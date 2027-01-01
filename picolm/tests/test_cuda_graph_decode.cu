/* test_cuda_graph_decode: experimental/cuda_graph_decode on a synthetic
 * multi-layer decode loop (dense GQA transformer and a top-k MoE variant,
 * F16 weights, F16 KV cache, greedy argmax on the device).
 *
 *   ./test_cuda_graph_decode [check]  1. cgd_rope_store / cgd_attn_decode
 *        against a double CPU reference; 2. every replay mode bit-identical
 *        to the eager run: the token and all logits of every step and the
 *        final KV cache, over a fresh decode, a decode at depth and a
 *        rewind-then-continue (speculative rollback) sequence; 3. a recorder
 *        that synchronises while capturing fails the capture cleanly.
 *   ./test_cuda_graph_decode small    the same on tiny shapes, without the
 *        deliberately broken capture (for compute-sanitizer, which reports
 *        that case's intended API errors)
 *   ./test_cuda_graph_decode bench    ms per token, eager vs replay modes,
 *                                     on model-like shapes
 *   make test-cuda-graph-decode
 *
 * Modes:
 *   eager      kernels take pos by value / pre-offset row pointers (engine style)
 *   eager-dev  kernels read the device-side position (set + advance kernels)
 *   graph-dev  captured once, replayed; position on the device, auto-advance
 *   graph-patch captured once with by-value kernels; every position-dependent
 *              argument rewritten with cudaGraphExecKernelNodeSetParams
 *   recapture  captured again every token, cudaGraphExecUpdate (old approach)
 */
#include "experimental/cuda_graph_decode.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <chrono>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(2); } } while (0)
#define REQ(x) do { if (!(x)) { fprintf(stderr, "FAILED: %s at %s:%d\n", #x, __FILE__, __LINE__); exit(1); } } while (0)

static int g_fail = 0;

/* ---- Synthetic model kernels -------------------------------------------------- */

__device__ __forceinline__ uint32_t hash32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16;
    return x;
}

__global__ void init_half(__half *w, size_t n, uint32_t seed, float scale) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const uint32_t h = hash32((uint32_t)i * 2654435761U ^ seed ^ (uint32_t)(i >> 32) * 40503U);
        w[i] = __float2half(((float)(h & 0xFFFFFF) / 8388608.0f - 1.0f) * scale);
    }
}

__global__ void init_float(float *w, size_t n, uint32_t seed, float scale, float offset) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const uint32_t h = hash32((uint32_t)i * 2654435761U ^ seed);
        w[i] = offset + ((float)(h & 0xFFFFFF) / 8388608.0f - 1.0f) * scale;
    }
}

/* x = emb[tok], r = 0 (the first add_rmsnorm adds nothing). */
__global__ void embed_kernel(float *x, float *r, const __half *emb, const int *tok, int D) {
    const int t = *tok;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        x[d] = __half2float(emb[(size_t)t * D + d]);
        r[d] = 0.0f;
    }
}

/* x += r; out = x / rms(x) * w. One block of 1024 threads. */
__global__ void add_rmsnorm_kernel(float *out, float *x, const float *r, const float *w, int D, float eps) {
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) { const float v = x[i] + r[i]; x[i] = v; ss += v * v; }
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, m);
    __shared__ float sm[32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        ss = lane < (int)(blockDim.x >> 5) ? sm[lane] : 0.0f;
        for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, m);
        if (lane == 0) sm[0] = ss;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(sm[0] / D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) out[i] = x[i] * inv * w[i];
}

/* y[e][o] = W_e[o] . x_e, a warp per row, 8 rows per block. blockIdx.y picks
 * the expert slot: W_e = W + ids[slot] * O * I (ids NULL: slot itself), x_e =
 * x + slot * x_stride, y_e = y + slot * O. I % 64 == 0. */
__global__ void __launch_bounds__(256)
gemv_f16(float *y, const __half *W, const float *x, int O, int I, const int *ids, int x_stride) {
    const int slot = blockIdx.y;
    const int e = ids ? ids[slot] : slot;
    const int o = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (o >= O) return;
    const __half2 *w = (const __half2 *)(W + ((size_t)e * O + o) * I);
    const float2 *xv = (const float2 *)(x + (size_t)slot * x_stride);
    float acc = 0.0f;
    for (int i = lane; i < I / 2; i += 32) {
        const float2 wf = __half22float2(w[i]);
        const float2 xf = xv[i];
        acc += wf.x * xf.x + wf.y * xf.y;
    }
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, m);
    if (lane == 0) y[(size_t)slot * O + o] = acc;
}

__global__ void silu_mul_kernel(float *g, const float *u, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const float a = g[i];
        g[i] = a / (1.0f + expf(-a)) * u[i];
    }
}

/* Router top-k with softmax over the chosen logits, one warp. E <= 1024, k <= 16. */
__global__ void topk_kernel(int *ids, float *wts, const float *logits, int E, int k) {
    const int lane = threadIdx.x;
    __shared__ float chosen_v[16];
    __shared__ int chosen_i[16];
    for (int t = 0; t < k; t++) {
        float bv = -INFINITY; int bi = 0x7fffffff;
        for (int e = lane; e < E; e += 32) {
            int taken = 0;
            for (int u = 0; u < t; u++) taken |= chosen_i[u] == e;
            const float v = logits[e];
            if (!taken && (v > bv || (v == bv && e < bi))) { bv = v; bi = e; }
        }
        for (int m = 16; m > 0; m >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, m);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, m);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { chosen_v[t] = bv; chosen_i[t] = bi; }
        __syncwarp();
    }
    if (lane == 0) {
        float s = 0.0f;
        for (int t = 0; t < k; t++) s += expf(chosen_v[t] - chosen_v[0]);
        for (int t = 0; t < k; t++) { ids[t] = chosen_i[t]; wts[t] = expf(chosen_v[t] - chosen_v[0]) / s; }
    }
}

/* r[d] = sum_t wts[t] * yk[t][d], fixed order. */
__global__ void moe_sum_kernel(float *r, const float *yk, const float *wts, int D, int k) {
    for (int d = blockIdx.x * blockDim.x + threadIdx.x; d < D; d += gridDim.x * blockDim.x) {
        float s = 0.0f;
        for (int t = 0; t < k; t++) s += wts[t] * yk[(size_t)t * D + d];
        r[d] = s;
    }
}

/* Greedy argmax over V logits (ties: lowest index), one block of 1024. */
__global__ void argmax_kernel(int *tok, const float *logits, int V) {
    float bv = -INFINITY; int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        const float v = logits[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    for (int m = 16; m > 0; m >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, m);
        const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, m);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < (int)(blockDim.x >> 5); w++)
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) { bv = sv[w]; bi = si[w]; }
        *tok = bi;
    }
}

/* ---- Synthetic model ----------------------------------------------------------- */

struct Cfg {
    const char *name;
    int D, L, H, KVH, Dh, F, V;
    int E, K, Fe;         /* E > 0: MoE FFN with E experts, top-K, expert width Fe */
    int max_pos, n_split;
};

struct Layer {
    __half *wq, *wk, *wv, *wo, *wg, *wu, *wd, *wr;
    float *n1, *n2;
    __half *kc, *vc;
};

struct Model {
    Cfg c;
    std::vector<Layer> L;
    __half *emb, *lm;
    float *nf, *cos_t, *sin_t;
    /* activations */
    float *x, *r, *xn, *q, *k, *v, *att, *g, *u, *logits, *partial, *yk, *wts;
    int *tok, *ids;
    size_t kv_row_bytes;
    int use_dpos;           /* recorder: device position (1) or by value + marks (0) */
    size_t weight_bytes;
    size_t active_bytes;    /* weights read per token (MoE: top-K experts only) */
};

static void fill_h(__half *p, size_t n, uint32_t seed, float scale) {
    init_half<<<1024, 256>>>(p, n, seed, scale);
    CK(cudaGetLastError());
}
static void fill_f(float *p, size_t n, uint32_t seed, float scale, float off) {
    init_float<<<256, 256>>>(p, n, seed, scale, off);
    CK(cudaGetLastError());
}
static __half *halloc(Model &m, size_t n, uint32_t seed, float scale) {
    __half *p; CK(cudaMalloc(&p, n * sizeof(__half))); fill_h(p, n, seed, scale);
    m.weight_bytes += n * sizeof(__half);
    return p;
}
static float *falloc(size_t n) { float *p; CK(cudaMalloc(&p, n * sizeof(float))); CK(cudaMemset(p, 0, n * sizeof(float))); return p; }

static void model_init(Model &m, const Cfg &c) {
    m.c = c; m.weight_bytes = 0;
    const int D = c.D, QD = c.H * c.Dh, KD = c.KVH * c.Dh;
    uint32_t seed = 1;
    m.emb = halloc(m, (size_t)c.V * D, seed++, 1.0f);
    m.lm = halloc(m, (size_t)c.V * D, seed++, 1.0f / sqrtf((float)D));
    m.nf = falloc(D); fill_f(m.nf, D, seed++, 0.1f, 1.0f);
    m.L.resize(c.L);
    m.kv_row_bytes = (size_t)KD * sizeof(__half);
    for (int l = 0; l < c.L; l++) {
        Layer &y = m.L[l];
        const float si = 1.0f / sqrtf((float)D);
        y.wq = halloc(m, (size_t)QD * D, seed++, 2.0f * si);
        y.wk = halloc(m, (size_t)KD * D, seed++, 2.0f * si);
        y.wv = halloc(m, (size_t)KD * D, seed++, si);
        y.wo = halloc(m, (size_t)D * QD, seed++, 1.0f / sqrtf((float)QD));
        if (c.E > 0) {
            y.wr = halloc(m, (size_t)c.E * D, seed++, 4.0f * si);
            y.wg = halloc(m, (size_t)c.E * c.Fe * D, seed++, si);
            y.wu = halloc(m, (size_t)c.E * c.Fe * D, seed++, si);
            y.wd = halloc(m, (size_t)c.E * D * c.Fe, seed++, 1.0f / sqrtf((float)c.Fe));
        } else {
            y.wr = NULL;
            y.wg = halloc(m, (size_t)c.F * D, seed++, si);
            y.wu = halloc(m, (size_t)c.F * D, seed++, si);
            y.wd = halloc(m, (size_t)D * c.F, seed++, 1.0f / sqrtf((float)c.F));
        }
        y.n1 = falloc(D); fill_f(y.n1, D, seed++, 0.1f, 1.0f);
        y.n2 = falloc(D); fill_f(y.n2, D, seed++, 0.1f, 1.0f);
        CK(cudaMalloc(&y.kc, (size_t)c.max_pos * m.kv_row_bytes));
        CK(cudaMalloc(&y.vc, (size_t)c.max_pos * m.kv_row_bytes));
    }
    /* NEOX tables, theta 10000 */
    const int half = c.Dh / 2;
    std::vector<float> ct((size_t)c.max_pos * half), st((size_t)c.max_pos * half);
    for (int p = 0; p < c.max_pos; p++)
        for (int i = 0; i < half; i++) {
            const double f = pow(10000.0, -2.0 * i / c.Dh);
            ct[(size_t)p * half + i] = (float)cos(p * f);
            st[(size_t)p * half + i] = (float)sin(p * f);
        }
    CK(cudaMalloc(&m.cos_t, ct.size() * 4)); CK(cudaMalloc(&m.sin_t, st.size() * 4));
    CK(cudaMemcpy(m.cos_t, ct.data(), ct.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(m.sin_t, st.data(), st.size() * 4, cudaMemcpyHostToDevice));
    const int FF = c.E > 0 ? c.K * c.Fe : c.F;
    m.x = falloc(D); m.r = falloc(D); m.xn = falloc(D);
    m.q = falloc(QD); m.k = falloc(KD); m.v = falloc(KD); m.att = falloc(QD);
    m.g = falloc(FF); m.u = falloc(FF);
    m.logits = falloc(c.V > c.E ? c.V : c.E);
    m.partial = falloc(cgd_attn_partial_floats(c.H, c.Dh, c.n_split));
    m.yk = falloc((size_t)(c.E > 0 ? c.K : 1) * D);
    m.wts = falloc(16);
    CK(cudaMalloc(&m.tok, sizeof(int))); CK(cudaMalloc(&m.ids, 16 * sizeof(int)));
    CK(cudaMemset(m.ids, 0, 16 * sizeof(int)));
    m.active_bytes = m.weight_bytes;
    if (c.E > 0) m.active_bytes -= (size_t)c.L * (c.E - c.K) * 3 * (size_t)c.Fe * D * sizeof(__half);
    CK(cudaDeviceSynchronize());
}

static void model_free(Model &m) {
    for (auto &y : m.L) {
        cudaFree(y.wq); cudaFree(y.wk); cudaFree(y.wv); cudaFree(y.wo);
        cudaFree(y.wg); cudaFree(y.wu); cudaFree(y.wd); if (y.wr) cudaFree(y.wr);
        cudaFree(y.n1); cudaFree(y.n2); cudaFree(y.kc); cudaFree(y.vc);
    }
    cudaFree(m.emb); cudaFree(m.lm); cudaFree(m.nf); cudaFree(m.cos_t); cudaFree(m.sin_t);
    float *fs[] = { m.x, m.r, m.xn, m.q, m.k, m.v, m.att, m.g, m.u, m.logits, m.partial, m.yk, m.wts };
    for (float *p : fs) cudaFree(p);
    cudaFree(m.tok); cudaFree(m.ids);
    m.L.clear();
}

/* KV rows [0, n) random (a "prefilled prompt"), the rest zero; same bytes every call. */
static void model_reset_kv(Model &m, int n, int tok0) {
    for (int l = 0; l < m.c.L; l++) {
        const size_t hal = m.kv_row_bytes / 2;
        CK(cudaMemset(m.L[l].kc, 0, (size_t)m.c.max_pos * m.kv_row_bytes));
        CK(cudaMemset(m.L[l].vc, 0, (size_t)m.c.max_pos * m.kv_row_bytes));
        if (n > 0) {
            fill_h(m.L[l].kc, (size_t)n * hal, 9000 + 2 * l, 1.5f);
            fill_h(m.L[l].vc, (size_t)n * hal, 9001 + 2 * l, 1.0f);
        }
    }
    CK(cudaMemcpy(m.tok, &tok0, sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());
}

static int gemv(cudaStream_t s, float *y, const __half *W, const float *x, int O, int I,
                const int *ids = NULL, int slots = 1, int x_stride = 0) {
    gemv_f16<<<dim3((O + 7) / 8, slots), 256, 0, s>>>(y, W, x, O, I, ids, x_stride);
    return cudaPeekAtLastError() == cudaSuccess;
}

/* One decode token. Kernel count per layer: dense 13, MoE 16. */
static int record_token(cgd_graph *g, cudaStream_t s, const int *d_pos, int pos, void *user) {
    Model &m = *(Model *)user;
    const Cfg &c = m.c;
    const int D = c.D, QD = c.H * c.Dh, KD = c.KVH * c.Dh, half = c.Dh / 2;
    const float scale = 1.0f / sqrtf((float)c.Dh);
    const int patch = !m.use_dpos && g && cgd_graph_capturing(g);
    int ok = 1;
    embed_kernel<<<1, 256, 0, s>>>(m.x, m.r, m.emb, m.tok, D);
    for (int l = 0; l < c.L && ok; l++) {
        const Layer &y = m.L[l];
        add_rmsnorm_kernel<<<1, 1024, 0, s>>>(m.xn, m.x, m.r, y.n1, D, 1e-5f);
        ok &= gemv(s, m.q, y.wq, m.xn, QD, D);
        ok &= gemv(s, m.k, y.wk, m.xn, KD, D);
        ok &= gemv(s, m.v, y.wv, m.xn, KD, D);
        if (m.use_dpos) {
            ok &= cgd_rope_store_launch(s, m.q, m.k, m.v, y.kc, y.vc, m.cos_t, m.sin_t,
                                        c.H, c.KVH, c.Dh, c.max_pos, pos, d_pos);
            ok &= cgd_attn_decode_launch(s, m.att, m.q, y.kc, y.vc, m.partial, c.H, c.KVH, c.Dh,
                                         c.n_split, scale, pos, d_pos);
        } else {
            ok &= cgd_rope_store_rows_launch(s, m.q, m.k, m.v,
                                             (char *)y.kc + (size_t)pos * m.kv_row_bytes,
                                             (char *)y.vc + (size_t)pos * m.kv_row_bytes,
                                             m.cos_t + (size_t)pos * half, m.sin_t + (size_t)pos * half,
                                             c.H, c.KVH, c.Dh);
            if (patch) {
                ok &= cgd_mark_pos_arg(g, 0, CGD_ROPE_NARGS, CGD_ROPE_ARG_KROW, CGD_ARG_PTR, y.kc, (long long)m.kv_row_bytes, 0);
                ok &= cgd_mark_pos_arg(g, 0, CGD_ROPE_NARGS, CGD_ROPE_ARG_VROW, CGD_ARG_PTR, y.vc, (long long)m.kv_row_bytes, 0);
                ok &= cgd_mark_pos_arg(g, 0, CGD_ROPE_NARGS, CGD_ROPE_ARG_COS, CGD_ARG_PTR, m.cos_t, (long long)half * 4, 0);
                ok &= cgd_mark_pos_arg(g, 0, CGD_ROPE_NARGS, CGD_ROPE_ARG_SIN, CGD_ARG_PTR, m.sin_t, (long long)half * 4, 0);
            }
            ok &= cgd_attn_decode_launch(s, m.att, m.q, y.kc, y.vc, m.partial, c.H, c.KVH, c.Dh,
                                         c.n_split, scale, pos, NULL);
            if (patch) ok &= cgd_mark_pos_arg(g, 1, CGD_ATTN_NARGS, CGD_ATTN_ARG_NKEYS, CGD_ARG_INT, NULL, 1, 1);
        }
        ok &= gemv(s, m.r, y.wo, m.att, D, QD);
        add_rmsnorm_kernel<<<1, 1024, 0, s>>>(m.xn, m.x, m.r, y.n2, D, 1e-5f);
        if (c.E > 0) {
            ok &= gemv(s, m.logits, y.wr, m.xn, c.E, D);
            topk_kernel<<<1, 32, 0, s>>>(m.ids, m.wts, m.logits, c.E, c.K);
            ok &= gemv(s, m.g, y.wg, m.xn, c.Fe, D, m.ids, c.K, 0);
            ok &= gemv(s, m.u, y.wu, m.xn, c.Fe, D, m.ids, c.K, 0);
            silu_mul_kernel<<<(c.K * c.Fe + 255) / 256, 256, 0, s>>>(m.g, m.u, c.K * c.Fe);
            ok &= gemv(s, m.yk, y.wd, m.g, D, c.Fe, m.ids, c.K, c.Fe);
            moe_sum_kernel<<<(D + 255) / 256, 256, 0, s>>>(m.r, m.yk, m.wts, D, c.K);
        } else {
            ok &= gemv(s, m.g, y.wg, m.xn, c.F, D);
            ok &= gemv(s, m.u, y.wu, m.xn, c.F, D);
            silu_mul_kernel<<<(c.F + 255) / 256, 256, 0, s>>>(m.g, m.u, c.F);
            ok &= gemv(s, m.r, y.wd, m.g, D, c.F);
        }
    }
    add_rmsnorm_kernel<<<1, 1024, 0, s>>>(m.xn, m.x, m.r, m.nf, D, 1e-5f);
    ok &= gemv(s, m.logits, m.lm, m.xn, c.V, D);
    argmax_kernel<<<1, 1024, 0, s>>>(m.tok, m.logits, c.V);
    return ok && cudaPeekAtLastError() == cudaSuccess;
}

/* ---- Runs ------------------------------------------------------------------------ */

enum { M_EAGER, M_EAGER_DEV, M_GRAPH_DEV, M_GRAPH_PATCH, M_RECAP, M_COUNT };
static const char *mode_name[M_COUNT] = { "eager", "eager-dev", "graph-dev", "graph-patch", "recapture" };

struct Runner {
    Model *m; cudaStream_t s; int mode; cgd_graph *g; int captured;
    void init(Model *mm, cudaStream_t ss, int md) {
        m = mm; s = ss; mode = md; captured = 0;
        const int dev = md == M_EAGER_DEV || md == M_GRAPH_DEV;
        g = cgd_graph_create(s, dev ? CGD_POS_DEVICE : CGD_POS_PATCH, record_token, m);
        REQ(g);
    }
    void fini() { cgd_graph_destroy(g); g = NULL; }
    /* Decode one token at pos; `jump`: pos does not follow the previous step. */
    void step(int pos, int jump) {
        m->use_dpos = mode == M_EAGER_DEV || mode == M_GRAPH_DEV;
        switch (mode) {
        case M_EAGER: case M_EAGER_DEV:
            REQ(cgd_graph_run_eager(g, pos)); break;
        case M_GRAPH_DEV: case M_GRAPH_PATCH:
            if (!captured) { REQ(cgd_graph_capture(g, pos)); captured = 1; REQ(cgd_graph_launch(g)); }
            else if (jump) REQ(cgd_graph_launch_at(g, pos));
            else REQ(cgd_graph_launch(g));
            break;
        case M_RECAP:
            REQ(cgd_graph_recapture(g, pos)); REQ(cgd_graph_launch(g)); break;
        }
    }
};

struct Trace { std::vector<int> tok; std::vector<float> logits; std::vector<uint8_t> kv; };

/* Steps: list of (pos, token to force or -1). Records token + logits per step and the final KV. */
static void run_trace(Model &m, cudaStream_t s, int mode, int prefill, const std::vector<int> &pos_list,
                      const std::vector<int> &force_tok, Trace &t) {
    model_reset_kv(m, prefill, 7);
    Runner r; r.init(&m, s, mode);
    const int V = m.c.V;
    std::vector<float> lg(V);
    int prev = -2;
    for (size_t i = 0; i < pos_list.size(); i++) {
        if (force_tok[i] >= 0) CK(cudaMemcpyAsync(m.tok, &force_tok[i], sizeof(int), cudaMemcpyHostToDevice, s));
        r.step(pos_list[i], pos_list[i] != prev + 1);
        prev = pos_list[i];
        int tk;
        CK(cudaMemcpyAsync(&tk, m.tok, sizeof(int), cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(lg.data(), m.logits, V * sizeof(float), cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        t.tok.push_back(tk);
        t.logits.insert(t.logits.end(), lg.begin(), lg.end());
    }
    const size_t kvb = (size_t)m.c.max_pos * m.kv_row_bytes;
    t.kv.resize(2 * kvb * m.c.L);
    for (int l = 0; l < m.c.L; l++) {
        CK(cudaMemcpy(t.kv.data() + (2 * l) * kvb, m.L[l].kc, kvb, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(t.kv.data() + (2 * l + 1) * kvb, m.L[l].vc, kvb, cudaMemcpyDeviceToHost));
    }
    r.fini();
}

static void check_equal(const char *what, const Trace &a, const Trace &b, const char *mode) {
    const int tok_ok = a.tok == b.tok;
    const int lg_ok = a.logits.size() == b.logits.size() &&
                      !memcmp(a.logits.data(), b.logits.data(), a.logits.size() * 4);
    const int kv_ok = a.kv == b.kv;
    int finite = 1;
    for (float v : b.logits) if (!isfinite(v)) { finite = 0; break; }
    const int ok = tok_ok && lg_ok && kv_ok && finite;
    printf("  %-34s %-12s tokens %s  logits %s  kv %s%s\n", what, mode, tok_ok ? "same" : "DIFF",
           lg_ok ? "bit-identical" : "DIFF", kv_ok ? "bit-identical" : "DIFF", finite ? "" : "  NON-FINITE");
    if (!ok) g_fail++;
}

static void check_modes(const Cfg &c, int n_steps, int depth) {
    Model m; model_init(m, c);
    cudaStream_t s; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    printf("%s: D %d, %d layers, %d/%d heads x %d, %s, V %d, max_pos %d, %d splits\n", c.name, c.D, c.L, c.H, c.KVH,
           c.Dh, c.E > 0 ? "MoE" : "dense", c.V, c.max_pos, c.n_split);
    struct Seq { const char *name; int prefill; std::vector<int> pos, force; } seqs[3];
    seqs[0].name = "fresh decode from pos 0"; seqs[0].prefill = 0;
    for (int i = 0; i < n_steps; i++) { seqs[0].pos.push_back(i); seqs[0].force.push_back(-1); }
    seqs[1].name = "decode at depth"; seqs[1].prefill = depth;
    for (int i = 0; i < n_steps; i++) { seqs[1].pos.push_back(depth + i); seqs[1].force.push_back(-1); }
    /* speculative rollback: decode, rewind to the middle with a different token, decode on */
    seqs[2].name = "rewind and continue"; seqs[2].prefill = depth;
    for (int i = 0; i < n_steps; i++) { seqs[2].pos.push_back(depth + i); seqs[2].force.push_back(-1); }
    for (int i = 0; i < n_steps; i++) { seqs[2].pos.push_back(depth + n_steps / 2 + i); seqs[2].force.push_back(i == 0 ? 3 : -1); }
    for (auto &q : seqs) {
        Trace ref; run_trace(m, s, M_EAGER, q.prefill, q.pos, q.force, ref);
        int changes = 0;
        for (size_t i = 1; i < ref.tok.size(); i++) changes += ref.tok[i] != ref.tok[i - 1];
        printf("  %-34s eager        %zu steps, %d token changes, first tokens %d %d %d %d\n", q.name, ref.tok.size(),
               changes, ref.tok[0], ref.tok[1], ref.tok[2], ref.tok[3]);
        if (changes == 0) { printf("  (degenerate: the same token every step)\n"); g_fail++; }
        for (int md = M_EAGER_DEV; md < M_COUNT; md++) {
            Trace t; run_trace(m, s, md, q.prefill, q.pos, q.force, t);
            check_equal(q.name, ref, t, mode_name[md]);
        }
    }
    CK(cudaStreamDestroy(s));
    model_free(m);
}

/* ---- Kernel checks against a double CPU reference ------------------------------- */

static float h2f(__half h) { return __half2float(h); }

static void check_kernels(void) {
    cudaStream_t s; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    struct { int H, KVH, Dh, n_split, pos, max_pos; } cs[] = {
        { 8, 2, 64, 4, 0, 64 }, { 8, 8, 32, 3, 17, 64 }, { 16, 4, 128, 8, 200, 512 },
        { 4, 1, 256, 16, 5, 64 }, { 32, 8, 128, 8, 1000, 1024 }, { 12, 4, 64, 256, 300, 512 },
    };
    for (auto &c : cs) {
        const int QD = c.H * c.Dh, KD = c.KVH * c.Dh, half = c.Dh / 2;
        uint32_t st = 1234 + c.pos;
        auto rnd = [&]() { st ^= st << 13; st ^= st >> 17; st ^= st << 5; return (st % 20001) / 10000.0f - 1.0f; };
        std::vector<float> q(QD), k(KD), v(KD), ct((size_t)c.max_pos * half), sn((size_t)c.max_pos * half);
        for (auto &x : q) x = rnd() * 2; for (auto &x : k) x = rnd() * 2; for (auto &x : v) x = rnd();
        for (int p = 0; p < c.max_pos; p++) for (int i = 0; i < half; i++) {
            const double f = pow(10000.0, -2.0 * i / c.Dh);
            ct[(size_t)p * half + i] = (float)cos(p * f); sn[(size_t)p * half + i] = (float)sin(p * f);
        }
        std::vector<__half> kc((size_t)c.max_pos * KD), vc((size_t)c.max_pos * KD);
        for (size_t i = 0; i < kc.size(); i++) { kc[i] = __float2half(rnd() * 1.5f); vc[i] = __float2half(rnd()); }
        float *dq, *dk, *dv, *dct, *dsn, *dout, *dpart; __half *dkc, *dvc; int *dpos;
        CK(cudaMalloc(&dq, QD * 4)); CK(cudaMalloc(&dk, KD * 4)); CK(cudaMalloc(&dv, KD * 4));
        CK(cudaMalloc(&dct, ct.size() * 4)); CK(cudaMalloc(&dsn, sn.size() * 4));
        CK(cudaMalloc(&dkc, kc.size() * 2)); CK(cudaMalloc(&dvc, vc.size() * 2));
        CK(cudaMalloc(&dout, QD * 4)); CK(cudaMalloc(&dpos, 4));
        CK(cudaMalloc(&dpart, cgd_attn_partial_floats(c.H, c.Dh, c.n_split) * 4));
        CK(cudaMemcpy(dq, q.data(), QD * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dk, k.data(), KD * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dv, v.data(), KD * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dct, ct.data(), ct.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dsn, sn.data(), sn.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dkc, kc.data(), kc.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dvc, vc.data(), vc.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dpos, &c.pos, 4, cudaMemcpyHostToDevice));
        REQ(cgd_rope_store_launch(s, dq, dk, dv, dkc, dvc, dct, dsn, c.H, c.KVH, c.Dh, c.max_pos, -99, dpos));
        const float scale = 1.0f / sqrtf((float)c.Dh);
        REQ(cgd_attn_decode_launch(s, dout, dq, dkc, dvc, dpart, c.H, c.KVH, c.Dh, c.n_split, scale, -99, dpos));
        std::vector<float> out(QD), gq(QD);
        std::vector<__half> gkc(kc.size()), gvc(vc.size());
        CK(cudaMemcpyAsync(out.data(), dout, QD * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(gq.data(), dq, QD * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(gkc.data(), dkc, kc.size() * 2, cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(gvc.data(), dvc, vc.size() * 2, cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        /* reference: rope in double, the stored row rounded to f16 */
        std::vector<double> rq(QD);
        double rope_err = 0;
        for (int h = 0; h < c.H + c.KVH; h++) {
            const int isk = h >= c.H;
            const float *x = isk ? &k[(size_t)(h - c.H) * c.Dh] : &q[(size_t)h * c.Dh];
            for (int d = 0; d < half; d++) {
                const double cc = ct[(size_t)c.pos * half + d], ss = sn[(size_t)c.pos * half + d];
                const double o1 = x[d] * cc - x[d + half] * ss, o2 = x[d] * ss + x[d + half] * cc;
                if (isk) {
                    const size_t b = (size_t)c.pos * KD + (size_t)(h - c.H) * c.Dh;
                    rope_err = fmax(rope_err, fabs(h2f(gkc[b + d]) - o1) / (fabs(o1) + 1e-2));
                    rope_err = fmax(rope_err, fabs(h2f(gkc[b + d + half]) - o2) / (fabs(o2) + 1e-2));
                    kc[b + d] = gkc[b + d]; kc[b + d + half] = gkc[b + d + half];   /* use the stored bytes */
                } else {
                    rq[(size_t)h * c.Dh + d] = o1; rq[(size_t)h * c.Dh + d + half] = o2;
                    rope_err = fmax(rope_err, fabs(gq[(size_t)h * c.Dh + d] - o1));
                    rope_err = fmax(rope_err, fabs(gq[(size_t)h * c.Dh + d + half] - o2));
                }
            }
        }
        int v_ok = 1;
        for (int i = 0; i < KD; i++) {
            const size_t b = (size_t)c.pos * KD + i;
            if (__half_as_ushort(gvc[b]) != __half_as_ushort(__float2half(v[i]))) v_ok = 0;
            vc[b] = gvc[b];
        }
        /* rows other than pos untouched */
        int other_ok = 1;
        for (int p = 0; p < c.max_pos; p++) {
            if (p == c.pos) continue;
            if (memcmp(&gkc[(size_t)p * KD], &kc[(size_t)p * KD], KD * 2) || memcmp(&gvc[(size_t)p * KD], &vc[(size_t)p * KD], KD * 2)) other_ok = 0;
        }
        double attn_err = 0, amax = 0;
        const int G = c.H / c.KVH;
        for (int h = 0; h < c.H; h++) {
            const int kh = h / G;
            std::vector<double> sc(c.pos + 1);
            double mx = -1e300;
            for (int j = 0; j <= c.pos; j++) {
                double dot = 0;
                for (int d = 0; d < c.Dh; d++) dot += (double)gq[(size_t)h * c.Dh + d] * h2f(kc[(size_t)j * KD + kh * c.Dh + d]);
                sc[j] = dot * scale; mx = fmax(mx, sc[j]);
            }
            double sum = 0;
            for (int j = 0; j <= c.pos; j++) { sc[j] = exp(sc[j] - mx); sum += sc[j]; }
            for (int d = 0; d < c.Dh; d++) {
                double o = 0;
                for (int j = 0; j <= c.pos; j++) o += sc[j] * h2f(vc[(size_t)j * KD + kh * c.Dh + d]);
                o /= sum;
                attn_err = fmax(attn_err, fabs(out[(size_t)h * c.Dh + d] - o));
                amax = fmax(amax, fabs(o));
            }
        }
        const int ok = rope_err < 2e-3 && v_ok && other_ok && attn_err < 1e-4 * (amax > 1 ? amax : 1) && isfinite(attn_err);
        printf("  kernels H %2d KVH %d Dh %3d splits %3d pos %4d: rope max err %.2e, v store %s, other rows %s, attn max |err| %.2e (max |o| %.2f) %s\n",
               c.H, c.KVH, c.Dh, c.n_split, c.pos, rope_err, v_ok ? "exact" : "WRONG", other_ok ? "untouched" : "CHANGED",
               attn_err, amax, ok ? "ok" : "FAIL");
        if (!ok) g_fail++;
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dct); cudaFree(dsn); cudaFree(dkc); cudaFree(dvc);
        cudaFree(dout); cudaFree(dpos); cudaFree(dpart);
    }
    /* argument validation */
    REQ(!cgd_attn_decode_launch(s, NULL, NULL, NULL, NULL, NULL, 8, 3, 64, 4, 1.0f, 0, NULL));
    REQ(!cgd_attn_decode_launch(s, NULL, NULL, NULL, NULL, NULL, 8, 2, 96, 4, 1.0f, 0, NULL));
    REQ(!cgd_attn_decode_launch(s, NULL, NULL, NULL, NULL, NULL, 8, 2, 64, 0, 1.0f, 0, NULL));
    REQ(!cgd_rope_store_launch(s, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 8, 2, 63, 16, 0, NULL));
    REQ(!cgd_graph_create(s, 7, record_token, NULL));
    REQ(!cgd_graph_create(NULL, CGD_POS_DEVICE, record_token, NULL));
    CK(cudaStreamDestroy(s));
}

/* A recorder that synchronises: the capture must fail cleanly and eager must still work. */
static int bad_recorder(cgd_graph *g, cudaStream_t s, const int *d_pos, int pos, void *user) {
    (void)g; (void)d_pos; (void)pos;
    int *dev = (int *)user;
    cgd_advance_pos_launch(s, dev);
    return cudaStreamSynchronize(s) == cudaSuccess;   /* illegal while capturing */
}

static void check_capture_failure(void) {
    cudaStream_t s; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    int *d; CK(cudaMalloc(&d, 4)); CK(cudaMemset(d, 0, 4));
    cgd_graph *g = cgd_graph_create(s, CGD_POS_PATCH, bad_recorder, d);
    REQ(g);
    const int cap = cgd_graph_capture(g, 0);
    const int launch = cgd_graph_launch(g);
    const int eager = cgd_graph_run_eager(g, 0);
    int v = -1; CK(cudaMemcpy(&v, d, 4, cudaMemcpyDeviceToHost));
    const int ok = !cap && !launch && eager && v == 1 && cudaGetLastError() == cudaSuccess;
    printf("  broken capture (recorder syncs): capture %s, replay refused %s, eager run %s %s\n",
           cap ? "SUCCEEDED" : "failed cleanly", launch ? "NO" : "yes", eager && v == 1 ? "ok" : "BROKEN", ok ? "ok" : "FAIL");
    if (!ok) g_fail++;
    cgd_graph_destroy(g);
    cudaFree(d);
    CK(cudaStreamDestroy(s));
}

/* ---- Bench ----------------------------------------------------------------------- */

static double now_us(void) {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void bench_cfg(const Cfg &c, int depth, int n_tok) {
    Model m; model_init(m, c);
    cudaStream_t s; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    const int per_layer = c.E > 0 ? 16 : 13;
    const int kernels = 1 + c.L * per_layer + 3;
    printf("%-11s D %4d L %2d %s weights %5.2f GB, %4d kernels/token, depth %d, %d tokens\n", c.name, c.D, c.L,
           c.E > 0 ? "MoE  " : "dense", m.weight_bytes / 1e9, kernels, depth, n_tok);
    double ms_sync[M_COUNT], ms_pipe[M_COUNT], host_us[M_COUNT];
    int nodes = 0, patches = 0;
    for (int md = 0; md < M_COUNT; md++) {
        if (md == M_EAGER_DEV) { ms_sync[md] = ms_pipe[md] = host_us[md] = 0; continue; }
        for (int pass = 0; pass < 2; pass++) {   /* pass 0: per-token sync (real greedy decode); 1: no sync */
            model_reset_kv(m, depth, 7);
            Runner r; r.init(&m, s, md);
            for (int i = 0; i < 4; i++) r.step(depth + i, 0);     /* warm-up (and capture) */
            CK(cudaStreamSynchronize(s));
            int tk;
            double host = 0;
            cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
            const double t0 = now_us();
            CK(cudaEventRecord(e0, s));
            for (int i = 4; i < 4 + n_tok; i++) {
                const double h0 = now_us();
                r.step(depth + i, 0);
                host += now_us() - h0;
                if (pass == 0) {
                    CK(cudaMemcpyAsync(&tk, m.tok, sizeof(int), cudaMemcpyDeviceToHost, s));
                    CK(cudaStreamSynchronize(s));
                }
            }
            CK(cudaEventRecord(e1, s));
            CK(cudaEventSynchronize(e1));
            const double wall = (now_us() - t0) / 1000.0;
            (void)wall;
            float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
            if (pass == 0) { ms_sync[md] = ms / n_tok; host_us[md] = host / n_tok; }
            else ms_pipe[md] = ms / n_tok;
            if (md == M_GRAPH_DEV) nodes = cgd_graph_nodes(r.g);
            if (md == M_GRAPH_PATCH) patches = cgd_graph_patch_count(r.g);
            CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
            r.fini();
        }
    }
    const double gbps = m.active_bytes / (ms_pipe[M_GRAPH_DEV] * 1e-3) / 1e9;
    printf("   %-12s %9s %9s %10s %9s\n", "mode", "ms/tok", "vs eager", "host us", "no-sync");
    for (int md = 0; md < M_COUNT; md++) {
        if (md == M_EAGER_DEV) continue;
        printf("   %-12s %9.3f %+8.1f%% %10.1f %9.3f\n", mode_name[md], ms_sync[md],
               100.0 * (ms_sync[M_EAGER] / ms_sync[md] - 1.0), host_us[md], ms_pipe[md]);
    }
    printf("   graph nodes %d, node updates per replay (graph-patch) %d, weights read at graph-dev no-sync %.0f GB/s\n",
           nodes, patches, gbps);
    CK(cudaStreamDestroy(s));
    model_free(m);
}

int main(int argc, char **argv) {
    const char *what = argc > 1 ? argv[1] : "check";
    int dev = 0; cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, dev));
    printf("device: %s (sm_%d%d)\n", p.name, p.major, p.minor);
    if (!strcmp(what, "small")) {
        check_kernels();   /* no deliberate capture failure: the sanitizer would count its API errors */
        Cfg a = { "tiny-dense", 256, 2, 4, 2, 64, 512, 1000, 0, 0, 0, 64, 4 };
        Cfg b = { "tiny-moe", 256, 2, 4, 1, 64, 0, 1000, 8, 2, 128, 64, 3 };
        check_modes(a, 6, 20);
        check_modes(b, 6, 20);
    } else if (!strcmp(what, "check")) {
        check_kernels();
        check_capture_failure();
        Cfg a = { "dense", 1024, 6, 16, 4, 128, 2816, 8192, 0, 0, 0, 512, 8 };
        Cfg b = { "moe", 1024, 4, 16, 2, 64, 0, 8192, 32, 8, 512, 512, 8 };
        Cfg c = { "dense-hd256", 512, 3, 4, 1, 256, 1536, 4096, 0, 0, 0, 256, 16 };
        check_modes(a, 40, 300);
        check_modes(b, 40, 300);
        check_modes(c, 24, 100);
    } else if (!strcmp(what, "bench")) {
        const int depth = argc > 2 ? atoi(argv[2]) : 512;
        const int n_tok = argc > 3 ? atoi(argv[3]) : 128;
        Cfg cs[] = {
            { "tiny",       512,  8,  8, 2,  64, 1536,  8192,  0, 0,   0, 2048, 8 },
            { "0.6B-like", 1024, 28, 16, 8, 128, 3072, 32000,  0, 0,   0, 2048, 8 },
            { "1B-like",   2048, 16, 32, 8,  64, 8192, 32000,  0, 0,   0, 2048, 8 },
            { "moe-A1B",   2048, 12, 32, 4, 128,    0, 32000, 32, 8, 768, 2048, 8 },
            { "8B-slice",  4096,  8, 32, 8, 128, 14336, 32000, 0, 0,   0, 2048, 8 },
        };
        for (auto &c : cs) bench_cfg(c, depth, n_tok);
    } else {
        fprintf(stderr, "usage: %s [check|small|bench [depth] [tokens]]\n", argv[0]);
        return 2;
    }
    if (strcmp(what, "bench")) printf("%s\n", g_fail ? "FAILED" : "ALL OK");
    return g_fail ? 1 : 0;
}
