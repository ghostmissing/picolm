/*
 * picolm-vision: CUDA FP16 encoder (qwen3vl_merger family), Volta (sm_70) and newer.
 *
 * Weights are dequantised once at load to FP16 (F32/F16/BF16/Q8_0 sources).
 * Every matmul, including attention Q.K^T and P.V, runs through one WMMA
 * tensor-core GEMM (FP16 inputs, FP32 accumulation) with a fused epilogue
 * (scale, bias, GELU, residual add, FP32 or FP16 store). The residual stream,
 * LayerNorm statistics, attention scores and softmax stay in FP32; GEMM inputs
 * (normed activations, Q/K/V, probabilities, MLP hidden) are FP16.
 */
#define PICOLM_VISION_INTERNAL
#include "vision.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

using namespace nvcuda;

#define GM_BM 64
#define GM_BN 64
#define GM_BK 32
#define GM_LDS (GM_BK + 8)
#define GM_LDC (GM_BN + 4)
#define GM_THREADS 128

/* score + probability scratch bound for one attention chunk */
#define ATTN_BUDGET_BYTES (256u << 20)

struct GemmArgs {
    const half *A, *B; /* A [M][K] (lda), B [N][K] (ldb): C = A . B^T */
    int M, N, K;
    long long lda, ldb, ldc, ldr;
    long long sA, sB, sC, sR; /* per blockIdx.z strides (elements) */
    const float *bias;        /* [N] or NULL */
    float alpha;
    int act;                  /* 0 none, 1 GELU (tanh) */
    const float *R;           /* residual [M][N] (ldr) added after act, or NULL */
    float *Cf;                /* FP32 out, or */
    half *Ch;                 /* FP16 out */
    int vec;                  /* 16-byte loads allowed */
};

__device__ __forceinline__ float gelu_f(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * x * (1.0f + 0.044715f * x * x)));
}

__device__ __forceinline__ void load_chunk(half *dst, const half *src, int row, int rows, int k, int K,
                                           long long ld, int vec) {
    if (row < rows && vec && k + 8 <= K) {
        *(uint4 *)dst = *(const uint4 *)(src + (long long)row * ld + k);
    } else {
#pragma unroll
        for (int j = 0; j < 8; j++)
            dst[j] = (row < rows && k + j < K) ? src[(long long)row * ld + k + j] : __float2half(0.0f);
    }
}

__global__ void __launch_bounds__(GM_THREADS) k_gemm(GemmArgs a) {
    __shared__ __align__(16) half As[GM_BM * GM_LDS];
    __shared__ __align__(16) half Bs[GM_BN * GM_LDS];
    __shared__ __align__(16) float Cs[GM_BM * GM_LDC];
    const int z = blockIdx.z;
    const half *A = a.A + (long long)z * a.sA;
    const half *B = a.B + (long long)z * a.sB;
    const int m0 = blockIdx.y * GM_BM, n0 = blockIdx.x * GM_BN;
    const int tid = threadIdx.x, warp = tid / 32, wm = warp / 2, wn = warp % 2;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 2; j++) wmma::fill_fragment(acc[i][j], 0.0f);

    for (int k0 = 0; k0 < a.K; k0 += GM_BK) {
        for (int c = tid; c < GM_BM * GM_BK / 8; c += GM_THREADS) {
            const int r = c / (GM_BK / 8), kc = (c % (GM_BK / 8)) * 8;
            load_chunk(As + r * GM_LDS + kc, A, m0 + r, a.M, k0 + kc, a.K, a.lda, a.vec);
            load_chunk(Bs + r * GM_LDS + kc, B, n0 + r, a.N, k0 + kc, a.K, a.ldb, a.vec);
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < GM_BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb[2];
#pragma unroll
            for (int i = 0; i < 2; i++) wmma::load_matrix_sync(fa[i], As + (wm * 32 + i * 16) * GM_LDS + kk, GM_LDS);
#pragma unroll
            for (int j = 0; j < 2; j++) wmma::load_matrix_sync(fb[j], Bs + (wn * 32 + j * 16) * GM_LDS + kk, GM_LDS);
#pragma unroll
            for (int i = 0; i < 2; i++)
#pragma unroll
                for (int j = 0; j < 2; j++) wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 2; j++)
            wmma::store_matrix_sync(Cs + (wm * 32 + i * 16) * GM_LDC + wn * 32 + j * 16, acc[i][j], GM_LDC,
                                    wmma::mem_row_major);
    __syncthreads();
    for (int idx = tid; idx < GM_BM * GM_BN; idx += GM_THREADS) {
        const int r = idx / GM_BN, c = idx % GM_BN, gm = m0 + r, gn = n0 + c;
        if (gm >= a.M || gn >= a.N) continue;
        float v = Cs[r * GM_LDC + c] * a.alpha;
        if (a.bias) v += a.bias[gn];
        if (a.act == 1) v = gelu_f(v);
        if (a.R) v += a.R[(long long)z * a.sR + (long long)gm * a.ldr + gn];
        const long long o = (long long)z * a.sC + (long long)gm * a.ldc + gn;
        if (a.Cf) a.Cf[o] = v;
        else a.Ch[o] = __float2half(v);
    }
}

/* LayerNorm over rows of E floats -> FP16. One block (256 threads) per row. */
__global__ void k_layernorm(const float *x, int E, const float *w, const float *b, float eps, half *y) {
    const float *xr = x + (long long)blockIdx.x * E;
    half *yr = y + (long long)blockIdx.x * E;
    __shared__ float red[32];
    float s = 0.0f;
    for (int e = threadIdx.x; e < E; e += blockDim.x) s += xr[e];
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x / 32] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : 0.0f;
        for (int o = 16; o; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
        if (threadIdx.x == 0) red[0] = t;
    }
    __syncthreads();
    const float mean = red[0] / (float)E;
    __syncthreads();
    float v = 0.0f;
    for (int e = threadIdx.x; e < E; e += blockDim.x) { const float d = xr[e] - mean; v += d * d; }
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x / 32] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : 0.0f;
        for (int o = 16; o; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
        if (threadIdx.x == 0) red[0] = t;
    }
    __syncthreads();
    const float sc = rsqrtf(red[0] / (float)E + eps);
    for (int e = threadIdx.x; e < E; e += blockDim.x) yr[e] = __float2half((xr[e] - mean) * sc * w[e] + b[e]);
}

/* im2col of the planar CHW image in merge order: cols[t][c*P*P + ky*P + kx] */
__global__ void k_im2col(const float *chw, int W, int H, int P, int gw, int n, half *cols) {
    const int K = 3 * P * P;
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)n * K) return;
    const int t = (int)(idx / K), k = (int)(idx % K);
    const int blk = t / 4, in = t % 4, bw = gw / 2;
    const int py = (blk / bw) * 2 + in / 2, px = (blk % bw) * 2 + in % 2;
    const int c = k / (P * P), ky = (k / P) % P, kx = k % P;
    cols[idx] = __float2half(chw[((long long)c * H + py * P + ky) * W + px * P + kx]);
}

/* qkv [n][3E] f32 -> rotated Q, K [NH][n][D] and transposed V [NH][D][ldv], FP16 */
__global__ void k_rope_split(const float *qkv, int n, int E, int NH, int D, const float *cs, const float *sn,
                             half *Q, half *K, half *Vt, int ldv) {
    const int t = blockIdx.x;
    const int half_d = D / 2;
    for (int i = threadIdx.x; i < NH * half_d; i += blockDim.x) {
        const int h = i / half_d, j = i % half_d;
        const float c = cs[(long long)t * half_d + j], s = sn[(long long)t * half_d + j];
        const float *q = qkv + (long long)t * 3 * E + h * D;
        const float *k = q + E;
        const float q0 = q[j], q1 = q[j + half_d], k0 = k[j], k1 = k[j + half_d];
        half *qo = Q + ((long long)h * n + t) * D, *ko = K + ((long long)h * n + t) * D;
        qo[j] = __float2half(q0 * c - q1 * s);
        qo[j + half_d] = __float2half(q0 * s + q1 * c);
        ko[j] = __float2half(k0 * c - k1 * s);
        ko[j + half_d] = __float2half(k0 * s + k1 * c);
    }
    for (int i = threadIdx.x; i < NH * D; i += blockDim.x) {
        const int h = i / D, d = i % D;
        Vt[((long long)h * D + d) * ldv + t] = __float2half(qkv[(long long)t * 3 * E + 2 * E + h * D + d]);
    }
}

/* row softmax: S [rows][ld] f32 (n valid) -> P [rows][ld] f16, pad columns zeroed */
__global__ void k_softmax(const float *S, int n, int ld, half *Pm) {
    const float *s = S + (long long)blockIdx.x * ld;
    half *p = Pm + (long long)blockIdx.x * ld;
    __shared__ float red[32];
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < n; j += blockDim.x) mx = fmaxf(mx, s[j]);
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x / 32] = mx;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : -INFINITY;
        for (int o = 16; o; o >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, o));
        if (threadIdx.x == 0) red[0] = t;
    }
    __syncthreads();
    mx = red[0];
    __syncthreads();
    float sum = 0.0f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) sum += __expf(s[j] - mx);
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x / 32] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : 0.0f;
        for (int o = 16; o; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
        if (threadIdx.x == 0) red[0] = t;
    }
    __syncthreads();
    const float inv = 1.0f / red[0];
    for (int j = threadIdx.x; j < ld; j += blockDim.x)
        p[j] = __float2half(j < n ? __expf(s[j] - mx) * inv : 0.0f);
}

/* ------------------------------------------------------------------ host */

struct GLayer {
    half *qkv_w, *o_w, *up_w, *down_w;
    float *qkv_b, *o_b, *up_b, *down_b, *ln1_w, *ln1_b, *ln2_w, *ln2_b;
};

struct vision_gpu {
    GLayer *L;
    int n_layer;
    half *patch_w, *mm0_w, *mm2_w;
    float *patch_b, *mm0_b, *mm2_b, *post_w, *post_b;
    size_t weight_bytes, act_bytes;
    int cap; /* patches the activation buffers hold */
    float *chw, *pos, *cs, *sn, *x, *qkv, *S, *out;
    half *cols, *hb, *Q, *K, *Vt, *attn, *ub, *mb, *Pm;
    size_t s_elems;
    void **allocs;
    int n_allocs, cap_allocs;
    int act_first; /* index of the first activation allocation */
};

#define CK(call)                                                                            \
    do {                                                                                    \
        cudaError_t e_ = (call);                                                            \
        if (e_ != cudaSuccess) {                                                            \
            if (err) snprintf(err, en, "CUDA error %s at %s:%d", cudaGetErrorString(e_), __FILE__, __LINE__); \
            return -1;                                                                      \
        }                                                                                   \
    } while (0)

static int g_alloc(vision_gpu *g, void **p, size_t bytes, size_t *acct, char *err, size_t en) {
    if (g->n_allocs == g->cap_allocs) {
        int nc = g->cap_allocs ? g->cap_allocs * 2 : 256;
        void **na = (void **)realloc(g->allocs, (size_t)nc * sizeof(void *));
        if (!na) { snprintf(err, en, "out of memory"); return -1; }
        g->allocs = na;
        g->cap_allocs = nc;
    }
    CK(cudaMalloc(p, bytes ? bytes : 16));
    g->allocs[g->n_allocs++] = *p;
    *acct += bytes;
    return 0;
}

static int up_f32(vision_gpu *g, float **dst, const vg_mat *w, char *err, size_t en) {
    const size_t n = (size_t)(w->rows * w->cols);
    float *h = (float *)malloc(n * sizeof(float));
    if (!h) { snprintf(err, en, "out of memory"); return -1; }
    vg_mat_to_f32(w, h);
    int rc = g_alloc(g, (void **)dst, n * sizeof(float), &g->weight_bytes, err, en);
    if (!rc && cudaMemcpy(*dst, h, n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        snprintf(err, en, "cudaMemcpy failed");
        rc = -1;
    }
    free(h);
    return rc;
}

static int up_f16(vision_gpu *g, half **dst, const vg_mat *w, char *err, size_t en) {
    const size_t n = (size_t)(w->rows * w->cols);
    float *row = (float *)malloc((size_t)w->cols * sizeof(float));
    uint16_t *h = (uint16_t *)malloc(n * sizeof(uint16_t));
    if (!row || !h) { free(row); free(h); snprintf(err, en, "out of memory"); return -1; }
    for (int64_t r = 0; r < w->rows; r++) {
        vg_row_to_f32(w, r, row);
        for (int64_t c = 0; c < w->cols; c++) h[r * w->cols + c] = vg_f32_to_fp16(row[c]);
    }
    int rc = g_alloc(g, (void **)dst, n * sizeof(uint16_t), &g->weight_bytes, err, en);
    if (!rc && cudaMemcpy(*dst, h, n * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        snprintf(err, en, "cudaMemcpy failed");
        rc = -1;
    }
    free(row);
    free(h);
    return rc;
}

static void free_acts(vision_gpu *g) {
    for (int i = g->act_first; i < g->n_allocs; i++) cudaFree(g->allocs[i]);
    g->n_allocs = g->act_first;
    g->act_bytes = 0;
    g->cap = 0;
}

extern "C" void vision_gpu_free(vision_gpu *g) {
    if (!g) return;
    for (int i = 0; i < g->n_allocs; i++) cudaFree(g->allocs[i]);
    free(g->allocs);
    free(g->L);
    free(g);
}

extern "C" size_t vision_gpu_bytes(const vision_gpu *g) { return g ? g->weight_bytes + g->act_bytes : 0; }

extern "C" vision_gpu *vision_gpu_init(const vision_model *m, char *err, size_t en) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        snprintf(err, en, "no CUDA device");
        return NULL;
    }
    vision_gpu *g = (vision_gpu *)calloc(1, sizeof(vision_gpu));
    if (!g) { snprintf(err, en, "out of memory"); return NULL; }
    g->n_layer = m->n_layer;
    g->L = (GLayer *)calloc((size_t)m->n_layer, sizeof(GLayer));
    if (!g->L) { free(g); snprintf(err, en, "out of memory"); return NULL; }
    const int E = m->n_embd, K = 3 * m->patch * m->patch;
    vg_mat pw = { E, K, VG_F32, m->patch_w };
    int rc = up_f16(g, &g->patch_w, &pw, err, en) || up_f32(g, &g->patch_b, &m->patch_b, err, en);
    for (int il = 0; il < m->n_layer && !rc; il++) {
        const vision_layer *s = &m->layers[il];
        GLayer *d = &g->L[il];
        rc = up_f16(g, &d->qkv_w, &s->qkv_w, err, en) || up_f16(g, &d->o_w, &s->o_w, err, en) ||
             up_f16(g, &d->up_w, &s->up_w, err, en) || up_f16(g, &d->down_w, &s->down_w, err, en) ||
             up_f32(g, &d->qkv_b, &s->qkv_b, err, en) || up_f32(g, &d->o_b, &s->o_b, err, en) ||
             up_f32(g, &d->up_b, &s->up_b, err, en) || up_f32(g, &d->down_b, &s->down_b, err, en) ||
             up_f32(g, &d->ln1_w, &s->ln1_w, err, en) || up_f32(g, &d->ln1_b, &s->ln1_b, err, en) ||
             up_f32(g, &d->ln2_w, &s->ln2_w, err, en) || up_f32(g, &d->ln2_b, &s->ln2_b, err, en);
    }
    if (!rc)
        rc = up_f32(g, &g->post_w, &m->post_w, err, en) || up_f32(g, &g->post_b, &m->post_b, err, en) ||
             up_f16(g, &g->mm0_w, &m->mm0_w, err, en) || up_f32(g, &g->mm0_b, &m->mm0_b, err, en) ||
             up_f16(g, &g->mm2_w, &m->mm2_w, err, en) || up_f32(g, &g->mm2_b, &m->mm2_b, err, en);
    if (rc) { vision_gpu_free(g); return NULL; }
    g->act_first = g->n_allocs;
    return g;
}

static int ensure_acts(vision_gpu *g, const vision_model *m, int n, char *err, size_t en) {
    if (n <= g->cap) return 0;
    free_acts(g);
    const size_t E = (size_t)m->n_embd, F = (size_t)m->n_ff, NH = (size_t)m->n_head, D = (size_t)m->d_head;
    const size_t P = (size_t)m->patch, K = 3 * P * P, Hm = (size_t)m->mm0_w.rows, PD = (size_t)m->proj_dim;
    const size_t N = (size_t)n, n8 = (N + 7) & ~(size_t)7;
    size_t s_elems = NH * N * n8;
    if (s_elems * 6 > ATTN_BUDGET_BYTES) {
        size_t rows = ATTN_BUDGET_BYTES / (6 * n8);
        rows = rows / GM_BM * GM_BM;
        if (rows < GM_BM) rows = GM_BM;
        s_elems = rows * n8;
    }
    g->s_elems = s_elems;
    size_t *a = &g->act_bytes;
    if (g_alloc(g, (void **)&g->chw, 3 * N * P * P * 4, a, err, en) ||
        g_alloc(g, (void **)&g->pos, N * E * 4, a, err, en) ||
        g_alloc(g, (void **)&g->cs, N * (D / 2) * 4, a, err, en) ||
        g_alloc(g, (void **)&g->sn, N * (D / 2) * 4, a, err, en) ||
        g_alloc(g, (void **)&g->x, N * E * 4, a, err, en) ||
        g_alloc(g, (void **)&g->qkv, N * 3 * E * 4, a, err, en) ||
        g_alloc(g, (void **)&g->S, s_elems * 4, a, err, en) ||
        g_alloc(g, (void **)&g->out, (N / 4) * PD * 4, a, err, en) ||
        g_alloc(g, (void **)&g->cols, N * K * 2, a, err, en) ||
        g_alloc(g, (void **)&g->hb, N * E * 2, a, err, en) ||
        g_alloc(g, (void **)&g->Q, NH * N * D * 2, a, err, en) ||
        g_alloc(g, (void **)&g->K, NH * N * D * 2, a, err, en) ||
        g_alloc(g, (void **)&g->Vt, NH * D * n8 * 2, a, err, en) ||
        g_alloc(g, (void **)&g->attn, N * E * 2, a, err, en) ||
        g_alloc(g, (void **)&g->ub, N * F * 2, a, err, en) ||
        g_alloc(g, (void **)&g->mb, (N / 4) * Hm * 2, a, err, en) ||
        g_alloc(g, (void **)&g->Pm, s_elems * 2, a, err, en)) {
        free_acts(g);
        return -1;
    }
    g->cap = n;
    return 0;
}

static int aligned16(const void *p) { return ((uintptr_t)p & 15u) == 0; }

static int gemm(const half *A, long long lda, long long sA, const half *B, long long ldb, long long sB, int M, int N,
                int K, int batch, float alpha, const float *bias, int act, const float *R, long long ldr,
                long long sR, float *Cf, half *Ch, long long ldc, long long sC, char *err, size_t en) {
    GemmArgs a;
    a.A = A; a.B = B; a.M = M; a.N = N; a.K = K;
    a.lda = lda; a.ldb = ldb; a.ldc = ldc; a.ldr = ldr;
    a.sA = sA; a.sB = sB; a.sC = sC; a.sR = sR;
    a.bias = bias; a.alpha = alpha; a.act = act; a.R = R; a.Cf = Cf; a.Ch = Ch;
    a.vec = lda % 8 == 0 && ldb % 8 == 0 && sA % 8 == 0 && sB % 8 == 0 && aligned16(A) && aligned16(B);
    dim3 grid((unsigned)((N + GM_BN - 1) / GM_BN), (unsigned)((M + GM_BM - 1) / GM_BM), (unsigned)batch);
    k_gemm<<<grid, GM_THREADS>>>(a);
    CK(cudaGetLastError());
    return 0;
}

extern "C" int vision_gpu_encode(vision_gpu *g, const vision_model *m, const float *chw, int W, int H,
                                 const float *pos, float *out, char *err, size_t en) {
    const int P = m->patch, E = m->n_embd, F = m->n_ff, NH = m->n_head, D = m->d_head;
    const int gw = W / P, gh = H / P, n = gw * gh, K = 3 * P * P;
    const int n8 = (n + 7) & ~7;
    const int Hm = (int)m->mm0_w.rows, PD = m->proj_dim;
    if (ensure_acts(g, m, n, err, en)) return -1;

    float *cs = (float *)malloc((size_t)n * (D / 2) * sizeof(float));
    float *sn = (float *)malloc((size_t)n * (D / 2) * sizeof(float));
    if (!cs || !sn) { free(cs); free(sn); snprintf(err, en, "out of memory"); return -1; }
    for (int t = 0; t < n; t++) {
        int px, py;
        vision_token_patch(m, gw, t, &px, &py);
        vision_rope_tables(D, py, px, cs + (size_t)t * (D / 2), sn + (size_t)t * (D / 2));
    }
    cudaError_t ce = cudaMemcpy(g->cs, cs, (size_t)n * (D / 2) * 4, cudaMemcpyHostToDevice);
    if (ce == cudaSuccess) ce = cudaMemcpy(g->sn, sn, (size_t)n * (D / 2) * 4, cudaMemcpyHostToDevice);
    free(cs);
    free(sn);
    CK(ce);
    CK(cudaMemcpy(g->chw, chw, (size_t)3 * W * H * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(g->pos, pos, (size_t)n * E * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(g->Vt, 0, (size_t)NH * D * n8 * 2));

    {
        const long long tot = (long long)n * K;
        k_im2col<<<(unsigned)((tot + 255) / 256), 256>>>(g->chw, W, H, P, gw, n, g->cols);
        CK(cudaGetLastError());
    }
    /* x = cols . patch_w^T + patch_b + pos */
    if (gemm(g->cols, K, 0, g->patch_w, K, 0, n, E, K, 1, 1.0f, g->patch_b, 0, g->pos, E, 0, g->x, NULL, E, 0,
             err, en))
        return -1;

    /* attention chunking: hg heads x qc queries per pass, bounded by s_elems */
    int hg = NH, qc = n;
    if ((size_t)NH * n * n8 > g->s_elems) {
        hg = 1;
        qc = (int)(g->s_elems / (size_t)n8);
        if (qc > n) qc = n;
        if ((size_t)n * n8 * 2 <= g->s_elems) { hg = (int)(g->s_elems / ((size_t)n * n8)); qc = n; }
    }
    const float scale = 1.0f / sqrtf((float)D);
    for (int il = 0; il < m->n_layer; il++) {
        const GLayer *L = &g->L[il];
        k_layernorm<<<n, 256>>>(g->x, E, L->ln1_w, L->ln1_b, m->eps, g->hb);
        CK(cudaGetLastError());
        if (gemm(g->hb, E, 0, L->qkv_w, E, 0, n, 3 * E, E, 1, 1.0f, L->qkv_b, 0, NULL, 0, 0, g->qkv, NULL, 3 * E, 0,
                 err, en))
            return -1;
        k_rope_split<<<n, 256>>>(g->qkv, n, E, NH, D, g->cs, g->sn, g->Q, g->K, g->Vt, n8);
        CK(cudaGetLastError());
        for (int h0 = 0; h0 < NH; h0 += hg) {
            const int nh = NH - h0 < hg ? NH - h0 : hg;
            for (int q0 = 0; q0 < n; q0 += qc) {
                const int nq = n - q0 < qc ? n - q0 : qc;
                if (gemm(g->Q + ((size_t)h0 * n + q0) * D, D, (long long)n * D, g->K + (size_t)h0 * n * D, D,
                         (long long)n * D, nq, n, D, nh, scale, NULL, 0, NULL, 0, 0, g->S, NULL, n8,
                         (long long)nq * n8, err, en))
                    return -1;
                k_softmax<<<nh * nq, 256>>>(g->S, n, n8, g->Pm);
                CK(cudaGetLastError());
                if (gemm(g->Pm, n8, (long long)nq * n8, g->Vt + (size_t)h0 * D * n8, n8, (long long)D * n8, nq, D,
                         n8, nh, 1.0f, NULL, 0, NULL, 0, 0, NULL, g->attn + (size_t)q0 * E + (size_t)h0 * D, E, D,
                         err, en))
                    return -1;
            }
        }
        if (gemm(g->attn, E, 0, L->o_w, E, 0, n, E, E, 1, 1.0f, L->o_b, 0, g->x, E, 0, g->x, NULL, E, 0, err, en))
            return -1;
        k_layernorm<<<n, 256>>>(g->x, E, L->ln2_w, L->ln2_b, m->eps, g->hb);
        CK(cudaGetLastError());
        if (gemm(g->hb, E, 0, L->up_w, E, 0, n, F, E, 1, 1.0f, L->up_b, 1, NULL, 0, 0, NULL, g->ub, F, 0, err, en))
            return -1;
        if (gemm(g->ub, F, 0, L->down_w, F, 0, n, E, F, 1, 1.0f, L->down_b, 0, g->x, E, 0, g->x, NULL, E, 0, err,
                 en))
            return -1;
    }
    k_layernorm<<<n, 256>>>(g->x, E, g->post_w, g->post_b, m->eps, g->hb);
    CK(cudaGetLastError());
    /* 2x2 merge: hb viewed as [n/4][4E] */
    if (gemm(g->hb, 4LL * E, 0, g->mm0_w, 4LL * E, 0, n / 4, Hm, 4 * E, 1, 1.0f, g->mm0_b, 1, NULL, 0, 0, NULL, g->mb,
             Hm, 0, err, en))
        return -1;
    if (gemm(g->mb, Hm, 0, g->mm2_w, Hm, 0, n / 4, PD, Hm, 1, 1.0f, g->mm2_b, 0, NULL, 0, 0, g->out, NULL, PD, 0,
             err, en))
        return -1;
    CK(cudaMemcpy(out, g->out, (size_t)(n / 4) * PD * 4, cudaMemcpyDeviceToHost));
    return 0;
}
