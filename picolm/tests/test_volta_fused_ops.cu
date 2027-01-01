/* Check and time experimental/volta_fused_ops.cu (standalone; not linked
 * into picolm).
 *
 *   ./test_volta_fused_ops          correctness: every fused op against
 *        (a) the separate engine kernels it replaces, bit for bit (f32 and
 *            fp16 outputs, row scales, the residual stream, the whole K/V
 *            cache buffer), and
 *        (b) a double-precision CPU reference (error bounds below),
 *        over many shapes, strides, aliasing cases and rows that need the
 *        fp16 power-of-two scale.
 *   ./test_volta_fused_ops small    the same on small shapes (compute-sanitizer)
 *   ./test_volta_fused_ops bench    fused vs separate kernels, us per call,
 *        at S = 1, 8, 128, 512, 2048 for two model shapes.
 *
 * The separate kernels: picolm_silu_mul and picolm_f32_to_f16_launch are
 * linked from backend_gpu_kernels-cuda.o. The ones in backend_gpu_host_misc.cu
 * (rmsnorm, add_rmsnorm, residual add, RoPE, per-head rmsnorm, KV pack and
 * quant store) live in a file that needs the whole engine context, so they are
 * copied below verbatim (kernel bodies as of 90c6d59, launch geometry of their
 * host wrappers). */
#include "experimental/volta_fused_ops.h"
#include <cuda_fp16.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <vector>

/* from backend_gpu_kernels-cuda.o */
__global__ void picolm_silu_mul(float *gate, const float *up, size_t n);
int picolm_f32_to_f16_launch(cudaStream_t stream, __half *dst, float *xscale, const float *x, int S, int I, int x_stride);
extern "C" int picolm_iq3xxs_vdec_enabled(void) { return 1; }

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); exit(2); } } while (0)

static int g_fail = 0;
#define EXPECT(c, ...) do { if (!(c)) { printf("  FAIL: "); printf(__VA_ARGS__); printf("\n"); g_fail++; } } while (0)

/* ================= reference kernels (copied from backend_gpu_host_misc.cu) ================= */

__global__ void
ref_rmsnorm_kernel(float *out, const float *x, const float *weight, int dim, float eps) {
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) sum_sq += x[i] * x[i];
    for (int m = 16; m > 0; m >>= 1) sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, m);
    __shared__ float ssum[32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) ssum[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        sum_sq = lane < (int)(blockDim.x >> 5) ? ssum[lane] : 0.0f;
        for (int m = 16; m > 0; m >>= 1) sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, m);
        if (lane == 0) ssum[0] = sum_sq;
    }
    __syncthreads();
    float rms = sqrtf(ssum[0] / dim + eps);
    float inv_rms = 1.0f / rms;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) out[d] = x[d] * inv_rms * weight[d];
}

__global__ void
ref_add_rmsnorm_kernel(float *out, float *x, const float *r, const float *weight, int dim, float eps) {
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = x[i] + r[i];
        x[i] = v;
        sum_sq += v * v;
    }
    for (int m = 16; m > 0; m >>= 1) sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, m);
    __shared__ float ssum[32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) ssum[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        sum_sq = lane < (int)(blockDim.x >> 5) ? ssum[lane] : 0.0f;
        for (int m = 16; m > 0; m >>= 1) sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, m);
        if (lane == 0) ssum[0] = sum_sq;
    }
    __syncthreads();
    float rms = sqrtf(ssum[0] / dim + eps);
    float inv_rms = 1.0f / rms;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) out[d] = x[d] * inv_rms * weight[d];
}

__global__ void
ref_rmsnorm_batched_kernel(float *out, const float *x, const float *weight, int dim, float eps, int x_stride) {
    int row = (int)blockIdx.x;
    int stride = (x_stride > 0) ? x_stride : dim;
    const float *xr = x + (size_t)row * stride;
    float *outr = out + (size_t)row * stride;
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) sum_sq += xr[i] * xr[i];
    __shared__ float ssum[256];
    ssum[threadIdx.x] = sum_sq;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s];
        __syncthreads();
    }
    float rms = sqrtf(ssum[0] / dim + eps);
    float inv_rms = 1.0f / rms;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) outr[d] = xr[d] * inv_rms * weight[d];
}

__global__ void
ref_residual_add_kernel(float *out, const float *a, const float *b, int n, int dim, int stride) {
    int i = threadIdx.x + (int)blockIdx.x * blockDim.x;
    int total = n * dim;
    for (; i < total; i += (int)gridDim.x * blockDim.x) {
        int tok = i / dim;
        int off = i % dim;
        out[tok * stride + off] = a[tok * stride + off] + b[tok * stride + off];
    }
}

__global__ void
ref_rmsnorm_qk_kernel(float *q, const float *wq, int nq, float *k, const float *wk, int dim, float eps) {
    const int b = (int)blockIdx.x;
    float *xr = b < nq ? q + (size_t)b * dim : k + (size_t)(b - nq) * dim;
    const float *weight = b < nq ? wq : wk;
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) sum_sq += xr[i] * xr[i];
    __shared__ float ssum[256];
    ssum[threadIdx.x] = sum_sq;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s];
        __syncthreads();
    }
    float rms = sqrtf(ssum[0] / dim + eps);
    float inv_rms = 1.0f / rms;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) xr[d] = xr[d] * inv_rms * weight[d];
}

__global__ void
ref_rope_batched_kernel(float *x, int n_heads, int head_dim, const float *cos_tbl, const float *sin_tbl,
                        int half_dim, int start_pos, int S, int rope_type) {
    int idx = threadIdx.x + (int)blockIdx.x * blockDim.x;
    int per_row = n_heads * head_dim;
    int total = S * per_row;
    for (int i = idx; i < total; i += (int)gridDim.x * blockDim.x) {
        int row = i / per_row;
        int rem = i % per_row;
        int h = rem / head_dim;
        int d = rem % head_dim;
        float *xr = x + (size_t)row * per_row;
        int pos = start_pos + row;
        if (rope_type < 0) continue;
        if (rope_type) {
            if (d >= half_dim) continue;
            int h1 = d, h2 = d + half_dim;
            float x1 = xr[h * head_dim + h1];
            float x2 = xr[h * head_dim + h2];
            float c = cos_tbl[(size_t)pos * half_dim + h1];
            float s = sin_tbl[(size_t)pos * half_dim + h1];
            xr[h * head_dim + h1] = x1 * c - x2 * s;
            xr[h * head_dim + h2] = x1 * s + x2 * c;
        } else {
            if (d & 1) continue;
            if (d + 1 >= head_dim) continue;
            int idx_pair = d >> 1;
            if (idx_pair >= half_dim) continue;
            float x0 = xr[h * head_dim + d];
            float x1v = xr[h * head_dim + d + 1];
            float c = cos_tbl[(size_t)pos * half_dim + idx_pair];
            float s = sin_tbl[(size_t)pos * half_dim + idx_pair];
            xr[h * head_dim + d]     = x0 * c - x1v * s;
            xr[h * head_dim + d + 1] = x0 * s + x1v * c;
        }
    }
}

__device__ __forceinline__ uint16_t
ref_fp32_to_fp16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(float));
    uint32_t sign = (bits >> 16) & 0x8000;
    int exp = (int)((bits >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = bits & 0x7FFFFF;
    if (((bits >> 23) & 0xFF) == 0) return (uint16_t)sign;
    if (((bits >> 23) & 0xFF) == 0xFF) return (uint16_t)(sign | 0x7C00 | (mant ? 0x0200 : 0));
    if (exp >= 31) return (uint16_t)(sign | 0x7C00);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t round_bit = 1U << (shift - 1);
        mant = (mant + round_bit) >> shift;
        return (uint16_t)(sign | mant);
    }
    mant += 0x00001000;
    if (mant & 0x00800000) {
        mant = 0;
        exp++;
        if (exp >= 31) return (uint16_t)(sign | 0x7C00);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

__global__ void
ref_kv_pack_store_kernel(uint16_t *dst_row, const float *src, int n) {
    for (int i = threadIdx.x + (int)blockIdx.x * blockDim.x; i < n; i += (int)gridDim.x * blockDim.x)
        dst_row[i] = ref_fp32_to_fp16(src[i]);
}

/* picolm_gpu_kv_quant_store_kernel, the kv_type 1 (Q8_0) branch. Built with
 * nvcc 12.4 for sm_70, `b[0] = (uint8_t)(dh & 0xFF)` here (and in the engine,
 * through gpu_fp32_to_fp16) compiles to F2I.U8.F16.TRUNC: the low byte of the
 * scale becomes the half's value truncated to an integer (0 for d < 1), not
 * the low byte of its bits. Kept verbatim so the test shows the difference. */
__global__ void
ref_kv_quant_store_kernel(uint8_t *dst_row, const float *src, int n_values, size_t dst_stride, size_t src_stride) {
    dst_row += (size_t)blockIdx.y * dst_stride;
    src += (size_t)blockIdx.y * src_stride;
    int tid = (int)threadIdx.x;
    int lane = tid % 32;
    int warp_in_block = tid / 32;
    int warps_per_block = (int)blockDim.x / 32;
    int blk = (int)blockIdx.x * warps_per_block + warp_in_block;
    int nblk = n_values / 32;
    if (blk >= nblk) return;
    float x = src[(size_t)blk * 32 + lane];
    float amax = fabsf(x);
    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_xor_sync(0xFFFFFFFFu, amax, off);
        if (o > amax) amax = o;
    }
    uint8_t *b = dst_row + (size_t)blk * 34;
    float d = amax / 127.0f;
    float id = (amax != 0.0f) ? 127.0f / amax : 0.0f;
    int q = (int)nearbyintf(x * id);
    if (q > 127) q = 127;
    if (q < -128) q = -128;
    if (lane == 0) {
        uint16_t dh = __half_as_ushort(__float2half(d));
        b[0] = (uint8_t)(dh & 0xFF);
        b[1] = (uint8_t)(dh >> 8);
    }
    b[2 + lane] = (uint8_t)(int8_t)q;
}

/* ---- reference sequences with the engine's launch geometry ---- */

static int imin(int a, int b) { return a < b ? a : b; }

/* rmsnorm of S rows: TREE = picolm_gpu_rmsnorm_batched_dev, WARP = one
 * picolm_gpu_rmsnorm_dev launch per row (the decode kernel). out rows share
 * x's stride, as in the engine. */
static void ref_norm(cudaStream_t st, float *out, float *x, const float *r, const float *w, int S, int dim,
                     int stride, float eps, int mode) {
    if (mode == VFO_RED_TREE) {
        if (r) ref_residual_add_kernel<<<imin((S * dim + 255) / 256, 256), 256, 0, st>>>(x, x, r, S, dim, stride);
        ref_rmsnorm_batched_kernel<<<S, imin(dim, 256), 0, st>>>(out, x, w, dim, eps, stride);
    } else {
        const int nt = imin((dim + 31) / 32 * 32, 1024);
        for (int s = 0; s < S; s++) {
            if (r) ref_add_rmsnorm_kernel<<<1, nt, 0, st>>>(out + (size_t)s * stride, x + (size_t)s * stride,
                                                           r + (size_t)s * stride, w, dim, eps);
            else ref_rmsnorm_kernel<<<1, nt, 0, st>>>(out + (size_t)s * stride, x + (size_t)s * stride, w, dim, eps);
        }
    }
}

static void ref_kv_store(cudaStream_t st, void *cache, size_t row_bytes, int type, int pos0, const float *src, int S,
                         int kv_dim) {
    uint8_t *dst = (uint8_t *)cache + (size_t)pos0 * row_bytes;
    if (type == VFO_KV_F16) {
        const int total = S * kv_dim;
        ref_kv_pack_store_kernel<<<imin((total + 255) / 256, 4096), 256, 0, st>>>((uint16_t *)dst, src, total);
    } else {
        dim3 grid((unsigned)((kv_dim / 32 + 3) / 4), (unsigned)S);
        ref_kv_quant_store_kernel<<<grid, 128, 0, st>>>(dst, src, kv_dim, row_bytes, (size_t)kv_dim);
    }
}

/* the engine's attention-input sequence for packed q / k / v rows */
static void ref_qkv(cudaStream_t st, const vfo_qkv_args &a) {
    const int hd = a.head_dim, kv_dim = a.n_kv_heads * hd;
    if (a.wq) ref_rmsnorm_qk_kernel<<<a.S * (a.n_heads + a.n_kv_heads), imin(hd, 256), 0, st>>>(
        a.q, a.wq, a.S * a.n_heads, a.k, a.wk, hd, a.eps);
    if (a.rope_type >= 0) {
        int tq = a.S * a.n_heads * hd, tk = a.S * kv_dim;
        ref_rope_batched_kernel<<<imin((tq + 255) / 256, 4096), 256, 0, st>>>(a.q, a.n_heads, hd, a.cos_tbl, a.sin_tbl,
                                                                            a.half_dim, a.start_pos, a.S, a.rope_type);
        ref_rope_batched_kernel<<<imin((tk + 255) / 256, 4096), 256, 0, st>>>(a.k, a.n_kv_heads, hd, a.cos_tbl,
                                                                            a.sin_tbl, a.half_dim, a.start_pos, a.S,
                                                                            a.rope_type);
    }
    ref_kv_store(st, a.k_cache, a.k_row_bytes, a.k_type, a.start_pos, a.k, a.S, kv_dim);
    if (a.v) ref_kv_store(st, a.v_cache, a.v_row_bytes, a.v_type, a.start_pos, a.v, a.S, kv_dim);
}

/* ================= host utilities ================= */

static uint32_t rs = 12345;
static uint32_t rnd() { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static float frand(float lo, float hi) { return lo + (hi - lo) * (float)(rnd() & 0xFFFFFF) / 16777215.0f; }
static float h2f(uint16_t h) { __half_raw r; r.x = h; return __half2float(__half(r)); }

template <typename T> static T *dalloc(size_t n) { T *p; CK(cudaMalloc(&p, n * sizeof(T) + 16)); return p; }
template <typename T> static void up(T *d, const std::vector<T> &h) { CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); }
template <typename T> static std::vector<T> down(const T *d, size_t n) {
    std::vector<T> h(n); CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h;
}
static size_t ndiff(const void *a, const void *b, size_t bytes, size_t unit) {
    size_t n = 0;
    for (size_t i = 0; i < bytes; i += unit) n += memcmp((const char *)a + i, (const char *)b + i, unit) != 0;
    return n;
}

/* Random activations: mostly U(-1,1), some rows spiky (one value x200) and
 * some scaled, so both the plain and the power-of-two fp16 paths run. */
static void fill_act(std::vector<float> &v, int S, int dim, int stride, float amp) {
    for (int s = 0; s < S; s++) {
        const float rs_ = (s % 5 == 3) ? 40.0f : 1.0f;
        for (int i = 0; i < dim; i++) v[(size_t)s * stride + i] = frand(-amp, amp) * rs_;
        if (s % 3 == 1) v[(size_t)s * stride + (int)(rnd() % dim)] *= 200.0f;
    }
}

/* ================= 1 + 2: rmsnorm / add + rmsnorm ================= */

static void check_norm(int S, int dim, int mode, int add, int alias, float wamp, int want_f32, int want_f16) {
    const int stride = dim + (S > 1 ? 8 : 0);          /* strided rows (engine xb2_stride) */
    const float eps = 1e-6f;
    const size_t n = (size_t)S * stride;
    std::vector<float> hx(n, 0.0f), hr(n, 0.0f), hw(dim);
    fill_act(hx, S, dim, stride, 1.0f);
    if (add) fill_act(hr, S, dim, stride, 0.5f);
    for (int i = 0; i < dim; i++) hw[i] = frand(0.2f, 1.5f) * wamp;

    float *x = dalloc<float>(n), *r = dalloc<float>(n), *w = dalloc<float>(dim), *out = dalloc<float>(n);
    float *x2 = dalloc<float>(n), *out2 = dalloc<float>(n), *sc = dalloc<float>(S), *sc2 = dalloc<float>(S);
    __half *h = dalloc<__half>((size_t)S * dim), *h2 = dalloc<__half>((size_t)S * dim);
    up(w, hw);
    /* alias: 1 = out is x (plain), out is r (add) */
    float *o_f = alias ? (add ? r : x) : out;
    /* fused */
    up(x, hx); up(r, hr); up(out, std::vector<float>(n, -7.0f));
    int ok = add ? vfo_add_rmsnorm_launch(0, want_f32 ? o_f : NULL, want_f16 ? h : NULL, want_f16 ? sc : NULL,
                                          x, r, w, S, dim, stride, stride, eps, mode)
                 : vfo_rmsnorm_f16_launch(0, want_f32 ? o_f : NULL, want_f16 ? h : NULL, want_f16 ? sc : NULL,
                                          x, w, S, dim, stride, stride, eps, mode);
    EXPECT(ok, "norm launch refused S=%d dim=%d", S, dim);
    CK(cudaDeviceSynchronize());
    std::vector<float> fx = down(x, n), fo = down(o_f, n);
    std::vector<__half> fh = want_f16 ? down(h, (size_t)S * dim) : std::vector<__half>();
    std::vector<float> fsc = want_f16 ? down(sc, S) : std::vector<float>();
    /* reference: the separate kernels, then picolm_f32_to_f16_rows on out */
    up(x2, hx); up(out2, std::vector<float>(n, -7.0f));
    float *r2 = r;
    up(r, hr);
    float *o_r = alias ? (add ? r2 : x2) : out2;
    ref_norm(0, o_r, x2, add ? r2 : NULL, w, S, dim, stride, eps, mode);
    if (want_f16) CK(picolm_f32_to_f16_launch(0, h2, sc2, o_r, S, dim, stride) ? cudaSuccess : cudaErrorUnknown);
    CK(cudaDeviceSynchronize());
    std::vector<float> rx = down(x2, n), ro = down(o_r, n);

    size_t d_x = 0, d_o = 0, d_h = 0, d_s = 0;
    for (int s = 0; s < S; s++) {
        d_x += ndiff(&fx[(size_t)s * stride], &rx[(size_t)s * stride], dim * 4, 4);
        if (want_f32) d_o += ndiff(&fo[(size_t)s * stride], &ro[(size_t)s * stride], dim * 4, 4);
    }
    int n_scaled = 0;
    if (want_f16) {
        std::vector<__half> rh = down(h2, (size_t)S * dim);
        std::vector<float> rsc = down(sc2, S);
        d_h = ndiff(fh.data(), rh.data(), (size_t)S * dim * 2, 2);
        d_s = ndiff(fsc.data(), rsc.data(), (size_t)S * 4, 4);
        for (int s = 0; s < S; s++) n_scaled += fsc[s] != 1.0f;
    }
    /* double reference */
    double e32 = 0, e16 = 0;
    for (int s = 0; s < S; s++) {
        std::vector<double> v(dim);
        double ss = 0;
        for (int i = 0; i < dim; i++) {
            v[i] = (double)hx[(size_t)s * stride + i] + (add ? (double)hr[(size_t)s * stride + i] : 0.0);
            ss += v[i] * v[i];
        }
        const double inv = 1.0 / sqrt(ss / dim + eps);
        double ymax = 0;
        for (int i = 0; i < dim; i++) ymax = fmax(ymax, fabs(v[i] * inv * hw[i]));
        for (int i = 0; i < dim; i++) {
            const double y = v[i] * inv * hw[i];
            if (want_f32) e32 = fmax(e32, fabs(fo[(size_t)s * stride + i] - y) / ymax);
            if (want_f16) {
                const double g = (double)__half2float(fh[(size_t)s * dim + i]) * fsc[s];
                e16 = fmax(e16, fabs(g - y) / fmax(fabs(y), ymax * 1e-3));
            }
        }
    }
    const char *mn = mode == VFO_RED_TREE ? "tree" : "warp";
    printf("  %-8s %s S=%-3d dim=%-5d%s%s%s  vs engine: x %zu out %zu f16 %zu scale %zu diffs | vs double: "
           "f32 %.1e f16 %.1e | scaled rows %d\n",
           add ? "add+norm" : "norm", mn, S, dim, alias ? " alias" : "", want_f32 ? " f32" : "", want_f16 ? " f16" : "",
           d_x, d_o, d_h, d_s, e32, e16, n_scaled);
    EXPECT(d_x == 0 && d_o == 0 && d_h == 0 && d_s == 0, "norm not bit-identical to the engine kernels");
    EXPECT(e32 < 2e-6, "norm f32 error %.2e", e32);
    EXPECT(e16 < 1.0 / 1024, "norm f16 error %.2e", e16);
    cudaFree(x); cudaFree(r); cudaFree(w); cudaFree(out); cudaFree(x2); cudaFree(out2);
    cudaFree(sc); cudaFree(sc2); cudaFree(h); cudaFree(h2);
}

/* ================= 3: SwiGLU ================= */

static void check_swiglu(int S, int I, int fused_buf, int hmode, float amp) {
    /* hmode 0: no f32 h, 1: separate h, 2: h written back to gate */
    const int gs = fused_buf ? 2 * I : I;
    const size_t n = (size_t)S * gs;
    std::vector<float> hg(n), hu(n);
    for (size_t i = 0; i < n; i++) { hg[i] = frand(-6.0f, 6.0f); hu[i] = frand(-amp, amp); }
    for (int s = 0; s < S; s += 4) hu[(size_t)s * gs + (int)(rnd() % I)] *= 50.0f;
    float *g = dalloc<float>(n), *u_sep = dalloc<float>(n), *hb = dalloc<float>((size_t)S * I), *sc = dalloc<float>(S);
    __half *h16 = dalloc<__half>((size_t)S * I);
    up(g, hg);
    float *gate = g, *upp;
    if (fused_buf) { for (int s = 0; s < S; s++) memcpy(&hg[(size_t)s * gs + I], &hu[(size_t)s * gs], I * 4); up(g, hg); upp = g + I; }
    else { up(u_sep, hu); upp = u_sep; }
    float *hout = hmode == 0 ? NULL : hmode == 1 ? hb : gate;
    int ok = vfo_swiglu_f16_launch(0, hout, h16, sc, gate, upp, S, I, gs, gs, hmode == 2 ? gs : I);
    EXPECT(ok, "swiglu launch refused");
    CK(cudaDeviceSynchronize());
    std::vector<__half> fh = down(h16, (size_t)S * I);
    std::vector<float> fsc = down(sc, S);
    std::vector<float> fhf;
    if (hout) {
        std::vector<float> t = down(hout, hmode == 2 ? n : (size_t)S * I);
        const int hs = hmode == 2 ? gs : I;
        fhf.resize((size_t)S * I);
        for (int s = 0; s < S; s++) memcpy(&fhf[(size_t)s * I], &t[(size_t)s * hs], I * 4);
    }
    /* reference: packed copies, picolm_silu_mul in place, picolm_f32_to_f16_rows */
    std::vector<float> pg((size_t)S * I), pu((size_t)S * I);
    for (int s = 0; s < S; s++) {
        memcpy(&pg[(size_t)s * I], &hg[(size_t)s * gs], I * 4);
        memcpy(&pu[(size_t)s * I], fused_buf ? &hg[(size_t)s * gs + I] : &hu[(size_t)s * gs], I * 4);
    }
    float *rg = dalloc<float>((size_t)S * I), *ru = dalloc<float>((size_t)S * I), *rsc = dalloc<float>(S);
    __half *rh16 = dalloc<__half>((size_t)S * I);
    up(rg, pg); up(ru, pu);
    const size_t nn = (size_t)S * I;
    picolm_silu_mul<<<(unsigned)((nn + 255) / 256), 256>>>(rg, ru, nn);
    CK(picolm_f32_to_f16_launch(0, rh16, rsc, rg, S, I, 0) ? cudaSuccess : cudaErrorUnknown);
    CK(cudaDeviceSynchronize());
    std::vector<float> rhf = down(rg, nn), rscv = down(rsc, S);
    std::vector<__half> rh = down(rh16, nn);
    size_t d_h = ndiff(fh.data(), rh.data(), nn * 2, 2), d_s = ndiff(fsc.data(), rscv.data(), S * 4, 4), d_f = 0;
    if (hout) d_f = ndiff(fhf.data(), rhf.data(), nn * 4, 4);
    double e32 = 0, e16 = 0;
    int n_scaled = 0;
    for (int s = 0; s < S; s++) {
        n_scaled += fsc[s] != 1.0f;
        double ymax = 0;
        std::vector<double> y(I);
        for (int i = 0; i < I; i++) {
            const double gv = pg[(size_t)s * I + i], uv = pu[(size_t)s * I + i];
            y[i] = gv / (1.0 + exp(-gv)) * uv;
            ymax = fmax(ymax, fabs(y[i]));
        }
        for (int i = 0; i < I; i++) {
            if (hout) e32 = fmax(e32, fabs(fhf[(size_t)s * I + i] - y[i]) / fmax(fabs(y[i]), ymax * 1e-3));
            const double gh = (double)__half2float(fh[(size_t)s * I + i]) * fsc[s];
            e16 = fmax(e16, fabs(gh - y[i]) / fmax(fabs(y[i]), ymax * 1e-3));
        }
    }
    printf("  swiglu S=%-3d I=%-5d%s h=%s  vs engine: h %zu f16 %zu scale %zu diffs | vs double: f32 %.1e f16 %.1e"
           " | scaled rows %d\n", S, I, fused_buf ? " gate|up" : "        ",
           hmode == 0 ? "none " : hmode == 1 ? "sep  " : "gate ", d_f, d_h, d_s, e32, e16, n_scaled);
    EXPECT(d_f == 0 && d_h == 0 && d_s == 0, "swiglu not bit-identical to the engine kernels");
    EXPECT(e32 < 1e-5, "swiglu f32 error %.2e", e32);
    EXPECT(e16 < 1.0 / 1024, "swiglu f16 error %.2e", e16);
    cudaFree(g); cudaFree(u_sep); cudaFree(hb); cudaFree(sc); cudaFree(h16);
    cudaFree(rg); cudaFree(ru); cudaFree(rsc); cudaFree(rh16);
}

/* ================= 4: Q/K norm + RoPE + KV store ================= */

static size_t kv_row_bytes(int type, int kv_dim) { return type == VFO_KV_F16 ? (size_t)kv_dim * 2 : (size_t)kv_dim / 32 * 34; }

static void rope_tables(std::vector<float> &c, std::vector<float> &s, int max_pos, int half, double base) {
    c.resize((size_t)max_pos * half); s.resize((size_t)max_pos * half);
    for (int p = 0; p < max_pos; p++)
        for (int i = 0; i < half; i++) {
            const double th = p * pow(base, -2.0 * i / (2.0 * half));
            c[(size_t)p * half + i] = (float)cos(th);
            s[(size_t)p * half + i] = (float)sin(th);
        }
}

static void check_qkv(int S, int nq, int nkv, int hd, int half, int rope_type, int norm, int kt, int vt,
                      int start_pos, int use_dpos, int write_k) {
    const int max_pos = start_pos + S + 4, kvd = nkv * hd;
    const size_t nqv = (size_t)S * nq * hd, nkvv = (size_t)S * kvd;
    std::vector<float> hq(nqv), hk(nkvv), hv(nkvv), hwq(hd), hwk(hd), ct, st;
    for (auto &x : hq) x = frand(-2.0f, 2.0f);
    for (auto &x : hk) x = frand(-2.0f, 2.0f);
    for (auto &x : hv) x = frand(-3.0f, 3.0f);
    for (int i = 0; i < hd; i++) { hwq[i] = frand(0.5f, 2.0f); hwk[i] = frand(0.5f, 2.0f); }
    rope_tables(ct, st, max_pos, half, 10000.0);
    const size_t kb = kv_row_bytes(kt, kvd), vb = kv_row_bytes(vt, kvd);
    std::vector<uint8_t> fill_k(kb * max_pos), fill_v(vb * max_pos);
    for (auto &b : fill_k) b = (uint8_t)rnd();
    for (auto &b : fill_v) b = (uint8_t)rnd();

    float *q = dalloc<float>(nqv), *k = dalloc<float>(nkvv), *v = dalloc<float>(nkvv), *wq = dalloc<float>(hd),
          *wk = dalloc<float>(hd), *dc = dalloc<float>(ct.size()), *ds = dalloc<float>(st.size());
    uint8_t *kc = dalloc<uint8_t>(fill_k.size()), *vc = dalloc<uint8_t>(fill_v.size());
    int *dpos = dalloc<int>(1);
    up(wq, hwq); up(wk, hwk); up(dc, ct); up(ds, st);
    CK(cudaMemcpy(dpos, &start_pos, 4, cudaMemcpyHostToDevice));

    vfo_qkv_args a;
    memset(&a, 0, sizeof(a));
    a.q = q; a.k = k; a.v = v; a.wq = norm ? wq : NULL; a.wk = norm ? wk : NULL; a.eps = 1e-6f;
    a.S = S; a.n_heads = nq; a.n_kv_heads = nkv; a.head_dim = hd;
    a.cos_tbl = dc; a.sin_tbl = ds; a.half_dim = half; a.rope_type = rope_type; a.start_pos = start_pos;
    a.d_start_pos = use_dpos ? dpos : NULL; a.write_k = write_k;
    a.k_cache = kc; a.v_cache = vc; a.k_row_bytes = kb; a.v_row_bytes = vb; a.k_type = kt; a.v_type = vt;

    up(q, hq); up(k, hk); up(v, hv); up(kc, fill_k); up(vc, fill_v);
    if (use_dpos) a.start_pos = -12345;                /* must not be used */
    EXPECT(vfo_qk_norm_rope_kv_launch(0, &a), "qkv launch refused");
    a.start_pos = start_pos;
    CK(cudaDeviceSynchronize());
    std::vector<float> fq = down(q, nqv), fk = down(k, nkvv);
    std::vector<uint8_t> fkc = down(kc, fill_k.size()), fvc = down(vc, fill_v.size());

    up(q, hq); up(k, hk); up(v, hv); up(kc, fill_k); up(vc, fill_v);
    ref_qkv(0, a);
    CK(cudaDeviceSynchronize());
    std::vector<float> rq = down(q, nqv), rk = down(k, nkvv);
    std::vector<uint8_t> rkc = down(kc, fill_k.size()), rvc = down(vc, fill_v.size());

    const size_t d_q = ndiff(fq.data(), rq.data(), nqv * 4, 4);
    const size_t d_k = write_k ? ndiff(fk.data(), rk.data(), nkvv * 4, 4) : ndiff(fk.data(), hk.data(), nkvv * 4, 4);
    /* Q8_0: the q bytes must match the engine; the two scale bytes of each
     * block are counted apart, because the engine kernel's build writes the
     * scale's low byte wrongly (see ref_kv_quant_store_kernel) and the fused
     * kernel does not. Their correctness is checked against the double
     * reference below. */
    size_t sc_kc = 0, sc_vc = 0;
    auto cdiff = [&](const std::vector<uint8_t> &x, const std::vector<uint8_t> &y, size_t rb, int type, size_t *sc) {
        size_t n = 0;
        for (size_t i = 0; i < x.size(); i++) {
            if (x[i] == y[i]) continue;
            if (type == VFO_KV_Q8_0 && (i % rb) % 34 < 2) (*sc)++;
            else n++;
        }
        return n;
    };
    const size_t d_kc = cdiff(fkc, rkc, kb, kt, &sc_kc), d_vc = cdiff(fvc, rvc, vb, vt, &sc_vc);
    /* rows outside [start_pos, start_pos + S) untouched */
    size_t d_out = ndiff(fkc.data(), fill_k.data(), (size_t)start_pos * kb, 1) +
                   ndiff(fvc.data(), fill_v.data(), (size_t)start_pos * vb, 1) +
                   ndiff(fkc.data() + (start_pos + S) * kb, fill_k.data() + (start_pos + S) * kb, 4 * kb, 1) +
                   ndiff(fvc.data() + (start_pos + S) * vb, fill_v.data() + (start_pos + S) * vb, 4 * vb, 1);

    /* double reference */
    double eq = 0, ek = 0, ekc = 0, evc = 0;
    size_t q8_off = 0, q8_n = 0;
    auto head_ref = [&](const float *x, const std::vector<float> &w, int pos, std::vector<double> &y) {
        std::vector<double> t(hd);
        double ss = 0;
        for (int i = 0; i < hd; i++) ss += (double)x[i] * x[i];
        const double inv = norm ? 1.0 / sqrt(ss / hd + 1e-6) : 1.0;
        for (int i = 0; i < hd; i++) t[i] = x[i] * inv * (norm ? w[i] : 1.0);
        y = t;
        if (rope_type < 0) return;
        for (int i = 0; i < half; i++) {
            const double th = pos * pow(10000.0, -2.0 * i / (2.0 * half)), c = cos(th), s = sin(th);
            const int a0 = rope_type ? i : 2 * i, a1 = rope_type ? i + half : 2 * i + 1;
            y[a0] = t[a0] * c - t[a1] * s;
            y[a1] = t[a0] * s + t[a1] * c;
        }
    };
    /* dequantised cache value e of row p */
    /* For Q8_0, *bound is the largest error a correct quantiser can make
     * against the exact value: half a step, plus |q| times the fp16 rounding
     * of the scale d (relative 2^-11). */
    auto cache_val = [&](const std::vector<uint8_t> &c, size_t rb, int type, int p, int e, double *bound) {
        const uint8_t *row = c.data() + (size_t)p * rb;
        if (type == VFO_KV_F16) { uint16_t h; memcpy(&h, row + 2 * e, 2); *bound = 0; return (double)h2f(h); }
        const uint8_t *b = row + (size_t)(e / 32) * 34;
        uint16_t dh = (uint16_t)(b[0] | (b[1] << 8));
        const double d = h2f(dh);
        const int q = (int8_t)b[2 + e % 32];
        *bound = d * (0.5 * (1.0 + 1.0 / 2048) + (abs(q) + 1) / 2048.0) + 1e-6;
        return d * (double)q;
    };
    for (int s = 0; s < S; s++) {
        const int pos = start_pos + s;
        std::vector<double> y;
        for (int h = 0; h < nq; h++) {
            head_ref(&hq[((size_t)s * nq + h) * hd], hwq, pos, y);
            for (int i = 0; i < hd; i++) eq = fmax(eq, fabs(fq[((size_t)s * nq + h) * hd + i] - y[i]));
        }
        for (int h = 0; h < nkv; h++) {
            head_ref(&hk[((size_t)s * nkv + h) * hd], hwk, pos, y);
            for (int i = 0; i < hd; i++) {
                const int e = h * hd + i;
                if (write_k) ek = fmax(ek, fabs(fk[(size_t)s * kvd + e] - y[i]));
                double bound, g = cache_val(fkc, kb, kt, pos, e, &bound);
                const double err = fabs(g - y[i]);
                if (kt == VFO_KV_F16) ekc = fmax(ekc, err / fmax(fabs(y[i]), 1e-3));
                else { q8_n++; ekc = fmax(ekc, err / bound); q8_off += err > bound; }
                const double vv = hv[(size_t)s * kvd + e];
                g = cache_val(fvc, vb, vt, pos, e, &bound);
                const double ev = fabs(g - vv);
                if (vt == VFO_KV_F16) evc = fmax(evc, ev / fmax(fabs(vv), 1e-3));
                else { q8_n++; evc = fmax(evc, ev / bound); q8_off += ev > bound; }
            }
        }
    }
    static const char *tn[2] = { "F16 ", "Q8_0" };
    printf("  qkv S=%-3d h%d/%d hd%-3d half%-3d %s%s K %s V %s pos%-4d%s  vs engine: q %zu k %zu Kc %zu Vc %zu"
           " outside %zu diffs | vs double: q %.1e k %.1e\n",
           S, nq, nkv, hd, half, rope_type == 1 ? "neox" : rope_type == 0 ? "pair" : "none", norm ? "+norm" : "     ",
           tn[kt], tn[vt], start_pos, use_dpos ? " dpos" : "     ", d_q, d_k, d_kc, d_vc, d_out, eq, ek);
    if (q8_n) printf("      Q8_0: %zu of %zu values past the quantiser's error bound (max err/bound K %.2f V %.2f);"
                     " scale bytes differing from the engine build: K %zu V %zu\n",
                     q8_off, q8_n, kt ? ekc : 0.0, vt ? evc : 0.0, sc_kc, sc_vc);
    EXPECT(d_q == 0 && d_k == 0 && d_kc == 0 && d_vc == 0 && d_out == 0, "qkv not bit-identical to the engine kernels");
    EXPECT(eq < 2e-5 * (norm ? 4 : 2) && ek < 2e-5 * (norm ? 4 : 2), "qkv f32 error q %.2e k %.2e", eq, ek);
    EXPECT((kt != VFO_KV_F16 || ekc < 1.0 / 1024) && (vt != VFO_KV_F16 || evc < 1.0 / 1024), "f16 cache error");
    /* the device rounds the f32 value, not the exact one: a value on a
     * rounding boundary may land one step over, nothing more */
    EXPECT(q8_off * 1000 <= q8_n && (kt == VFO_KV_F16 || ekc < 2.0) && (vt == VFO_KV_F16 || evc < 2.0),
           "Q8_0 cache error");
    cudaFree(q); cudaFree(k); cudaFree(v); cudaFree(wq); cudaFree(wk); cudaFree(dc); cudaFree(ds);
    cudaFree(kc); cudaFree(vc); cudaFree(dpos);
}

static void check_refusals() {
    float *p = dalloc<float>(4096);
    __half *h = dalloc<__half>(4096);
    EXPECT(!vfo_rmsnorm_f16_launch(0, p, NULL, NULL, p, p, 1, 200, 0, 0, 1e-6f, VFO_RED_TREE), "tree dim 200 accepted");
    EXPECT(!vfo_rmsnorm_f16_launch(0, NULL, h, NULL, p, p, 1, 256, 0, 0, 1e-6f, VFO_RED_TREE), "f16 without scale accepted");
    EXPECT(!vfo_add_rmsnorm_launch(0, p, NULL, NULL, p, p + 1024, p + 2048, 1, 256, 0, 0, 1e-6f, VFO_RED_WARP), "add with out == x accepted");
    vfo_qkv_args a;
    memset(&a, 0, sizeof(a));
    a.q = p; a.k = p; a.k_cache = p; a.S = 1; a.n_heads = 1; a.n_kv_heads = 1; a.head_dim = 96; a.rope_type = -1;
    a.k_row_bytes = 4096;
    EXPECT(!vfo_qk_norm_rope_kv_launch(0, &a), "head_dim 96 accepted");
    a.head_dim = 64; a.k_row_bytes = 100;
    EXPECT(!vfo_qk_norm_rope_kv_launch(0, &a), "short cache row accepted");
    CK(cudaGetLastError());
    cudaFree(p); cudaFree(h);
    printf("  bad arguments refused\n");
}

static void run_checks(int small) {
    printf("rmsnorm [+ residual add] [+ fp16 cast]\n");
    const int dims_big[] = { 256, 896, 1024, 4096, 5120, 14336 };
    const int dims_small[] = { 256, 1000, 12000 };
    const int *dims = small ? dims_small : dims_big;
    const int nd = small ? 3 : 6;
    for (int di = 0; di < nd; di++)
        for (int mode = 0; mode < 2; mode++)
            for (int add = 0; add < 2; add++) {
                const int dim = dims[di];
                if (mode == VFO_RED_TREE && dim < 256) continue;
                const int S = small ? 3 : (dim >= 5120 ? 9 : 37);
                const float wamp = dim >= 4096 ? 300.0f : 1.0f; /* rows past the fp16 limit */
                check_norm(S, dim, mode, add, 0, wamp, 1, 1);
                if (di == 1 || di == nd - 1 || small) {
                    check_norm(S, dim, mode, add, 1, wamp, 1, 1);   /* in place / out over r */
                    check_norm(S, dim, mode, add, 0, wamp, 0, 1);   /* fp16 only */
                    check_norm(2, dim, mode, add, 0, wamp, 1, 0);   /* f32 only */
                }
            }
    if (!small) check_norm(1, 128, VFO_RED_TREE, 0, 0, 1.0f, 1, 1);
    printf("SwiGLU + fp16 cast\n");
    const int Is[] = { 14336, 2048, 1000, 100 };
    for (int ii = small ? 1 : 0; ii < 4; ii++)
        for (int fb = 0; fb < 2; fb++)
            for (int hm = 0; hm < 3; hm++) {
                if (small && ii == 2) continue;
                /* I = 2048: up values large enough for rows past the fp16 limit */
                check_swiglu(small ? 3 : (Is[ii] > 4096 ? 9 : 33), Is[ii], fb, hm, ii == 1 ? 300.0f : 1.5f);
            }
    /* S <= 16 with I > 1024 takes the row-split kernel (the cases above with
     * S = 3 or 9 too); these add S = 1, the S limit, scaled rows and a
     * non-vector width */
    {
        struct { int S, I; float amp; } sc[] = { { 1, 14336, 1.5f }, { 16, 6144, 300.0f }, { 5, 2048, 300.0f }, { 4, 3000, 300.0f } };
        for (int i = small ? 2 : 0; i < 4; i++)
            for (int hm = 0; hm < 3; hm++) check_swiglu(sc[i].S, sc[i].I, hm == 1, hm, sc[i].amp);
    }
    printf("Q/K rmsnorm + RoPE + KV store\n");
    struct { int S, nq, nkv, hd, half, rt, norm, kt, vt, pos, dpos, wk; } qc[] = {
        { 1, 32, 8, 128, 64, 1, 1, 0, 0, 100, 0, 0 },
        { 40, 32, 8, 128, 64, 1, 1, 0, 0, 7, 0, 1 },
        { 7, 16, 8, 128, 64, 0, 0, 1, 1, 300, 1, 1 },
        { 5, 8, 2, 64, 16, 1, 1, 0, 1, 33, 0, 1 },
        { 3, 8, 4, 256, 128, 1, 1, 1, 0, 1, 1, 0 },
        { 6, 4, 4, 32, 8, 0, 1, 1, 1, 50, 0, 1 },
        { 2, 4, 2, 64, 32, -1, 1, 0, 0, 10, 0, 1 },
    };
    const int nqc = (int)(sizeof(qc) / sizeof(qc[0]));
    for (int i = 0; i < nqc; i++) {
        int S = qc[i].S;
        if (small && S > 3) S = 3;
        if (small && qc[i].nq > 8) continue;
        check_qkv(S, qc[i].nq, qc[i].nkv, qc[i].hd, qc[i].half, qc[i].rt, qc[i].norm, qc[i].kt, qc[i].vt, qc[i].pos,
                  qc[i].dpos, qc[i].wk);
    }
    check_refusals();
}

/* ================= bench ================= */

struct Shape { const char *name; int D, I, nq, nkv, hd; };

typedef void (*fn_t)(void *);
static float time_us(fn_t f, void *c, int reps) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    for (int i = 0; i < 3; i++) f(c);
    CK(cudaEventRecord(a));
    for (int i = 0; i < reps; i++) f(c);
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float ms; CK(cudaEventElapsedTime(&ms, a, b));
    CK(cudaGetLastError());
    cudaEventDestroy(a); cudaEventDestroy(b);
    return ms * 1000.0f / reps;
}

struct Bctx {
    int S, D, I, mode;
    float *x, *r, *w, *out, *sc, *gate, *upp;
    __half *h16;
    vfo_qkv_args qa;
};
static void b_norm_fused(void *p) { Bctx *c = (Bctx *)p; vfo_rmsnorm_f16_launch(0, NULL, c->h16, c->sc, c->x, c->w, c->S, c->D, 0, 0, 1e-6f, c->mode); }
static void b_norm_sep(void *p) {
    Bctx *c = (Bctx *)p;
    ref_norm(0, c->out, c->x, NULL, c->w, c->S, c->D, c->D, 1e-6f, c->mode);
    picolm_f32_to_f16_launch(0, c->h16, c->sc, c->out, c->S, c->D, 0);
}
static void b_add_fused(void *p) { Bctx *c = (Bctx *)p; vfo_add_rmsnorm_launch(0, NULL, c->h16, c->sc, c->x, c->r, c->w, c->S, c->D, 0, 0, 1e-6f, c->mode); }
static void b_add_sep(void *p) {
    Bctx *c = (Bctx *)p;
    ref_norm(0, c->out, c->x, c->r, c->w, c->S, c->D, c->D, 1e-6f, c->mode);
    picolm_f32_to_f16_launch(0, c->h16, c->sc, c->out, c->S, c->D, 0);
}
static void b_swi_fused(void *p) { Bctx *c = (Bctx *)p; vfo_swiglu_f16_launch(0, c->gate, c->h16, c->sc, c->gate, c->upp, c->S, c->I, 0, 0, 0); }
static void b_swi_sep(void *p) {
    Bctx *c = (Bctx *)p;
    const size_t n = (size_t)c->S * c->I;
    picolm_silu_mul<<<(unsigned)((n + 255) / 256), 256>>>(c->gate, c->upp, n);
    picolm_f32_to_f16_launch(0, c->h16, c->sc, c->gate, c->S, c->I, 0);
}
static void b_qkv_fused(void *p) { Bctx *c = (Bctx *)p; vfo_qk_norm_rope_kv_launch(0, &c->qa); }
static void b_qkv_sep(void *p) { Bctx *c = (Bctx *)p; ref_qkv(0, c->qa); }

static void run_bench() {
    const Shape shapes[] = { { "8B-like  ", 4096, 14336, 32, 8, 128 }, { "1.7B-like", 2048, 6144, 16, 8, 128 } };
    const int Ss[] = { 1, 8, 128, 512, 2048 };
    printf("us per call (cudaEvent over back-to-back launches), separate -> fused (speed-up)\n");
    for (const Shape &sh : shapes) {
        const int Smax = 2048, max_pos = 4096 + Smax;
        const int kvd = sh.nkv * sh.hd;
        Bctx c;
        memset(&c, 0, sizeof(c));
        c.D = sh.D; c.I = sh.I;
        c.x = dalloc<float>((size_t)Smax * sh.D); c.r = dalloc<float>((size_t)Smax * sh.D);
        c.out = dalloc<float>((size_t)Smax * sh.D); c.w = dalloc<float>(sh.D); c.sc = dalloc<float>(Smax);
        c.gate = dalloc<float>((size_t)Smax * sh.I); c.upp = dalloc<float>((size_t)Smax * sh.I);
        c.h16 = dalloc<__half>((size_t)Smax * sh.I);
        std::vector<float> t((size_t)Smax * sh.I);
        for (auto &v : t) v = frand(-1.0f, 1.0f);
        up(c.gate, t); up(c.upp, t);
        t.resize((size_t)Smax * sh.D); up(c.x, t); up(c.r, t);
        t.resize(sh.D); for (auto &v : t) v = frand(0.5f, 1.5f); up(c.w, t);
        float *q = dalloc<float>((size_t)Smax * sh.nq * sh.hd), *k = dalloc<float>((size_t)Smax * kvd),
              *v = dalloc<float>((size_t)Smax * kvd), *wq = dalloc<float>(sh.hd), *wk = dalloc<float>(sh.hd);
        std::vector<float> ct, st;
        rope_tables(ct, st, max_pos, sh.hd / 2, 1e6);
        float *dc = dalloc<float>(ct.size()), *ds = dalloc<float>(st.size());
        up(dc, ct); up(ds, st);
        { std::vector<float> th(t.begin(), t.begin() + sh.hd); up(wq, th); up(wk, th); }
        t.resize((size_t)Smax * sh.nq * sh.hd); for (auto &x : t) x = frand(-1.0f, 1.0f);
        up(q, t); t.resize((size_t)Smax * kvd); up(k, t); up(v, t);
        uint8_t *kc = dalloc<uint8_t>((size_t)max_pos * kvd * 2), *vc = dalloc<uint8_t>((size_t)max_pos * kvd * 2);
        printf("%s D %d, I %d, heads %d/%d x %d\n", sh.name, sh.D, sh.I, sh.nq, sh.nkv, sh.hd);
        printf("   S   norm->f16        add+norm->f16    SwiGLU->f16      QK-norm+RoPE+KV F16  +KV Q8_0\n");
        for (int S : Ss) {
            c.S = S;
            const int reps = S <= 8 ? 400 : S <= 128 ? 100 : 30;
            memset(&c.qa, 0, sizeof(c.qa));
            vfo_qkv_args &a = c.qa;
            a.q = q; a.k = k; a.v = v; a.wq = wq; a.wk = wk; a.eps = 1e-6f; a.S = S; a.n_heads = sh.nq;
            a.n_kv_heads = sh.nkv; a.head_dim = sh.hd; a.cos_tbl = dc; a.sin_tbl = ds; a.half_dim = sh.hd / 2;
            a.rope_type = 1; a.start_pos = 4096 - S; a.write_k = 1; a.k_cache = kc; a.v_cache = vc;
            float t_ns, t_nf, t_as, t_af, t_ss, t_sf, t_qs, t_qf, t_8s, t_8f;
            c.mode = VFO_RED_TREE;
            t_ns = time_us(b_norm_sep, &c, reps); t_nf = time_us(b_norm_fused, &c, reps);
            t_as = time_us(b_add_sep, &c, reps); t_af = time_us(b_add_fused, &c, reps);
            t_ss = time_us(b_swi_sep, &c, reps); t_sf = time_us(b_swi_fused, &c, reps);
            a.k_type = a.v_type = VFO_KV_F16; a.k_row_bytes = a.v_row_bytes = kv_row_bytes(0, kvd);
            t_qs = time_us(b_qkv_sep, &c, reps); t_qf = time_us(b_qkv_fused, &c, reps);
            a.k_type = a.v_type = VFO_KV_Q8_0; a.k_row_bytes = a.v_row_bytes = kv_row_bytes(1, kvd);
            t_8s = time_us(b_qkv_sep, &c, reps); t_8f = time_us(b_qkv_fused, &c, reps);
            printf("%5d %6.1f->%6.1f %4.2fx %6.1f->%6.1f %4.2fx %6.1f->%6.1f %4.2fx %6.1f->%6.1f %4.2fx  %6.1f->%6.1f %4.2fx\n",
                   S, t_ns, t_nf, t_ns / t_nf, t_as, t_af, t_as / t_af, t_ss, t_sf, t_ss / t_sf, t_qs, t_qf,
                   t_qs / t_qf, t_8s, t_8f, t_8s / t_8f);
            if (S == 1) {
                c.mode = VFO_RED_WARP;                  /* the decode kernels */
                t_ns = time_us(b_norm_sep, &c, reps); t_nf = time_us(b_norm_fused, &c, reps);
                t_as = time_us(b_add_sep, &c, reps); t_af = time_us(b_add_fused, &c, reps);
                printf("  1w %6.1f->%6.1f %4.2fx %6.1f->%6.1f %4.2fx   (decode kernels: rmsnorm / add_rmsnorm + f16 cast)\n",
                       t_ns, t_nf, t_ns / t_nf, t_as, t_af, t_as / t_af);
            }
        }
        cudaFree(c.x); cudaFree(c.r); cudaFree(c.out); cudaFree(c.w); cudaFree(c.sc); cudaFree(c.gate);
        cudaFree(c.upp); cudaFree(c.h16); cudaFree(q); cudaFree(k); cudaFree(v); cudaFree(wq); cudaFree(wk);
        cudaFree(dc); cudaFree(ds); cudaFree(kc); cudaFree(vc);
    }
}

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "check";
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    printf("device: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    if (!strcmp(mode, "bench")) { run_bench(); return 0; }
    run_checks(!strcmp(mode, "small"));
    CK(cudaDeviceSynchronize());
    printf(g_fail ? "FAILED (%d)\n" : "ALL OK\n", g_fail);
    return g_fail ? 1 : 0;
}
