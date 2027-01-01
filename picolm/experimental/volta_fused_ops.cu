/* Fused per-layer row ops for the fp16 tensor-core path (experimental,
 * standalone). See volta_fused_ops.h for the contract; the comments here are
 * about why each kernel is bit-identical to the separate engine kernels it
 * replaces (backend_gpu_host_misc.cu / backend_gpu_kernels.cu).
 *
 * The rule throughout: a value that feeds a reduction is summed by the same
 * thread, in the same order, with the same block size as in the engine
 * kernel; every other step is elementwise, so its thread mapping is free and
 * is chosen for memory efficiency (8-wide vector loads where aligned). The
 * row max for the fp16 scale is order-independent (fmaxf), so it can be
 * taken in any mapping.
 */
#include "volta_fused_ops.h"
#include <stdint.h>
#include <string.h>

#define VFO_F16_LIMIT 16384.0f       /* as picolm_f32_to_f16_rows */
#define VFO_STAGE_MAX 11264          /* floats of a staged row: 44 KiB dynamic smem */

/* ---- helpers ---- */

__device__ __forceinline__ float vfo_block_max(float m, float *red) {
    /* red: >= 32 floats; caller has synchronised before any earlier use of red */
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    for (int k = 16; k > 0; k >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, k));
    if (lane == 0) red[warp] = m;
    __syncthreads();
    m = red[0];
    for (int k = 1; k < nw; k++) m = fmaxf(m, red[k]);
    return m;
}

/* picolm_f32_to_f16_rows' scale rule: 1 unless max > 16384 and finite. */
__device__ __forceinline__ float vfo_row_scale(float m) {
    return (m > VFO_F16_LIMIT && isfinite(m)) ? exp2f(ceilf(log2f(m / VFO_F16_LIMIT))) : 1.0f;
}

__device__ __forceinline__ uint4 vfo_pack8(const float *y, float mul) {
    __half2 h0 = __floats2half2_rn(y[0] * mul, y[1] * mul), h1 = __floats2half2_rn(y[2] * mul, y[3] * mul);
    __half2 h2 = __floats2half2_rn(y[4] * mul, y[5] * mul), h3 = __floats2half2_rn(y[6] * mul, y[7] * mul);
    return make_uint4(*(uint32_t *)&h0, *(uint32_t *)&h1, *(uint32_t *)&h2, *(uint32_t *)&h3);
}

/* y * 1.0f == y exactly, so the first (optimistic) pass can share the code. */
__device__ __forceinline__ uint4 vfo_pack8(const float *y) {
    __half2 h0 = __floats2half2_rn(y[0], y[1]), h1 = __floats2half2_rn(y[2], y[3]);
    __half2 h2 = __floats2half2_rn(y[4], y[5]), h3 = __floats2half2_rn(y[6], y[7]);
    return make_uint4(*(uint32_t *)&h0, *(uint32_t *)&h1, *(uint32_t *)&h2, *(uint32_t *)&h3);
}

static int vfo_al16(const void *p) { return ((uintptr_t)p & 15) == 0; }

/* ---- 1 + 2: [residual add +] rmsnorm [+ fp16 cast] ----
 *
 * Pass 1 (the only order-sensitive part): thread t sums v*v over
 * i = t, t + nt, ... exactly like picolm_gpu_rmsnorm_batched_kernel (TREE,
 * nt = min(dim, 256)) or picolm_gpu_rmsnorm_kernel / _add_rmsnorm_kernel
 * (WARP, nt = min(round_up(dim, 32), 1024)), where v = x[i] (+ r[i]). The
 * row is staged in shared memory when it fits, so pass 2 does not re-read
 * global memory.
 * Pass 2: y = v * inv * w, the engine's expression, written as f32 and/or
 * fp16 (round to nearest, as __floats2half2_rn in picolm_f32_to_f16_rows);
 * a row over the fp16 limit is rewritten with the power-of-two factor. */
template <int MODE>
__global__ void vfo_norm_kernel(float *out, __half *out16, float *xscale, float *x,
                                const float *r, const float *w, int dim, int x_stride,
                                int out_stride, float eps, int stage, int vec) {
    extern __shared__ float vrow[];
    __shared__ float red[256];
    const int s = (int)blockIdx.x, tid = (int)threadIdx.x, nt = (int)blockDim.x;
    float *xr = x + (size_t)s * x_stride;
    const float *rr = r ? r + (size_t)s * x_stride : NULL;
    float *orow = out ? out + (size_t)s * out_stride : NULL;
    __half *hrow = out16 ? out16 + (size_t)s * dim : NULL;

    float ss = 0.0f;
    for (int i = tid; i < dim; i += nt) {
        float v = xr[i];
        if (rr) { v = v + rr[i]; xr[i] = v; }
        ss += v * v;
        if (stage) vrow[i] = v;
    }
    float tot;
    if (MODE == VFO_RED_WARP) {
        for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, m);
        const int lane = tid & 31, warp = tid >> 5;
        if (lane == 0) red[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            ss = lane < (nt >> 5) ? red[lane] : 0.0f;
            for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, m);
            if (lane == 0) red[0] = ss;
        }
        __syncthreads();
        tot = red[0];
    } else {
        red[tid] = ss;
        __syncthreads();
        for (int st = nt / 2; st > 0; st >>= 1) {
            if (tid < st) red[tid] += red[tid + st];
            __syncthreads();
        }
        tot = red[0];
    }
    __syncthreads();                                   /* red is reused for the max */
    const float rms = sqrtf(tot / dim + eps);
    const float inv = 1.0f / rms;

    /* the values of pass 1: staged row, or x itself (x was rewritten in
     * place by the add before the barriers above, so any thread may read it) */
    const float *vsrc = stage ? (const float *)vrow : (const float *)xr;
    float m = 0.0f;
    if (vec) {
        const int n8 = dim >> 3;
        for (int c = tid; c < n8; c += nt) {
            float y[8];
            const float4 v0 = ((const float4 *)vsrc)[2 * c], v1 = ((const float4 *)vsrc)[2 * c + 1];
            const float4 w0 = __ldg((const float4 *)w + 2 * c), w1 = __ldg((const float4 *)w + 2 * c + 1);
            y[0] = v0.x * inv * w0.x; y[1] = v0.y * inv * w0.y; y[2] = v0.z * inv * w0.z; y[3] = v0.w * inv * w0.w;
            y[4] = v1.x * inv * w1.x; y[5] = v1.y * inv * w1.y; y[6] = v1.z * inv * w1.z; y[7] = v1.w * inv * w1.w;
            if (orow) {
                ((float4 *)orow)[2 * c] = make_float4(y[0], y[1], y[2], y[3]);
                ((float4 *)orow)[2 * c + 1] = make_float4(y[4], y[5], y[6], y[7]);
            }
            if (hrow) {
                ((uint4 *)hrow)[c] = vfo_pack8(y);
                for (int j = 0; j < 8; j++) m = fmaxf(m, fabsf(y[j]));
            }
        }
    } else {
        for (int i = tid; i < dim; i += nt) {
            const float y = vsrc[i] * inv * w[i];
            if (orow) orow[i] = y;
            if (hrow) { hrow[i] = __float2half(y); m = fmaxf(m, fabsf(y)); }
        }
    }
    if (!hrow) return;
    m = vfo_block_max(m, red);
    const float sc = vfo_row_scale(m);
    if (sc != 1.0f) {                                  /* rare: rewrite the row scaled */
        /* orow may alias x (non-add in-place use): re-derive y from the stage
         * or, without one, from orow / x, which now hold y or v */
        const float is = 1.0f / sc;
        for (int i = tid; i < dim; i += nt) {
            const float y = stage ? vrow[i] * inv * w[i] : (orow ? orow[i] : xr[i] * inv * w[i]);
            hrow[i] = __float2half(y * is);
        }
    }
    if (tid == 0) xscale[s] = sc;
}

static int vfo_norm_launch(cudaStream_t stream, float *out, __half *out16, float *xscale,
                           float *x, const float *r, const float *w, int S, int dim,
                           int x_stride, int out_stride, float eps, int mode) {
    if (S < 1 || dim < 1 || !x || !w || (!out && !out16) || (!out16 != !xscale)) return 0;
    if (x_stride <= 0) x_stride = dim;
    if (out_stride <= 0) out_stride = dim;
    int nt;
    if (mode == VFO_RED_TREE) {
        nt = dim < 256 ? dim : 256;
        if (nt & (nt - 1)) return 0;                   /* the tree needs a power of two */
    } else if (mode == VFO_RED_WARP) {
        nt = (dim + 31) / 32 * 32;
        if (nt > 1024) nt = 1024;
    } else {
        return 0;
    }
    const int stage = dim <= VFO_STAGE_MAX;
    /* If not staged and out aliases x, the scaled rewrite reads y back from
     * out, which is what it holds by then; otherwise y is recomputed. The
     * only case that cannot work is add + out aliasing x (documented). */
    if (r && out == x) return 0;
    const int vec = (dim % 8) == 0 && vfo_al16(w) && (!out16 || vfo_al16(out16)) &&
                    (!out || (vfo_al16(out) && out_stride % 4 == 0)) &&
                    (stage || (vfo_al16(x) && x_stride % 4 == 0));
    const size_t smem = stage ? (size_t)dim * sizeof(float) : 0;
    if (mode == VFO_RED_TREE)
        vfo_norm_kernel<VFO_RED_TREE><<<(unsigned)S, (unsigned)nt, smem, stream>>>(
            out, out16, xscale, x, r, w, dim, x_stride, out_stride, eps, stage, vec);
    else
        vfo_norm_kernel<VFO_RED_WARP><<<(unsigned)S, (unsigned)nt, smem, stream>>>(
            out, out16, xscale, x, r, w, dim, x_stride, out_stride, eps, stage, vec);
    return cudaGetLastError() == cudaSuccess;
}

extern "C" int vfo_rmsnorm_f16_launch(cudaStream_t stream, float *out, __half *out16, float *xscale,
                                      const float *x, const float *w, int S, int dim, int x_stride,
                                      int out_stride, float eps, int red_mode) {
    /* x is only written when r is set */
    return vfo_norm_launch(stream, out, out16, xscale, (float *)x, NULL, w, S, dim, x_stride,
                           out_stride, eps, red_mode);
}

extern "C" int vfo_add_rmsnorm_launch(cudaStream_t stream, float *out, __half *out16, float *xscale,
                                      float *x, const float *r, const float *w, int S, int dim,
                                      int x_stride, int out_stride, float eps, int red_mode) {
    if (!r) return 0;
    return vfo_norm_launch(stream, out, out16, xscale, x, r, w, S, dim, x_stride, out_stride, eps,
                           red_mode);
}

/* ---- 3: SwiGLU + fp16 cast ----
 *
 * h = (g / (1.0f + expf(-g))) * u, picolm_silu_mul's expression, then the
 * fp16 row with its scale. Purely elementwise apart from the max, so the
 * mapping is 8 consecutive values per thread when everything is aligned. */
#define VFO_SWIGLU_THREADS 256

__device__ __forceinline__ float vfo_silu_mul(float g, float u) { return (g / (1.0f + expf(-g))) * u; }

__global__ void __launch_bounds__(VFO_SWIGLU_THREADS)
vfo_swiglu_kernel(float *h_out, __half *h16, float *xscale, const float *gate, const float *up,
                  int I, int g_stride, int u_stride, int h_stride, int vec) {
    __shared__ float red[32];
    const int s = (int)blockIdx.x, tid = (int)threadIdx.x;
    const float *gr = gate + (size_t)s * g_stride, *ur = up + (size_t)s * u_stride;
    float *hr = h_out ? h_out + (size_t)s * h_stride : NULL;
    __half *dr = h16 + (size_t)s * I;
    float m = 0.0f;
    if (vec) {
        const int n8 = I >> 3;
        for (int c = tid; c < n8; c += VFO_SWIGLU_THREADS) {
            float g[8], u[8], y[8];
            *(float4 *)&g[0] = ((const float4 *)gr)[2 * c]; *(float4 *)&g[4] = ((const float4 *)gr)[2 * c + 1];
            *(float4 *)&u[0] = __ldg((const float4 *)ur + 2 * c); *(float4 *)&u[4] = __ldg((const float4 *)ur + 2 * c + 1);
            for (int j = 0; j < 8; j++) { y[j] = vfo_silu_mul(g[j], u[j]); m = fmaxf(m, fabsf(y[j])); }
            if (hr) { ((float4 *)hr)[2 * c] = *(float4 *)&y[0]; ((float4 *)hr)[2 * c + 1] = *(float4 *)&y[4]; }
            ((uint4 *)dr)[c] = vfo_pack8(y);
        }
    } else {
        for (int i = tid; i < I; i += VFO_SWIGLU_THREADS) {
            const float y = vfo_silu_mul(gr[i], ur[i]);
            m = fmaxf(m, fabsf(y));
            if (hr) hr[i] = y;
            dr[i] = __float2half(y);
        }
    }
    m = vfo_block_max(m, red);
    const float sc = vfo_row_scale(m);
    if (sc != 1.0f) {
        /* h_out may be gate itself, so read y back from it when it exists;
         * each thread only touches elements it wrote above (scalar mapping
         * here, vector above: every element in both is owned by one thread,
         * and the barrier in vfo_block_max orders the writes before these
         * reads) */
        const float is = 1.0f / sc;
        for (int i = tid; i < I; i += VFO_SWIGLU_THREADS) {
            const float y = hr ? hr[i] : vfo_silu_mul(gr[i], ur[i]);
            dr[i] = __float2half(y * is);
        }
    }
    if (tid == 0) xscale[s] = sc;
}

/* Small S (decode, short verify batches): one block per row leaves most of
 * the GPU idle (at S = 1 a whole 14336-wide row on one SM), so the row is
 * split over blocks of VFO_SWSPLIT_CHUNK values. Each block writes its part
 * optimistically unscaled and folds its |h| max into a per-row word; the last
 * block of a row to finish (ticket counter, threadfence-reduction pattern)
 * reads the row max, writes xscale, does the rare scaled rewrite of the whole
 * row and resets the row's words for the next call. The words are a static
 * device array, so two such calls must not run at the same time on different
 * streams (same stream, or graph replay, is fine). */
#define VFO_SWSPLIT_THREADS 128
#define VFO_SWSPLIT_CHUNK (VFO_SWSPLIT_THREADS * 8)
#define VFO_SWSPLIT_MAX_S 16

__device__ unsigned int vfo_swsplit_max[VFO_SWSPLIT_MAX_S];
__device__ unsigned int vfo_swsplit_cnt[VFO_SWSPLIT_MAX_S];

__global__ void __launch_bounds__(VFO_SWSPLIT_THREADS)
vfo_swiglu_split_kernel(float *h_out, __half *h16, float *xscale, const float *gate, const float *up,
                        int I, int g_stride, int u_stride, int h_stride, int vec) {
    __shared__ float red[32];
    __shared__ int last;
    __shared__ float row_max;
    const int s = (int)blockIdx.y, tid = (int)threadIdx.x, nb = (int)gridDim.x;
    const float *gr = gate + (size_t)s * g_stride, *ur = up + (size_t)s * u_stride;
    float *hr = h_out ? h_out + (size_t)s * h_stride : NULL;
    __half *dr = h16 + (size_t)s * I;
    const int c0 = (int)blockIdx.x * VFO_SWSPLIT_CHUNK;
    const int c1 = min(I, c0 + VFO_SWSPLIT_CHUNK);
    float m = 0.0f;
    if (vec) {
        const int c = (c0 >> 3) + tid;                 /* one 8-vector per thread */
        if (c * 8 < c1) {
            float g[8], u[8], y[8];
            *(float4 *)&g[0] = ((const float4 *)gr)[2 * c]; *(float4 *)&g[4] = ((const float4 *)gr)[2 * c + 1];
            *(float4 *)&u[0] = __ldg((const float4 *)ur + 2 * c); *(float4 *)&u[4] = __ldg((const float4 *)ur + 2 * c + 1);
            for (int j = 0; j < 8; j++) { y[j] = vfo_silu_mul(g[j], u[j]); m = fmaxf(m, fabsf(y[j])); }
            if (hr) { ((float4 *)hr)[2 * c] = *(float4 *)&y[0]; ((float4 *)hr)[2 * c + 1] = *(float4 *)&y[4]; }
            ((uint4 *)dr)[c] = vfo_pack8(y);
        }
    } else {
        for (int i = c0 + tid; i < c1; i += VFO_SWSPLIT_THREADS) {
            const float y = vfo_silu_mul(gr[i], ur[i]);
            m = fmaxf(m, fabsf(y));
            if (hr) hr[i] = y;
            dr[i] = __float2half(y);
        }
    }
    /* every thread fences its own h / h16 writes before the barrier in
     * vfo_block_max, so they are visible device-wide before thread 0 takes
     * the ticket */
    __threadfence();
    m = vfo_block_max(m, red);
    if (tid == 0) {
        /* m >= 0 (fmaxf drops NaNs, as in the one-block kernel), so the
         * bits order as the values */
        atomicMax(&vfo_swsplit_max[s], __float_as_uint(m));
        __threadfence();
        last = atomicAdd(&vfo_swsplit_cnt[s], 1u) == (unsigned)(nb - 1);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (tid == 0) row_max = __uint_as_float(atomicExch(&vfo_swsplit_max[s], 0u));   /* read + reset */
    __syncthreads();
    const float sc = vfo_row_scale(row_max);
    if (sc != 1.0f) {
        const float is = 1.0f / sc;
        for (int i = tid; i < I; i += VFO_SWSPLIT_THREADS) {
            const float y = hr ? __ldcg(hr + i) : vfo_silu_mul(gr[i], ur[i]);
            dr[i] = __float2half(y * is);
        }
    }
    if (tid == 0) { xscale[s] = sc; vfo_swsplit_cnt[s] = 0; }
}

extern "C" int vfo_swiglu_f16_launch(cudaStream_t stream, float *h_out, __half *h16, float *xscale,
                                     const float *gate, const float *up, int S, int I,
                                     int g_stride, int u_stride, int h_stride) {
    if (S < 1 || I < 1 || !gate || !up || !h16 || !xscale) return 0;
    if (g_stride <= 0) g_stride = I;
    if (u_stride <= 0) u_stride = I;
    if (h_stride <= 0) h_stride = I;
    /* h_out == gate is fine (each value is read before it is overwritten, by
     * the same thread); any other overlap with gate / up is not. */
    if (h_out && h_out != gate && h_out == up) return 0;
    const int vec = (I % 8) == 0 && vfo_al16(gate) && vfo_al16(up) && vfo_al16(h16) &&
                    g_stride % 4 == 0 && u_stride % 4 == 0 &&
                    (!h_out || (vfo_al16(h_out) && h_stride % 4 == 0));
    const int nb = (I + VFO_SWSPLIT_CHUNK - 1) / VFO_SWSPLIT_CHUNK;
    if (S <= VFO_SWSPLIT_MAX_S && nb > 1)
        vfo_swiglu_split_kernel<<<dim3((unsigned)nb, (unsigned)S), VFO_SWSPLIT_THREADS, 0, stream>>>(
            h_out, h16, xscale, gate, up, I, g_stride, u_stride, h_stride, vec);
    else
        vfo_swiglu_kernel<<<(unsigned)S, VFO_SWIGLU_THREADS, 0, stream>>>(h_out, h16, xscale, gate, up, I,
                                                                         g_stride, u_stride, h_stride, vec);
    return cudaGetLastError() == cudaSuccess;
}

/* ---- 4: Q/K rmsnorm + RoPE + K/V cache store ----
 *
 * One block per (head, token), head_dim threads, one value per thread. Q
 * heads are blocks 0 .. n_heads - 1, K heads the next n_kv_heads; a K block
 * also stores the matching V head.
 *
 * - rmsnorm: picolm_gpu_rmsnorm_qk_kernel launches min(head_dim, 256) =
 *   head_dim threads per head, so each thread's sum is 0 + x*x (== x*x) and
 *   the same shared-memory tree follows; then x * inv * w.
 * - RoPE: each thread computes its own output with the expression
 *   picolm_gpu_rope_batched_kernel uses for that element (x1*c - x2*s for the
 *   first of a pair, x1*s + x2*c for the second).
 * - F16 store: picolm_gpu_fp32_to_fp16 (round half away from zero, not
 *   __float2half), copied below, as picolm_gpu_kv_pack_store_kernel.
 * - Q8_0 store: one warp per 32 values (head_dim is a multiple of 32, so a
 *   warp is exactly one block), the absmax butterfly, d = amax / 127 stored
 *   with __float2half, q = nearbyintf(x * 127 / amax) clamped: as
 *   picolm_gpu_kv_quant_store_kernel with kv_type 1, with one deliberate
 *   difference in how the scale's two bytes are written. nvcc 12.4 for sm_70
 *   compiles `b[0] = (uint8_t)(h & 0xFF)`, where h holds the bits of a
 *   freshly converted half, to F2I.U8.F16 (the half's value truncated to an
 *   integer, so 0 for any scale below 1) instead of the low byte of its bits.
 *   The engine kernel is built that way (see its SASS), so its stored scales
 *   keep only the top two mantissa bits. The bytes are taken here with
 *   __byte_perm, which is compiled correctly; the q bytes are unchanged. */
__device__ __forceinline__ uint16_t vfo_kv_fp16(float f) {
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

__device__ __forceinline__ void vfo_kv_store(uint8_t *row, int type, int e, float x) {
    if (type == VFO_KV_F16) {
        ((uint16_t *)row)[e] = vfo_kv_fp16(x);
        return;
    }
    const int lane = e & 31;
    float amax = fabsf(x);
    for (int off = 16; off > 0; off >>= 1) {
        const float o = __shfl_xor_sync(0xFFFFFFFFu, amax, off);
        if (o > amax) amax = o;
    }
    uint8_t *b = row + (size_t)(e >> 5) * 34;
    const float d = amax / 127.0f;
    const float id = (amax != 0.0f) ? 127.0f / amax : 0.0f;
    int q = (int)nearbyintf(x * id);
    if (q > 127) q = 127;
    if (q < -128) q = -128;
    if (lane == 0) {
        const unsigned u = __half_as_ushort(__float2half(d));
        b[0] = (uint8_t)__byte_perm(u, 0, 0x4440);
        b[1] = (uint8_t)__byte_perm(u, 0, 0x4441);
    }
    b[2 + lane] = (uint8_t)(int8_t)q;
}

__global__ void __launch_bounds__(256) vfo_qkv_kernel(vfo_qkv_args a) {
    __shared__ float buf[256];
    const int t = (int)threadIdx.x, hd = a.head_dim, s = (int)blockIdx.y;
    const int isk = (int)blockIdx.x >= a.n_heads;
    const int h = isk ? (int)blockIdx.x - a.n_heads : (int)blockIdx.x;
    float *row = isk ? a.k + (size_t)s * a.k_stride + (size_t)h * hd
                     : a.q + (size_t)s * a.q_stride + (size_t)h * hd;
    float x = row[t];
    const float *w = isk ? a.wk : a.wq;
    if (w) {
        buf[t] = x * x;                                /* == 0.0f + x*x */
        __syncthreads();
        for (int st = hd / 2; st > 0; st >>= 1) {
            if (t < st) buf[t] += buf[t + st];
            __syncthreads();
        }
        const float rms = sqrtf(buf[0] / hd + a.eps);
        const float inv = 1.0f / rms;
        x = x * inv * w[t];
        __syncthreads();                               /* buf is reused below */
    }
    float y = x;
    if (a.rope_type >= 0) {
        buf[t] = x;
        __syncthreads();
        const int pos = (a.d_start_pos ? *a.d_start_pos : a.start_pos) + s;
        const float *ct = a.cos_tbl + (size_t)pos * a.half_dim, *stb = a.sin_tbl + (size_t)pos * a.half_dim;
        const int half = a.half_dim;
        if (a.rope_type) {                             /* NEOX: (d, d + half) */
            if (t < half) {
                const float x1 = buf[t], x2 = buf[t + half], c = ct[t], sn = stb[t];
                y = x1 * c - x2 * sn;
            } else if (t < 2 * half) {
                const int i = t - half;
                const float x1 = buf[i], x2 = buf[t], c = ct[i], sn = stb[i];
                y = x1 * sn + x2 * c;
            }
        } else {                                       /* pairwise: (2i, 2i + 1) */
            const int i = t >> 1, d0 = t & ~1;
            if (d0 + 1 < hd && i < half) {
                const float x0 = buf[d0], x1 = buf[d0 + 1], c = ct[i], sn = stb[i];
                y = (t & 1) ? x0 * sn + x1 * c : x0 * c - x1 * sn;
            }
        }
    }
    if (!isk) {
        row[t] = y;
        return;
    }
    if (a.write_k) row[t] = y;
    const int pos = (a.d_start_pos ? *a.d_start_pos : a.start_pos) + s;
    const int e = h * hd + t;
    vfo_kv_store((uint8_t *)a.k_cache + (size_t)pos * a.k_row_bytes, a.k_type, e, y);
    if (a.v) {
        const float vv = a.v[(size_t)s * a.v_stride + e];
        vfo_kv_store((uint8_t *)a.v_cache + (size_t)pos * a.v_row_bytes, a.v_type, e, vv);
    }
}

extern "C" int vfo_qk_norm_rope_kv_launch(cudaStream_t stream, const vfo_qkv_args *ap) {
    if (!ap) return 0;
    vfo_qkv_args a = *ap;
    const int hd = a.head_dim;
    if (a.S < 1 || a.n_heads < 1 || a.n_kv_heads < 1 || hd < 32 || hd > 256 || (hd & (hd - 1))) return 0;
    if (!a.q || !a.k || !a.k_cache || (a.v && !a.v_cache)) return 0;
    if ((!a.wq) != (!a.wk)) return 0;
    if (a.rope_type > 1 || a.rope_type < -1) return 0;
    if (a.rope_type >= 0 && (!a.cos_tbl || !a.sin_tbl || a.half_dim < 1 || 2 * a.half_dim > hd)) return 0;
    const int kv_dim = a.n_kv_heads * hd;
    const int types[2] = { a.k_type, a.v_type };
    const size_t rb[2] = { a.k_row_bytes, a.v_row_bytes };
    for (int j = 0; j < (a.v ? 2 : 1); j++) {
        if (types[j] == VFO_KV_F16) { if (rb[j] < (size_t)kv_dim * 2) return 0; }
        else if (types[j] == VFO_KV_Q8_0) { if (rb[j] < (size_t)kv_dim / 32 * 34) return 0; }
        else return 0;
    }
    if (a.q_stride <= 0) a.q_stride = a.n_heads * hd;
    if (a.k_stride <= 0) a.k_stride = kv_dim;
    if (a.v_stride <= 0) a.v_stride = kv_dim;
    dim3 grid((unsigned)(a.n_heads + a.n_kv_heads), (unsigned)a.S);
    vfo_qkv_kernel<<<grid, (unsigned)hd, 0, stream>>>(a);
    return cudaGetLastError() == cudaSuccess;
}
