/* Volta (sm_70) fused dequant + fp16 tensor-core GEMM for Q8_0 / Q4_K / Q6_K.
 * See volta_fused_gemm.h for the contract.
 *
 * Warp layout, fragment order, swizzle and epilogue follow
 * picolm_h16_gemm_volta_t (backend_gpu_kernels.cu): warps of 64 x 64 in
 * CTAs of 128 x 256 (weight rows x tokens) or 256 x 128 with 8 warps
 * (1 CTA/SM), or 128 x 128 with 4 warps (2 CTAs/SM); K steps of 32, double-buffered through
 * registers; XOR-swizzled 128-bit shared loads/stores; 2D CTA swizzle for L2
 * reuse; mma.sync.m8n8k4 with f32 accumulation. The only difference is the A
 * (weight) operand: instead of 16 fp16 bytes per thread and row from a
 * dequantised buffer, each thread loads the quantized bytes of its 8 weights
 * (and the block scales) one K step ahead, and decodes them to fp16 just
 * before the shared-memory store:
 *   Q8_0: int8 -> fp16 by the 0x6400 exponent trick, times d in fp16 (the
 *         product of an fp16 d and an int8 is exact in f32, so one fp16
 *         rounding equals quant.c's f32 product rounded to fp16);
 *   Q4_K: d1 * q - m1 in f32 (d1 * q is exact, so the fma equals quant.c's
 *         multiply-then-subtract), rounded to fp16;
 *   Q6_K: (d * sc) * q in f32 as quant.c, rounded to fp16.
 * The decoded weights therefore equal picolm_dequant_f16's bit for bit. */
#include "volta_fused_gemm.h"
#include <stdint.h>

#define VFG_BK 32

__device__ __forceinline__ void vfg_mma(float *c, uint2 a, uint2 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
        : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
#else
    (void)c; (void)a; (void)b;
#endif
}

/* XOR swizzle for 32-half (4 x uint4) rows, as h16_swiz4. */
__device__ __forceinline__ int vfg_swiz4(int r, int c) { return c ^ (((r >> 1) & 1) | ((r >> 2) & 2)); }

__device__ __forceinline__ uint32_t vfg_h2sub(uint32_t a, uint32_t b) {
    uint32_t r; asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r;
}
__device__ __forceinline__ uint32_t vfg_h2mul(uint32_t a, uint32_t b) {
    uint32_t r; asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r;
}
__device__ __forceinline__ uint32_t vfg_pack2(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *(uint32_t *)&h;
}
__device__ __forceinline__ float vfg_h2f(uint32_t bits) { return __half2float(__ushort_as_half((unsigned short)bits)); }
/* Byte i (0..3) of w as an exact float, through the 2^23 magic exponent. */
__device__ __forceinline__ float vfg_byte_f(uint32_t w, int i) {
    return __int_as_float((int)__byte_perm(w, 0x4B000000u, 0x7440u + (unsigned)i)) - 8388608.0f;
}

/* Byte i of w minus 32 (a Q6_K value), exact. */
__device__ __forceinline__ float vfg_byte_f6(uint32_t w, int i) {
    return __int_as_float((int)__byte_perm(w, 0x4B000000u, 0x7440u + (unsigned)i)) - 8388640.0f;
}

/* Bytes p[0..7] for a 2-byte aligned p (the alignment depends on the block index,
 * so it is warp-uniform whenever row_bytes is a multiple of 8). */
__device__ __forceinline__ uint2 vfg_ld8(const uint8_t *p) {
    const uintptr_t a = (uintptr_t)p;
    if ((a & 7) == 0) return __ldg((const uint2 *)p);
    if ((a & 3) == 0) return make_uint2(__ldg((const uint32_t *)p), __ldg((const uint32_t *)p + 1));
    const uint32_t lo = __ldg((const uint16_t *)p), mid = __ldg((const uint32_t *)(p + 2)),
                   hi = __ldg((const uint16_t *)(p + 6));
    return make_uint2(lo | (mid << 16), (mid >> 16) | (hi << 16));
}

/* Bytes p[0..7] for a 2-byte aligned p, from the three aligned words that
 * cover them (reads up to 4 bytes past p + 8: only where that stays inside
 * the quant block). Branch-free. */
__device__ __forceinline__ uint2 vfg_ld8_over(const uint8_t *p) {
    const uint32_t *a = (const uint32_t *)((uintptr_t)p & ~(uintptr_t)3);
    const uint32_t sh = ((uint32_t)(uintptr_t)p & 3) * 8;
    const uint32_t w0 = __ldg(a), w1 = __ldg(a + 1), w2 = __ldg(a + 2);
    return make_uint2(__funnelshift_r(w0, w1, sh), __funnelshift_r(w1, w2, sh));
}

/* Per-type loader/decoder. load(): the quantized bytes for values
 * [32 * kt + 8 * lc, +8) of one weight row; cvt(): those 8 values as fp16. */
template <int QT> struct vfg_q;

template <> struct vfg_q<8> {                  /* Q8_0: d(fp16) qs[32], 34 bytes */
    struct raw { uint2 q; uint32_t d; };
    __device__ static __forceinline__ raw zero() { raw r; r.q = make_uint2(0, 0); r.d = 0; return r; }
    __device__ static __forceinline__ raw load(const uint8_t *row, int kt, int lc) {
        const uint8_t *b = row + (size_t)kt * 34;
        raw r;
        r.d = __ldg((const uint16_t *)b);
        r.q = vfg_ld8(b + 2 + 8 * lc);
        return r;
    }
    __device__ static __forceinline__ uint4 cvt(const raw &r, int) {
        const uint32_t dd = r.d | (r.d << 16), bias = 0x64806480u;   /* 1152 = 1024 + 128 */
        const uint32_t x0 = r.q.x ^ 0x80808080u, x1 = r.q.y ^ 0x80808080u;
        uint4 o;
        o.x = vfg_h2mul(vfg_h2sub(__byte_perm(x0, 0x64646464u, 0x4140u), bias), dd);
        o.y = vfg_h2mul(vfg_h2sub(__byte_perm(x0, 0x64646464u, 0x4342u), bias), dd);
        o.z = vfg_h2mul(vfg_h2sub(__byte_perm(x1, 0x64646464u, 0x4140u), bias), dd);
        o.w = vfg_h2mul(vfg_h2sub(__byte_perm(x1, 0x64646464u, 0x4342u), bias), dd);
        return o;
    }
};

template <> struct vfg_q<12> {                 /* Q4_K: d dmin scales[12] qs[128], 144 bytes */
    struct raw { uint2 q; uint32_t dm, s0, s1, s2; };
    __device__ static __forceinline__ raw zero() { raw r; r.q = make_uint2(0, 0); r.dm = r.s0 = r.s1 = r.s2 = 0; return r; }
    __device__ static __forceinline__ raw load(const uint8_t *row, int kt, int lc) {
        const uint8_t *b = row + (size_t)(kt >> 3) * 144;
        const int j = kt & 7;
        raw r;
        const uint4 h = __ldg((const uint4 *)b);   /* d dmin scales[12] */
        r.dm = h.x; r.s0 = h.y; r.s1 = h.z; r.s2 = h.w;
        r.q = __ldg((const uint2 *)(b + 16 + 32 * (j >> 1) + 8 * lc));
        return r;
    }
    __device__ static __forceinline__ uint4 cvt(const raw &r, int kt) {
        const int j = kt & 7, jj = j & 3, sh = 8 * jj;
        int sc, mn;
        if (j < 4) {
            sc = (r.s0 >> sh) & 63; mn = (r.s1 >> sh) & 63;
        } else {
            const uint32_t b2 = (r.s2 >> sh) & 0xFF;
            sc = (int)((b2 & 0xF) | (((r.s0 >> sh) & 0xC0) >> 2));
            mn = (int)((b2 >> 4) | (((r.s1 >> sh) & 0xC0) >> 2));
        }
        const float d1 = vfg_h2f(r.dm) * (float)sc, m1 = vfg_h2f(r.dm >> 16) * (float)mn;
        uint32_t w0 = r.q.x, w1 = r.q.y;
        if (j & 1) { w0 >>= 4; w1 >>= 4; }
        w0 &= 0x0F0F0F0Fu; w1 &= 0x0F0F0F0Fu;
        uint4 o;
        o.x = vfg_pack2(fmaf(d1, vfg_byte_f(w0, 0), -m1), fmaf(d1, vfg_byte_f(w0, 1), -m1));
        o.y = vfg_pack2(fmaf(d1, vfg_byte_f(w0, 2), -m1), fmaf(d1, vfg_byte_f(w0, 3), -m1));
        o.z = vfg_pack2(fmaf(d1, vfg_byte_f(w1, 0), -m1), fmaf(d1, vfg_byte_f(w1, 1), -m1));
        o.w = vfg_pack2(fmaf(d1, vfg_byte_f(w1, 2), -m1), fmaf(d1, vfg_byte_f(w1, 3), -m1));
        return o;
    }
};

template <> struct vfg_q<14> {                 /* Q6_K: ql[128] qh[64] scales[16] d, 210 bytes */
    struct raw { uint2 ql, qh; uint32_t sd; };
    __device__ static __forceinline__ raw zero() { raw r; r.ql = r.qh = make_uint2(0, 0); r.sd = 0; return r; }
    __device__ static __forceinline__ raw load(const uint8_t *row, int kt, int lc) {
        const uint8_t *b = row + (size_t)(kt >> 3) * 210;
        const int j = kt & 7, ch = j >> 2, k = j & 3;
        raw r;
        r.ql = vfg_ld8_over(b + 64 * ch + 32 * (k & 1) + 8 * lc);   /* ends <= b + 132 */
        r.qh = vfg_ld8_over(b + 128 + 32 * ch + 8 * lc);             /* ends <= b + 196 */
        r.sd = (uint32_t)__ldg(b + 192 + 8 * ch + (lc >> 1) + 2 * k) | ((uint32_t)__ldg((const uint16_t *)(b + 208)) << 16);
        return r;
    }
    __device__ static __forceinline__ uint4 cvt(const raw &r, int kt) {
        const int k = kt & 3;
        const float ds = vfg_h2f(r.sd >> 16) * (float)(int8_t)(r.sd & 0xFF);
        uint32_t l0 = r.ql.x, l1 = r.ql.y;
        if (k >> 1) { l0 >>= 4; l1 >>= 4; }
        const uint32_t u0 = (l0 & 0x0F0F0F0Fu) | (((r.qh.x >> (2 * k)) & 0x03030303u) << 4);
        const uint32_t u1 = (l1 & 0x0F0F0F0Fu) | (((r.qh.y >> (2 * k)) & 0x03030303u) << 4);
        uint4 o;
        o.x = vfg_pack2(__fmul_rn(ds, vfg_byte_f6(u0, 0)), __fmul_rn(ds, vfg_byte_f6(u0, 1)));
        o.y = vfg_pack2(__fmul_rn(ds, vfg_byte_f6(u0, 2)), __fmul_rn(ds, vfg_byte_f6(u0, 3)));
        o.z = vfg_pack2(__fmul_rn(ds, vfg_byte_f6(u1, 0)), __fmul_rn(ds, vfg_byte_f6(u1, 1)));
        o.w = vfg_pack2(__fmul_rn(ds, vfg_byte_f6(u1, 2)), __fmul_rn(ds, vfg_byte_f6(u1, 3)));
        return o;
    }
};

/* One CTA computes a BO (weight rows) x BS (tokens) tile with BO/64 x BS/64
 * warps of 64 x 64. Each thread loads 8 values of BO/NT4 weight rows and
 * BS/NT4 activation rows per K step (NT4 = threads / 4). */
template <int QT, int BO, int BS>
__global__ void __launch_bounds__(BO * BS / 128, BO * BS == 128 * 128 ? 2 : 1)
vfg_gemm_kernel(float *__restrict__ y, const uint8_t *__restrict__ W, int row_bytes, const __half *__restrict__ X,
                const float *__restrict__ xscale, int S, int I, int O, int ys) {
    typedef vfg_q<QT> Q;
    typedef typename Q::raw raw;
    enum { NT = BO * BS / 128, WO = BO / 64, WS = BS / 64, STEP = NT / 4, NA = BO / STEP, NB = BS / STEP };
    __shared__ __align__(16) union {
        struct {
            uint4 As[2][BO][4];
            uint4 Bs[2][BS][4];
        } ab;
        float ep[16 * WS][BO + 4];
    } sm;
    const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp % WO, wn = warp / WO;

    /* 2D CTA swizzle: 8-tile O stripes rasterized along S */
    const int gm = (int)gridDim.x, gn = (int)gridDim.y;
    const int bid = (int)blockIdx.y * gm + (int)blockIdx.x;
    const int grp = 8, gsz = grp * gn, gid = bid / gsz, bm0 = gid * grp;
    const int gm_cur = (gm - bm0) < grp ? (gm - bm0) : grp;
    const int rem = bid - gid * gsz;
    const int o0 = (bm0 + (rem % gm_cur)) * BO;
    const int s0 = (rem / gm_cur) * BS;

    const int lr = tid >> 2, lc_c = tid & 3, lc = lc_c * 8;
    const int qp = (lane >> 2) & 3;
    const int r = (lane & 3) + 4 * (lane >> 4);
    const int arow = wm * 64 + 8 * (qp & 1) + r;
    const int brow = wn * 64 + 8 * (qp >> 1) + r;
    const int sc0 = vfg_swiz4(lr, lc_c);   /* depends on row bits 1..2 only: same for lr + STEP * h */

    const uint8_t *pW[NA];
    int vW[NA], vX[NB];
#pragma unroll
    for (int h = 0; h < NA; h++) {
        vW[h] = o0 + lr + h * STEP < O;
        pW[h] = W + (size_t)(vW[h] ? o0 + lr + h * STEP : 0) * row_bytes;
    }
#pragma unroll
    for (int h = 0; h < NB; h++) vX[h] = s0 + lr + h * STEP < S;
    const __half *pX = X + (size_t)(s0 + lr) * I + lc;
    const size_t stride = (size_t)STEP * I;
    const uint4 z4 = make_uint4(0, 0, 0, 0);

    raw ra[NA];
    uint4 rb[NB];
#pragma unroll
    for (int h = 0; h < NA; h++) ra[h] = vW[h] ? Q::load(pW[h], 0, lc_c) : Q::zero();
#pragma unroll
    for (int h = 0; h < NB; h++) rb[h] = vX[h] ? __ldg((const uint4 *)(pX + h * stride)) : z4;
#pragma unroll
    for (int h = 0; h < NA; h++) sm.ab.As[0][lr + h * STEP][sc0] = Q::cvt(ra[h], 0);
#pragma unroll
    for (int h = 0; h < NB; h++) sm.ab.Bs[0][lr + h * STEP][sc0] = rb[h];
    __syncthreads();

    float acc[4][4][8];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
            for (int j = 0; j < 8; j++) acc[i][n][j] = 0.0f;

    const int nk = I / VFG_BK;
    for (int kt = 0; kt < nk; kt++) {
        const int bf = kt & 1;
        const int kn = kt + 1;
        const int has_next = kn < nk;
        if (has_next) pX += VFG_BK;
#pragma unroll
        for (int c = 0; c < 4; c++) {
            uint4 a[4], b[4];
            const int ca = vfg_swiz4(arow, c), cb = vfg_swiz4(brow, c);
#pragma unroll
            for (int i = 0; i < 4; i++) a[i] = sm.ab.As[bf][arow + 16 * i][ca];
#pragma unroll
            for (int n = 0; n < 4; n++) b[n] = sm.ab.Bs[bf][brow + 16 * n][cb];
            if (has_next) {   /* spread the next step's global loads over the 4 chunks */
#pragma unroll
                for (int h = 0; h < NA; h++)
                    if (h % 4 == c && vW[h]) ra[h] = Q::load(pW[h], kn, lc_c);
#pragma unroll
                for (int h = 0; h < NB; h++)
                    if (h % 4 == c) rb[h] = vX[h] ? __ldg((const uint4 *)(pX + h * stride)) : z4;
            }
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int n = 0; n < 4; n++) {
                    const int nn = (i & 1) ? (3 - n) : n;
                    vfg_mma(acc[i][nn], make_uint2(a[i].x, a[i].y), make_uint2(b[nn].x, b[nn].y));
                }
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int n = 0; n < 4; n++) {
                    const int nn = (i & 1) ? (3 - n) : n;
                    vfg_mma(acc[i][nn], make_uint2(a[i].z, a[i].w), make_uint2(b[nn].z, b[nn].w));
                }
        }
        if (has_next) {
#pragma unroll
            for (int h = 0; h < NA; h++) sm.ab.As[bf ^ 1][lr + h * STEP][sc0] = Q::cvt(ra[h], kn);
#pragma unroll
            for (int h = 0; h < NB; h++) sm.ab.Bs[bf ^ 1][lr + h * STEP][sc0] = rb[h];
        }
        __syncthreads();
    }

    /* Coalesced float4 smem epilogue: 4 passes of 16 * WS token rows x BO outputs */
    int drow[2], dcol[4];
    for (int u = 0; u < 2; u++) drow[u] = 8 * (qp & 1) + (lane & 1) + 2 * u + 4 * (lane >> 4);
    for (int u = 0; u < 4; u++) dcol[u] = 8 * (qp >> 1) + (u & 1) + 2 * ((lane >> 1) & 1) + 4 * (u >> 1);
    const int ep_col4 = tid % (BO / 4);
    const int ep_row0 = tid / (BO / 4);
    enum { EP_RSTEP = NT / (BO / 4) };
    const int vec_ok = (o0 + BO <= O) && ((ys & 3) == 0) && (((uintptr_t)y & 15) == 0);
#pragma unroll
    for (int n = 0; n < 4; n++) {
        if (n > 0) __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const int ol = wm * 64 + 16 * i + drow[(j >> 1) & 1];
                const int sl = wn * 16 + dcol[(j & 1) | ((j >> 2) << 1)];
                sm.ep[sl][ol] = acc[i][n][j];
            }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 16 * WS / EP_RSTEP; k++) {
            const int sl = ep_row0 + EP_RSTEP * k;
            const int s = s0 + (sl >> 4) * 64 + 16 * n + (sl & 15);
            if (s < S) {
                const float sc = xscale[s];
                float4 v = *(const float4 *)&sm.ep[sl][ep_col4 * 4];
                v.x *= sc; v.y *= sc; v.z *= sc; v.w *= sc;
                const int o = o0 + ep_col4 * 4;
                if (vec_ok) {
                    *(float4 *)(y + (size_t)s * ys + o) = v;
                } else {
                    if (o + 0 < O) y[(size_t)s * ys + o + 0] = v.x;
                    if (o + 1 < O) y[(size_t)s * ys + o + 1] = v.y;
                    if (o + 2 < O) y[(size_t)s * ys + o + 2] = v.z;
                    if (o + 3 < O) y[(size_t)s * ys + o + 3] = v.w;
                }
            }
        }
    }
}

template <int QT, int BO, int BS>
static void vfg_launch_tile(cudaStream_t stream, float *y, const uint8_t *W, int row_bytes, const __half *X,
                            const float *xscale, int S, int I, int O, int ys) {
    static int carve_set;
    if (!carve_set) {
        carve_set = 1;
        (void)cudaFuncSetAttribute((const void *)vfg_gemm_kernel<QT, BO, BS>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    }
    dim3 grid((unsigned)((O + BO - 1) / BO), (unsigned)((S + BS - 1) / BS));
    vfg_gemm_kernel<QT, BO, BS><<<grid, BO * BS / 128, 0, stream>>>(y, W, row_bytes, X, xscale, S, I, O, ys);
}

/* Tile choice: 128 weight rows x 256 tokens decodes each weight once per 256
 * tokens (half the decode work of 256 x 128) and is used once there are at
 * least 80 such CTAs; otherwise 256 x 128 (>= 80 CTAs) or 128 x 128. */
template <int QT>
static void vfg_launch_t(cudaStream_t stream, float *y, const uint8_t *W, int row_bytes, const __half *X,
                         const float *xscale, int S, int I, int O, int ys) {
    const size_t nwide = (size_t)((O + 127) / 128) * (size_t)((S + 255) / 256);
    const size_t n256 = (size_t)((O + 255) / 256) * (size_t)((S + 127) / 128);
    if (S > 128 && nwide >= 80) vfg_launch_tile<QT, 128, 256>(stream, y, W, row_bytes, X, xscale, S, I, O, ys);
    else if (n256 >= 80) vfg_launch_tile<QT, 256, 128>(stream, y, W, row_bytes, X, xscale, S, I, O, ys);
    else vfg_launch_tile<QT, 128, 128>(stream, y, W, row_bytes, X, xscale, S, I, O, ys);
}

extern "C" int vfg_supported(int qtype) { return qtype == 8 || qtype == 12 || qtype == 14; }

extern "C" int vfg_gemm_launch(cudaStream_t stream, float *y, const void *W, int qtype, int row_bytes,
                               const __half *X, const float *xscale, int S, int I, int O, int ys) {
    if (!y || !W || !X || !xscale || S <= 0 || I <= 0 || O <= 0) return 0;
    const int ld = ys > 0 ? ys : O;
    if (ld < O || ((uintptr_t)X & 15) || (I & 7)) return 0;
    const uintptr_t wa = (uintptr_t)W;
    const uint8_t *w8 = (const uint8_t *)W;
    switch (qtype) {
    case 8:
        if (I % 32 || row_bytes != I / 32 * 34 || (wa & 1)) return 0;
        vfg_launch_t<8>(stream, y, w8, row_bytes, X, xscale, S, I, O, ld);
        return 1;
    case 12:
        if (I % 256 || row_bytes != I / 256 * 144 || (wa & 15)) return 0;
        vfg_launch_t<12>(stream, y, w8, row_bytes, X, xscale, S, I, O, ld);
        return 1;
    case 14:
        if (I % 256 || row_bytes != I / 256 * 210 || (wa & 1)) return 0;
        vfg_launch_t<14>(stream, y, w8, row_bytes, X, xscale, S, I, O, ld);
        return 1;
    }
    return 0;
}

/* One block per row; same algorithm as picolm_f32_to_f16_rows. */
__global__ void __launch_bounds__(256)
vfg_f32_to_f16_rows(__half *__restrict__ dst, float *__restrict__ xscale, const float *__restrict__ x,
                    int S, int I, int x_stride) {
    __shared__ float red[8];
    const int s = (int)blockIdx.x, tid = (int)threadIdx.x;
    if (s >= S) return;
    const float *xr = x + (size_t)s * (x_stride > 0 ? x_stride : I);
    __half *dr = dst + (size_t)s * I;
    const int vec8 = (((uintptr_t)xr & 15) == 0) && (((uintptr_t)dr & 15) == 0) && ((I & 7) == 0);
    float m = 0.0f;
    for (int pass = 0; pass < 2; pass++) {
        float inv = 1.0f;
        if (pass == 1) {
            for (int k = 16; k > 0; k >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, k));
            if ((tid & 31) == 0) red[tid >> 5] = m;
            __syncthreads();
            m = red[0];
            for (int k = 1; k < 8; k++) m = fmaxf(m, red[k]);
            float sc = 1.0f;
            if (m > 16384.0f && isfinite(m)) sc = exp2f(ceilf(log2f(m / 16384.0f)));   /* power of two */
            if (tid == 0) xscale[s] = sc;
            if (sc == 1.0f) return;
            inv = 1.0f / sc;
        }
        if (vec8) {
            const float4 *x4 = (const float4 *)xr;
            uint4 *d4 = (uint4 *)dr;
            for (int i = tid; i < (I >> 3); i += 256) {
                float4 a = __ldg(x4 + 2 * i), b = __ldg(x4 + 2 * i + 1);
                if (pass == 0)
                    m = fmaxf(m, fmaxf(fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))),
                                       fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w)))));
                d4[i] = make_uint4(vfg_pack2(a.x * inv, a.y * inv), vfg_pack2(a.z * inv, a.w * inv),
                                   vfg_pack2(b.x * inv, b.y * inv), vfg_pack2(b.z * inv, b.w * inv));
            }
        } else {
            for (int i = tid; i < I; i += 256) {
                const float v = xr[i];
                if (pass == 0) m = fmaxf(m, fabsf(v));
                dr[i] = __float2half(v * inv);
            }
        }
    }
}

extern "C" int vfg_f32_to_f16_launch(cudaStream_t stream, __half *dst, float *xscale, const float *x,
                                     int S, int I, int x_stride) {
    if (!dst || !xscale || !x || S <= 0 || I <= 0) return 0;
    vfg_f32_to_f16_rows<<<(unsigned)S, 256, 0, stream>>>(dst, xscale, x, S, I, x_stride);
    return 1;
}
