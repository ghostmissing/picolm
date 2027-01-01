/* gqa_attn_universal.cu: standalone Volta tensor-core GQA attention
 * (prompt and decode), see gqa_attn_universal.h for the interface.
 *
 * Design (starts from picolm_gpu_attention_prefill_gqa_kernel):
 *
 *  - A thread block is one KV head x QT queries. Its R = 16 * RW rows are
 *    the (query, head) pairs in query-major order, row = qi * G + g, so any
 *    G from 1 to R fits: QT = R / G queries, and the R - QT * G rows left
 *    over are padding (at most 8% of the rows for G = 13 and R = 128; none
 *    for G in {1, 2, 4, 8, 16}). Each K/V tile is loaded and converted once
 *    for all G heads that read it.
 *  - Warps are laid out as RW row groups x KS key slices x DS head_dim
 *    parts. The prompt variant has KS = 1 (8 row groups of 16 rows); the
 *    decode variant (at most 16 rows) has RW = 1 and splits every tile's
 *    keys over KS warps, each with its own online-softmax state.
 *  - DS > 1 (head_dim 512 prompt; the decode variants from head_dim 128):
 *    DS warps share each 16 rows x key slice. Each computes its part of the
 *    Q.K dot products, the parts are summed through shared memory in the
 *    same order by all DS warps, all run the same softmax, and each
 *    accumulates its part of the output columns. That keeps the output
 *    accumulator (16 rows x head_dim / DS) within the registers.
 *  - Split-KV: grid.z cuts every block's key range into n_split pieces; each
 *    piece (and each decode key slice) writes an unnormalised partial output
 *    with its row max and sum to the workspace, and gqa_uni_combine merges
 *    them. Used when the grid alone would not fill the GPU (decode, short
 *    batches at depth, few KV heads).
 *  - mma.sync.m8n8k4 (fp16 in, f32 accumulate), the same fragment layout as
 *    the engine's kernels. Q, K, V and P are fp16; scores, softmax and the
 *    output accumulate in f32. Softmax is base 2 with log2(e) folded into
 *    the scale. V is stored transposed as half2 key pairs.
 *  - When the raw next-tile K/V fits in 64 registers per thread it is loaded
 *    while the current tile computes (prompt variants, decode head_dim <=
 *    128); otherwise each tile is loaded at its start and the several
 *    resident blocks per SM hide the latency.
 *  - Q8_0 decode has its own kernel (gqa_uni_q8dec_kernel, see there): raw
 *    blocks in shared memory, dequantised straight into the mma operands.
 */
#include "gqa_attn_universal.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int cmax(int a, int b) { return a > b ? a : b; }

template <int D, int RW, int KS, int DS_, int TK>
struct uni_cfg {
    static constexpr int DS = DS_;                     /* warps per 16 rows x key slice */
    static constexpr int W = RW * KS * DS;             /* warps per block */
    static constexpr int T = 32 * W;                   /* threads per block */
    static constexpr int R = 16 * RW;                  /* (query, head) rows per block */
    static constexpr int TKB = KS * TK;                /* keys per block tile */
    static constexpr int DD = D / DS;                  /* head_dim columns per warp */
    static constexpr int LDQ = D + 4;                  /* rows 2 banks apart */
    static constexpr int LDV = TKB + 4;
    static constexpr bool SHARE = D >= 256;            /* K and V^T share one buffer */
    static constexpr int KVH = SHARE ? cmax(TKB * LDQ, D * LDV) : TKB * LDQ + D * LDV;
    static constexpr int CH = D / 8;                   /* 8-value chunks per row */
    static constexpr int NP = TKB / 2;                 /* key pairs per tile */
    static constexpr int NKU = TKB * CH / T;           /* K chunks per thread */
    static constexpr int NVU = NP * CH / T;            /* V chunk pairs per thread */
    static constexpr bool PREFETCH = NKU + 2 * NVU <= 16;
    static constexpr int NS = TK / 16 * 8;             /* score floats per thread */
    static constexpr size_t SMEM = (size_t)(R * LDQ + KVH + R * LDV) * 2;
};

__device__ __forceinline__ void uni_mma(float *c, uint2 a, uint2 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
        : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
#endif
}

/* 8 consecutive values (d % 8 == 0) of one KV row, raw: loaded early and
 * converted to 8 halves when stored. */
template <int KVT> struct uni_raw;
template <> struct uni_raw<0> {
    uint4 v;
    __device__ __forceinline__ void load(const uint8_t *row, int d, bool ok) {
        v = ok ? *(const uint4 *)(row + 2 * d) : make_uint4(0, 0, 0, 0);
    }
    __device__ __forceinline__ uint4 halves() const { return v; }
};
template <> struct uni_raw<1> {
    uint32_t q0, q1; uint16_t s;
    __device__ __forceinline__ void load(const uint8_t *row, int d, bool ok) {
        if (!ok) { q0 = q1 = 0; s = 0; return; }
        /* Rows are 4-byte aligned (checked at launch); a block starts at
         * 34 b, so its scale and values sit at a 2-byte offset every other
         * block: load aligned words and shift. */
        const int off = (d >> 5) * 34, qo = off + 2 + (d & 31), sh = (qo & 2) * 8;
        const uint32_t *w = (const uint32_t *)(row + (qo & ~3));
        const uint32_t w0 = w[0], w1 = w[1], w2 = sh ? w[2] : 0u;
        q0 = sh ? __funnelshift_r(w0, w1, 16) : w0;
        q1 = sh ? __funnelshift_r(w1, w2, 16) : w1;
        s = (uint16_t)(*(const uint32_t *)(row + (off & ~3)) >> ((off & 2) * 8));
    }
    /* int8 -> half exactly: the byte (sign flipped) under exponent 0x64 is
     * 1024 + q + 128; subtract 1152, multiply by the scale (one rounding,
     * the same as rounding the f32 product). */
    static __device__ __forceinline__ uint32_t pair(uint32_t w, uint32_t sel, __half2 s2) {
        const uint32_t x = __byte_perm(w ^ 0x80808080u, 0x64646464u, sel);
        __half2 h = __hsub2(*(const __half2 *)&x, __float2half2_rn(1152.0f));
        h = __hmul2(h, s2);
        return *(const uint32_t *)&h;
    }
    __device__ __forceinline__ uint4 halves() const {
        const __half2 s2 = __half2half2(__ushort_as_half(s));
        return make_uint4(pair(q0, 0x4140, s2), pair(q0, 0x4342, s2), pair(q1, 0x4140, s2), pair(q1, 0x4342, s2));
    }
};

struct uni_args {
    const float *q; float *out;
    const uint8_t *k, *v;
    size_t k_pos, v_pos, k_head, v_head;
    int start_pos, n_tokens, n_heads, G, causal, n_swa;
    float score_mul;      /* scale * log2 e, or scale / softcap with softcap */
    float cap_l2;         /* softcap * log2 e, 0 = no softcap */
    int n_split;
    float *part_o;        /* NULL: write out directly */
    float2 *part_ml;
};

template <int KVT, int D, int RW, int KS, int DS_, int TK, int MINB>
__global__ void __launch_bounds__(uni_cfg<D, RW, KS, DS_, TK>::T, MINB)
gqa_uni_kernel(const uni_args a)
{
    typedef uni_cfg<D, RW, KS, DS_, TK> C;
    constexpr int DS = C::DS, T = C::T, R = C::R, TKB = C::TKB, DD = C::DD;
    constexpr int LDQ = C::LDQ, LDV = C::LDV, CH = C::CH, NP = C::NP;
    constexpr int NKU = C::NKU, NVU = C::NVU;
    constexpr bool SHARE = C::SHARE, PREFETCH = C::PREFETCH;
    static_assert(NKU * T == TKB * CH && NVU * T == NP * CH, "load mapping");
    static_assert(DS == 1 || (size_t)C::W * C::NS * 32 * 4 <= (size_t)(SHARE ? C::KVH : TKB * LDQ) * 2,
                  "score exchange buffer");

    extern __shared__ __align__(16) unsigned char uni_smem[];
    __half (*q_sh)[LDQ] = (__half (*)[LDQ])uni_smem;
    __half (*k_sh)[LDQ] = q_sh + R;
    __half (*vt_sh)[LDV] = (__half (*)[LDV])(SHARE ? (__half *)k_sh : (__half *)(k_sh + TKB));
    __half (*p_sh)[LDV] = (__half (*)[LDV])((__half *)uni_smem + R * LDQ + C::KVH);
    float *x_sh = (float *)k_sh;   /* DS > 1: partial scores, [warp][NS][32], over the dead K tile */

    const int G = a.G, QT = R / G;
    const int kv_h = blockIdx.x, q0 = blockIdx.y * QT, z = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int ds = warp % DS, ks = (warp / DS) % KS, rw = warp / (DS * KS);
    const int nq = min(QT, a.n_tokens - q0), nrows = nq * G;

    const int qp = (lane >> 2) & 3;
    const int r = (lane & 3) + 4 * (lane >> 4);
    const int arow = 8 * (qp & 1) + r;
    int drow[2];
#pragma unroll
    for (int u = 0; u < 2; u++) drow[u] = 8 * (qp & 1) + (lane & 1) + 2 * u + 4 * (lane >> 4);
    int dcol[4];
#pragma unroll
    for (int u = 0; u < 4; u++) dcol[u] = 8 * (qp >> 1) + (u & 1) + 2 * ((lane >> 1) & 1) + 4 * (u >> 1);
#define UNI_COL(j) dcol[((j) & 1) | ((j) >> 2) << 1]

    /* Q rows, query-major: row = qi * G + g reads q[q0 + qi][kv_h * G + g]. */
    for (int i = tid; i < R * D / 4; i += T) {
        const int row = i / (D / 4), d = 4 * (i % (D / 4));
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (row < nrows) {
            const int qi = row / G, g = row - qi * G;
            v = *(const float4 *)(a.q + ((size_t)(q0 + qi) * a.n_heads + kv_h * G + g) * D + d);
        }
        __half2 h0 = __floats2half2_rn(v.x, v.y), h1 = __floats2half2_rn(v.z, v.w);
        *(uint2 *)&q_sh[row][d] = make_uint2(*(uint32_t *)&h0, *(uint32_t *)&h1);
    }

    /* This block's key range, then this split's share of it (whole tiles). */
    const int total = a.start_pos + a.n_tokens;
    const int pos_first = a.start_pos + q0, pos_last = a.start_pos + q0 + nq - 1;
    const int hi = a.causal ? pos_last + 1 : total;
    const int lo = (a.causal && a.n_swa > 0) ? max(0, pos_first - a.n_swa + 1) / TKB * TKB : 0;
    const int ntiles = (hi - lo + TKB - 1) / TKB, per = (ntiles + a.n_split - 1) / a.n_split;
    const int s_lo = lo + z * per * TKB, s_hi = min(hi, s_lo + per * TKB);

    /* Rows of this warp and of this thread's two accumulator rows. */
    const int wr0 = 16 * rw;
    const bool wvalid = wr0 < nrows;
    const int wq_first = pos_first + wr0 / G;
    const int wq_last = pos_first + min(wr0 + 15, nrows - 1) / G;
    int qpos[2];
#pragma unroll
    for (int u = 0; u < 2; u++) {
        const int row = wr0 + drow[u];
        qpos[u] = row < nrows ? pos_first + row / G : -0x40000000;
    }

    float o[DD / 16][8], m[2], l[2];
#pragma unroll
    for (int n = 0; n < DD / 16; n++)
#pragma unroll
        for (int j = 0; j < 8; j++) o[n][j] = 0.0f;
    m[0] = m[1] = -INFINITY; l[0] = l[1] = 0.0f;

    const uint8_t *kb = a.k + (size_t)kv_h * a.k_head, *vb = a.v + (size_t)kv_h * a.v_head;
    /* PREFETCH: the whole next tile in registers. Otherwise copy_k / copy_v
     * move a tile in waves of 4 chunks, so the raw values never exceed 16
     * registers (the head_dim 256/512 decode variants). */
    constexpr int RK = PREFETCH ? NKU : 4, RV = PREFETCH ? NVU : 2;
    static_assert(PREFETCH || (NKU % 4 == 0 && NVU % 2 == 0), "copy waves");
    uni_raw<KVT> kr[RK], vr[RV][2];
    auto load_k = [&](int t0, int w) {
#pragma unroll
        for (int j = 0; j < RK; j++) {
            const int u = tid + T * (j + w), t = u / CH, c = u % CH;
            kr[j].load(kb + (size_t)(t0 + t) * a.k_pos, 8 * c, t0 + t < s_hi);
        }
    };
    auto load_v = [&](int t0, int w) {
#pragma unroll
        for (int j = 0; j < RV; j++) {
            const int u = tid + T * (j + w), t = 2 * (u % NP), c = u / NP;
            vr[j][0].load(vb + (size_t)(t0 + t) * a.v_pos, 8 * c, t0 + t < s_hi);
            vr[j][1].load(vb + (size_t)(t0 + t + 1) * a.v_pos, 8 * c, t0 + t + 1 < s_hi);
        }
    };
    auto store_k = [&](int w) {
#pragma unroll
        for (int j = 0; j < RK; j++) {
            const int u = tid + T * (j + w), t = u / CH, c = u % CH;
            const uint4 h = kr[j].halves();
            *(uint2 *)&k_sh[t][8 * c] = make_uint2(h.x, h.y);
            *(uint2 *)&k_sh[t][8 * c + 4] = make_uint2(h.z, h.w);
        }
    };
    auto store_v = [&](int w) {
#pragma unroll
        for (int j = 0; j < RV; j++) {
            const int u = tid + T * (j + w), vp = u % NP, c = u / NP;
            const uint4 x = vr[j][0].halves(), y = vr[j][1].halves();
            const __half *hx = (const __half *)&x, *hy = (const __half *)&y;
#pragma unroll
            for (int e = 0; e < 8; e++)
                *(__half2 *)&vt_sh[8 * c + e][2 * vp] = __halves2half2(hx[e], hy[e]);
        }
    };

    auto copy_k = [&](int t0) {
#pragma unroll 1
        for (int w = 0; w < NKU; w += RK) { load_k(t0, w); store_k(w); }
    };
    auto copy_v = [&](int t0) {
#pragma unroll 1
        for (int w = 0; w < NVU; w += RV) { load_v(t0, w); store_v(w); }
    };

    if (PREFETCH && s_lo < s_hi) { load_k(s_lo, 0); load_v(s_lo, 0); }
    for (int t0 = s_lo; t0 < s_hi; t0 += TKB) {
        const bool next = t0 + TKB < s_hi;
        const int ss = t0 + ks * TK;   /* this warp's key slice */
        const bool act = wvalid && ss < s_hi && (!a.causal || ss <= wq_last)
                         && !(a.causal && a.n_swa > 0 && ss + TK - 1 < wq_first - a.n_swa + 1);
        __syncthreads();               /* the last tile's shared reads are done */
        if (PREFETCH) { store_k(0); if (!SHARE) store_v(0); }
        else { copy_k(t0); if (!SHARE) copy_v(t0); }
        __syncthreads();
        if (PREFETCH && next) { load_k(t0 + TKB, 0); if (!SHARE) load_v(t0 + TKB, 0); }

        float s[TK / 16][8];
        if (act) {
#pragma unroll
            for (int n = 0; n < TK / 16; n++)
#pragma unroll
                for (int j = 0; j < 8; j++) s[n][j] = 0.0f;
#pragma unroll 8
            for (int k = 0; k < DD; k += 4) {
                const uint2 qa = *(const uint2 *)&q_sh[wr0 + arow][ds * DD + k];
#pragma unroll
                for (int n = 0; n < TK / 16; n++)
                    uni_mma(s[n], qa, *(const uint2 *)&k_sh[ks * TK + 16 * n + 8 * (qp >> 1) + r][ds * DD + k]);
            }
        }
        if (DS > 1) {                  /* sum the head_dim parts, in the same order in every part's warp */
            __syncthreads();           /* every warp is done with k_sh */
            if (act)
#pragma unroll
                for (int i = 0; i < C::NS; i++) x_sh[(warp * C::NS + i) * 32 + lane] = s[i / 8][i % 8];
            __syncthreads();
            if (act) {
                const int w0 = warp - ds;
#pragma unroll
                for (int i = 0; i < C::NS; i++) {
                    float t = x_sh[(w0 * C::NS + i) * 32 + lane];
#pragma unroll
                    for (int e = 1; e < DS; e++) t += x_sh[((w0 + e) * C::NS + i) * 32 + lane];
                    s[i / 8][i % 8] = t;
                }
            }
        }
        if (act) {
            float mt[2] = {-INFINITY, -INFINITY};
            if (a.cap_l2 > 0.0f) {
#pragma unroll
                for (int n = 0; n < TK / 16; n++)
#pragma unroll
                    for (int j = 0; j < 8; j++) s[n][j] = a.cap_l2 * tanhf(s[n][j] * a.score_mul);
            } else {
#pragma unroll
                for (int n = 0; n < TK / 16; n++)
#pragma unroll
                    for (int j = 0; j < 8; j++) s[n][j] *= a.score_mul;
            }
            /* Whole slice visible to every row of the warp: no per-key mask. */
            const bool full = ss + TK <= s_hi && (!a.causal || (ss + TK - 1 <= wq_first
                              && (a.n_swa <= 0 || ss >= wq_last - a.n_swa + 1)));
            if (full) {
#pragma unroll
                for (int n = 0; n < TK / 16; n++)
#pragma unroll
                    for (int j = 0; j < 8; j++) mt[(j >> 1) & 1] = fmaxf(mt[(j >> 1) & 1], s[n][j]);
            } else {
                int kmin[2], kmax[2];   /* visible keys of each row: kmin <= key <= kmax */
#pragma unroll
                for (int u = 0; u < 2; u++) {
                    kmax[u] = a.causal ? min(qpos[u], s_hi - 1) : s_hi - 1;
                    kmin[u] = a.causal && a.n_swa > 0 ? qpos[u] - a.n_swa + 1 : 0;
                }
#pragma unroll
                for (int n = 0; n < TK / 16; n++)
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        const int u = (j >> 1) & 1, key = ss + 16 * n + UNI_COL(j);
                        if (key > kmax[u] || key < kmin[u]) s[n][j] = -INFINITY;
                        mt[u] = fmaxf(mt[u], s[n][j]);
                    }
            }
            float alpha[2], mn[2], ls[2] = {0.0f, 0.0f};
#pragma unroll
            for (int u = 0; u < 2; u++) {
                mt[u] = fmaxf(mt[u], __shfl_xor_sync(0xFFFFFFFFu, mt[u], 2));
                mt[u] = fmaxf(mt[u], __shfl_xor_sync(0xFFFFFFFFu, mt[u], 8));
                mn[u] = fmaxf(m[u], mt[u]);
                alpha[u] = mn[u] == -INFINITY ? 0.0f : exp2f(m[u] - mn[u]);
                m[u] = mn[u];
            }
#pragma unroll
            for (int n = 0; n < TK / 16; n++)
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const int u = (j >> 1) & 1;
                    const float p = mn[u] == -INFINITY ? 0.0f : exp2f(s[n][j] - mn[u]);
                    ls[u] += p;
                    if (ds == 0) p_sh[wr0 + drow[u]][ks * TK + 16 * n + UNI_COL(j)] = __float2half(p);
                }
#pragma unroll
            for (int u = 0; u < 2; u++) {
                ls[u] += __shfl_xor_sync(0xFFFFFFFFu, ls[u], 2);
                ls[u] += __shfl_xor_sync(0xFFFFFFFFu, ls[u], 8);
                l[u] = l[u] * alpha[u] + ls[u];
            }
#pragma unroll
            for (int n = 0; n < DD / 16; n++)
#pragma unroll
                for (int j = 0; j < 8; j++) o[n][j] *= alpha[(j >> 1) & 1];
        }
        if (SHARE) {                   /* V^T goes where K was, once every warp is done with K */
            __syncthreads();
            if (PREFETCH) store_v(0); else copy_v(t0);
            __syncthreads();
            if (PREFETCH && next) load_v(t0 + TKB, 0);
        } else if (DS > 1) {
            __syncthreads();           /* p_sh of part 0 is complete */
        }
        if (!act) continue;
        __syncwarp();
#pragma unroll
        for (int k = 0; k < TK; k += 4) {
            const uint2 pa = *(const uint2 *)&p_sh[wr0 + arow][ks * TK + k];
#pragma unroll
            for (int n = 0; n < DD / 16; n++)
                uni_mma(o[n], pa, *(const uint2 *)&vt_sh[ds * DD + 16 * n + 8 * (qp >> 1) + r][ks * TK + k]);
        }
        __syncwarp();
    }

    /* Rows out: final (normalised) or this split's partial. */
    const int slot = z * KS + ks;
#pragma unroll
    for (int u = 0; u < 2; u++) {
        const int row = wr0 + drow[u];
        if (row >= nrows) continue;
        const int qi = row / G, g = row - qi * G, q = q0 + qi, h = kv_h * G + g;
        float *dst;
        float mul;
        if (a.part_o) {
            const size_t idx = ((size_t)slot * a.n_tokens + q) * a.n_heads + h;
            dst = a.part_o + idx * D;
            mul = 1.0f;
            if (ds == 0 && (lane & 0xA) == 0) a.part_ml[idx] = make_float2(m[u], l[u]);
        } else {
            dst = a.out + ((size_t)q * a.n_heads + h) * D;
            mul = l[u] > 0.0f ? 1.0f / l[u] : 0.0f;
        }
#pragma unroll
        for (int n = 0; n < DD / 16; n++)
#pragma unroll
            for (int j = 0; j < 8; j++)
                if (((j >> 1) & 1) == u) dst[ds * DD + 16 * n + UNI_COL(j)] = o[n][j] * mul;
    }
#undef UNI_COL
}

/* ---- Q8_0 decode: raw blocks in shared memory, converted in the mma fragments ----
 *
 * The generic kernel above turns every Q8_0 chunk into halves on its way to
 * shared memory (and V into a transposed half layout), in small waves when
 * the raw tile does not fit its prefetch registers. At one query row that
 * conversion and its latency dominate: Q8_0 decode ran at a third of the F16
 * bandwidth. This variant, used for Q8_0 decode plans (at most 16 rows):
 *
 *  - copies each K and V tile as raw 34-byte blocks, one coalesced 32-bit
 *    word per thread and step, with the whole next tile held in registers
 *    while the current one computes (5 to 9 words per thread and tensor);
 *  - never converts a tile in shared memory: each mma operand is built from
 *    the raw bytes when it is loaded (4 int8 -> 4 halves exactly, times the
 *    block scale: the same single rounding as the generic path). Q.K^T reads
 *    4 consecutive values of one key (the B operand, column-major as above);
 *    P.V uses the row-major B operand (mma .row.row), which also holds 4
 *    consecutive values of one key, so V needs no transpose either;
 *  - splits head_dim over the DS warps of the block: every warp computes the
 *    Q.K^T part of its columns for all TK keys, the parts are summed through
 *    shared memory in a fixed order, every warp then runs the same softmax
 *    and accumulates its own output columns (16 x D / DS accumulators per
 *    warp instead of 16 x D). One P copy per warp, so P needs no block barrier.
 *
 * Raw rows sit at a pitch of PW words, PW = 5 (mod 8): the Q.K^T operand
 * loads (16 keys, one word column) and the P.V loads (4 keys x 4 word
 * columns) then hit distinct banks. */
template <int D, int TK, int DS>
struct q8d_cfg {
    static constexpr int T = 32 * DS;
    static constexpr int DD = D / DS;                     /* head_dim columns per warp */
    static constexpr int LDQ = D + 4;
    static constexpr int RBW = D / 32 * 34 / 4;           /* words per raw row */
    static constexpr int PW = RBW + (13 - RBW % 8) % 8;   /* row pitch in words, 5 mod 8 */
    static constexpr int NW = TK * RBW;                   /* raw words per tile and tensor */
    static constexpr int NWT = (NW + T - 1) / T;          /* of them per thread */
    static constexpr int LDP = TK + 4;
    static constexpr int NS = TK / 16 * 8;                /* score floats per thread */
    static constexpr size_t SMEM = (size_t)16 * LDQ * 2 + (size_t)2 * TK * PW * 4
                                   + (size_t)DS * 16 * LDP * 2 + (DS > 1 ? (size_t)DS * NS * 32 * 4 : 0);
};

__device__ __forceinline__ void uni_mma_rr(float *c, uint2 a, uint2 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
        : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
#endif
}

/* Scale of block b of a raw Q8_0 row (word-aligned row start). */
__device__ __forceinline__ __half2 q8d_scale(const uint32_t *row, int b) {
    const int off = 34 * b;
    const uint16_t s = (uint16_t)(row[off >> 2] >> ((off & 2) * 8));
    return __half2half2(__ushort_as_half(s));
}

/* 4 int8 at byte offset off (even) of a raw row, as 4 halves times s2. */
__device__ __forceinline__ uint2 q8d_frag(const uint32_t *row, int off, __half2 s2) {
    const uint32_t w0 = row[off >> 2];
    const uint32_t x = (off & 2) ? __byte_perm(w0, row[(off >> 2) + 1], 0x5432) : w0;
    return make_uint2(uni_raw<1>::pair(x, 0x4140, s2), uni_raw<1>::pair(x, 0x4342, s2));
}

template <int D, int TK, int DS, int MINB>
__global__ void __launch_bounds__(32 * DS, MINB)
gqa_uni_q8dec_kernel(const uni_args a)
{
    typedef q8d_cfg<D, TK, DS> C;
    constexpr int T = C::T, DD = C::DD, LDQ = C::LDQ, RBW = C::RBW, PW = C::PW;
    constexpr int NW = C::NW, NWT = C::NWT, LDP = C::LDP, NS = C::NS;
    static_assert(DD % 32 == 0 && TK % 16 == 0 && D % 64 == 0, "q8 decode shape");

    extern __shared__ __align__(16) unsigned char uni_smem[];
    __half (*q_sh)[LDQ] = (__half (*)[LDQ])uni_smem;
    uint32_t *kr_sh = (uint32_t *)(uni_smem + (size_t)16 * LDQ * 2);   /* [TK][PW] raw K */
    uint32_t *vr_sh = kr_sh + TK * PW;                                  /* [TK][PW] raw V */
    __half *p_all = (__half *)(vr_sh + TK * PW);                        /* [DS][16][LDP] */
    float *x_sh = (float *)(p_all + DS * 16 * LDP);                     /* [DS][NS][32] */

    const int G = a.G, QT = 16 / G;
    const int kv_h = blockIdx.x, q0 = blockIdx.y * QT, z = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, ds = tid >> 5;
    const int nq = min(QT, a.n_tokens - q0), nrows = nq * G;
    __half (*p_sh)[LDP] = (__half (*)[LDP])(p_all + ds * 16 * LDP);

    const int qp = (lane >> 2) & 3;
    const int r = (lane & 3) + 4 * (lane >> 4);
    const int arow = 8 * (qp & 1) + r;
    int drow[2];
#pragma unroll
    for (int u = 0; u < 2; u++) drow[u] = 8 * (qp & 1) + (lane & 1) + 2 * u + 4 * (lane >> 4);
    int dcol[4];
#pragma unroll
    for (int u = 0; u < 4; u++) dcol[u] = 8 * (qp >> 1) + (u & 1) + 2 * ((lane >> 1) & 1) + 4 * (u >> 1);
#define UNI_COL(j) dcol[((j) & 1) | ((j) >> 2) << 1]

    for (int i = tid; i < 16 * D / 4; i += T) {
        const int row = i / (D / 4), d = 4 * (i % (D / 4));
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (row < nrows) {
            const int qi = row / G, g = row - qi * G;
            v = *(const float4 *)(a.q + ((size_t)(q0 + qi) * a.n_heads + kv_h * G + g) * D + d);
        }
        __half2 h0 = __floats2half2_rn(v.x, v.y), h1 = __floats2half2_rn(v.z, v.w);
        *(uint2 *)&q_sh[row][d] = make_uint2(*(uint32_t *)&h0, *(uint32_t *)&h1);
    }

    const int total = a.start_pos + a.n_tokens;
    const int pos_first = a.start_pos + q0, pos_last = a.start_pos + q0 + nq - 1;
    const int hi = a.causal ? pos_last + 1 : total;
    const int lo = (a.causal && a.n_swa > 0) ? max(0, pos_first - a.n_swa + 1) / TK * TK : 0;
    const int ntiles = (hi - lo + TK - 1) / TK, per = (ntiles + a.n_split - 1) / a.n_split;
    const int s_lo = lo + z * per * TK, s_hi = min(hi, s_lo + per * TK);
    const int wq_first = pos_first, wq_last = pos_first + (nrows - 1) / G;
    int qpos[2];
#pragma unroll
    for (int u = 0; u < 2; u++) qpos[u] = drow[u] < nrows ? pos_first + drow[u] / G : -0x40000000;

    float o[DD / 16][8], m[2], l[2];
#pragma unroll
    for (int n = 0; n < DD / 16; n++)
#pragma unroll
        for (int j = 0; j < 8; j++) o[n][j] = 0.0f;
    m[0] = m[1] = -INFINITY; l[0] = l[1] = 0.0f;

    const uint8_t *kb = a.k + (size_t)kv_h * a.k_head, *vb = a.v + (size_t)kv_h * a.v_head;
    uint32_t pk[NWT], pv[NWT];
    /* Keys at or past s_hi load as zero words: value 0, scale 0 (never NaN). */
    auto load = [&](int t0) {
#pragma unroll
        for (int j = 0; j < NWT; j++) {
            const int i = tid + T * j, key = i / RBW, w = i - key * RBW;
            const bool ok = (NW % T == 0 || i < NW) && t0 + key < s_hi;
            pk[j] = ok ? *(const uint32_t *)(kb + (size_t)(t0 + key) * a.k_pos + 4 * w) : 0u;
            pv[j] = ok ? *(const uint32_t *)(vb + (size_t)(t0 + key) * a.v_pos + 4 * w) : 0u;
        }
    };
    auto store = [&]() {
#pragma unroll
        for (int j = 0; j < NWT; j++) {
            const int i = tid + T * j, key = i / RBW, w = i - key * RBW;
            if (NW % T == 0 || i < NW) { kr_sh[key * PW + w] = pk[j]; vr_sh[key * PW + w] = pv[j]; }
        }
    };

    if (s_lo < s_hi) load(s_lo);
    for (int t0 = s_lo; t0 < s_hi; t0 += TK) {
        __syncthreads();               /* every warp is done with the last tile */
        store();
        __syncthreads();
        if (t0 + TK < s_hi) load(t0 + TK);

        /* This warp's part of Q.K^T: columns [ds * DD, ds * DD + DD). */
        float s[TK / 16][8];
#pragma unroll
        for (int n = 0; n < TK / 16; n++)
#pragma unroll
            for (int j = 0; j < 8; j++) s[n][j] = 0.0f;
#pragma unroll
        for (int bb = 0; bb < DD / 32; bb++) {
            const int b = ds * (DD / 32) + bb;
            const uint32_t *krow[TK / 16];
            __half2 sc[TK / 16];
#pragma unroll
            for (int n = 0; n < TK / 16; n++) {
                krow[n] = kr_sh + (16 * n + 8 * (qp >> 1) + r) * PW;
                sc[n] = q8d_scale(krow[n], b);
            }
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const uint2 qa = *(const uint2 *)&q_sh[arow][32 * b + 4 * j];
#pragma unroll
                for (int n = 0; n < TK / 16; n++) uni_mma(s[n], qa, q8d_frag(krow[n], 34 * b + 2 + 4 * j, sc[n]));
            }
        }
        if (DS > 1) {                  /* sum the parts, in the same order in every warp */
#pragma unroll
            for (int i = 0; i < NS; i++) x_sh[(ds * NS + i) * 32 + lane] = s[i / 8][i % 8];
            __syncthreads();
#pragma unroll
            for (int i = 0; i < NS; i++) {
                float t = x_sh[i * 32 + lane];
#pragma unroll
                for (int e = 1; e < DS; e++) t += x_sh[(e * NS + i) * 32 + lane];
                s[i / 8][i % 8] = t;
            }
        }

        float mt[2] = {-INFINITY, -INFINITY};
        if (a.cap_l2 > 0.0f) {
#pragma unroll
            for (int n = 0; n < TK / 16; n++)
#pragma unroll
                for (int j = 0; j < 8; j++) s[n][j] = a.cap_l2 * tanhf(s[n][j] * a.score_mul);
        } else {
#pragma unroll
            for (int n = 0; n < TK / 16; n++)
#pragma unroll
                for (int j = 0; j < 8; j++) s[n][j] *= a.score_mul;
        }
        const bool full = t0 + TK <= s_hi && (!a.causal || (t0 + TK - 1 <= wq_first
                          && (a.n_swa <= 0 || t0 >= wq_last - a.n_swa + 1)));
        if (full) {
#pragma unroll
            for (int n = 0; n < TK / 16; n++)
#pragma unroll
                for (int j = 0; j < 8; j++) mt[(j >> 1) & 1] = fmaxf(mt[(j >> 1) & 1], s[n][j]);
        } else {
            int kmin[2], kmax[2];
#pragma unroll
            for (int u = 0; u < 2; u++) {
                kmax[u] = a.causal ? min(qpos[u], s_hi - 1) : s_hi - 1;
                kmin[u] = a.causal && a.n_swa > 0 ? qpos[u] - a.n_swa + 1 : 0;
            }
#pragma unroll
            for (int n = 0; n < TK / 16; n++)
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const int u = (j >> 1) & 1, key = t0 + 16 * n + UNI_COL(j);
                    if (key > kmax[u] || key < kmin[u]) s[n][j] = -INFINITY;
                    mt[u] = fmaxf(mt[u], s[n][j]);
                }
        }
        float alpha[2], mn[2], ls[2] = {0.0f, 0.0f};
#pragma unroll
        for (int u = 0; u < 2; u++) {
            mt[u] = fmaxf(mt[u], __shfl_xor_sync(0xFFFFFFFFu, mt[u], 2));
            mt[u] = fmaxf(mt[u], __shfl_xor_sync(0xFFFFFFFFu, mt[u], 8));
            mn[u] = fmaxf(m[u], mt[u]);
            alpha[u] = mn[u] == -INFINITY ? 0.0f : exp2f(m[u] - mn[u]);
            m[u] = mn[u];
        }
#pragma unroll
        for (int n = 0; n < TK / 16; n++)
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const int u = (j >> 1) & 1;
                const float p = mn[u] == -INFINITY ? 0.0f : exp2f(s[n][j] - mn[u]);
                ls[u] += p;
                p_sh[drow[u]][16 * n + UNI_COL(j)] = __float2half(p);
            }
#pragma unroll
        for (int u = 0; u < 2; u++) {
            ls[u] += __shfl_xor_sync(0xFFFFFFFFu, ls[u], 2);
            ls[u] += __shfl_xor_sync(0xFFFFFFFFu, ls[u], 8);
            l[u] = l[u] * alpha[u] + ls[u];
        }
#pragma unroll
        for (int n = 0; n < DD / 16; n++)
#pragma unroll
            for (int j = 0; j < 8; j++) o[n][j] *= alpha[(j >> 1) & 1];
        __syncwarp();

        /* P.V for this warp's columns: B = V rows (row-major operand). */
#pragma unroll 4
        for (int k = 0; k < TK; k += 4) {
            const uint2 pa = *(const uint2 *)&p_sh[arow][k];
            const uint32_t *vrow = vr_sh + (k + (lane & 3)) * PW;
#pragma unroll
            for (int n = 0; n < DD / 16; n += 2) {
                const int b = (ds * DD + 16 * n) >> 5;   /* columns 16n .. 16n + 31 share a block */
                const __half2 s2 = q8d_scale(vrow, b);
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const int dc = 16 * (n + e) + 8 * (qp >> 1) + 4 * (lane >> 4);   /* % 32 == (ds*DD + dc) % 32 */
                    uni_mma_rr(o[n + e], pa, q8d_frag(vrow, 34 * b + 2 + (dc & 31), s2));
                }
            }
        }
        __syncwarp();
    }

#pragma unroll
    for (int u = 0; u < 2; u++) {
        const int row = drow[u];
        if (row >= nrows) continue;
        const int qi = row / G, g = row - qi * G, q = q0 + qi, h = kv_h * G + g;
        float *dst;
        float mul;
        if (a.part_o) {
            const size_t idx = ((size_t)z * a.n_tokens + q) * a.n_heads + h;
            dst = a.part_o + idx * D;
            mul = 1.0f;
            if (ds == 0 && (lane & 0xA) == 0) a.part_ml[idx] = make_float2(m[u], l[u]);
        } else {
            dst = a.out + ((size_t)q * a.n_heads + h) * D;
            mul = l[u] > 0.0f ? 1.0f / l[u] : 0.0f;
        }
#pragma unroll
        for (int n = 0; n < DD / 16; n++)
#pragma unroll
            for (int j = 0; j < 8; j++)
                if (((j >> 1) & 1) == u) dst[ds * DD + 16 * n + UNI_COL(j)] = o[n][j] * mul;
    }
#undef UNI_COL
}

/* Merge n_slots partials per (token, head) row: one block per row. */
__global__ void __launch_bounds__(128)
gqa_uni_combine(float *out, const float *part_o, const float2 *part_ml, int n_slots, int n_rows, int D)
{
    __shared__ float w_sh[256];
    __shared__ float inv_sh;
    const int row = blockIdx.x;
    if (threadIdx.x < 32) {
        float mx = -INFINITY;
        for (int s = threadIdx.x; s < n_slots; s += 32) mx = fmaxf(mx, part_ml[(size_t)s * n_rows + row].x);
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
        float sum = 0.0f;
        for (int s = threadIdx.x; s < n_slots; s += 32) {
            const float2 ml = part_ml[(size_t)s * n_rows + row];
            const float w = mx == -INFINITY || ml.x == -INFINITY ? 0.0f : exp2f(ml.x - mx);
            w_sh[s] = w;
            sum += w * ml.y;
        }
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o);
        if (threadIdx.x == 0) inv_sh = sum > 0.0f ? 1.0f / sum : 0.0f;
    }
    __syncthreads();
    const float inv = inv_sh;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < n_slots; s++) {
            const float w = w_sh[s];
            if (w != 0.0f) acc += w * part_o[((size_t)s * n_rows + row) * D + d];
        }
        out[(size_t)row * D + d] = acc * inv;
    }
}

/* ---- host side ---- */

constexpr int MAX_SLOTS = 256;

struct uni_variant {
    const void *fn;
    int D, R, KS, TKB, T;
    int bps;              /* resident blocks per SM, for the split heuristic */
    int min_tiles;        /* fewest key tiles per split piece */
    size_t smem;
};

template <int KVT, int D, int RW, int KS, int DS, int TK, int MINB>
uni_variant variant_of() {
    typedef uni_cfg<D, RW, KS, DS, TK> C;
    uni_variant v;
    v.fn = (const void *)gqa_uni_kernel<KVT, D, RW, KS, DS, TK, MINB>;
    v.D = D; v.R = C::R; v.KS = KS; v.TKB = C::TKB; v.T = C::T; v.smem = C::SMEM;
    v.bps = C::SMEM * 2 <= 96 * 1024 ? 2 : 1; v.min_tiles = 4;
    return v;
}

template <int D, int TK, int DS, int MINB>
uni_variant q8dec_variant() {
    typedef q8d_cfg<D, TK, DS> C;
    uni_variant v;
    v.fn = (const void *)gqa_uni_q8dec_kernel<D, TK, DS, MINB>;
    v.D = D; v.R = 16; v.KS = 1; v.TKB = TK; v.T = C::T; v.smem = C::SMEM;
    v.bps = (int)(96 * 1024 / C::SMEM) < MINB ? (int)(96 * 1024 / C::SMEM) : MINB;
    v.min_tiles = 128 / TK;
    return v;
}

/* Q8_0 decode shapes (keys per tile, head_dim warps, min blocks), the best
 * of a sweep over tile size and warp split at 4K-32K context on a V100. */
template <int KVT> uni_variant pick_q8dec(int D);
template <> uni_variant pick_q8dec<0>(int) { return uni_variant(); }   /* never called */
template <> uni_variant pick_q8dec<1>(int D) {
    switch (D) {
        case 64:  return q8dec_variant<64, 32, 2, 4>();
        case 128: return q8dec_variant<128, 16, 4, 4>();
        case 256: return q8dec_variant<256, 16, 4, 4>();
        default:  return q8dec_variant<512, 16, 8, 2>();
    }
}

/* Tile shapes. Prompt: 8 warps; 128 rows (64 for head_dim 512, two warps
 * per 16 rows); keys per tile 64 / 64 / 32 / 16. Decode: 16 rows, the tile's
 * keys split over 4 warps (2 key slices x 2 halves for head_dim 512); Q8_0
 * decode uses gqa_uni_q8dec_kernel instead (pick_q8dec). */
template <int KVT>
uni_variant pick(int D, bool decode) {
    if (!decode) switch (D) {
        case 64:  return variant_of<KVT, 64, 8, 1, 1, 64, 1>();
        case 128: return variant_of<KVT, 128, 8, 1, 1, 64, 1>();
        case 256: return variant_of<KVT, 256, 8, 1, 1, 32, 1>();
        default:  return variant_of<KVT, 512, 4, 1, 2, 16, 1>();
    }
    if (KVT == 1) return pick_q8dec<KVT>(D);
    switch (D) {
        case 64:  return variant_of<KVT, 64, 1, 4, 1, 16, 3>();
        case 128: return variant_of<KVT, 128, 1, 4, 1, 16, 2>();
        case 256: return variant_of<KVT, 256, 1, 4, 1, 16, 2>();
        default:  return variant_of<KVT, 512, 1, 2, 2, 16, 2>();
    }
}

struct uni_plan {
    uni_variant v;
    int decode, n_split, n_qtiles, slots;
    size_t ws;
};

bool supported(const gqa_uni_params *p) {
    if (!p || p->n_tokens < 1 || p->start_pos < 0 || p->n_kv_heads < 1 || p->n_heads < 1) return false;
    if (p->n_heads % p->n_kv_heads) return false;
    const int G = p->n_heads / p->n_kv_heads;
    if (G < 1 || G > 16) return false;
    if (p->head_dim != 64 && p->head_dim != 128 && p->head_dim != 256 && p->head_dim != 512) return false;
    if (p->kv_type != 0 && p->kv_type != 1) return false;
    if (p->n_swa < 0 || (p->n_swa > 0 && !p->causal)) return false;
    /* F16 rows are read as 16-byte vectors, Q8_0 rows as 4-byte words; q in float4. */
    const size_t al = p->kv_type == 0 ? 16 : 4;
    if (((size_t)p->k | (size_t)p->v | p->k_pos_stride | p->v_pos_stride | p->k_head_stride | p->v_head_stride) % al)
        return false;
    if (((size_t)p->q | (size_t)p->out) % 16) return false;
    return true;
}

size_t slot_bytes(const gqa_uni_params *p) {
    return (size_t)p->n_tokens * p->n_heads * ((size_t)p->head_dim + 2) * sizeof(float);
}

int device_sms() {
    int dev = 0, sms = 80;
    if (cudaGetDevice(&dev) == cudaSuccess) cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    return sms;
}

/* Fill the plan. ws_cap: usable workspace bytes, or (size_t)-1 to size it. */
bool make_plan(const gqa_uni_params *p, size_t ws_cap, uni_plan *pl) {
    const int G = p->n_heads / p->n_kv_heads;
    pl->decode = p->n_tokens * G <= 16;
    for (;;) {
        pl->v = p->kv_type == 0 ? pick<0>(p->head_dim, pl->decode) : pick<1>(p->head_dim, pl->decode);
        const int QT = pl->v.R / G;
        pl->n_qtiles = (p->n_tokens + QT - 1) / QT;
        const int blocks = p->n_kv_heads * pl->n_qtiles;
        /* Keys one block reads at most, in tiles. */
        const int total = p->start_pos + p->n_tokens;
        int span = total;
        if (p->causal && p->n_swa > 0 && p->n_swa + QT < span) span = p->n_swa + QT + pl->v.TKB;
        const int tiles = (span + pl->v.TKB - 1) / pl->v.TKB;
        int ns = p->n_split;
        if (ns <= 0) {
            /* Split only when the grid does not fill the SMs once; then aim
             * at about two resident waves, at least 4 tiles per piece. */
            const int sms = device_sms();
            const int want = 2 * sms * pl->v.bps;
            ns = blocks >= sms ? 1 : (want + blocks - 1) / blocks;
            if (ns > tiles / pl->v.min_tiles) ns = tiles / pl->v.min_tiles;
        }
        if (ns > tiles) ns = tiles;
        if (ns < 1) ns = 1;
        if (ns * pl->v.KS > MAX_SLOTS) ns = MAX_SLOTS / pl->v.KS;
        int slots = ns * pl->v.KS;
        if (slots > 1 && ws_cap != (size_t)-1 && (size_t)slots * slot_bytes(p) > ws_cap) {
            ns = (int)(ws_cap / slot_bytes(p)) / pl->v.KS;
            if (ns < 1) ns = 1;
            slots = ns * pl->v.KS;
            if (slots > 1 && (size_t)slots * slot_bytes(p) > ws_cap) {
                if (pl->decode) { pl->decode = 0; continue; }   /* prompt variant needs none */
                return false;
            }
        }
        pl->n_split = ns;
        pl->slots = slots;
        pl->ws = slots > 1 ? (size_t)slots * slot_bytes(p) : 0;
        return true;
    }
}

/* Raise the dynamic shared memory limit once per variant and device. */
bool smem_opt_in(const uni_variant &v) {
    static const void *done[64][8];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    const int slot = dev >= 0 && dev < 8 ? dev : -1;
    if (slot >= 0)
        for (int i = 0; i < 64 && done[i][slot]; i++)
            if (done[i][slot] == v.fn) return true;
    if (cudaFuncSetAttribute(v.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)v.smem) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (slot >= 0)
        for (int i = 0; i < 64; i++)
            if (!done[i][slot]) { done[i][slot] = v.fn; break; }
    return true;
}

}  // namespace

extern "C" size_t gqa_uni_workspace_bytes(const gqa_uni_params *p) {
    uni_plan pl;
    if (!supported(p) || !make_plan(p, (size_t)-1, &pl)) return 0;
    return pl.ws;
}

extern "C" int gqa_uni_plan(const gqa_uni_params *p, int *decode, int *n_split) {
    uni_plan pl;
    if (!supported(p)) return GQA_UNI_EUNSUPPORTED;
    if (!make_plan(p, p->workspace ? p->workspace_bytes : 0, &pl)) return GQA_UNI_EWORKSPACE;
    if (decode) *decode = pl.decode;
    if (n_split) *n_split = pl.n_split;
    return GQA_UNI_OK;
}

extern "C" int gqa_uni_launch(const gqa_uni_params *p, void *stream) {
    if (!supported(p)) return GQA_UNI_EUNSUPPORTED;
    uni_plan pl;
    if (!make_plan(p, p->workspace ? p->workspace_bytes : 0, &pl)) return GQA_UNI_EWORKSPACE;
    cudaStream_t st = (cudaStream_t)stream;
    if (!smem_opt_in(pl.v)) return GQA_UNI_ECUDA;

    const int G = p->n_heads / p->n_kv_heads;
    const float scale = p->scale > 0.0f ? p->scale : 1.0f / sqrtf((float)p->head_dim);
    const float LOG2E = 1.4426950408889634f;
    uni_args a;
    a.q = p->q; a.out = p->out;
    a.k = (const uint8_t *)p->k; a.v = (const uint8_t *)p->v;
    a.k_pos = p->k_pos_stride; a.v_pos = p->v_pos_stride;
    a.k_head = p->k_head_stride; a.v_head = p->v_head_stride;
    a.start_pos = p->start_pos; a.n_tokens = p->n_tokens; a.n_heads = p->n_heads; a.G = G;
    a.causal = p->causal != 0; a.n_swa = p->n_swa;
    if (p->softcap > 0.0f) { a.score_mul = scale / p->softcap; a.cap_l2 = p->softcap * LOG2E; }
    else { a.score_mul = scale * LOG2E; a.cap_l2 = 0.0f; }
    a.n_split = pl.n_split;
    a.part_o = NULL; a.part_ml = NULL;
    const size_t rows = (size_t)p->n_tokens * p->n_heads;
    if (pl.slots > 1) {
        a.part_o = (float *)p->workspace;
        a.part_ml = (float2 *)(a.part_o + (size_t)pl.slots * rows * p->head_dim);
    }
    void *args[] = {&a};
    dim3 grid((unsigned)p->n_kv_heads, (unsigned)pl.n_qtiles, (unsigned)pl.n_split);
    if (cudaLaunchKernel(pl.v.fn, grid, dim3(pl.v.T), args, pl.v.smem, st) != cudaSuccess) return GQA_UNI_ECUDA;
    if (pl.slots > 1) {
        gqa_uni_combine<<<(unsigned)rows, 128, 0, st>>>(p->out, a.part_o, a.part_ml, pl.slots, (int)rows, p->head_dim);
        if (cudaGetLastError() != cudaSuccess) return GQA_UNI_ECUDA;
    }
    return GQA_UNI_OK;
}
