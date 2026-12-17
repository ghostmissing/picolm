/* Gemma 4 kernels: per-head Q/K norms + RoPE + KV store, attention over a
 * per-layer F16 KV cache (sliding-window layers use a ring of slots), GELU
 * gating, fused norm-residual, logit soft-capping, and the MoE router,
 * top-k and expert GEMVs. Host orchestration lives in model_gemma4.c.
 *
 * Attention prefill runs on Volta tensor cores (WMMA m16n16k16, fp16 in,
 * fp32 accumulate) with a two-pass softmax: pass 1 finds each row's max,
 * pass 2 accumulates exp(s - max) V. That costs one extra Q K^T but needs no
 * knowledge of the accumulator fragment layout. Head sizes 256 and 512. */
#include "backend_gpu_kernels.cuh"
#include <mma.h>
#include <float.h>

using namespace nvcuda;

#define G4_WARP 32

static gpu_device_ctx_t *g4_ctx(int device) {
    gpu_device_ctx_t *ctx = find_ctx(device);
    if (!ctx || !select_ctx(ctx)) return NULL;
    return ctx;
}

__device__ static inline float g4_warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ static inline float g4_warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

/* block-wide sum, blockDim.x multiple of 32, <= 1024 */
__device__ static inline float g4_block_sum(float v, float *red) {
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = g4_warp_sum(v);
    __syncthreads();
    if (lane == 0) red[w] = v;
    __syncthreads();
    float s = 0.0f;
    for (int i = 0; i < nw; i++) s += red[i];
    return s;
}

/* ---------------------------------------------------------------- rows */

/* out[t] = x[t] * rsqrt(mean(x[t]^2) + eps) * w   (w NULL: no weight) */
__global__ void g4k_rmsnorm_rows(float *out, const float *x, const float *w, int D, float eps,
                                 int xs, int os) {
    __shared__ float red[32];
    const float *xr = x + (size_t)blockIdx.x * xs;
    float *orow = out + (size_t)blockIdx.x * os;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) ss += xr[i] * xr[i];
    ss = g4_block_sum(ss, red);
    float sc = rsqrtf(ss / D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) orow[i] = xr[i] * sc * (w ? w[i] : 1.0f);
}

/* x[t] = (x[t] + rmsnorm(a[t]) * w) * scale */
__global__ void g4k_norm_add(float *x, const float *a, const float *w, int D, float eps, float scale) {
    __shared__ float red[32];
    const float *ar = a + (size_t)blockIdx.x * D;
    float *xr = x + (size_t)blockIdx.x * D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) ss += ar[i] * ar[i];
    ss = g4_block_sum(ss, red);
    float sc = rsqrtf(ss / D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) xr[i] = (xr[i] + ar[i] * sc * w[i]) * scale;
}

/* a[t] = rmsnorm(a[t]) * wa + rmsnorm(b[t]) * wb   (MoE: shared MLP + experts) */
__global__ void g4k_norm2_sum(float *a, const float *b, const float *wa, const float *wb, int D, float eps) {
    __shared__ float red[32];
    float *ar = a + (size_t)blockIdx.x * D;
    const float *br = b + (size_t)blockIdx.x * D;
    float sa = 0.0f, sb = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) { sa += ar[i] * ar[i]; sb += br[i] * br[i]; }
    sa = g4_block_sum(sa, red);
    sb = g4_block_sum(sb, red);
    float ca = rsqrtf(sa / D + eps), cb = rsqrtf(sb / D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) ar[i] = ar[i] * ca * wa[i] + br[i] * cb * wb[i];
}

__device__ static inline float g4_gelu(float x) {
    const float c = 0.7978845608028654f;
    return 0.5f * x * (1.0f + tanhf(c * (x + 0.044715f * x * x * x)));
}

/* g[t][i] = gelu(g[t][i]) * u[t][i], i < F */
__global__ void g4k_gelu_mul(float *g, const float *u, int F, int gs, int us, int S) {
    size_t n = (size_t)S * F;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += (size_t)gridDim.x * blockDim.x) {
        int t = (int)(idx / F), i = (int)(idx % F);
        float *gp = g + (size_t)t * gs + i;
        *gp = g4_gelu(*gp) * u[(size_t)t * us + i];
    }
}

/* h[t][i] = gelu(gu[t][i]) * gu[t][F + i]  (merged gate|up rows -> packed h) */
__global__ void g4k_gelu_mul_merged(float *h, const float *gu, int F, int S) {
    size_t n = (size_t)S * F;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += (size_t)gridDim.x * blockDim.x) {
        int t = (int)(idx / F), i = (int)(idx % F);
        const float *r = gu + (size_t)t * 2 * F;
        h[idx] = g4_gelu(r[i]) * r[F + i];
    }
}

__global__ void g4k_softcap(float *x, int n, float cap) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = tanhf(x[i] / cap) * cap;
}

/* ---------------------------------------------------- Q/K/V prep + store */

/* grid (S, H + nkv), block 128. q: [S][H*HD] f32 (normed+roped in place, also
 * written to qh as f16), k/v: [S][nkv*HD] raw projections (v NULL: use raw k).
 * K/V (normed, K roped) go to the cache ring slot (p0+t) % slots. */
__global__ void g4k_qkv(float *q, __half *qh, const float *k, const float *v,
                        __half *kc, __half *vc, const float *qn, const float *kn,
                        const float *cos_t, const float *sin_t,
                        int p0, int H, int nkv, int HD, int n_rot, int slots, float eps) {
    extern __shared__ float sm[];
    __shared__ float red[32];
    const int t = blockIdx.x, j = blockIdx.y, p = p0 + t;
    const int half = n_rot / 2;
    const float *cs = cos_t + (size_t)p * half, *sn = sin_t + (size_t)p * half;
    if (j < H) {
        float *qr = q + ((size_t)t * H + j) * HD;
        float ss = 0.0f;
        for (int i = threadIdx.x; i < HD; i += blockDim.x) { float a = qr[i]; sm[i] = a; ss += a * a; }
        ss = g4_block_sum(ss, red);
        float sc = rsqrtf(ss / HD + eps);
        for (int i = threadIdx.x; i < HD; i += blockDim.x) sm[i] = sm[i] * sc * qn[i];
        __syncthreads();
        __half *qo = qh + ((size_t)t * H + j) * HD;
        for (int i = threadIdx.x; i < HD; i += blockDim.x) {
            float o;
            if (i < half)        o = sm[i] * cs[i] - sm[i + half] * sn[i];
            else if (i < n_rot)  o = sm[i - half] * sn[i - half] + sm[i] * cs[i - half];
            else                 o = sm[i];
            qr[i] = o; qo[i] = __float2half_rn(o);
        }
        return;
    }
    const int h = j - H;
    const float *kr = k + ((size_t)t * nkv + h) * HD;
    const float *vr = v ? v + ((size_t)t * nkv + h) * HD : kr;
    size_t row = (size_t)((p % slots) * nkv + h) * HD;
    /* V: rmsnorm without weight */
    float sv = 0.0f, sk = 0.0f;
    for (int i = threadIdx.x; i < HD; i += blockDim.x) { float a = vr[i], b = kr[i]; sv += a * a; sk += b * b; sm[i] = b; }
    sv = g4_block_sum(sv, red);
    sk = g4_block_sum(sk, red);
    float cv = rsqrtf(sv / HD + eps), ck = rsqrtf(sk / HD + eps);
    for (int i = threadIdx.x; i < HD; i += blockDim.x) {
        vc[row + i] = __float2half_rn(vr[i] * cv);
        sm[i] = sm[i] * ck * kn[i];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < HD; i += blockDim.x) {
        float o;
        if (i < half)        o = sm[i] * cs[i] - sm[i + half] * sn[i];
        else if (i < n_rot)  o = sm[i - half] * sn[i - half] + sm[i] * cs[i - half];
        else                 o = sm[i];
        kc[row + i] = __float2half_rn(o);
    }
}

/* ---------------------------------------------------- attention: prefill */

#define G4A_BM 32
#define G4A_BN 32

template <int HD>
struct g4a_layout {
    static const int LDQ = HD + 8;           /* halfs, keeps rows 16-byte aligned, breaks bank aliasing */
    static const int LDP = G4A_BN + 8;
    static const size_t q_off  = 0;
    static const size_t kv_off = q_off + (size_t)G4A_BM * LDQ * 2;
    static const size_t s_off  = kv_off + (size_t)G4A_BN * LDQ * 2;
    static const size_t p_off  = s_off + (size_t)2 * G4A_BM * G4A_BN * 4;
    static const size_t m_off  = p_off + (size_t)G4A_BM * LDP * 2;
    static const size_t total  = m_off + (size_t)2 * G4A_BM * 4;
};

/* Copy a tile of 32 key rows (positions j0..j0+31, ring slots) of kv head kvh into smem. */
template <int HD>
__device__ static inline void g4a_load_kv(__half *dst, const __half *src, int j0, int jmax, int nkv, int kvh, int slots) {
    const int LDQ = g4a_layout<HD>::LDQ;
    const int chunks = HD / 8;               /* uint4 = 8 halfs */
    for (int c = threadIdx.x; c < G4A_BN * chunks; c += blockDim.x) {
        int r = c / chunks, cc = c % chunks;
        int j = j0 + r;
        uint4 val = make_uint4(0, 0, 0, 0);
        if (j >= 0 && j <= jmax) {
            const __half *s = src + ((size_t)(j % slots) * nkv + kvh) * HD + cc * 8;
            val = *(const uint4 *)s;
        }
        *(uint4 *)(dst + (size_t)r * LDQ + cc * 8) = val;
    }
}

/* S tile = Q K^T over HD, written to Sp (2 partial halves of the k-dim summed). 8 warps. */
template <int HD>
__device__ static inline void g4a_qk(const __half *Qs, const __half *Ks, float *Sp) {
    const int LDQ = g4a_layout<HD>::LDQ;
    const int w = threadIdx.x >> 5;
    const int f = w & 3, kh = w >> 2;        /* fragment (rb,cb) and k half */
    const int rb = f >> 1, cb = f & 1;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    for (int k = kh * (HD / 2); k < (kh + 1) * (HD / 2); k += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
        wmma::load_matrix_sync(a, Qs + (size_t)rb * 16 * LDQ + k, LDQ);
        wmma::load_matrix_sync(b, Ks + (size_t)cb * 16 * LDQ + k, LDQ);
        wmma::mma_sync(acc, a, b, acc);
    }
    wmma::store_matrix_sync(Sp + (size_t)kh * G4A_BM * G4A_BN + rb * 16 * G4A_BN + cb * 16, acc, G4A_BN, wmma::mem_row_major);
}

/* grid (ceil(S/32), H), block 256. out [S][H*HD] f32 (rows padded to a multiple of 32). */
template <int HD>
__global__ void __launch_bounds__(256, 1)
g4k_attn_prefill(float *out, const __half *qh, const __half *kc, const __half *vc,
                 int S, int p0, int H, int nkv, int slots, int n_swa) {
    typedef g4a_layout<HD> L;
    extern __shared__ __align__(16) unsigned char smem[];
    __half *Qs = (__half *)(smem + L::q_off);
    __half *KVs = (__half *)(smem + L::kv_off);
    float *Sp = (float *)(smem + L::s_off);
    __half *Ps = (__half *)(smem + L::p_off);
    float *rm = (float *)(smem + L::m_off), *rl = rm + G4A_BM;
    const int h = blockIdx.y, kvh = h / (H / nkv);
    const int t0 = blockIdx.x * G4A_BM;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nrows = min(G4A_BM, S - t0);
    /* load Q */
    {
        const int chunks = HD / 8;
        for (int c = threadIdx.x; c < G4A_BM * chunks; c += blockDim.x) {
            int r = c / chunks, cc = c % chunks;
            uint4 val = make_uint4(0, 0, 0, 0);
            if (r < nrows) val = *(const uint4 *)(qh + ((size_t)(t0 + r) * H + h) * HD + cc * 8);
            *(uint4 *)(Qs + (size_t)r * L::LDQ + cc * 8) = val;
        }
    }
    if (threadIdx.x < G4A_BM) { rm[threadIdx.x] = -FLT_MAX; rl[threadIdx.x] = 0.0f; }
    const int pmin = p0 + t0, pmax = p0 + t0 + nrows - 1;
    int jlo = (n_swa > 0) ? max(0, pmin - n_swa + 1) : 0;
    jlo &= ~(G4A_BN - 1);
    __syncthreads();

    /* pass 1: row maxima */
    for (int j0 = jlo; j0 <= pmax; j0 += G4A_BN) {
        g4a_load_kv<HD>(KVs, kc, j0, pmax, nkv, kvh, slots);
        __syncthreads();
        g4a_qk<HD>(Qs, KVs, Sp);
        __syncthreads();
        for (int rr = 0; rr < 4; rr++) {
            int r = w * 4 + rr;
            int p = p0 + t0 + r, j = j0 + lane;
            float s = Sp[r * G4A_BN + lane] + Sp[G4A_BM * G4A_BN + r * G4A_BN + lane];
            bool ok = r < nrows && j <= p && (n_swa <= 0 || j > p - n_swa);
            float mx = g4_warp_max(ok ? s : -FLT_MAX);
            if (lane == 0) rm[r] = fmaxf(rm[r], mx);
        }
        __syncthreads();
    }

    /* pass 2: P = exp(S - max), O += P V */
    const int NCB = HD / 8 / 16;             /* column blocks per warp */
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o[2][NCB];
    for (int a = 0; a < 2; a++) for (int b = 0; b < NCB; b++) wmma::fill_fragment(o[a][b], 0.0f);
    for (int j0 = jlo; j0 <= pmax; j0 += G4A_BN) {
        g4a_load_kv<HD>(KVs, kc, j0, pmax, nkv, kvh, slots);
        __syncthreads();
        g4a_qk<HD>(Qs, KVs, Sp);
        __syncthreads();
        for (int rr = 0; rr < 4; rr++) {
            int r = w * 4 + rr;
            int p = p0 + t0 + r, j = j0 + lane;
            float s = Sp[r * G4A_BN + lane] + Sp[G4A_BM * G4A_BN + r * G4A_BN + lane];
            bool ok = r < nrows && j <= p && (n_swa <= 0 || j > p - n_swa);
            float e = ok ? __expf(s - rm[r]) : 0.0f;
            float sum = g4_warp_sum(e);
            if (lane == 0) rl[r] += sum;
            Ps[r * L::LDP + lane] = __float2half_rn(e);
        }
        __syncthreads();                     /* Ps done, K tile no longer needed */
        g4a_load_kv<HD>(KVs, vc, j0, pmax, nkv, kvh, slots);
        __syncthreads();
        for (int kk = 0; kk < G4A_BN; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a0, a1;
            wmma::load_matrix_sync(a0, Ps + kk, L::LDP);
            wmma::load_matrix_sync(a1, Ps + 16 * L::LDP + kk, L::LDP);
            for (int b = 0; b < NCB; b++) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb;
                int n0 = w * (HD / 8) + b * 16;
                wmma::load_matrix_sync(vb, KVs + (size_t)kk * L::LDQ + n0, L::LDQ);
                wmma::mma_sync(o[0][b], a0, vb, o[0][b]);
                wmma::mma_sync(o[1][b], a1, vb, o[1][b]);
            }
        }
        __syncthreads();
    }
    /* store un-normalised O, then divide each row by its sum */
    const size_t ld = (size_t)H * HD;
    for (int a = 0; a < 2; a++)
        for (int b = 0; b < NCB; b++) {
            int n0 = w * (HD / 8) + b * 16;
            wmma::store_matrix_sync(out + (size_t)(t0 + a * 16) * ld + (size_t)h * HD + n0, o[a][b], (unsigned)ld,
                                    wmma::mem_row_major);
        }
    __syncthreads();
    for (int c = threadIdx.x; c < nrows * HD; c += blockDim.x) {
        int r = c / HD, d = c % HD;
        float *po = out + (size_t)(t0 + r) * ld + (size_t)h * HD + d;
        *po = *po / rl[r];
    }
}

/* ---------------------------------------------------- attention: decode */

/* grid (nkv, nsplit), block 128 (4 warps). One query per head; the G heads
 * sharing a KV head are done together so each K/V row is read once. Writes
 * per-split partials (max, sum, unnormalised acc). */
template <int HD, int G>
__global__ void __launch_bounds__(128)
g4k_attn_decode(float *pm, float *pl, float *pacc, const float *q, const __half *kc, const __half *vc,
                int pos, int nkv, int slots, int n_swa, int nsplit) {
    const int E = HD / 32;
    __shared__ float qs[G * HD];
    __shared__ float mm[G], ll[G];
    __shared__ float accs[G * HD];
    const int kvh = blockIdx.x, sp = blockIdx.y;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int H = nkv * G;
    for (int i = threadIdx.x; i < G * HD; i += blockDim.x) qs[i] = q[(size_t)kvh * G * HD + i];
    __syncthreads();
    int lo = (n_swa > 0) ? max(0, pos - n_swa + 1) : 0;
    int n = pos - lo + 1;
    int per = (n + nsplit - 1) / nsplit;
    int ka = lo + sp * per, kb = min(pos + 1, ka + per);
    float m[G], l[G], acc[G][E];
    for (int g = 0; g < G; g++) { m[g] = -FLT_MAX; l[g] = 0.0f; for (int e = 0; e < E; e++) acc[g][e] = 0.0f; }
    for (int j = ka + w; j < kb; j += 4) {
        const size_t row = ((size_t)(j % slots) * nkv + kvh) * HD + lane * E;
        float kf[E], vf[E];
        for (int c = 0; c < E; c += 8) {
            uint4 kk = *(const uint4 *)(kc + row + c), vv = *(const uint4 *)(vc + row + c);
            const __half *kh = (const __half *)&kk, *vh = (const __half *)&vv;
            for (int e = 0; e < 8; e++) { kf[c + e] = __half2float(kh[e]); vf[c + e] = __half2float(vh[e]); }
        }
        for (int g = 0; g < G; g++) {
            float d = 0.0f;
            const float *qq = qs + g * HD + lane * E;
            for (int e = 0; e < E; e++) d += qq[e] * kf[e];
            d = g4_warp_sum(d);
            if (d > m[g]) {
                float c = __expf(m[g] - d);
                l[g] = l[g] * c + 1.0f;
                for (int e = 0; e < E; e++) acc[g][e] = acc[g][e] * c + vf[e];
                m[g] = d;
            } else {
                float p = __expf(d - m[g]);
                l[g] += p;
                for (int e = 0; e < E; e++) acc[g][e] += p * vf[e];
            }
        }
    }
    /* merge the 4 warps */
    for (int ww = 0; ww < 4; ww++) {
        if (w == ww) {
            for (int g = 0; g < G; g++) {
                if (ww == 0) {
                    if (lane == 0) { mm[g] = m[g]; ll[g] = l[g]; }
                    for (int e = 0; e < E; e++) accs[g * HD + lane * E + e] = acc[g][e];
                } else {
                    float M = fmaxf(mm[g], m[g]);
                    float ca = (mm[g] == -FLT_MAX) ? 0.0f : __expf(mm[g] - M);
                    float cb = (m[g] == -FLT_MAX) ? 0.0f : __expf(m[g] - M);
                    for (int e = 0; e < E; e++) {
                        float *pa = &accs[g * HD + lane * E + e];
                        *pa = *pa * ca + acc[g][e] * cb;
                    }
                    __syncwarp();
                    if (lane == 0) { ll[g] = ll[g] * ca + l[g] * cb; mm[g] = M; }
                }
            }
        }
        __syncthreads();
    }
    for (int g = 0; g < G; g++) {
        int hh = kvh * G + g;
        size_t pi = (size_t)hh * nsplit + sp;
        if (threadIdx.x == 0) { pm[pi] = mm[g]; pl[pi] = ll[g]; }
        for (int d = threadIdx.x; d < HD; d += blockDim.x) pacc[pi * HD + d] = accs[g * HD + d];
    }
    (void)H;
}

/* grid H, block 128: combine the split partials of one head. */
__global__ void g4k_attn_combine(float *out, const float *pm, const float *pl, const float *pacc, int HD, int nsplit) {
    const int h = blockIdx.x;
    float M = -FLT_MAX;
    for (int s = 0; s < nsplit; s++) M = fmaxf(M, pm[(size_t)h * nsplit + s]);
    float L = 0.0f;
    for (int s = 0; s < nsplit; s++) {
        float m = pm[(size_t)h * nsplit + s];
        if (m != -FLT_MAX) L += __expf(m - M) * pl[(size_t)h * nsplit + s];
    }
    for (int d = threadIdx.x; d < HD; d += blockDim.x) {
        float o = 0.0f;
        for (int s = 0; s < nsplit; s++) {
            float m = pm[(size_t)h * nsplit + s];
            if (m != -FLT_MAX) o += __expf(m - M) * pacc[((size_t)h * nsplit + s) * HD + d];
        }
        out[(size_t)h * HD + d] = o / L;
    }
}

/* ---------------------------------------------------------------- MoE */

/* logits[t][e] = Wr[e] . xr[t]  (Wr F32 [E][D]); grid S, block 256 */
__global__ void g4k_router(float *logits, const float *xr, const float *Wr, int D, int E) {
    extern __shared__ float xs[];
    const int t = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    for (int i = threadIdx.x; i < D; i += blockDim.x) xs[i] = xr[(size_t)t * D + i];
    __syncthreads();
    for (int e = w; e < E; e += nw) {
        const float *wr = Wr + (size_t)e * D;
        float s = 0.0f;
        for (int i = lane; i < D; i += 32) s += wr[i] * xs[i];
        s = g4_warp_sum(s);
        if (lane == 0) logits[(size_t)t * E + e] = s;
    }
}

/* softmax over E, top-K, renormalise, times the per-expert scale. grid S, block 32. */
__global__ void g4k_topk(int *ids, float *wts, const float *logits, const float *escale, int E, int K) {
    const int t = blockIdx.x, lane = threadIdx.x;
    const float *lg = logits + (size_t)t * E;
    float mx = -FLT_MAX;
    for (int e = lane; e < E; e += 32) mx = fmaxf(mx, lg[e]);
    mx = g4_warp_max(mx);
    float s = 0.0f;
    for (int e = lane; e < E; e += 32) s += __expf(lg[e] - mx);
    s = g4_warp_sum(s);
    __shared__ int chosen[64];
    __shared__ float cw[64];
    float tot = 0.0f;
    for (int k = 0; k < K; k++) {
        float bv = -FLT_MAX; int bi = 0x7fffffff;
        for (int e = lane; e < E; e += 32) {
            bool used = false;
            for (int j = 0; j < k; j++) if (chosen[j] == e) used = true;
            float v = lg[e];
            if (!used && (v > bv || (v == bv && e < bi))) { bv = v; bi = e; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { chosen[k] = bi; cw[k] = __expf(bv - mx) / s; }
        __syncwarp();
        tot += cw[k];
    }
    if (tot < 6.103515625e-5f) tot = 6.103515625e-5f;
    if (lane < K) {
        int e = chosen[lane];
        ids[(size_t)t * K + lane] = e;
        wts[(size_t)t * K + lane] = cw[lane] / tot * (escale ? escale[e] : 1.0f);
    }
}

/* dot of one Q8_0 row (n values) with f32 x, one warp */
__device__ static inline float g4_dot_q8_0(const uint8_t *row, const float *x, int n, int lane) {
    float s = 0.0f;
    const int nb = n / 32;
    for (int b = lane; b < nb; b += 32) {
        const uint8_t *blk = row + (size_t)b * 34;
        float d = __half2float(*(const __half *)blk);
        const int8_t *qs = (const int8_t *)(blk + 2);
        const float *xx = x + b * 32;
        float a = 0.0f;
        for (int i = 0; i < 32; i++) a += (float)qs[i] * xx[i];
        s += d * a;
    }
    return g4_warp_sum(s);
}

/* decode: gu[k][r] = Wgu[ids[k]][r] . x for r < R; grid (ceil(R/8), K), block 256 */
__global__ void g4k_moe_gemv_gu(float *gu, const float *x, const uint8_t *W, size_t row_bytes, int D, int R,
                                const int *ids) {
    extern __shared__ float xs[];
    for (int i = threadIdx.x; i < D; i += blockDim.x) xs[i] = x[i];
    __syncthreads();
    const int k = blockIdx.y, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + w;
    if (r >= R) return;
    const uint8_t *row = W + ((size_t)ids[k] * R + r) * row_bytes;
    float s = g4_dot_q8_0(row, xs, D, lane);
    if (lane == 0) gu[(size_t)k * R + r] = s;
}

/* decode: y[r] = sum_k wts[k] * Wd[ids[k]][r] . h[k]; grid ceil(D/8), block 256 */
__global__ void g4k_moe_gemv_down(float *y, const float *h, const uint8_t *W, size_t row_bytes, int F, int D,
                                  const int *ids, const float *wts, int K) {
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + w;
    if (r >= D) return;
    float acc = 0.0f;
    for (int k = 0; k < K; k++) {
        const uint8_t *row = W + ((size_t)ids[k] * D + r) * row_bytes;
        acc += wts[k] * g4_dot_q8_0(row, h + (size_t)k * F, F, lane);
    }
    if (lane == 0) y[r] = acc;
}

/* prefill: xg[i] = x[src[i]] */
__global__ void g4k_gather(float *xg, const float *x, const int *src, int D) {
    const int i = blockIdx.x;
    const float *s = x + (size_t)src[i] * D;
    float *d = xg + (size_t)i * D;
    for (int c = threadIdx.x; c < D; c += blockDim.x) d[c] = s[c];
}

/* prefill: y[t] = sum_k wts[t][k] * dn[pidx[t][k]] */
__global__ void g4k_moe_combine(float *y, const float *dn, const int *pidx, const float *wts, int K, int D) {
    const int t = blockIdx.x;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        float a = 0.0f;
        for (int k = 0; k < K; k++) a += wts[(size_t)t * K + k] * dn[(size_t)pidx[(size_t)t * K + k] * D + c];
        y[(size_t)t * D + c] = a;
    }
}

/* ================================================================ host */

template <int HD>
static int g4_attn_prefill_launch(gpu_device_ctx_t *ctx, float *out, const void *qh, const void *kc, const void *vc,
                                  int S, int p0, int H, int nkv, int slots, int n_swa) {
    static int cfg[PICOLM_GPU_MAX_DEVICES];
    const size_t sm = g4a_layout<HD>::total;
    int d = ctx->device >= 0 && ctx->device < PICOLM_GPU_MAX_DEVICES ? ctx->device : 0;
    if (!cfg[d]) {
        if (gpuFuncSetAttribute((const void *)g4k_attn_prefill<HD>, gpuFuncAttributeMaxDynamicSharedMemorySize,
                                (int)sm) != gpuSuccess) { (void)gpuGetLastError(); return 0; }
        cfg[d] = 1;
    }
    dim3 grid((unsigned)((S + G4A_BM - 1) / G4A_BM), (unsigned)H);
    g4k_attn_prefill<HD><<<grid, 256, sm, ctx->stream>>>(out, (const __half *)qh, (const __half *)kc, (const __half *)vc,
                                                         S, p0, H, nkv, slots, n_swa);
    return gpu_ok(gpuGetLastError(), "g4 attn prefill");
}

extern "C" {

int g4gpu_rmsnorm_rows(float *out, const float *x, const float *w, int S, int D, float eps, int xs, int os, int device) {
    gpu_device_ctx_t *ctx = g4_ctx(device); if (!ctx) return 0;
    g4k_rmsnorm_rows<<<S, 256, 0, ctx->stream>>>(out, x, w, D, eps, xs > 0 ? xs : D, os > 0 ? os : D);
    return gpu_ok(gpuGetLastError(), "g4 rmsnorm");
}

int g4gpu_norm_add(float *x, const float *a, const float *w, int S, int D, float eps, float scale, int device) {
    gpu_device_ctx_t *ctx = g4_ctx(device); if (!ctx) return 0;
    g4k_norm_add<<<S, 256, 0, ctx->stream>>>(x, a, w, D, eps, scale);
    return gpu_ok(gpuGetLastError(), "g4 norm_add");
}

int g4gpu_norm2_sum(float *a, const float *b, const float *wa, const float *wb, int S, int D, float eps, int device) {
    gpu_device_ctx_t *ctx = g4_ctx(device); if (!ctx) return 0;
    g4k_norm2_sum<<<S, 256, 0, ctx->stream>>>(a, b, wa, wb, D, eps);
    return gpu_ok(gpuGetLastError(), "g4 norm2_sum");
}

int g4gpu_gelu_mul(float *g, const float *u, int S, int F, int gs, int us, int device) {
    gpu_device_ctx_t *ctx = g4_ctx(device); if (!ctx) return 0;
    size_t n = (size_t)S * F;
    unsigned blocks = (unsigned)((n + 255) / 256); if (blocks > 65535u * 4) blocks = 65535u * 4;
    g4k_gelu_mul<<<blocks, 256, 0, ctx->stream>>>(g, u, F, gs, us, S);
    return gpu_ok(gpuGetLastError(), "g4 gelu_mul");
}

int g4gpu_gelu_mul_merged(float *h, const float *gu, int S, int F, int device) {
    gpu_device_ctx_t *ctx = g4_ctx(device); if (!ctx) return 0;
    size_t n = (size_t)S * F;
    unsigned blocks = (unsigned)((n + 255) / 256); if (blocks > 65535u * 4) blocks = 65535u * 4;
    g4k_gelu_mul_merged<<<blocks, 256, 0, ctx->stream>>>(h, gu, F, S);
    return gpu_ok(gpuGetLastError(), "g4 gelu_mul_merged");
}

int g4gpu_softcap(float *x, int n, float cap, int device) {
    gpu_device_ctx_t *ctx = g4_ctx(device); if (!ctx) return 0;
    g4k_softcap<<<(n + 255) / 256, 256, 0, ctx->stream>>>(x, n, cap);
    return gpu_ok(gpuGetLastError(), "g4 softcap");
}

int g4gpu_qkv(float *q, void *qh, const float *k, const float *v, void *kc, void *vc,
              const float *qn, const float *kn, const float *cos_t, const float *sin_t,
              int S, int p0, int H, int nkv, int HD, int n_rot, int slots, float eps, int device) {
    gpu_device_ctx_t *ctx = g4_ctx(device); if (!ctx) return 0;
    dim3 grid((unsigned)S, (unsigned)(H + nkv));
    g4k_qkv<<<grid, 128, (size_t)HD * sizeof(float), ctx->stream>>>(q, (__half *)qh, k, v, (__half *)kc, (__half *)vc,
        qn, kn, cos_t, sin_t, p0, H, nkv, HD, n_rot, slots, eps);
    return gpu_ok(gpuGetLastError(), "g4 qkv");
}

int g4gpu_attn_prefill(float *out, const void *qh, const void *kc, const void *vc,
                       int S, int p0, int H, int nkv, int HD, int slots, int n_swa, int device) {
    gpu_device_ctx_t *ctx = g4_ctx(device); if (!ctx) return 0;
    if (HD == 256) return g4_attn_prefill_launch<256>(ctx, out, qh, kc, vc, S, p0, H, nkv, slots, n_swa);
    if (HD == 512) return g4_attn_prefill_launch<512>(ctx, out, qh, kc, vc, S, p0, H, nkv, slots, n_swa);
    return 0;
}

/* scratch for the decode partials: [H][nsplit] m, l and [H][nsplit][HD] acc */
int g4gpu_attn_decode(float *out, const float *q, const void *kc, const void *vc, int pos,
                      int H, int nkv, int HD, int slots, int n_swa, float *scratch, size_t scratch_floats,
                      int device) {
    gpu_device_ctx_t *ctx = g4_ctx(device); if (!ctx) return 0;
    const int G = H / nkv;
    int lo = n_swa > 0 ? (pos - n_swa + 1 > 0 ? pos - n_swa + 1 : 0) : 0;
    int n = pos - lo + 1;
    int nsplit = (n + 63) / 64;
    int want = (160 + nkv - 1) / nkv;
    if (nsplit > want) nsplit = want;
    if (nsplit < 1) nsplit = 1;
    size_t need = (size_t)H * nsplit * (2 + HD);
    if (need > scratch_floats) return 0;
    float *pm = scratch, *pl = pm + (size_t)H * nsplit, *pacc = pl + (size_t)H * nsplit;
    dim3 grid((unsigned)nkv, (unsigned)nsplit);
#define G4D(HDV, GV) if (HD == HDV && G == GV) { \
        g4k_attn_decode<HDV, GV><<<grid, 128, 0, ctx->stream>>>(pm, pl, pacc, q, (const __half *)kc, (const __half *)vc, \
                                                               pos, nkv, slots, n_swa, nsplit); } else
    G4D(256, 1) G4D(256, 2) G4D(256, 4) G4D(256, 8) G4D(512, 1) G4D(512, 2) G4D(512, 4) G4D(512, 8)
    { return 0; }
#undef G4D
    if (!gpu_ok(gpuGetLastError(), "g4 attn decode")) return 0;
    g4k_attn_combine<<<H, 128, 0, ctx->stream>>>(out, pm, pl, pacc, HD, nsplit);
    return gpu_ok(gpuGetLastError(), "g4 attn combine");
}

int g4gpu_router(float *logits, const float *xr, const float *Wr, int S, int D, int E, int device) {
    gpu_device_ctx_t *ctx = g4_ctx(device); if (!ctx) return 0;
    g4k_router<<<S, 256, (size_t)D * sizeof(float), ctx->stream>>>(logits, xr, Wr, D, E);
    return gpu_ok(gpuGetLastError(), "g4 router");
}

int g4gpu_topk(int *ids, float *wts, const float *logits, const float *escale, int S, int E, int K, int device) {
    gpu_device_ctx_t *ctx = g4_ctx(device); if (!ctx) return 0;
    if (K > 32) return 0;
    g4k_topk<<<S, 32, 0, ctx->stream>>>(ids, wts, logits, escale, E, K);
    return gpu_ok(gpuGetLastError(), "g4 topk");
}

int g4gpu_moe_decode(float *y, const float *x, const void *Wgu, size_t gu_row_bytes, const void *Wd, size_t d_row_bytes,
                     const int *ids, const float *wts, int K, int D, int F, float *gu, float *h, int device) {
    gpu_device_ctx_t *ctx = g4_ctx(device); if (!ctx) return 0;
    dim3 g1((unsigned)((2 * F + 7) / 8), (unsigned)K);
    g4k_moe_gemv_gu<<<g1, 256, (size_t)D * sizeof(float), ctx->stream>>>(gu, x, (const uint8_t *)Wgu, gu_row_bytes, D, 2 * F, ids);
    if (!gpu_ok(gpuGetLastError(), "g4 moe gu")) return 0;
    if (!g4gpu_gelu_mul_merged(h, gu, K, F, device)) return 0;
    g4k_moe_gemv_down<<<(D + 7) / 8, 256, 0, ctx->stream>>>(y, h, (const uint8_t *)Wd, d_row_bytes, F, D, ids, wts, K);
    return gpu_ok(gpuGetLastError(), "g4 moe down");
}

int g4gpu_gather(float *xg, const float *x, const int *src, int n, int D, int device) {
    gpu_device_ctx_t *ctx = g4_ctx(device); if (!ctx) return 0;
    if (n < 1) return 1;
    g4k_gather<<<n, 256, 0, ctx->stream>>>(xg, x, src, D);
    return gpu_ok(gpuGetLastError(), "g4 gather");
}

int g4gpu_moe_combine(float *y, const float *dn, const int *pidx, const float *wts, int S, int K, int D, int device) {
    gpu_device_ctx_t *ctx = g4_ctx(device); if (!ctx) return 0;
    g4k_moe_combine<<<S, 256, 0, ctx->stream>>>(y, dn, pidx, wts, K, D);
    return gpu_ok(gpuGetLastError(), "g4 moe combine");
}

/* A tensor handle viewing rows [r0, r0+rows) of a resident tensor (no copy).
 * Free with plain free(). */
void *g4gpu_tensor_view(void *base, size_t r0, int rows) {
    picolm_gpu_tensor_t *b = (picolm_gpu_tensor_t *)base;
    if (!b) return NULL;
    picolm_gpu_tensor_t *v = (picolm_gpu_tensor_t *)malloc(sizeof(picolm_gpu_tensor_t));
    if (!v) return NULL;
    *v = *b;
    v->weights = (uint8_t *)b->weights + r0 * b->row_bytes;
    v->O = rows;
    v->tracked = 0;
    return v;
}

size_t g4gpu_tensor_row_bytes(void *t) { return t ? ((picolm_gpu_tensor_t *)t)->row_bytes : 0; }

} /* extern "C" */
