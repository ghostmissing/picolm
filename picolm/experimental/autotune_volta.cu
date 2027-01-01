/* autotune_volta.cu -- standalone GPU sweep for picolm's Q8_0 matmul dispatch.
 *
 * What it measures on the local CUDA GPU (written for Volta sm_70, runs on any
 * sm_70+; it adds no flag and changes no kernel):
 *
 *   gemv      decode GEMV, S = 1. picolm_q8_0_gemv is fixed at GEMV_WARPS = 4
 *             warps on one row, GEMV_VDR = 2 ints per thread (compile-time
 *             constants in backend_gpu_kernels.cuh), so the tuner carries its
 *             own templated copy of that kernel (same thread split, loads and
 *             reduction as picolm_q8_0_gemv_mc) and sweeps warps W in {1,2,4,8},
 *             rows per block R in {1,2,4} and VDR in {2,4}. picolm's own kernel
 *             is timed as the baseline.
 *   gemv_mc   S = 2..8 (speculative verify, short chunks). Baseline:
 *             picolm_q8_0_gemv_mc_launch (W = 4, R = S >= 3 ? 2 : 1). Candidates:
 *             the templated kernel at R in {1,2,4} x W in {2,4,8}. Also NC = 12
 *             and 16 against the HMMA path, i.e. whether PICOLM_Q8_GEMV_MC_MAX
 *             (8) is the right cut.
 *   prefill   S = 9..512 on Volta: picolm_q8_q8_matmul_hmma (split-K target
 *             320 blocks in backend_gpu_host_core.cu; candidates off/160/320/640)
 *             against the dequant-to-fp16 + dense GEMM path
 *             (picolm_dequant_f16_launch + picolm_f32_to_f16_launch +
 *             picolm_h16_gemm_launch) that PICOLM_H16_MIN (128) switches on.
 *             Both are picolm's own kernels, launched the way the host code
 *             launches them; the crossover gives the H16_MIN for this GPU.
 *   h2d       page-locked host-to-device copy rate at expert-sized buffers,
 *             for the PICOLM_MOE_SPLIT / PICOLM_MOE_CACHE cost model in
 *             autotune_emit.py.
 *
 * Every candidate is validated before it is timed: outputs of sampled rows (all
 * columns up to 16) against a double-precision host product of the same
 * quantised operands. A candidate over tolerance is reported "valid": false and
 * never timed. Timing: 3 warmup passes, then the median of N samples, each
 * sample the mean of L back-to-back launches cycling through enough weight
 * copies that no sample is served from L2.
 *
 *   ./picolm-autotune-gpu [--out gpu.json] [--quick] [--reps N] [--inject-bad]
 */
#include "backend_gpu_kernels.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <functional>
#include <vector>

/* backend_gpu_kernels-cuda.o references this switch from the host side. */
extern "C" int picolm_iq3xxs_vdec_enabled(void) { return 1; }

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "autotune-gpu: %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); exit(3); } } while (0)

static const int Q8B = 34;   /* bytes per Q8_0 block */

/* ---------------------------------------------------------------- candidate GEMV */

__device__ __forceinline__ int cand_get_int_b2(const uint8_t *x, int i) {   /* 2-byte aligned int load */
    const uint16_t *p = (const uint16_t *)x;
    return (int)((uint32_t)p[2 * i] | ((uint32_t)p[2 * i + 1] << 16));
}

/* NC activation rows x R weight rows per block, W warps, VDR ints per thread per
 * 32-value block. With NC = 1, W = 4, R = 1, VDR = 2 this is the thread split of
 * picolm_q8_0_gemv. bad != 0 (smoke test only) drops the last weight block. */
template <int NC, int R, int W, int VDR>
__global__ void __launch_bounds__(32 * W)
cand_q8_gemv(float *y, const int8_t *xq, const float *xd, const uint8_t *w, int I, int O, int rb, int ys, int bad) {
    constexpr int TPB = 8 / VDR;                 /* threads per 32-value block */
    constexpr int BPI = W * 32 / TPB;            /* blocks per iteration */
    const int o0 = (int)blockIdx.x * R;
    if (o0 >= O) return;
    const int lane = (int)(threadIdx.x & 31), warp = (int)(threadIdx.x >> 5);
    const int tid = warp * 32 + lane;
    const int nb = I / 32 - (bad ? 1 : 0);
    const int kbx0 = tid / TPB, kqs = VDR * (tid % TPB);
    const uint8_t *wrow[R];
#pragma unroll
    for (int r = 0; r < R; r++) wrow[r] = w + (size_t)(o0 + r < O ? o0 + r : O - 1) * rb;
    float sumf[R][NC];
#pragma unroll
    for (int r = 0; r < R; r++)
#pragma unroll
        for (int c = 0; c < NC; c++) sumf[r][c] = 0.0f;
    for (int kbx = kbx0; kbx < nb; kbx += BPI) {
        float wd[R];
        int wv[R][VDR];
#pragma unroll
        for (int r = 0; r < R; r++) {
            const uint8_t *b = wrow[r] + (size_t)kbx * Q8B;
            wd[r] = __half2float(__ushort_as_half((unsigned short)(b[0] | (b[1] << 8))));
#pragma unroll
            for (int i = 0; i < VDR; i++) wv[r][i] = cand_get_int_b2(b + 2, kqs + i);
        }
#pragma unroll
        for (int c = 0; c < NC; c++) {
            const int8_t *xp = xq + (size_t)c * I + (size_t)kbx * 32 + 4 * kqs;
            int xv[VDR];
            if (VDR == 4) { const int4 v = *(const int4 *)xp; xv[0] = v.x; xv[1] = v.y; xv[VDR > 2 ? 2 : 0] = v.z; xv[VDR > 3 ? 3 : 0] = v.w; }
            else          { const int2 v = *(const int2 *)xp; xv[0] = v.x; xv[1] = v.y; }
            const float xdv = xd[(size_t)c * (I / 32) + kbx];
#pragma unroll
            for (int r = 0; r < R; r++) {
                int acc = 0;
#pragma unroll
                for (int i = 0; i < VDR; i++) acc = __dp4a(wv[r][i], xv[i], acc);
                sumf[r][c] += wd[r] * xdv * (float)acc;
            }
        }
    }
    __shared__ float red[R * NC][W > 1 ? W - 1 : 1][32];
    if (W > 1 && warp > 0) {
#pragma unroll
        for (int r = 0; r < R; r++)
#pragma unroll
            for (int c = 0; c < NC; c++) red[r * NC + c][warp - 1][lane] = sumf[r][c];
    }
    if (W > 1) __syncthreads();
    if (warp > 0) return;
#pragma unroll
    for (int r = 0; r < R; r++)
#pragma unroll
        for (int c = 0; c < NC; c++) {
            float s = sumf[r][c];
            for (int k = 0; k < W - 1; k++) s += red[r * NC + c][k][lane];
            for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
            if (lane == 0 && o0 + r < O) y[(size_t)c * ys + o0 + r] = s;
        }
}

template <int NC, int R, int W, int VDR>
static void cand_launch(cudaStream_t st, float *y, const int8_t *xq, const float *xd, const uint8_t *w,
                        int I, int O, int bad) {
    cand_q8_gemv<NC, R, W, VDR><<<(unsigned)((O + R - 1) / R), 32 * W, 0, st>>>(y, xq, xd, w, I, O, I / 32 * Q8B, O, bad);
}

typedef void (*cand_fn)(cudaStream_t, float *, const int8_t *, const float *, const uint8_t *, int, int, int);
struct cand_t { int nc, r, w, vdr; cand_fn fn; };

#define C1(R, W, V) { 1, R, W, V, cand_launch<1, R, W, V> }
static const cand_t k_gemv_cands[] = {
    C1(1, 1, 2), C1(1, 2, 2), C1(1, 4, 2), C1(1, 8, 2), C1(2, 1, 2), C1(2, 2, 2), C1(2, 4, 2), C1(2, 8, 2),
    C1(4, 1, 2), C1(4, 2, 2), C1(4, 4, 2), C1(4, 8, 2),
    C1(1, 1, 4), C1(1, 2, 4), C1(1, 4, 4), C1(1, 8, 4), C1(2, 1, 4), C1(2, 2, 4), C1(2, 4, 4), C1(2, 8, 4),
    C1(4, 1, 4), C1(4, 2, 4), C1(4, 4, 4), C1(4, 8, 4),
};
#define CM(NC) { NC, 1, 2, 2, cand_launch<NC, 1, 2, 2> }, { NC, 1, 4, 2, cand_launch<NC, 1, 4, 2> }, \
               { NC, 1, 8, 2, cand_launch<NC, 1, 8, 2> }, { NC, 2, 2, 2, cand_launch<NC, 2, 2, 2> }, \
               { NC, 2, 4, 2, cand_launch<NC, 2, 4, 2> }, { NC, 2, 8, 2, cand_launch<NC, 2, 8, 2> }, \
               { NC, 4, 2, 2, cand_launch<NC, 4, 2, 2> }, { NC, 4, 4, 2, cand_launch<NC, 4, 4, 2> }, \
               { NC, 4, 8, 2, cand_launch<NC, 4, 8, 2> }
static const cand_t k_mc_cands[] = { CM(2), CM(3), CM(4), CM(6), CM(8) };
/* Beyond PICOLM_Q8_GEMV_MC_MAX: does a wider GEMV still beat the HMMA tile? */
static const cand_t k_wide_cands[] = {
    { 12, 1, 4, 2, cand_launch<12, 1, 4, 2> }, { 12, 2, 4, 2, cand_launch<12, 2, 4, 2> },
    { 16, 1, 4, 2, cand_launch<16, 1, 4, 2> }, { 16, 2, 4, 2, cand_launch<16, 2, 4, 2> },
};

/* ---------------------------------------------------------------- host helpers */

static uint32_t g_rs = 0x2545F491u;
static uint32_t rnd() { g_rs ^= g_rs << 13; g_rs ^= g_rs >> 17; g_rs ^= g_rs << 5; return g_rs; }
static float rndf() { return (float)(rnd() >> 8) / 8388608.0f - 1.0f; }
static uint16_t f2h(float f) { __half h = __float2half(f); uint16_t u; memcpy(&u, &h, 2); return u; }
static float h2f(uint16_t u) { __half h; memcpy(&h, &u, 2); return __half2float(h); }

static int g_reps = 15, g_quick = 0, g_inject = 0;
static FILE *J;
static bool j_first = true;
static void jsep() { if (!j_first) fputs(",\n", J); j_first = false; }

struct shape_t { int I, O; const char *role; };
/* A 24B-class dense layer (hidden 5120): attention Q/O, K/V, FFN gate|up, down. */
static const shape_t k_shapes[] = { {5120, 4096, "attn_q"}, {5120, 1024, "attn_kv"}, {5120, 32768, "ffn_up"}, {32768, 5120, "ffn_down"} };
static const shape_t k_pf_shapes[] = { {5120, 4096, "attn_q"}, {5120, 32768, "ffn_up"}, {32768, 5120, "ffn_down"} };

/* One weight matrix with enough device copies (>= 64 MB in all) that cycling
 * through them keeps every timed launch out of L2. */
struct weights_t {
    int I, O, rb, ncopy;
    std::vector<uint8_t> h;
    std::vector<uint8_t *> d;
};

static void weights_make(weights_t &wt, int I, int O) {
    wt.I = I; wt.O = O; wt.rb = I / 32 * Q8B;
    const size_t bytes = (size_t)O * wt.rb;
    wt.h.resize(bytes);
    for (int o = 0; o < O; o++)
        for (int b = 0; b < I / 32; b++) {
            uint8_t *p = &wt.h[(size_t)o * wt.rb + (size_t)b * Q8B];
            const uint16_t d = f2h((0.5f + 0.5f * fabsf(rndf())) * 0.05f / 127.0f);
            memcpy(p, &d, 2);
            for (int j = 0; j < 32; j++) p[2 + j] = (uint8_t)(int8_t)((int)(rnd() % 255u) - 127);
        }
    wt.ncopy = (int)std::max<size_t>(1, std::min<size_t>(16, ((size_t)64 << 20) / bytes + 1));
    wt.d.resize(wt.ncopy);
    for (int c = 0; c < wt.ncopy; c++) {
        CK(cudaMalloc(&wt.d[c], bytes));
        CK(cudaMemcpy(wt.d[c], wt.h.data(), bytes, cudaMemcpyHostToDevice));
    }
}

static void weights_free(weights_t &wt) {
    for (auto p : wt.d) cudaFree(p);
    wt.d.clear(); wt.h.clear();
}

static double wval(const weights_t &wt, int o, int i) {
    const uint8_t *p = &wt.h[(size_t)o * wt.rb + (size_t)(i / 32) * Q8B];
    uint16_t d; memcpy(&d, p, 2);
    return (double)h2f(d) * (double)(int8_t)p[2 + i % 32];
}

/* Rows to validate: both ends (R-block and tile edges) plus a random spread. */
static std::vector<int> sample_rows(int O) {
    std::vector<int> v;
    for (int i = 0; i < 8 && i < O; i++) { v.push_back(i); v.push_back(O - 1 - i); }
    for (int i = 0; i < 112; i++) v.push_back((int)(rnd() % (unsigned)O));
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return v;
}

/* Activations: float x (S x I) on the device, and its Q8_0 form from picolm's
 * own quantiser, copied back for the quantised reference. */
struct acts_t {
    int S, I;
    std::vector<float> xf;
    std::vector<int8_t> xq;
    std::vector<float> xd;
    float *d_x = nullptr; int8_t *d_xq = nullptr; float *d_xd = nullptr;
    size_t xq_bytes = 0, xd_bytes = 0;
};

static void acts_make(acts_t &a, int S, int I, cudaStream_t st) {
    a.S = S; a.I = I;
    const int Sp = (S + 127) & ~127;                /* the HMMA tile reads whole 128-row tiles */
    a.xf.resize((size_t)S * I);
    for (auto &v : a.xf) v = rndf();
    a.xq_bytes = (size_t)Sp * I; a.xd_bytes = (size_t)Sp * (I / 32) * sizeof(float);
    CK(cudaMalloc(&a.d_x, (size_t)S * I * sizeof(float)));
    CK(cudaMalloc(&a.d_xq, a.xq_bytes));
    CK(cudaMalloc(&a.d_xd, a.xd_bytes));
    CK(cudaMemcpy(a.d_x, a.xf.data(), (size_t)S * I * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemset(a.d_xq, 0, a.xq_bytes));
    CK(cudaMemset(a.d_xd, 0, a.xd_bytes));
    picolm_quantize_q8_0<<<dim3((unsigned)(I / 32), (unsigned)S), 32, 32 * sizeof(float), st>>>(a.d_xq, a.d_xd, a.d_x, I, S);
    CK(cudaStreamSynchronize(st));
    a.xq.resize((size_t)S * I); a.xd.resize((size_t)S * (I / 32));
    CK(cudaMemcpy(a.xq.data(), a.d_xq, a.xq.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(a.xd.data(), a.d_xd, a.xd.size() * sizeof(float), cudaMemcpyDeviceToHost));
}

static void acts_free(acts_t &a) { cudaFree(a.d_x); cudaFree(a.d_xq); cudaFree(a.d_xd); a.d_x = nullptr; a.d_xq = nullptr; a.d_xd = nullptr; }

/* Worst error over sampled rows and up to 16 columns, in units of
 * tol * sum|w*x| (+1e-6); <= 1 passes. quantised: reference on the Q8_0
 * activations (GEMV/HMMA); otherwise on the float activations (fp16 path). */
static double validate(const weights_t &wt, const acts_t &a, int S, const float *d_y, int ys, bool quantised, double tol) {
    std::vector<float> y((size_t)S * ys);
    CK(cudaMemcpy(y.data(), d_y, y.size() * sizeof(float), cudaMemcpyDeviceToHost));
    const std::vector<int> rows = sample_rows(wt.O);
    const int ncol = std::min(S, 16);
    double worst = 0;
    std::vector<double> wr(wt.I);
    for (int o : rows) {
        for (int i = 0; i < wt.I; i++) wr[i] = wval(wt, o, i);
        for (int k = 0; k < ncol; k++) {
            const int c = ncol == S ? k : (int)((long)k * (S - 1) / (ncol - 1));
            double s = 0, m = 0;
            for (int i = 0; i < wt.I; i++) {
                const double xv = quantised ? (double)a.xd[(size_t)c * (wt.I / 32) + i / 32] * a.xq[(size_t)c * wt.I + i]
                                            : (double)a.xf[(size_t)c * wt.I + i];
                s += wr[i] * xv; m += fabs(wr[i] * xv);
            }
            const double e = fabs((double)y[(size_t)c * ys + o] - s) / (m * tol + 1e-6);
            if (e != e) return 1e30;                 /* NaN output (y starts as NaN) */
            if (e > worst) worst = e;
        }
    }
    return worst;
}

/* Median over g_reps samples; each sample is L launches of f(copy index). */
static double time_ms(cudaStream_t st, int ncopy, const std::function<void(int)> &f, double est_ms = 0.05) {
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    for (int i = 0; i < 3; i++) f(i % ncopy);
    CK(cudaStreamSynchronize(st));
    const int L = std::max(1, std::min(50, (int)(1.0 / est_ms)));
    std::vector<double> t;
    int k = 0;
    for (int s = 0; s < g_reps; s++) {
        CK(cudaEventRecord(e0, st));
        for (int l = 0; l < L; l++) f(k++ % ncopy);
        CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1));
        float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
        t.push_back(ms / L);
    }
    CK(cudaGetLastError());
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

/* ---------------------------------------------------------------- section: gemv S=1 */

static void section_gemv(cudaStream_t st) {
    const int ns = g_quick ? 2 : 4;
    const int nc = (int)(sizeof k_gemv_cands / sizeof k_gemv_cands[0]);
    std::vector<double> tot(nc, 0.0);
    std::vector<bool> ok(nc, true);
    double base_tot = 0;
    fputs("  \"gemv\": {\n    \"default\": {\"warps\": 4, \"rows_per_block\": 1, \"vdr\": 2},\n    \"points\": [\n", J);
    j_first = true;
    for (int s = 0; s < ns; s++) {
        const shape_t sh = k_shapes[s];
        weights_t wt; weights_make(wt, sh.I, sh.O);
        acts_t a; acts_make(a, 1, sh.I, st);
        float *y; CK(cudaMalloc(&y, (size_t)sh.O * sizeof(float)));
        const double est = (double)sh.O * wt.rb / 800e6;   /* ms at ~800 GB/s */
        /* baseline: picolm's kernel */
        CK(cudaMemset(y, 0xff, (size_t)sh.O * sizeof(float)));
        picolm_q8_0_gemv<<<(unsigned)sh.O, 32 * GEMV_WARPS, 0, st>>>(y, a.d_xq, a.d_xd, wt.d[0], sh.I, sh.O, wt.rb, sh.O);
        CK(cudaStreamSynchronize(st));
        const double berr = validate(wt, a, 1, y, sh.O, true, 1e-5);
        const double bms = time_ms(st, wt.ncopy, [&](int c) {
            picolm_q8_0_gemv<<<(unsigned)sh.O, 32 * GEMV_WARPS, 0, st>>>(y, a.d_xq, a.d_xd, wt.d[c], sh.I, sh.O, wt.rb, sh.O); }, est);
        base_tot += bms;
        jsep();
        fprintf(J, "      {\"shape\": \"%s\", \"I\": %d, \"O\": %d, \"kernel\": \"picolm_q8_0_gemv\", \"valid\": %s, \"err\": %.3g, \"ms\": %.5f, \"gbps\": %.1f}",
                sh.role, sh.I, sh.O, berr <= 1 ? "true" : "false", berr, bms, (double)sh.O * wt.rb / (bms * 1e6));
        for (int k = 0; k < nc + (g_inject ? 1 : 0); k++) {
            const bool inj = k == nc;
            const cand_t &cd = inj ? k_gemv_cands[2] : k_gemv_cands[k];
            CK(cudaMemset(y, 0xff, (size_t)sh.O * sizeof(float)));
            cd.fn(st, y, a.d_xq, a.d_xd, wt.d[0], sh.I, sh.O, inj ? 1 : 0);
            CK(cudaStreamSynchronize(st)); CK(cudaGetLastError());
            const double err = validate(wt, a, 1, y, sh.O, true, 1e-5);
            jsep();
            if (!(err <= 1.0)) {
                if (!inj) ok[k] = false;
                fprintf(J, "      {\"shape\": \"%s\", \"I\": %d, \"O\": %d, \"warps\": %d, \"rows_per_block\": %d, \"vdr\": %d, \"valid\": false, \"err\": %.3g%s}",
                        sh.role, sh.I, sh.O, cd.w, cd.r, cd.vdr, err, inj ? ", \"injected_bug\": true" : "");
                continue;
            }
            const double ms = time_ms(st, wt.ncopy, [&](int c) { cd.fn(st, y, a.d_xq, a.d_xd, wt.d[c], sh.I, sh.O, 0); }, est);
            tot[k] += ms;
            fprintf(J, "      {\"shape\": \"%s\", \"I\": %d, \"O\": %d, \"warps\": %d, \"rows_per_block\": %d, \"vdr\": %d, \"valid\": true, \"err\": %.3g, \"ms\": %.5f, \"gbps\": %.1f}",
                    sh.role, sh.I, sh.O, cd.w, cd.r, cd.vdr, err, ms, (double)sh.O * wt.rb / (ms * 1e6));
        }
        cudaFree(y); acts_free(a); weights_free(wt);
    }
    int bi = -1;
    for (int k = 0; k < nc; k++) if (ok[k] && (bi < 0 || tot[k] < tot[bi])) bi = k;
    fprintf(J, "\n    ],\n    \"layer_ms_default\": %.5f,\n", base_tot);
    if (bi >= 0)
        fprintf(J, "    \"best\": {\"warps\": %d, \"rows_per_block\": %d, \"vdr\": %d, \"layer_ms\": %.5f}\n  },\n",
                k_gemv_cands[bi].w, k_gemv_cands[bi].r, k_gemv_cands[bi].vdr, tot[bi]);
    else
        fputs("    \"best\": null\n  },\n", J);
}

/* ---------------------------------------------------------------- section: gemv_mc S=2..8 */

static void section_gemv_mc(cudaStream_t st) {
    static const int Ss[] = { 2, 3, 4, 6, 8 };
    const int nc = (int)(sizeof k_mc_cands / sizeof k_mc_cands[0]);
    const int ns = g_quick ? 1 : 3;
    fputs("  \"gemv_mc\": {\n    \"default\": \"warps 4, rows_per_block = S >= 3 ? 2 : 1\",\n    \"points\": [\n", J);
    j_first = true;
    std::vector<double> best_ms(5, 1e300), base_ms(5, 0.0);
    std::vector<int> best_k(5, -1);
    std::vector<std::vector<double>> tot(5, std::vector<double>(nc, 0.0));
    std::vector<std::vector<bool>> ok(5, std::vector<bool>(nc, true));
    for (int s = 0; s < ns; s++) {
        const shape_t sh = k_pf_shapes[s];
        weights_t wt; weights_make(wt, sh.I, sh.O);
        acts_t a; acts_make(a, 8, sh.I, st);
        float *y; CK(cudaMalloc(&y, (size_t)8 * sh.O * sizeof(float)));
        const double est = (double)sh.O * wt.rb / 700e6;
        for (int si = 0; si < 5; si++) {
            const int S = Ss[si];
            CK(cudaMemset(y, 0xff, (size_t)8 * sh.O * sizeof(float)));
            picolm_q8_0_gemv_mc_launch(st, y, a.d_xq, a.d_xd, wt.d[0], S, sh.I, sh.O, wt.rb, sh.O);
            CK(cudaStreamSynchronize(st));
            const double berr = validate(wt, a, S, y, sh.O, true, 1e-5);
            const double bms = time_ms(st, wt.ncopy, [&](int c) {
                picolm_q8_0_gemv_mc_launch(st, y, a.d_xq, a.d_xd, wt.d[c], S, sh.I, sh.O, wt.rb, sh.O); }, est);
            base_ms[si] += bms;
            jsep();
            fprintf(J, "      {\"shape\": \"%s\", \"S\": %d, \"kernel\": \"picolm_q8_0_gemv_mc_launch\", \"valid\": %s, \"err\": %.3g, \"ms\": %.5f}",
                    sh.role, S, berr <= 1 ? "true" : "false", berr, bms);
            for (int k = 0; k < nc; k++) {
                const cand_t &cd = k_mc_cands[k];
                if (cd.nc != S) continue;
                CK(cudaMemset(y, 0xff, (size_t)8 * sh.O * sizeof(float)));
                cd.fn(st, y, a.d_xq, a.d_xd, wt.d[0], sh.I, sh.O, 0);
                CK(cudaStreamSynchronize(st)); CK(cudaGetLastError());
                const double err = validate(wt, a, S, y, sh.O, true, 1e-5);
                jsep();
                if (!(err <= 1.0)) {
                    ok[si][k] = false;
                    fprintf(J, "      {\"shape\": \"%s\", \"S\": %d, \"warps\": %d, \"rows_per_block\": %d, \"valid\": false, \"err\": %.3g}",
                            sh.role, S, cd.w, cd.r, err);
                    continue;
                }
                const double ms = time_ms(st, wt.ncopy, [&](int c) { cd.fn(st, y, a.d_xq, a.d_xd, wt.d[c], sh.I, sh.O, 0); }, est);
                tot[si][k] += ms;
                fprintf(J, "      {\"shape\": \"%s\", \"S\": %d, \"warps\": %d, \"rows_per_block\": %d, \"valid\": true, \"err\": %.3g, \"ms\": %.5f}",
                        sh.role, S, cd.w, cd.r, err, ms);
            }
        }
        cudaFree(y); acts_free(a); weights_free(wt);
    }
    fputs("\n    ],\n    \"best\": [\n", J);
    for (int si = 0; si < 5; si++) {
        for (int k = 0; k < nc; k++)
            if (k_mc_cands[k].nc == Ss[si] && ok[si][k] && tot[si][k] < best_ms[si]) { best_ms[si] = tot[si][k]; best_k[si] = k; }
        const int k = best_k[si];
        fprintf(J, "      {\"S\": %d, \"warps\": %d, \"rows_per_block\": %d, \"ms\": %.5f, \"default_ms\": %.5f, \"default_rows_per_block\": %d}%s\n",
                Ss[si], k >= 0 ? k_mc_cands[k].w : 0, k >= 0 ? k_mc_cands[k].r : 0, k >= 0 ? best_ms[si] : 0.0, base_ms[si],
                Ss[si] >= 3 ? 2 : 1, si < 4 ? "," : "");
    }
    fputs("    ]\n  },\n", J);
}

/* ---------------------------------------------------------------- section: prefill crossover */

/* picolm's Volta Q8_0 prefill below H16_MIN: memset + quantise + HMMA tile,
 * split-K when the grid is under `target` blocks (host_core uses 320). */
static void hmma_path(cudaStream_t st, float *y, float *splitk, const acts_t &a, const uint8_t *w,
                      int S, int I, int O, int rb, int target) {
    const int Sp = (S + 15) & ~15;
    cudaMemsetAsync(a.d_xq, 0, (size_t)Sp * I, st);
    cudaMemsetAsync(a.d_xd, 0, (size_t)Sp * (I / 32) * sizeof(float), st);
    picolm_quantize_q8_0<<<dim3((unsigned)(I / 32), (unsigned)S), 32, 32 * sizeof(float), st>>>(a.d_xq, a.d_xd, a.d_x, I, S);
    dim3 grid((unsigned)((O + 63) / 64), (unsigned)((S + 127) / 128));
    int splits = 1;
    const unsigned nb = grid.x * grid.y;
    if (target > 0 && nb < (unsigned)target) {
        splits = (int)((target + nb - 1) / nb);
        if (splits > I / 32 / 16) splits = I / 32 / 16;
        if (splits < 1) splits = 1;
    }
    if (splits > 1) {
        grid.z = (unsigned)splits;
        picolm_q8_q8_matmul_hmma<<<grid, 128, 0, st>>>(splitk, a.d_xq, a.d_xd, w, S, I, O, rb, O);
        const size_t n = (size_t)S * O;
        picolm_splitk_reduce<<<(unsigned)((n + 255) / 256 < 1024 ? (n + 255) / 256 : 1024), 256, 0, st>>>(y, splitk, splits, S, O, O);
    } else {
        picolm_q8_q8_matmul_hmma<<<grid, 128, 0, st>>>(y, a.d_xq, a.d_xd, w, S, I, O, rb, O);
    }
}

static void mc_path(cudaStream_t st, float *y, const acts_t &a, const uint8_t *w, int S, int I, int O, int rb, const cand_t *cd) {
    const int Sp = (S + 15) & ~15;
    cudaMemsetAsync(a.d_xq, 0, (size_t)Sp * I, st);
    cudaMemsetAsync(a.d_xd, 0, (size_t)Sp * (I / 32) * sizeof(float), st);
    picolm_quantize_q8_0<<<dim3((unsigned)(I / 32), (unsigned)S), 32, 32 * sizeof(float), st>>>(a.d_xq, a.d_xd, a.d_x, I, S);
    if (cd) cd->fn(st, y, a.d_xq, a.d_xd, w, I, O, 0);
    else picolm_q8_0_gemv_mc_launch(st, y, a.d_xq, a.d_xd, w, S, I, O, rb, O);
}

static bool h16_path(cudaStream_t st, float *y, __half *w16, __half *x16, float *xsc, const acts_t &a, const uint8_t *w,
                     int S, int I, int O, int rb) {
    return picolm_dequant_f16_launch(st, w16, w, 8 /* GGUF_TYPE_Q8_0 */, I, O, rb) &&
           picolm_f32_to_f16_launch(st, x16, xsc, a.d_x, S, I, 0) &&
           picolm_h16_gemm_launch(st, y, w16, x16, xsc, S, I, O, O);
}

static void section_prefill(cudaStream_t st) {
    std::vector<int> Ss = g_quick ? std::vector<int>{ 8, 16, 64, 128, 256 }
                                  : std::vector<int>{ 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 192, 256, 384, 512 };
    static const int targets[] = { 0, 160, 320, 640 };
    const int ns = g_quick ? 1 : 3;
    const int Smax = Ss.back();
    fputs("  \"prefill\": {\n    \"qtype\": \"Q8_0\",\n    \"default\": {\"h16_min\": 128, \"splitk_target\": 320, \"gemv_mc_max\": 8},\n    \"points\": [\n", J);
    j_first = true;
    const int nS = (int)Ss.size();
    /* per S, summed over shapes: [0..3] hmma per target, 4 h16, 5 mc default (S<=8), 6 wide GEMV (S 12/16) */
    std::vector<std::vector<double>> tot(nS, std::vector<double>(7, 0.0));
    std::vector<std::vector<bool>> ok(nS, std::vector<bool>(7, true));
    for (int s = 0; s < ns; s++) {
        const shape_t sh = k_pf_shapes[s];
        weights_t wt; weights_make(wt, sh.I, sh.O);
        acts_t a; acts_make(a, Smax, sh.I, st);
        float *y, *splitk, *xsc; __half *w16, *x16;
        CK(cudaMalloc(&y, (size_t)Smax * sh.O * sizeof(float)));
        CK(cudaMalloc(&splitk, (size_t)64 * Smax * sh.O * sizeof(float) > ((size_t)1 << 31) ? ((size_t)1 << 31) : (size_t)64 * Smax * sh.O * sizeof(float)));
        CK(cudaMalloc(&w16, (size_t)sh.O * sh.I * sizeof(__half)));
        CK(cudaMalloc(&x16, (size_t)Smax * sh.I * sizeof(__half)));
        CK(cudaMalloc(&xsc, ((size_t)2 * Smax + 64) * sizeof(float)));
        const size_t splitk_cap = std::min((size_t)64 * Smax * sh.O * sizeof(float), (size_t)1 << 31);
        for (int si = 0; si < nS; si++) {
            const int S = Ss[si];
            const double est = std::max(0.05, (double)sh.O * sh.I * S * 2 / 60e9);   /* ms at ~60 TFLOPS */
            auto record = [&](const char *path, int target, int slot, const std::function<void(int)> &f, bool quant, double tol) {
                CK(cudaMemset(y, 0xff, (size_t)S * sh.O * sizeof(float)));
                f(0);
                CK(cudaStreamSynchronize(st)); CK(cudaGetLastError());
                const double err = validate(wt, a, S, y, sh.O, quant, tol);
                jsep();
                if (!(err <= 1.0)) {
                    ok[si][slot] = false;
                    fprintf(J, "      {\"shape\": \"%s\", \"S\": %d, \"path\": \"%s\", \"splitk_target\": %d, \"valid\": false, \"err\": %.3g}",
                            sh.role, S, path, target, err);
                    return;
                }
                const double ms = time_ms(st, wt.ncopy, f, est);
                tot[si][slot] += ms;
                fprintf(J, "      {\"shape\": \"%s\", \"S\": %d, \"path\": \"%s\", \"splitk_target\": %d, \"valid\": true, \"err\": %.3g, \"ms\": %.5f}",
                        sh.role, S, path, target, err, ms);
            };
            for (int t = 0; t < 4; t++) {
                int splits_needed = 1;
                { const unsigned nb = (unsigned)(((sh.O + 63) / 64) * ((S + 127) / 128));
                  if (targets[t] > 0 && nb < (unsigned)targets[t]) splits_needed = std::min((int)((targets[t] + nb - 1) / nb), sh.I / 32 / 16); }
                if ((size_t)splits_needed * S * sh.O * sizeof(float) > splitk_cap) { ok[si][t] = false; continue; }
                record("hmma", targets[t], t, [&](int c) { hmma_path(st, y, splitk, a, wt.d[c], S, sh.I, sh.O, wt.rb, targets[t]); }, true, 2e-4);
            }
            if (sh.I % 256 == 0)
                record("h16", 0, 4, [&](int c) { h16_path(st, y, w16, x16, xsc, a, wt.d[c], S, sh.I, sh.O, wt.rb); }, false, 2e-4);
            else ok[si][4] = false;
            if (S <= 8) record("gemv_mc", 0, 5, [&](int c) { mc_path(st, y, a, wt.d[c], S, sh.I, sh.O, wt.rb, nullptr); }, true, 1e-5);
            else ok[si][5] = false;
            const cand_t *wide = nullptr;
            for (const cand_t &cd : k_wide_cands) if (cd.nc == S && cd.r == 2) wide = &cd;
            if (wide) record("gemv_wide", 0, 6, [&](int c) { mc_path(st, y, a, wt.d[c], S, sh.I, sh.O, wt.rb, wide); }, true, 1e-5);
            else ok[si][6] = false;
        }
        cudaFree(y); cudaFree(splitk); cudaFree(w16); cudaFree(x16); cudaFree(xsc);
        acts_free(a); weights_free(wt);
    }
    fputs("\n    ],\n    \"summary\": [\n", J);
    for (int si = 0; si < nS; si++) {
        fprintf(J, "      {\"S\": %d", Ss[si]);
        static const char *nm[7] = { "hmma_nosplit", "hmma_t160", "hmma_t320", "hmma_t640", "h16", "gemv_mc", "gemv_wide" };
        for (int k = 0; k < 7; k++)
            if (ok[si][k]) fprintf(J, ", \"%s\": %.5f", nm[k], tot[si][k]);
        fprintf(J, "}%s\n", si + 1 < nS ? "," : "");
    }
    fputs("    ]\n  },\n", J);
}

/* ---------------------------------------------------------------- section: h2d */

static void section_h2d(cudaStream_t st) {
    static const size_t mb[] = { 1, 4, 16, 64 };
    void *h, *d;
    CK(cudaMallocHost(&h, (size_t)64 << 20));
    CK(cudaMalloc(&d, (size_t)64 << 20));
    memset(h, 0x5a, (size_t)64 << 20);
    fputs("  \"h2d\": {\n    \"pinned\": true,\n    \"points\": [\n", J);
    for (size_t k = 0; k < sizeof mb / sizeof mb[0]; k++) {
        const size_t n = mb[k] << 20;
        const double ms = time_ms(st, 1, [&](int) { cudaMemcpyAsync(d, h, n, cudaMemcpyHostToDevice, st); }, (double)n / 10e6);
        fprintf(J, "      {\"mb\": %zu, \"ms\": %.4f, \"gbps\": %.2f}%s\n", mb[k], ms, (double)n / (ms * 1e6), k < 3 ? "," : "");
    }
    fputs("    ]\n  }\n", J);
    cudaFreeHost(h); cudaFree(d);
}

/* ---------------------------------------------------------------- main */

int main(int argc, char **argv) {
    const char *out = nullptr;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--quick")) g_quick = 1;
        else if (!strcmp(argv[i], "--reps") && i + 1 < argc) g_reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--inject-bad")) g_inject = 1;
        else { fprintf(stderr, "usage: %s [--out FILE] [--quick] [--reps N] [--inject-bad]\n", argv[0]); return 2; }
    }
    if (g_reps < 3) g_reps = 3;
    if (g_quick && g_reps > 7) g_reps = 7;
    cudaDeviceProp prop;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        fprintf(stderr, "autotune-gpu: no CUDA device\n");
        return 3;
    }
    if (prop.major < 7) { fprintf(stderr, "autotune-gpu: needs sm_70 or newer (dp4a + HMMA)\n"); return 3; }
    J = out ? fopen(out, "w") : stdout;
    if (!J) { perror(out); return 2; }
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    for (char *p = prop.name; *p; p++) if (*p == '"' || *p == '\\') *p = ' ';
    fprintf(J, "{\n  \"tool\": \"autotune_volta\",\n  \"gpu\": {\"name\": \"%s\", \"cc\": \"%d.%d\", \"sms\": %d, \"mem_mb\": %zu},\n"
               "  \"timing\": {\"warmup\": 3, \"reps\": %d, \"stat\": \"median\"},\n",
            prop.name, prop.major, prop.minor, prop.multiProcessorCount, (size_t)(prop.totalGlobalMem >> 20), g_reps);
    section_gemv(st);
    section_gemv_mc(st);
    if (prop.major == 7 && prop.minor == 0) section_prefill(st);
    else fputs("  \"prefill\": null,\n", J);
    section_h2d(st);
    fputs("}\n", J);
    if (out) fclose(J);
    cudaStreamDestroy(st);
    return 0;
}
