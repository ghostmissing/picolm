/* test_volta_fused_gemm: experimental/volta_fused_gemm (fused Q8_0 / Q4_K / Q6_K
 * dequant + fp16 tensor-core GEMM for Volta).
 *
 *   ./test_volta_fused_gemm [check]  correctness, odd/tail and target shapes:
 *     1. against a CPU F32 oracle (quant.c dequantize_row weights, f32
 *        activations, double sums): max_rel_err = max |y - ref| / max |ref|
 *        over the checked outputs, <= 3e-3 for Q8_0 and <= 2e-2 for the
 *        K-quants; also reported: worst |y - ref| / sum |terms|;
 *     2. bit-identical to picolm's dequantise + h16 GEMM path
 *        (picolm_dequant_f16_launch, picolm_f32_to_f16_launch,
 *        picolm_h16_gemm_launch) on every output, and all outputs finite
 *        (y starts as NaN).
 *   ./test_volta_fused_gemm small    the same on small shapes only (for
 *                                    compute-sanitizer memcheck / racecheck)
 *   ./test_volta_fused_gemm bench [qtype]  timing on K=5120, M in {128, 512, 1024, 2048},
 *                                    N in {5120, 14336, 32768}: fused vs
 *                                    dequantise + h16 GEMM vs dequantise + cuBLAS.
 *   make test-volta-fused-gemm */
#include "backend_gpu_kernels.cuh"
#include "experimental/volta_fused_gemm.h"
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <vector>
extern "C" {
#include "quant.h"
}
extern "C" int picolm_iq3xxs_vdec_enabled(void) { return 1; }

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); exit(2); } } while (0)

static uint32_t rs = 4242;
static uint32_t rnd() { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static uint16_t f2h(float f) { __half h = __float2half(f); return *(uint16_t *)&h; }

static const char *qname(int qt) { return qt == 8 ? "Q8_0" : qt == 12 ? "Q4_K" : "Q6_K"; }
static int qblk(int qt) { return qt == 8 ? 34 : qt == 12 ? 144 : 210; }
static int qper(int qt) { return qt == 8 ? 32 : 256; }

/* Random quantized rows with sane block scales. */
static void gen_w(std::vector<uint8_t> &w, int qt, int I, int O) {
    const int blk = qblk(qt), nb = I / qper(qt), rb = nb * blk;
    w.resize((size_t)O * rb);
    for (auto &b : w) b = (uint8_t)(rnd() >> 11);
    for (int o = 0; o < O; o++) for (int bi = 0; bi < nb; bi++) {
        uint8_t *b = &w[(size_t)o * rb + (size_t)bi * blk];
        uint16_t d = f2h(0.002f + (rnd() % 100) * 1e-4f), m = f2h(0.001f + (rnd() % 100) * 1e-4f);
        if (qt == 14) memcpy(b + 208, &d, 2);
        else { memcpy(b, &d, 2); if (qt == 12) memcpy(b + 2, &m, 2); }
    }
}

/* One correctness case. ys > O checks the output stride; big puts one value
 * past fp16's range into every third activation row. full: check every output
 * against the oracle, else nsamp sampled outputs plus the last row and column. */
static int check(int qt, int S, int I, int O, int ys = 0, int big = 0, int nsamp = 3000) {
    const int rb = I / qper(qt) * qblk(qt), ld = ys > 0 ? ys : O;
    std::vector<uint8_t> w;
    gen_w(w, qt, I, O);
    /* oracle weights: rows dequantised on first use */
    std::vector<float> wf((size_t)O * I);
    std::vector<char> wdone(O, 0);
    auto wrow = [&](int o) -> const float * {
        if (!wdone[o]) { dequantize_row(&w[(size_t)o * rb], &wf[(size_t)o * I], I, (gguf_type_t)qt); wdone[o] = 1; }
        return &wf[(size_t)o * I];
    };
    std::vector<float> x((size_t)S * I);
    for (auto &v : x) v = (rnd() % 20001) / 10000.0f - 1.0f;
    if (big) for (int s = 0; s < S; s += 3) x[(size_t)s * I + rnd() % I] = 1.0e5f + (rnd() % 1000);

    void *dw; float *dx, *dyf, *dyh, *dsc, *dsc2; __half *dx16, *dx16b, *dw16;
    CK(cudaMalloc(&dw, w.size())); CK(cudaMalloc(&dx, x.size() * 4));
    CK(cudaMalloc(&dyf, (size_t)S * ld * 4)); CK(cudaMalloc(&dyh, (size_t)S * ld * 4));
    CK(cudaMalloc(&dx16, x.size() * 2)); CK(cudaMalloc(&dx16b, x.size() * 2)); CK(cudaMalloc(&dw16, (size_t)O * I * 2));
    CK(cudaMalloc(&dsc, (size_t)S * 4)); CK(cudaMalloc(&dsc2, (size_t)S * 4));
    CK(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(dyf, 0xff, (size_t)S * ld * 4)); CK(cudaMemset(dyh, 0xff, (size_t)S * ld * 4));
    int ok = vfg_f32_to_f16_launch(0, dx16, dsc, dx, S, I, 0) &&
             vfg_gemm_launch(0, dyf, dw, qt, rb, dx16, dsc, S, I, O, ys);
    int okh = picolm_dequant_f16_launch(0, dw16, dw, qt, I, O, rb) && picolm_f32_to_f16_launch(0, dx16b, dsc2, dx, S, I, 0) &&
              picolm_h16_gemm_launch(0, dyh, dw16, dx16b, dsc2, S, I, O, ld);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    std::vector<float> yf((size_t)S * ld), yh((size_t)S * ld);
    CK(cudaMemcpy(yf.data(), dyf, yf.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(yh.data(), dyh, yh.size() * 4, cudaMemcpyDeviceToHost));

    size_t nonfinite = 0, diff = 0, pad_touched = 0;
    for (int s = 0; s < S; s++) for (int o = 0; o < ld; o++) {
        const size_t i = (size_t)s * ld + o;
        if (o >= O) { uint32_t u; memcpy(&u, &yf[i], 4); if (u != 0xffffffffu) pad_touched++; continue; }
        if (!isfinite(yf[i])) nonfinite++;
        if (memcmp(&yf[i], &yh[i], 4)) diff++;
    }
    const int full = (double)S * O * I <= 4e9;
    double max_err = 0, max_ref = 0, worst_terms = 0;
    auto one = [&](int s, int o) {
        double ref = 0, mag = 0;
        const float *wr = wrow(o);
        for (int i = 0; i < I; i++) { const double t = (double)wr[i] * x[(size_t)s * I + i]; ref += t; mag += fabs(t); }
        const double err = fabs((double)yf[(size_t)s * ld + o] - ref);
        if (err > max_err) max_err = err;
        if (fabs(ref) > max_ref) max_ref = fabs(ref);
        if (mag > 0 && err / mag > worst_terms) worst_terms = err / mag;
    };
    if (full) {
        for (int s = 0; s < S; s++) for (int o = 0; o < O; o++) one(s, o);
    } else {
        for (int k = 0; k < nsamp; k++) one(rnd() % S, rnd() % O);
        for (int o = 0; o < O; o += 97) one(S - 1, o);
        for (int s = 0; s < S; s += 13) one(s, O - 1);
    }
    const double rel = max_err / (max_ref > 0 ? max_ref : 1), tol = qt == 8 ? 3e-3 : 2e-2;
    const int pass = ok && okh && nonfinite == 0 && diff == 0 && pad_touched == 0 && rel <= tol;
    printf("%s %-4s S=%-5d I=%-5d O=%-6d ys=%-6d%s %s  max_rel_err %.2e (tol %.0e)  err/sum|terms| %.1e  vs h16: %s  nonfinite %zu\n",
           pass ? "ok  " : "FAIL", qname(qt), S, I, O, ld, big ? " big" : "    ", full ? "full   " : "sampled",
           rel, tol, worst_terms, diff ? "DIFFER" : "bit-identical", nonfinite);
    if (diff) printf("     %zu of %zu outputs differ from the h16 path\n", diff, (size_t)S * O);
    if (pad_touched) printf("     %zu padding floats written\n", pad_touched);
    cudaFree(dw); cudaFree(dx); cudaFree(dyf); cudaFree(dyh); cudaFree(dx16); cudaFree(dx16b); cudaFree(dw16);
    cudaFree(dsc); cudaFree(dsc2);
    return !pass;
}

/* ---- benchmark ---- */
__global__ void h2f_rows(float *y, const __half *h, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        y[i] = __half2float(h[i]);
}

static cublasHandle_t cub;
static float time_ms(int reps, void (*fn)(void *), void *arg) {
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    fn(arg); fn(arg); CK(cudaDeviceSynchronize());
    cudaEventRecord(a);
    for (int r = 0; r < reps; r++) fn(arg);
    cudaEventRecord(b); cudaEventSynchronize(b);
    float ms; cudaEventElapsedTime(&ms, a, b);
    CK(cudaGetLastError());
    cudaEventDestroy(a); cudaEventDestroy(b);
    return ms / reps;
}
struct bctx {
    int qt, S, I, O, rb;
    void *w; float *x, *y, *sc; __half *x16, *w16, *y16;
};
static void f_conv(void *p) { bctx *c = (bctx *)p; vfg_f32_to_f16_launch(0, c->x16, c->sc, c->x, c->S, c->I, 0); }
static void f_fused_gemm(void *p) { bctx *c = (bctx *)p; vfg_gemm_launch(0, c->y, c->w, c->qt, c->rb, c->x16, c->sc, c->S, c->I, c->O, c->O); }
static void f_fused(void *p) { f_conv(p); f_fused_gemm(p); }
static void f_deq(void *p) { bctx *c = (bctx *)p; picolm_dequant_f16_launch(0, c->w16, c->w, c->qt, c->I, c->O, c->rb); }
static void f_h16_gemm(void *p) { bctx *c = (bctx *)p; picolm_h16_gemm_launch(0, c->y, c->w16, c->x16, c->sc, c->S, c->I, c->O, c->O); }
static void f_h16(void *p) {
    bctx *c = (bctx *)p; f_deq(p);
    picolm_f32_to_f16_launch(0, c->x16, c->sc, c->x, c->S, c->I, 0); f_h16_gemm(p);
}
static void f_cub32_gemm(void *p) {
    bctx *c = (bctx *)p; const float one = 1.0f, zero = 0.0f;
    cublasGemmEx(cub, CUBLAS_OP_T, CUBLAS_OP_N, c->O, c->S, c->I, &one, c->w16, CUDA_R_16F, c->I, c->x16, CUDA_R_16F, c->I,
                 &zero, c->y, CUDA_R_32F, c->O, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}
static void f_cub16_gemm(void *p) {
    bctx *c = (bctx *)p; const __half one = __float2half(1.0f), zero = __float2half(0.0f);
    cublasGemmEx(cub, CUBLAS_OP_T, CUBLAS_OP_N, c->O, c->S, c->I, &one, c->w16, CUDA_R_16F, c->I, c->x16, CUDA_R_16F, c->I,
                 &zero, c->y16, CUDA_R_16F, c->O, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}
/* cuBLAS paths: the activations are all |x| <= 1 here, so the xscale rescale
 * picolm applies after a cuBLAS GEMM is a no-op and is left out. */
static void f_cub32(void *p) { f_deq(p); f_conv(p); f_cub32_gemm(p); }
static void f_cub16(void *p) {
    bctx *c = (bctx *)p; f_deq(p); f_conv(p); f_cub16_gemm(p);
    h2f_rows<<<1024, 256>>>(c->y, c->y16, (size_t)c->S * c->O);
}

static void bench(int only) {
    cublasCreate(&cub);
    cudaDeviceProp prop; cudaGetDeviceProperties(&prop, 0);
    printf("%s, %d SMs\n", prop.name, prop.multiProcessorCount);
    printf("end-to-end: f32 activations in, f32 outputs out (incl. the activation fp16 conversion and, for the\n"
           "non-fused paths, the weight dequantisation). TFLOPS = 2*M*N*K / time.\n");
    printf("%-4s %5s %5s %6s | %8s %6s | %8s %6s | %8s %6s | %8s %6s || %7s %7s %7s %7s %7s\n", "type", "M", "K", "N",
           "fused ms", "TF", "h16 ms", "TF", "cb32 ms", "TF", "cb16 ms", "TF", "deq", "h16gemm", "cb32gm", "cb16gm", "fusedgm");
    const int Ms[] = {128, 512, 1024, 2048}, Ns[] = {5120, 14336, 32768}, qts[] = {8, 12, 14};
    const int K = 5120;
    for (int qt : qts) for (int N : Ns) {
        if (only && qt != only) continue;
        bctx c; c.qt = qt; c.I = K; c.O = N; c.rb = K / qper(qt) * qblk(qt);
        std::vector<uint8_t> w; gen_w(w, qt, K, N);
        const int Smax = 2048;
        std::vector<float> x((size_t)Smax * K);
        for (auto &v : x) v = (rnd() % 20001) / 10000.0f - 1.0f;
        CK(cudaMalloc(&c.w, w.size())); CK(cudaMalloc(&c.x, x.size() * 4)); CK(cudaMalloc(&c.y, (size_t)Smax * N * 4));
        CK(cudaMalloc(&c.sc, Smax * 4)); CK(cudaMalloc(&c.x16, x.size() * 2)); CK(cudaMalloc(&c.w16, (size_t)N * K * 2));
        CK(cudaMalloc(&c.y16, (size_t)Smax * N * 2));
        CK(cudaMemcpy(c.w, w.data(), w.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(c.x, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
        for (int M : Ms) {
            c.S = M;
            const double fl = 2.0 * M * (double)N * K;
            const int reps = fl > 2e11 ? 5 : fl > 5e10 ? 10 : 20;
            f_deq(&c); f_conv(&c);
            const float tf = time_ms(reps, f_fused, &c), th = time_ms(reps, f_h16, &c);
            const float t32 = time_ms(reps, f_cub32, &c), t16 = time_ms(reps, f_cub16, &c);
            const float td = time_ms(reps, f_deq, &c), thg = time_ms(reps, f_h16_gemm, &c);
            const float t32g = time_ms(reps, f_cub32_gemm, &c), t16g = time_ms(reps, f_cub16_gemm, &c);
            const float tfg = time_ms(reps, f_fused_gemm, &c);
            auto T = [&](float ms) { return fl / (ms * 1e-3) / 1e12; };
            printf("%-4s %5d %5d %6d | %8.3f %6.1f | %8.3f %6.1f | %8.3f %6.1f | %8.3f %6.1f || %7.3f %7.3f %7.3f %7.3f %7.3f\n",
                   qname(qt), M, K, N, tf, T(tf), th, T(th), t32, T(t32), t16, T(t16), td, thg, t32g, t16g, tfg);
            fflush(stdout);
        }
        cudaFree(c.w); cudaFree(c.x); cudaFree(c.y); cudaFree(c.sc); cudaFree(c.x16); cudaFree(c.w16); cudaFree(c.y16);
    }
    cublasDestroy(cub);
}

int main(int argc, char **argv) {
    fp16_table_init();   /* quant.c's dequantisers read fp16 through its lookup table */
    const char *mode = argc > 1 ? argv[1] : "check";
    if (!strcmp(mode, "bench")) { bench(argc > 2 ? atoi(argv[2]) : 0); return 0; }
    const int small = !strcmp(mode, "small");
    int f = 0;
    const int qts[] = {8, 12, 14};
    for (int qt : qts) {
        /* odd / tail shapes, all three CTA tiles, output stride, fp16-range rescale */
        f |= check(qt, 1, 256, 1);
        f |= check(qt, 7, 512, 129, 131);
        f |= check(qt, 130, 256, 3, 0, 1);
        f |= check(qt, 129, 1024, 1027);
        f |= check(qt, 300, 512, 2600, 0, 1);
        f |= check(qt, 100, 256, 20485, 20488);     /* 256 x 128 CTAs (>= 80 of them, S <= 128) */
        f |= check(qt, 257, 256, 5123, 0, 1);       /* 128 x 256 CTAs (>= 80 of them) */
        if (qt == 8) f |= check(qt, 33, 32 * 7, 200); /* Q8_0: I not a multiple of 256, odd block count */
        if (qt == 14) f |= check(qt, 45, 256 * 3, 77); /* Q6_K: odd block count, rows 2-byte aligned */
        if (small) continue;
        f |= check(qt, 1585, 5120, 1000);
        /* target shapes, sampled against the oracle, bit-compared in full */
        const int Ms[] = {128, 512, 1024, 2048}, Ns[] = {5120, 14336, 32768};
        for (int M : Ms) for (int N : Ns) f |= check(qt, M, 5120, N, 0, 0, 1500);
    }
    printf(f ? "FAILED\n" : "all ok\n");
    return f;
}
