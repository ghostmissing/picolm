/* test_h16_gemm_gpu: the Volta prefill path that dequantises weights to fp16
 * (picolm_dequant_f16_launch) and multiplies with one dense fp16 tensor-core GEMM
 * (picolm_h16_gemm_launch), for Q8_0 / Q4_K / Q5_K / Q6_K / IQ3_S.
 *  1. the fp16 weights against quant.c's dequantize_row (fp16-rounded): exact;
 *  2. sampled outputs against a double product of the same fp16 W and X: pass
 *     <= 1e-5 of the row's sum |terms|, all outputs finite (y starts as NaN).
 *   make test-h16-gemm-gpu && ./test_h16_gemm_gpu */
#include "backend_gpu_kernels.cuh"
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
static uint32_t rs = 4242;
static uint32_t rnd() { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static uint16_t f2h(float f) { __half h = __float2half(f); return *(uint16_t *)&h; }
static float h2f(uint16_t u) { __half h; memcpy(&h, &u, 2); return __half2float(h); }
static float r16(float f) { return h2f(f2h(f)); }

static int run(int qt, const char *name, int S, int I, int O, int xs = 0, int big = 0) {
    const int blk = qt == 8 ? 34 : qt == 12 ? 144 : qt == 13 ? 176 : qt == 14 ? 210 : 110;
    const int per = qt == 8 ? 32 : 256, nb = I / per, rb = nb * blk;
    const int xr = xs > 0 ? xs : I;
    std::vector<uint8_t> w((size_t)O * rb);
    for (auto &b : w) b = (uint8_t)(rnd() >> 11);
    for (int o = 0; o < O; o++) for (int bi = 0; bi < nb; bi++) {   /* sane scales */
        uint8_t *b = &w[(size_t)o * rb + (size_t)bi * blk];
        uint16_t d = f2h(0.002f + (rnd() % 100) * 1e-4f), m = f2h(0.001f + (rnd() % 100) * 1e-4f);
        if (qt == 14) memcpy(b + 208, &d, 2);
        else { memcpy(b, &d, 2); if (qt == 12 || qt == 13) memcpy(b + 2, &m, 2); }
    }
    /* CPU reference weights, fp16-rounded */
    std::vector<float> wf((size_t)O * I);
    for (int o = 0; o < O; o++) dequantize_row(&w[(size_t)o * rb], &wf[(size_t)o * I], I, (gguf_type_t)qt);
    for (auto &v : wf) v = r16(v);
    std::vector<float> x((size_t)S * xr), y((size_t)S * O);
    for (auto &v : x) v = (rnd() % 20001) / 10000.0f - 1.0f;
    if (big) for (int s = 0; s < S; s += 3) x[(size_t)s * xr + rnd() % I] = 1.0e5f + (rnd() % 1000);   /* past fp16's range */
    void *dw; float *dx, *dy, *dsc; __half *dw16, *dx16;
    cudaMalloc(&dw, w.size()); cudaMalloc(&dx, x.size() * 4); cudaMalloc(&dy, y.size() * 4);
    cudaMalloc(&dw16, (size_t)O * I * 2); cudaMalloc(&dx16, (size_t)S * I * 2); cudaMalloc(&dsc, (size_t)S * 4);
    cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaMemset(dy, 0xff, y.size() * 4);
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    cudaEventRecord(a);
    int ok = picolm_dequant_f16_launch(0, dw16, dw, qt, I, O, rb) && picolm_f32_to_f16_launch(0, dx16, dsc, dx, S, I, xs) &&
             picolm_h16_gemm_launch(0, dy, dw16, dx16, dsc, S, I, O, O);
    cudaEventRecord(b); cudaEventSynchronize(b);
    float ms; cudaEventElapsedTime(&ms, a, b);
    cudaError_t e = cudaDeviceSynchronize();
    std::vector<uint16_t> w16((size_t)O * I);
    cudaMemcpy(w16.data(), dw16, w16.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
    size_t wbad = 0;
    for (size_t i = 0; i < w16.size(); i++)
        if (h2f(w16[i]) != wf[i]) {
            if (!wbad) printf("  first weight mismatch at row %zu col %zu: gpu %g cpu %g\n", i / I, i % I, h2f(w16[i]), wf[i]);
            wbad++;
        }
    double worst = 0; int nonfinite = 0;
    for (size_t i = 0; i < y.size(); i++) if (!isfinite(y[i])) nonfinite++;
    for (int k = 0; k < 400; k++) {
        const int s = rnd() % S, o = rnd() % O;
        double ref = 0, mag = 0;
        double mx = 0; for (int i = 0; i < I; i++) mx = fmax(mx, fabs(x[(size_t)s * xr + i]));
        const double sc = mx > 16384 ? exp2(ceil(log2(mx / 16384))) : 1.0;   /* as picolm_f32_to_f16_rows */
        for (int i = 0; i < I; i++) { const double t = (double)wf[(size_t)o * I + i] * r16((float)(x[(size_t)s * xr + i] / sc)) * sc; ref += t; mag += fabs(t); }
        const double err = fabs(y[(size_t)s * O + o] - ref) / (mag > 0 ? mag : 1);
        if (err > worst) worst = err;
    }
    const int pass = ok && e == cudaSuccess && wbad == 0 && nonfinite == 0 && worst <= 1e-5;
    printf("%s %-5s S=%-5d I=%-6d O=%-6d xs=%-6d%s weights %s  worst err/sum|terms| %.1e nonfinite %d  %.2f ms (%.1f TFLOPS)\n",
           pass ? "ok  " : "FAIL", name, S, I, O, xs, big ? " big" : "", wbad ? "MISMATCH" : "exact", worst, nonfinite, ms,
           2.0 * S * I * (double)O / (ms * 1e-3) / 1e12);
    cudaFree(dw); cudaFree(dx); cudaFree(dy); cudaFree(dw16); cudaFree(dx16); cudaFree(dsc);
    return !pass;
}

int main() {
    fp16_table_init();   /* quant.c's dequantisers read fp16 through its lookup table */
    int f = 0;
    f |= run(8, "Q8_0", 300, 4096, 1000);
    f |= run(8, "Q8_0", 300, 512, 2048, 0, 1);       /* activations past fp16's 65504 */
    f |= run(14, "Q6_K", 1585, 2048, 8192, 8192, 1);
    f |= run(12, "Q4_K", 257, 5120, 1027);
    f |= run(13, "Q5_K", 512, 5120, 2048, 6000);
    f |= run(14, "Q6_K", 129, 4096, 640);
    f |= run(21, "IQ3_S", 1585, 5120, 17408);
    f |= run(21, "IQ3_S", 2048, 17408, 5120);
    f |= run(12, "Q4_K", 2048, 4096, 14336);
    printf(f ? "FAILED\n" : "all ok\n");
    return f;
}
