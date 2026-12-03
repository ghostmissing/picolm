/* test_iq3s_gemm_gpu: the IQ3_S GEMV (S == 1) and Volta tensor-core GEMM (S > 1)
 * against a double reference from quant.c's dequantize_row_iq3_s and the same
 * device-quantised Q8_K activations, so only the kernels' arithmetic is compared.
 *   make test-iq3s-gemm-gpu && ./test_iq3s_gemm_gpu */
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
static uint32_t rs = 777;
static uint32_t rnd() { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static uint16_t f2h(float f) { __half h = __float2half(f); return *(uint16_t *)&h; }

static int run(int S, int I, int O, int xs = 0) {  /* xs: floats between x rows (0: I) */
    const int xr = xs > 0 ? xs : I;
    const int rb = I / 256 * 110, ns = I / 256;
    std::vector<uint8_t> w((size_t)O * rb);
    for (auto &b : w) b = (uint8_t)(rnd() >> 11);
    for (int o = 0; o < O; o++) for (int bi = 0; bi < ns; bi++) {
        uint16_t d = f2h(0.002f + (rnd() % 100) * 1e-4f); memcpy(&w[(size_t)o * rb + (size_t)bi * 110], &d, 2);
    }
    std::vector<float> x((size_t)S * xr), y((size_t)S * O, NAN), wf(I);
    for (auto &v : x) v = (rnd() % 20001) / 10000.0f - 1.0f;
    void *dw; float *dx, *dy, *dxd; int8_t *dxq; int16_t *dbs;
    cudaMalloc(&dw, w.size()); cudaMalloc(&dx, x.size() * 4); cudaMalloc(&dy, y.size() * 4);
    cudaMalloc(&dxq, (size_t)S * I); cudaMalloc(&dxd, (size_t)S * ns * 4); cudaMalloc(&dbs, (size_t)S * ns * 32);
    cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaMemset(dy, 0xff, y.size() * 4);
    picolm_quantize_q8_K<<<dim3(ns, S), 256>>>(dxd, dxq, dbs, dx, I, S, xs);
    if (S == 1) picolm_iq3_s_gemv<<<(O + 7) / 8, 256>>>(dy, dxq, dxd, dw, I, O, rb);
    else picolm_iq3_s_q8_K_matmul_hmma<<<dim3((O + 63) / 64, (S + 127) / 128), 128>>>(dy, dxq, dxd, dw, S, I, O, rb, O);
    cudaError_t e = cudaDeviceSynchronize();
    std::vector<int8_t> xq((size_t)S * I); std::vector<float> xd((size_t)S * ns);
    cudaMemcpy(xq.data(), dxq, xq.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(xd.data(), dxd, xd.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
    double worst = 0; size_t bad = 0;
    for (int o = 0; o < O; o++) {
        dequantize_row_iq3_s(&w[(size_t)o * rb], wf.data(), I);
        for (int s = 0; s < S; s++) {
            double a = 0, mag = 0;
            for (int i = 0; i < I; i++) {
                const double t = (double)wf[i] * xq[(size_t)s * I + i] * xd[(size_t)s * ns + i / 256];
                a += t; mag += fabs(t);
            }
            const float g = y[(size_t)s * O + o];
            if (!isfinite(g)) { bad++; continue; }
            worst = fmax(worst, fabs(g - a) / (mag > 0 ? mag : 1));
        }
    }
    const int ok = e == cudaSuccess && bad == 0 && worst < 1e-5;
    printf("%-4s S=%-4d I=%-6d O=%-5d xs=%-5d worst err/sum|terms| %.1e nonfinite %zu %s\n", ok ? "ok" : "FAIL", S, I, O, xs, worst, bad,
           e == cudaSuccess ? "" : cudaGetErrorString(e));
    cudaFree(dw); cudaFree(dx); cudaFree(dy); cudaFree(dxq); cudaFree(dxd); cudaFree(dbs);
    return !ok;
}
int main(void) {
    fp16_table_init();
    int f = 0;
    f |= run(1, 5120, 17408);
    f |= run(1, 17408, 5120);
    f |= run(1, 5120, 6146);     /* O not a multiple of 4 */
    f |= run(7, 5120, 300);
    f |= run(130, 5120, 1000);   /* ragged S and O tiles */
    f |= run(512, 17408, 512);
    f |= run(261, 5120, 1024, 12288);   /* strided rows, as the SSM prefill passes them */
    printf(f ? "FAILED\n" : "all ok\n");
    return f;
}
