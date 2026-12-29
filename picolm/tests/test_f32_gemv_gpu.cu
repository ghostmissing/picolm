/* test_f32_gemv_gpu: picolm_f32_gemv_block (the S == 1 F32 matmul: MoE router
 * at decode, SSM alpha/beta) against a CPU reference that sums the float
 * products exactly (long double) and rounds once. The kernel sums in double,
 * like the prefill router kernel, so it must land within one float ulp of the
 * reference even when the terms cancel; a float sum misses by far more.
 * Covers the router shapes, a row_map (SSM head map) and cancelling rows.
 *
 *   make test-f32-gemv-gpu && ./test_f32_gemv_gpu */
#include "backend_gpu_kernels.cuh"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
static uint32_t rng = 7;
static float frand(void) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return (rng % 20001) / 10000.0f - 1.0f; }

static int run(int I, int O, int use_map, int cancel) {
    float *w = (float *)malloc((size_t)O * I * 4), *x = (float *)malloc((size_t)I * 4);
    float *y = (float *)malloc((size_t)O * 4);
    int *map = (int *)malloc((size_t)O * 4);
    for (int i = 0; i < I; i++) x[i] = frand() * (1 + (i % 7));
    for (int o = 0; o < O; o++) {
        float *r = w + (size_t)o * I;
        for (int i = 0; i < I; i++) r[i] = frand() * 0.05f;
        /* cancelling rows: big terms that sum to near zero, the router's near-tie case */
        if (cancel) for (int i = 0; i + 1 < I; i += 2) if (fabsf(x[i + 1]) > 0.1f) { r[i] = frand() * 4; r[i + 1] = -r[i] * x[i] / x[i + 1] + frand() * 1e-4f; }
        map[o] = O - 1 - o;
    }
    float *dw, *dx, *dy; int *dm;
    cudaMalloc(&dw, (size_t)O * I * 4); cudaMalloc(&dx, (size_t)I * 4); cudaMalloc(&dy, (size_t)O * 4); cudaMalloc(&dm, (size_t)O * 4);
    cudaMemcpy(dw, w, (size_t)O * I * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x, (size_t)I * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dm, map, (size_t)O * 4, cudaMemcpyHostToDevice);
    picolm_f32_gemv_block<<<(unsigned)O, 128>>>(dy, dx, dw, I, O, use_map ? dm : NULL);
    cudaError_t e = cudaDeviceSynchronize();
    cudaMemcpy(y, dy, (size_t)O * 4, cudaMemcpyDeviceToHost);
    int bad = 0, exact = 0; double worst = 0;
    for (int o = 0; o < O; o++) {
        const float *r = w + (size_t)(use_map ? map[o] : o) * I;
        long double s = 0, sa = 0;
        for (int i = 0; i < I; i++) { volatile float p = r[i] * x[i]; s += p; sa += fabsl((long double)p); }
        const float ref = (float)s;
        const double err = fabs((double)y[o] - (double)ref);
        const double tol = ldexp(fabs((double)ref), -23) + 1e-12 * (double)sa;
        if (err > tol) bad++;
        if (y[o] == ref) exact++;
        if (err / (tol > 0 ? tol : 1) > worst) worst = err / (tol > 0 ? tol : 1);
    }
    printf("I=%5d O=%4d map=%d cancel=%d: %s, %d/%d exact, worst err/tol %.3g%s\n", I, O, use_map, cancel,
           e == cudaSuccess && !bad ? "ok" : "FAIL", exact, O, worst, e != cudaSuccess ? " (CUDA error)" : "");
    cudaFree(dw); cudaFree(dx); cudaFree(dy); cudaFree(dm);
    free(w); free(x); free(y); free(map);
    return e != cudaSuccess || bad;
}

int main(void) {
    int fail = 0;
    fail |= run(2048, 256, 0, 0);   /* Qwen MoE router */
    fail |= run(4096, 128, 0, 0);   /* glm4moe router */
    fail |= run(5120, 160, 0, 0);
    fail |= run(2048, 32, 1, 0);    /* SSM alpha/beta with head map */
    fail |= run(2048, 256, 0, 1);
    fail |= run(4096, 128, 0, 1);
    fail |= run(2048, 32, 1, 1);
    printf(fail ? "FAIL\n" : "all ok\n");
    return fail;
}
