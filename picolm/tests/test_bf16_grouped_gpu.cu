/* test_bf16_grouped_gpu: picolm_bf16_gemv_grouped (the grouped S == 1 BF16
 * product: GLM-5 MLA k_b/v_b per head at decode) against a CPU reference that
 * sums the float products exactly (long double) and rounds once. The kernel
 * sums in double, so it must land within one float ulp of the reference.
 * Covers the MLA shapes, a ragged I and O, and cancelling rows.
 *
 *   make test-bf16-grouped-gpu && ./test_bf16_grouped_gpu */
#include "backend_gpu_kernels.cuh"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
static uint32_t rng = 11;
static float frand(void) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return (rng % 20001) / 10000.0f - 1.0f; }
static uint16_t to_bf16(float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t)(u >> 16); }   /* truncate */
static float from_bf16(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; }

static int run(int G, int I, int O, int cancel) {
    const size_t nw = (size_t)G * O * I;
    uint16_t *w = (uint16_t *)malloc(nw * 2);
    float *x = (float *)malloc((size_t)G * I * 4), *y = (float *)malloc((size_t)G * O * 4);
    for (size_t i = 0; i < (size_t)G * I; i++) x[i] = frand() * (1 + (i % 7));
    for (int g = 0; g < G; g++) for (int o = 0; o < O; o++) {
        uint16_t *r = w + ((size_t)g * O + o) * I;
        const float *xg = x + (size_t)g * I;
        for (int i = 0; i < I; i++) r[i] = to_bf16(frand() * 0.05f);
        if (cancel) for (int i = 0; i + 1 < I; i += 2) if (fabsf(xg[i + 1]) > 0.1f) {
            const float a = from_bf16(to_bf16(frand() * 4));
            r[i] = to_bf16(a);
            r[i + 1] = to_bf16(-a * xg[i] / xg[i + 1]);
        }
    }
    uint16_t *dw; float *dx, *dy;
    cudaMalloc(&dw, nw * 2); cudaMalloc(&dx, (size_t)G * I * 4); cudaMalloc(&dy, (size_t)G * O * 4);
    cudaMemcpy(dw, w, nw * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x, (size_t)G * I * 4, cudaMemcpyHostToDevice);
    cudaMemset(dy, 0xff, (size_t)G * O * 4);   /* NaN: an output the kernel skips fails */
    picolm_bf16_gemv_grouped<<<dim3((unsigned)((O + 3) / 4), (unsigned)G), 128>>>(dy, dx, dw, I, O, I * 2);
    cudaError_t e = cudaDeviceSynchronize();
    cudaMemcpy(y, dy, (size_t)G * O * 4, cudaMemcpyDeviceToHost);
    int bad = 0, exact = 0; double worst = 0;
    for (int g = 0; g < G; g++) for (int o = 0; o < O; o++) {
        const uint16_t *r = w + ((size_t)g * O + o) * I;
        const float *xg = x + (size_t)g * I;
        long double s = 0, sa = 0;
        for (int i = 0; i < I; i++) { volatile float p = xg[i] * from_bf16(r[i]); s += p; sa += fabsl((long double)p); }
        const float ref = (float)s, got = y[(size_t)g * O + o];
        const double err = fabs((double)got - (double)ref);
        const double tol = ldexp(fabs((double)ref), -23) + 1e-12 * (double)sa;
        if (!(err <= tol)) bad++;
        if (got == ref) exact++;
        if (err / (tol > 0 ? tol : 1) > worst) worst = err / (tol > 0 ? tol : 1);
    }
    printf("G=%3d I=%4d O=%4d cancel=%d: %s, %d/%d exact, worst err/tol %.3g%s\n", G, I, O, cancel,
           e == cudaSuccess && !bad ? "ok" : "FAIL", exact, G * O, worst, e != cudaSuccess ? " (CUDA error)" : "");
    cudaFree(dw); cudaFree(dx); cudaFree(dy);
    free(w); free(x); free(y);
    return e != cudaSuccess || bad;
}

int main(void) {
    int fail = 0;
    fail |= run(64, 192, 512, 0);   /* MLA k_b: nope dim -> kv_lora, per head */
    fail |= run(64, 512, 256, 0);   /* MLA v_b: kv_lora -> v_head */
    fail |= run(128, 128, 512, 0);
    fail |= run(3, 100, 7, 0);      /* ragged: I not a multiple of 32, O not of 4 */
    fail |= run(64, 192, 512, 1);
    fail |= run(64, 512, 256, 1);
    printf(fail ? "FAIL\n" : "all ok\n");
    return fail;
}
