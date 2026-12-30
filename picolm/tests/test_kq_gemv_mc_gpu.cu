/* test_kq_gemv_mc_gpu: the small-batch Q4_K/Q5_K/Q6_K GEMV
 * (picolm_kquant_gemv_mc_launch, S = 2..8) must give, for every row c, exactly
 * the floats of the decode GEMV (picolm_kquant_gemv_w_launch) on row c. Also
 * prints the time of one S-row pass against one S=1 pass.
 *
 *   make test-kq-gemv-mc-gpu && ./test_kq_gemv_mc_gpu */
#include "backend_gpu_kernels.cuh"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static uint32_t rng = 7;
static uint32_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; }
static float time_ms(cudaEvent_t a, cudaEvent_t b) { float ms; cudaEventSynchronize(b); cudaEventElapsedTime(&ms, a, b); return ms; }

static int run(int which, int S, int I, int O, int ys_pad) {
    const int bsz = which == 6 ? 210 : which == 5 ? 176 : 144, ns = I / 256, rb = ns * bsz, ys = O + ys_pad;
    uint8_t *w = (uint8_t *)malloc((size_t)O * rb);
    for (size_t i = 0; i < (size_t)O * rb; i++) w[i] = rnd();
    for (size_t k = 0; k < (size_t)O * ns; k++) {   /* finite fp16 scales */
        uint8_t *b = w + k * bsz;
        if (which == 6) { b[208] = rnd(); b[209] = 0x10 + rnd() % 0x10; }
        else { b[0] = rnd(); b[1] = 0x10 + rnd() % 0x10; b[2] = rnd(); b[3] = 0x10 + rnd() % 0x10; }
    }
    int8_t *xq = (int8_t *)malloc((size_t)S * I); float *xd = (float *)malloc((size_t)S * ns * 4);
    for (size_t i = 0; i < (size_t)S * I; i++) xq[i] = rnd() % 255 - 127;
    for (size_t k = 0; k < (size_t)S * ns; k++) xd[k] = (rnd() % 1000 + 1) / 1e5f;
    void *dw; int8_t *dq; float *dd, *dy, *dy1;
    cudaMalloc(&dw, (size_t)O * rb); cudaMalloc(&dq, (size_t)S * I); cudaMalloc(&dd, (size_t)S * ns * 4);
    cudaMalloc(&dy, (size_t)S * ys * 4); cudaMalloc(&dy1, (size_t)S * O * 4);
    cudaMemcpy(dw, w, (size_t)O * rb, cudaMemcpyHostToDevice); cudaMemcpy(dq, xq, (size_t)S * I, cudaMemcpyHostToDevice);
    cudaMemcpy(dd, xd, (size_t)S * ns * 4, cudaMemcpyHostToDevice);
    cudaMemset(dy, 0xFF, (size_t)S * ys * 4);   /* NaN: catches rows never written */
    int ok = picolm_kquant_gemv_mc_launch(which, 0, dy, dq, dd, dw, S, I, O, rb, ys);
    for (int c = 0; c < S; c++)
        picolm_kquant_gemv_w_launch(which, 0, dy1 + (size_t)c * O, dq + (size_t)c * I, dd + (size_t)c * ns, dw, I, O, rb);
    cudaEvent_t a, b, e; cudaEventCreate(&a); cudaEventCreate(&b); cudaEventCreate(&e);
    const int reps = 20;
    cudaEventRecord(a);
    for (int r = 0; r < reps; r++) picolm_kquant_gemv_w_launch(which, 0, dy1, dq, dd, dw, I, O, rb);
    cudaEventRecord(b);
    for (int r = 0; r < reps; r++) picolm_kquant_gemv_mc_launch(which, 0, dy, dq, dd, dw, S, I, O, rb, ys);
    cudaEventRecord(e);
    const float t1 = time_ms(a, b) / reps, tS = time_ms(b, e) / reps;
    /* the timed S=1 loop overwrote row 0 of dy1 with row 0's result again: same values */
    float *hy = (float *)malloc((size_t)S * ys * 4), *hy1 = (float *)malloc((size_t)S * O * 4);
    cudaMemcpy(hy, dy, (size_t)S * ys * 4, cudaMemcpyDeviceToHost); cudaMemcpy(hy1, dy1, (size_t)S * O * 4, cudaMemcpyDeviceToHost);
    cudaError_t err = cudaGetLastError();
    long bad = 0;
    for (int c = 0; c < S; c++)
        for (int o = 0; o < O; o++)
            if (memcmp(&hy[(size_t)c * ys + o], &hy1[(size_t)c * O + o], 4)) bad++;
    const int fail = !ok || err != cudaSuccess || bad;
    printf("Q%d_K S=%d I=%-5d O=%-5d ys=%-5d  S=1 %.3f ms  S=%d %.3f ms (%.2fx)  mismatches %ld  %s\n",
           which, S, I, O, ys, t1, S, tS, tS / t1, bad, err != cudaSuccess ? cudaGetErrorString(err) : fail ? "FAIL" : "ok");
    cudaFree(dw); cudaFree(dq); cudaFree(dd); cudaFree(dy); cudaFree(dy1);
    free(w); free(xq); free(xd); free(hy); free(hy1);
    return fail;
}

int main() {
    int f = 0;
    for (int which = 4; which <= 6; which++) {
        f |= run(which, 2, 256, 9, 0);          /* tail rows, one super-block */
        f |= run(which, 3, 1024, 130, 3);       /* strided y */
        f |= run(which, 8, 8192, 1024, 0);      /* wpr 2 */
        for (int S = 2; S <= 8; S++) f |= run(which, S, 5120, 32768, 0);
        f |= run(which, 4, 32768, 5120, 0);
    }
    printf(f ? "FAILED\n" : "all ok\n");
    return f;
}
