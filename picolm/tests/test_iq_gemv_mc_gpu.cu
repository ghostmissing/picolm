/* test_iq_gemv_mc_gpu: the small-batch IQ GEMV (picolm_iq_gemv_mc_launch,
 * S = 2..8) must give, for every row c, exactly the floats of the decode
 * GEMV on row c: picolm_iq_gemv_launch (float x) for IQ2_XS / IQ3_XXS,
 * picolm_iq3_s_gemv (Q8_K) for IQ3_S, picolm_iq4nl_gemv_launch (Q8_0) for
 * IQ4_NL. Also prints the time of one S-row pass against one S=1 pass.
 *
 *   make test-iq-gemv-mc-gpu && ./test_iq_gemv_mc_gpu */
#include "backend_gpu_kernels.cuh"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static uint32_t rng = 7;
static uint32_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; }
static float time_ms(cudaEvent_t a, cudaEvent_t b) { float ms; cudaEventSynchronize(b); cudaEventElapsedTime(&ms, a, b); return ms; }

/* qt: 17 IQ2_XS (74 B / 256), 18 IQ3_XXS (98 B / 256), 21 IQ3_S (110 B / 256), 20 IQ4_NL (18 B / 32) */
static void s1(int qt, float *y, const float *x, const int8_t *xq, const float *xd, const void *w, int I, int O, int rb) {
    if (qt == 17 || qt == 18) picolm_iq_gemv_launch(qt, 0, y, x, w, I, O, rb);
    else if (qt == 21) picolm_iq3_s_gemv<<<(O + 7) / 8, 256>>>(y, xq, xd, w, I, O, rb);
    else picolm_iq4nl_gemv_launch(0, y, xq, xd, w, I, O, rb);
}

static int run(int qt, int S, int I, int O, int ys_pad, int xs_pad) {
    const int blk = qt == 20 ? 32 : 256, bsz = qt == 17 ? 74 : qt == 18 ? 98 : qt == 21 ? 110 : 18;
    const int nb = I / blk, rb = nb * bsz, ys = O + ys_pad, xs = I + xs_pad;
    const int q8blk = qt == 20 ? 32 : 256, nq = I / q8blk;   /* activation blocks per row */
    const char *name = qt == 17 ? "IQ2_XS" : qt == 18 ? "IQ3_XXS" : qt == 21 ? "IQ3_S" : "IQ4_NL";
    uint8_t *w = (uint8_t *)malloc((size_t)O * rb);
    for (size_t i = 0; i < (size_t)O * rb; i++) w[i] = rnd();
    for (size_t k = 0; k < (size_t)O * nb; k++) {   /* finite fp16 d at offset 0 */
        uint8_t *b = w + k * bsz;
        b[0] = rnd(); b[1] = 0x10 + rnd() % 0x10;
    }
    float *x = (float *)malloc((size_t)S * xs * 4);
    for (size_t i = 0; i < (size_t)S * xs; i++) x[i] = ((int)(rnd() % 2001) - 1000) / 250.0f;
    int8_t *xq = (int8_t *)malloc((size_t)S * I); float *xd = (float *)malloc((size_t)S * nq * 4);
    for (size_t i = 0; i < (size_t)S * I; i++) xq[i] = rnd() % 255 - 127;
    for (size_t k = 0; k < (size_t)S * nq; k++) xd[k] = (rnd() % 1000 + 1) / 1e5f;
    void *dw; int8_t *dq; float *dx, *dd, *dy, *dy1;
    cudaMalloc(&dw, (size_t)O * rb); cudaMalloc(&dq, (size_t)S * I); cudaMalloc(&dd, (size_t)S * nq * 4);
    cudaMalloc(&dx, (size_t)S * xs * 4); cudaMalloc(&dy, (size_t)S * ys * 4); cudaMalloc(&dy1, (size_t)S * O * 4);
    cudaMemcpy(dw, w, (size_t)O * rb, cudaMemcpyHostToDevice); cudaMemcpy(dq, xq, (size_t)S * I, cudaMemcpyHostToDevice);
    cudaMemcpy(dd, xd, (size_t)S * nq * 4, cudaMemcpyHostToDevice); cudaMemcpy(dx, x, (size_t)S * xs * 4, cudaMemcpyHostToDevice);
    cudaMemset(dy, 0xFF, (size_t)S * ys * 4);   /* NaN: catches rows never written */
    int ok = picolm_iq_gemv_mc_launch(qt, 0, dy, dx, xs, dq, dd, dw, S, I, O, rb, ys);
    for (int c = 0; c < S; c++)   /* S=1 float GEMV reads packed x: row c starts at dx + c * xs */
        s1(qt, dy1 + (size_t)c * O, dx + (size_t)c * xs, dq + (size_t)c * I, dd + (size_t)c * nq, dw, I, O, rb);
    cudaEvent_t a, b, e; cudaEventCreate(&a); cudaEventCreate(&b); cudaEventCreate(&e);
    const int reps = 20;
    cudaEventRecord(a);
    for (int r = 0; r < reps; r++) s1(qt, dy1, dx, dq, dd, dw, I, O, rb);
    cudaEventRecord(b);
    for (int r = 0; r < reps; r++) picolm_iq_gemv_mc_launch(qt, 0, dy, dx, xs, dq, dd, dw, S, I, O, rb, ys);
    cudaEventRecord(e);
    const float t1 = time_ms(a, b) / reps, tS = time_ms(b, e) / reps;
    /* the timed S=1 loop rewrote row 0 of dy1 with the same values */
    float *hy = (float *)malloc((size_t)S * ys * 4), *hy1 = (float *)malloc((size_t)S * O * 4);
    cudaMemcpy(hy, dy, (size_t)S * ys * 4, cudaMemcpyDeviceToHost); cudaMemcpy(hy1, dy1, (size_t)S * O * 4, cudaMemcpyDeviceToHost);
    cudaError_t err = cudaGetLastError();
    long bad = 0;
    for (int c = 0; c < S; c++)
        for (int o = 0; o < O; o++)
            if (memcmp(&hy[(size_t)c * ys + o], &hy1[(size_t)c * O + o], 4) || hy1[(size_t)c * O + o] != hy1[(size_t)c * O + o]) bad++;
    const int fail = !ok || err != cudaSuccess || bad;
    printf("%-7s S=%d I=%-5d O=%-5d ys=%-5d xs=%-5d  S=1 %.3f ms  S=%d %.3f ms (%.2fx)  mismatches %ld  %s\n",
           name, S, I, O, ys, xs, t1, S, tS, tS / t1, bad, err != cudaSuccess ? cudaGetErrorString(err) : fail ? "FAIL" : "ok");
    cudaFree(dw); cudaFree(dq); cudaFree(dd); cudaFree(dx); cudaFree(dy); cudaFree(dy1);
    free(w); free(x); free(xq); free(xd); free(hy); free(hy1);
    return fail;
}

int main() {
    int f = 0;
    const int qts[4] = {21, 20, 17, 18};
    for (int k = 0; k < 4; k++) {
        const int qt = qts[k];
        f |= run(qt, 2, 256, 9, 0, 0);            /* tail rows, one super-block */
        f |= run(qt, 3, 1024, 130, 3, 0);         /* strided y */
        f |= run(qt, 5, 2048, 77, 1, qt == 17 || qt == 18 ? 256 : 0);   /* odd O, strided x (float types) */
        f |= run(qt, 8, 8192, 1021, 0, 0);
        for (int S = 2; S <= 8; S++) f |= run(qt, S, 5120, 17408, 0, 0);   /* 27B FFN up */
        f |= run(qt, 4, 17408, 5120, 0, 0);       /* 27B FFN down */
    }
    printf(f ? "FAILED\n" : "all ok\n");
    return f;
}
