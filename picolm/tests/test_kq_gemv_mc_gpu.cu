/* test_kq_gemv_mc_gpu: the small-batch Q4_K/Q5_K/Q6_K GEMV
 * (picolm_kquant_gemv_mc_launch, S = 2..8) must give, for every row c, exactly
 * the floats of the decode GEMV (picolm_kquant_gemv_w_launch) on row c. Also
 * prints the time of one S-row pass against one S=1 pass. The same for
 * Q2_K / Q3_K (picolm_q23_K_gemv_mc_launch against picolm_q2_K_gemv /
 * picolm_q3_K_gemv) and Q4_0 (picolm_q4_0_gemv_mc_launch against its own
 * S=1 pass, which is also checked against a double-precision reference).
 *
 *   make test-kq-gemv-mc-gpu && ./test_kq_gemv_mc_gpu */
#include "backend_gpu_kernels.cuh"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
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

static float h2f(uint16_t h) {
    const uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    uint32_t u;
    if (e == 0) { float v = (float)m / 16777216.0f; return s ? -v : v; }
    u = s | ((e + 112) << 23) | (m << 13);
    float v; memcpy(&v, &u, 4); return v;
}

/* which 2 / 3: Q2_K / Q3_K, 0: Q4_0 (Q8_0 activations). */
static int run_small(int which, int S, int I, int O, int ys_pad) {
    const int q40 = which == 0;
    const int bsz = q40 ? 18 : which == 3 ? 110 : 84, blk = q40 ? 32 : 256;
    const int ns = I / blk, rb = ns * bsz, ys = O + ys_pad;
    uint8_t *w = (uint8_t *)malloc((size_t)O * rb);
    for (size_t i = 0; i < (size_t)O * rb; i++) w[i] = rnd();
    for (size_t k = 0; k < (size_t)O * ns; k++) {   /* finite fp16 scales */
        uint8_t *b = w + k * bsz;
        if (q40) { b[0] = rnd(); b[1] = 0x10 + rnd() % 0x10; }
        else if (which == 3) { b[108] = rnd(); b[109] = 0x10 + rnd() % 0x10; }
        else { b[80] = rnd(); b[81] = 0x10 + rnd() % 0x10; b[82] = rnd(); b[83] = 0x10 + rnd() % 0x10; }
    }
    int8_t *xq = (int8_t *)malloc((size_t)S * I); float *xd = (float *)malloc((size_t)S * ns * 4);
    int16_t *bs = (int16_t *)calloc((size_t)S * (I / 16), 2);
    for (size_t i = 0; i < (size_t)S * I; i++) { xq[i] = rnd() % 255 - 127; bs[i / 16] += xq[i]; }
    for (size_t k = 0; k < (size_t)S * ns; k++) xd[k] = (rnd() % 1000 + 1) / 1e5f;
    void *dw; int8_t *dq; float *dd, *dy, *dy1; int16_t *db;
    cudaMalloc(&dw, (size_t)O * rb); cudaMalloc(&dq, (size_t)S * I); cudaMalloc(&dd, (size_t)S * ns * 4);
    cudaMalloc(&db, (size_t)S * (I / 16) * 2);
    cudaMalloc(&dy, (size_t)S * ys * 4); cudaMalloc(&dy1, (size_t)S * O * 4);
    cudaMemcpy(dw, w, (size_t)O * rb, cudaMemcpyHostToDevice); cudaMemcpy(dq, xq, (size_t)S * I, cudaMemcpyHostToDevice);
    cudaMemcpy(dd, xd, (size_t)S * ns * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(db, bs, (size_t)S * (I / 16) * 2, cudaMemcpyHostToDevice);
    cudaMemset(dy, 0xFF, (size_t)S * ys * 4);   /* NaN: catches rows never written */
    cudaMemset(dy1, 0xFF, (size_t)S * O * 4);
#define MC() (q40 ? picolm_q4_0_gemv_mc_launch(0, dy, dq, dd, dw, S, I, O, rb, ys) \
              : picolm_q23_K_gemv_mc_launch(which, 0, dy, dq, dd, db, dw, S, I, O, rb, ys))
#define ONE(c) do { \
        if (q40) picolm_q4_0_gemv_mc_launch(0, dy1 + (size_t)(c) * O, dq + (size_t)(c) * I, dd + (size_t)(c) * ns, dw, 1, I, O, rb, O); \
        else if (which == 3) picolm_q3_K_gemv<<<O, 128>>>(dy1 + (size_t)(c) * O, dq + (size_t)(c) * I, dd + (size_t)(c) * ns, \
                                                         db + (size_t)(c) * (I / 16), dw, I, O, rb, O); \
        else picolm_q2_K_gemv<<<O, 128>>>(dy1 + (size_t)(c) * O, dq + (size_t)(c) * I, dd + (size_t)(c) * ns, \
                                         db + (size_t)(c) * (I / 16), dw, I, O, rb, O); \
    } while (0)
    int ok = MC();
    for (int c = 0; c < S; c++) ONE(c);
    cudaEvent_t a, b, e; cudaEventCreate(&a); cudaEventCreate(&b); cudaEventCreate(&e);
    const int reps = 20;
    cudaEventRecord(a);
    for (int r = 0; r < reps; r++) ONE(0);
    cudaEventRecord(b);
    for (int r = 0; r < reps; r++) MC();
    cudaEventRecord(e);
    const float t1 = time_ms(a, b) / reps, tS = time_ms(b, e) / reps;
#undef MC
#undef ONE
    float *hy = (float *)malloc((size_t)S * ys * 4), *hy1 = (float *)malloc((size_t)S * O * 4);
    cudaMemcpy(hy, dy, (size_t)S * ys * 4, cudaMemcpyDeviceToHost); cudaMemcpy(hy1, dy1, (size_t)S * O * 4, cudaMemcpyDeviceToHost);
    cudaError_t err = cudaGetLastError();
    long bad = 0, badref = 0;
    for (int c = 0; c < S; c++)
        for (int o = 0; o < O; o++) {
            if (memcmp(&hy[(size_t)c * ys + o], &hy1[(size_t)c * O + o], 4)) bad++;
            if (q40) {   /* vec_dot_q4_0_q8_0 in double */
                double ref = 0, mag = 0;
                for (int k = 0; k < ns; k++) {
                    const uint8_t *bb = w + (size_t)o * rb + (size_t)k * 18;
                    const int8_t *qq = xq + (size_t)c * I + (size_t)k * 32;
                    long si = 0, sa = 0;
                    for (int j = 0; j < 16; j++) {
                        si += ((bb[2 + j] & 15) - 8) * qq[j] + ((bb[2 + j] >> 4) - 8) * qq[j + 16];
                        sa += 8 * (abs(qq[j]) + abs(qq[j + 16]));
                    }
                    const double dk = (double)h2f((uint16_t)(bb[0] | (bb[1] << 8))) * xd[(size_t)c * ns + k];
                    ref += dk * si; mag += fabs(dk) * sa;
                }
                if (!(fabs(hy1[(size_t)c * O + o] - ref) <= 1e-5 * mag + 1e-30)) badref++;
            }
        }
    const int fail = !ok || err != cudaSuccess || bad || badref;
    printf("%s S=%d I=%-5d O=%-5d ys=%-5d  S=1 %.3f ms  S=%d %.3f ms (%.2fx)  mismatches %ld%s  %s\n",
           q40 ? "Q4_0" : which == 3 ? "Q3_K" : "Q2_K", S, I, O, ys, t1, S, tS, tS / t1, bad,
           q40 ? (badref ? "  REF MISMATCH" : "  ref ok") : "",
           err != cudaSuccess ? cudaGetErrorString(err) : fail ? "FAIL" : "ok");
    cudaFree(dw); cudaFree(dq); cudaFree(dd); cudaFree(db); cudaFree(dy); cudaFree(dy1);
    free(w); free(xq); free(xd); free(bs); free(hy); free(hy1);
    return fail;
}

int main() {
    int f = 0;
    for (int which = 0; which <= 3; which++) {
        if (which == 1) continue;
        if (which == 0) f |= run_small(0, 1, 32, 9, 0);      /* S=1 vs reference only */
        f |= run_small(which, 2, 256, 9, 0);      /* tail rows, one super-block */
        f |= run_small(which, 3, 1024, 131, 3);   /* odd O, strided y */
        f |= run_small(which, 5, 2816, 257, 5);   /* odd O, R = 2 tail, strided y */
        for (int S = 2; S <= 8; S++) f |= run_small(which, S, 5120, 13824, 0);
        f |= run_small(which, 4, 13824, 5120, 0);
        f |= run_small(which, 8, 4096, 4096, 0);
    }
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
