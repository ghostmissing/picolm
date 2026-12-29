/* test_moe_topk_nan_gpu: the decode router top-K kernels (softmax:
 * picolm_moe_topk_kernel, sigmoid + bias: picolm_moe_topk_sig_kernel) must
 * return K valid, distinct expert ids and finite weights whatever the router
 * scores hold: all NaN, some NaN, -inf, fewer finite scores than K. Finite
 * experts must still win and get all the weight. The weight tables must point
 * inside the expert arrays. Before the MOE_TOPK_FLOOR guard, a NaN left the id
 * at 0x7fffffff. A CUDA error is sticky: after one, the later cases fail too.
 *
 *   make test-moe-topk-nan-gpu && ./test_moe_topk_nan_gpu */
#include "backend_gpu_kernels.cuh"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

enum { MAXK = 16 };
static const size_t GS = 4096, DS = 2048;   /* fake expert strides: tables are only pointer arithmetic */

/* kind 0: softmax kernel, 1: sigmoid kernel. nfin: how many finite scores
 * (spread over the experts), the rest NaN, or -inf when ninf. */
static int run(int kind, int NE, int K, int nfin, int ninf, const char *name) {
    float h[1024], hb[1024];
    for (int e = 0; e < NE; e++) {
        h[e] = ninf ? -INFINITY : NAN;
        hb[e] = 0.01f * (e % 5);
    }
    int fin[1024], nf = 0;
    for (int i = 0; i < nfin; i++) { const int e = (i * 37 + 11) % NE; if (!isfinite(h[e])) { h[e] = 0.5f - 0.03f * i; fin[nf++] = e; } }

    float *dl, *db, *dw, *dsg; int *di; const void **dgu, **dd;
    cudaMalloc(&dl, NE * 4); cudaMalloc(&db, NE * 4); cudaMalloc(&dw, MAXK * 4); cudaMalloc(&dsg, 4);
    cudaMalloc(&di, MAXK * 4); cudaMalloc(&dgu, 2 * (MAXK + 1) * sizeof(void *)); cudaMalloc(&dd, (MAXK + 1) * sizeof(void *));
    cudaMemcpy(dl, h, NE * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(db, hb, NE * 4, cudaMemcpyHostToDevice);
    cudaMemset(di, 0x7f, MAXK * 4);
    const uint8_t *bg = (const uint8_t *)0x10000000, *bu = (const uint8_t *)0x20000000, *bd = (const uint8_t *)0x30000000;
    if (kind == 0) {
        if (NE <= 256)
            picolm_moe_topk_kernel<8><<<1, 256>>>(dl, NE, K, NULL, NULL, 0, di, dw, dsg, bg, bu, bd, GS, DS,
                                                  NULL, NULL, NULL, dgu, dd, NULL, NULL, NULL);
        else
            picolm_moe_topk_kernel<32><<<1, 256>>>(dl, NE, K, NULL, NULL, 0, di, dw, dsg, bg, bu, bd, GS, DS,
                                                   NULL, NULL, NULL, dgu, dd, NULL, NULL, NULL);
    } else {
        picolm_moe_topk_sig_launch(0, dl, db, NE, K, 2.5f, 1, di, dw, dsg, bg, bu, bd, GS, DS, dgu, dd);
    }
    cudaError_t e = cudaDeviceSynchronize();
    int ids[MAXK]; float w[MAXK]; const void *gu[2 * MAXK], *d[MAXK];
    cudaMemcpy(ids, di, K * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(w, dw, K * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gu, dgu, 2 * K * sizeof(void *), cudaMemcpyDeviceToHost);
    cudaMemcpy(d, dd, K * sizeof(void *), cudaMemcpyDeviceToHost);
    cudaFree(dl); cudaFree(db); cudaFree(dw); cudaFree(dsg); cudaFree(di); cudaFree(dgu); cudaFree(dd);

    int bad = e != cudaSuccess;
    float wsum = 0.0f;
    for (int k = 0; k < K && !bad; k++) {
        if (ids[k] < 0 || ids[k] >= NE) { bad = 1; break; }
        for (int j = 0; j < k; j++) if (ids[j] == ids[k]) bad = 1;
        if (!isfinite(w[k]) || w[k] < 0.0f) bad = 1;
        if (gu[k] != bg + (size_t)ids[k] * GS || gu[K + k] != bu + (size_t)ids[k] * GS || d[k] != bd + (size_t)ids[k] * DS) bad = 1;
        const int is_fin = isfinite(h[ids[k]]);
        if (!is_fin && w[k] != 0.0f) bad = 1;   /* a non-finite expert gets no weight */
        if (is_fin) wsum += w[k];
    }
    /* every finite expert is chosen while K allows, and they carry the weight */
    const int want = nf < K ? nf : K;
    int got = 0;
    for (int k = 0; k < K && !bad; k++) if (isfinite(h[ids[k]])) got++;
    if (got != want) bad = 1;
    const float target = kind == 0 ? 1.0f : 2.5f;   /* softmax renormalises to 1; sigmoid norm to scale */
    if (!bad && want > 0 && fabsf(wsum - target) > 1e-4f * target) bad = 1;
    printf("%-4s %-28s NE %4d K %2d: %s (ids", bad ? "FAIL" : "ok", name, NE, K,
           e != cudaSuccess ? cudaGetErrorString(e) : "no CUDA error");
    for (int k = 0; k < K && k < 8; k++) printf(" %d", ids[k]);
    printf("%s, finite-weight sum %.5f)\n", K > 8 ? " ..." : "", wsum);
    return bad;
}

int main(void) {
    int fails = 0;
    for (int kind = 0; kind < 2; kind++) {
        const char *kn = kind ? "sig" : "softmax";
        const int ne[2] = { 128, 512 };
        for (int i = 0; i < 2; i++) {
            char n[64];
            snprintf(n, sizeof n, "%s all NaN", kn);            fails += run(kind, ne[i], 8, 0, 0, n);
            snprintf(n, sizeof n, "%s all -inf", kn);           fails += run(kind, ne[i], 8, 0, 1, n);
            snprintf(n, sizeof n, "%s 3 finite, rest NaN", kn); fails += run(kind, ne[i], 8, 3, 0, n);
            snprintf(n, sizeof n, "%s 3 finite, rest -inf", kn); fails += run(kind, ne[i], 8, 3, 1, n);
            snprintf(n, sizeof n, "%s 40 finite, rest NaN", kn); fails += run(kind, ne[i], 8, 40, 0, n);
            snprintf(n, sizeof n, "%s all finite", kn);         fails += run(kind, ne[i], 8, ne[i], 0, n);
        }
    }
    printf(fails ? "%d FAILED\n" : "all ok\n", fails);
    return fails != 0;
}
