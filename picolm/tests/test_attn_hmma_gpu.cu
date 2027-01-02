/* test_attn_hmma_gpu: on Volta, picolm_gpu_attention_prefill_hmma_kernel
 * must agree with picolm_gpu_attention_prefill_warpgrp_kernel to within
 * fp16 rounding (max abs diff < 1e-2 on outputs of magnitude ~1; observed
 * ~3e-4), over GQA, sliding window, start_pos > 0, ragged tails and
 * F16/Q8_0/Q4_0 KV caches. The GQA kernel (picolm_gpu_attention_prefill_gqa_launch,
 * head_dim 128 and 256, G <= 8, F16/Q8_0, contexts of 256+) is checked the same way
 * where it applies. Mixed K/V cache types (K and V in different formats, so
 * different row strides) are checked for both kernels against a double-precision
 * CPU reference built from the dequantized cache.
 *
 *   make test-attn-hmma-gpu && ./test_attn_hmma_gpu */
#include "backend_gpu_kernels.cuh"
#include <cuda_fp16.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
static uint32_t rng = 99;
static float frand(void) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return (rng % 20001) / 10000.0f - 1.0f; }

/* Encode one head row of D floats as kv_type 0 (F16), 1 (Q8_0) or 2 (Q4_0). */
static size_t kv_row_bytes(int kvt, int D) { return kvt == 0 ? (size_t)D * 2 : (size_t)(D / 32) * (kvt == 1 ? 34 : 18); }
static void kv_encode(uint8_t *dst, const float *x, int D, int kvt) {
    if (kvt == 0) { for (int i = 0; i < D; i++) { __half h = __float2half(x[i]); memcpy(dst + 2 * i, &h, 2); } return; }
    for (int b = 0; b < D / 32; b++) {
        const float *v = x + 32 * b; uint8_t *o = dst + (size_t)b * (kvt == 1 ? 34 : 18);
        float amax = 0, mx = 0;
        for (int j = 0; j < 32; j++) if (fabsf(v[j]) > amax) { amax = fabsf(v[j]); mx = v[j]; }
        float d = kvt == 1 ? amax / 127.0f : mx / -8.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        __half hd = __float2half(d); memcpy(o, &hd, 2);
        if (kvt == 1) for (int j = 0; j < 32; j++) o[2 + j] = (uint8_t)(int8_t)lroundf(v[j] * id);
        else for (int j = 0; j < 16; j++) {
            int a = (int)(v[j] * id + 8.5f), c = (int)(v[j + 16] * id + 8.5f);
            a = a > 15 ? 15 : a; c = c > 15 ? 15 : c;
            o[2 + j] = (uint8_t)(a | (c << 4));
        }
    }
}
/* Decode one encoded head row back to floats (the reference for mixed K/V). */
static void kv_decode(float *x, const uint8_t *src, int D, int kvt) {
    if (kvt == 0) { for (int i = 0; i < D; i++) { __half h; memcpy(&h, src + 2 * i, 2); x[i] = __half2float(h); } return; }
    for (int b = 0; b < D / 32; b++) {
        const uint8_t *o = src + (size_t)b * (kvt == 1 ? 34 : 18); __half hd; memcpy(&hd, o, 2); float d = __half2float(hd);
        if (kvt == 1) for (int j = 0; j < 32; j++) x[32 * b + j] = d * (float)(int8_t)o[2 + j];
        else for (int j = 0; j < 16; j++) { x[32 * b + j] = d * (float)((o[2 + j] & 15) - 8); x[32 * b + j + 16] = d * (float)((o[2 + j] >> 4) - 8); }
    }
}
static int g_D = 128;   /* head_dim under test: 128 (static kernel) or 256 (template) */
/* vt < 0: V uses K's type. Otherwise V is stored as type vt (own row stride) and
 * both kernels are compared against a CPU reference instead of each other. */
static int run(int start_pos, int n_tokens, int n_heads, int n_kv, int n_swa, int kvt, int vt = -1) {
    int D = g_D, max_seq = start_pos + n_tokens + 64, layers = 1, mixed = vt >= 0;
    if (vt < 0) vt = kvt;
    size_t head_stride = kv_row_bytes(kvt, D), pos_stride = (size_t)n_kv * head_stride;
    size_t head_stride_v = kv_row_bytes(vt, D), pos_stride_v = (size_t)n_kv * head_stride_v;
    size_t kvn = (size_t)layers * max_seq * n_kv * D, kvb = (size_t)layers * max_seq * pos_stride;
    size_t kvb_v = (size_t)layers * max_seq * pos_stride_v;
    uint8_t *hk = (uint8_t *)malloc(kvb), *hv = (uint8_t *)malloc(kvb_v);
    { float *fk = (float *)malloc(kvn * 4), *fv = (float *)malloc(kvn * 4);
      for (size_t i = 0; i < kvn; i++) { fk[i] = frand() * 2; fv[i] = frand(); }
      for (size_t r = 0; r < kvn / D; r++) { kv_encode(hk + r * head_stride, fk + r * D, D, kvt); kv_encode(hv + r * head_stride_v, fv + r * D, D, vt); }
      free(fk); free(fv); }
    size_t qn = (size_t)n_tokens * n_heads * D;
    float *hq = (float *)malloc(qn * 4), *o0 = (float *)malloc(qn * 4), *o1 = (float *)malloc(qn * 4);
    for (size_t i = 0; i < qn; i++) hq[i] = frand() * 2;
    uint16_t *dk, *dv; float *dq, *dy;
    cudaMalloc(&dk, kvb); cudaMalloc(&dv, kvb_v); cudaMalloc(&dq, qn * 4); cudaMalloc(&dy, qn * 4);
    cudaMemcpy(dk, hk, kvb, cudaMemcpyHostToDevice); cudaMemcpy(dv, hv, kvb_v, cudaMemcpyHostToDevice);
    cudaMemcpy(dq, hq, qn * 4, cudaMemcpyHostToDevice);
    int tile_q = 16;
    size_t sh = (size_t)ATTN_TILE_K * D * 2 * 2 + (size_t)tile_q * D * 4 + 2 * tile_q * 4;
    cudaFuncSetAttribute((const void *)picolm_gpu_attention_prefill_warpgrp_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sh);
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b); float ms0, ms1;
    cudaEventRecord(a);
    picolm_gpu_attention_prefill_warpgrp_kernel<<<dim3(n_heads, (n_tokens + tile_q - 1) / tile_q), 256, sh>>>(
        dy, dq, dk, dv, 0, start_pos, n_tokens, n_heads, n_kv, D, max_seq, pos_stride, head_stride, head_stride_v, tile_q, n_swa, kvt, pos_stride_v, vt);
    cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&ms0, a, b);
    cudaMemcpy(o0, dy, qn * 4, cudaMemcpyDeviceToHost);
    cudaMemset(dy, 0xFF, qn * 4);
    cudaEventRecord(a);
    if (D == 128)
        picolm_gpu_attention_prefill_hmma_kernel<<<dim3(n_heads, (n_tokens + 63) / 64), 128>>>(
        dy, dq, dk, dv, 0, start_pos, n_tokens, n_heads, n_kv, max_seq, pos_stride, head_stride, head_stride_v, n_swa, kvt, pos_stride_v, vt);
    else {
        size_t sm = picolm_attn_hmma_smem(256);
        cudaFuncSetAttribute((const void *)picolm_gpu_attention_prefill_hmma_kernel_t<256>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
        picolm_gpu_attention_prefill_hmma_kernel_t<256><<<dim3(n_heads, (n_tokens + 63) / 64), 128, sm>>>(
        dy, dq, dk, dv, 0, start_pos, n_tokens, n_heads, n_kv, max_seq, pos_stride, head_stride, head_stride_v, n_swa, kvt, pos_stride_v, vt);
    }
    cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&ms1, a, b);
    cudaMemcpy(o1, dy, qn * 4, cudaMemcpyDeviceToHost);
    cudaError_t err = cudaGetLastError();
    double max_abs = 0, max_ref = 0;
    for (size_t i = 0; i < qn; i++) { double e = fabs(o0[i] - o1[i]); if (!(e <= max_abs)) max_abs = e; if (fabs(o0[i]) > max_ref) max_ref = fabs(o0[i]); }
    int fail = err != cudaSuccess || !(max_abs < 1e-2);
    /* Mixed K/V: both kernels against a CPU reference on the dequantized cache. */
    double ref_w = 0, ref_h = 0;
    if (mixed) {
        float *kf = (float *)malloc((size_t)D * 4 * max_seq), *vf = (float *)malloc((size_t)D * 4 * max_seq);
        double *sc = (double *)malloc(sizeof(double) * max_seq), *acc = (double *)malloc(sizeof(double) * D);
        int G = n_heads / n_kv;
        for (int kh = 0; kh < n_kv; kh++) {
            int ctx = start_pos + n_tokens;
            for (int t = 0; t < ctx; t++) {
                kv_decode(kf + (size_t)t * D, hk + t * pos_stride + kh * head_stride, D, kvt);
                kv_decode(vf + (size_t)t * D, hv + t * pos_stride_v + kh * head_stride_v, D, vt);
            }
            for (int h = kh * G; h < kh * G + G; h++) for (int i = 0; i < n_tokens; i++) {
                int pos = start_pos + i, t_lo = n_swa > 0 && pos - n_swa + 1 > 0 ? pos - n_swa + 1 : 0;
                const float *q = hq + ((size_t)i * n_heads + h) * D;
                double mx = -1e300, sum = 0;
                for (int t = t_lo; t <= pos; t++) { double s = 0; for (int d = 0; d < D; d++) s += (double)q[d] * kf[(size_t)t * D + d]; sc[t] = s / sqrt((double)D); if (sc[t] > mx) mx = sc[t]; }
                for (int d = 0; d < D; d++) acc[d] = 0;
                for (int t = t_lo; t <= pos; t++) { double w = exp(sc[t] - mx); sum += w; for (int d = 0; d < D; d++) acc[d] += w * vf[(size_t)t * D + d]; }
                for (int d = 0; d < D; d++) {
                    size_t o = ((size_t)i * n_heads + h) * D + d; double r = acc[d] / sum;
                    double ew = fabs(o0[o] - r), eh = fabs(o1[o] - r);
                    if (!(ew <= ref_w)) ref_w = ew; if (!(eh <= ref_h)) ref_h = eh;
                }
            }
        }
        free(kf); free(vf); free(sc); free(acc);
        fail |= !(ref_w < 1e-2) || !(ref_h < 1e-2);
    }
    /* The GQA kernel (one block per KV head), where it applies. */
    char gq[96] = "";
    if (kvt <= 1 && !mixed) {
        cudaMemset(dy, 0xFF, qn * 4);
        cudaEventRecord(a);
        int used = picolm_gpu_attention_prefill_gqa_launch(0, 0, dy, dq, dk, dv, 0, start_pos, n_tokens, n_heads, n_kv,
            D, max_seq, pos_stride, head_stride, head_stride, n_swa, kvt);
        cudaEventRecord(b); cudaEventSynchronize(b);
        if (used) {
            float ms2; cudaEventElapsedTime(&ms2, a, b);
            cudaMemcpy(o1, dy, qn * 4, cudaMemcpyDeviceToHost);
            cudaError_t e2 = cudaGetLastError();
            double m2 = 0;
            for (size_t i = 0; i < qn; i++) { double e = fabs(o0[i] - o1[i]); if (!(e <= m2)) m2 = e; }
            int f2 = e2 != cudaSuccess || !(m2 < 1e-2);
            fail |= f2;
            snprintf(gq, sizeof gq, "  gqa %7.2f ms diff %.1e %s", ms2, m2, f2 ? "FAIL" : "ok");
        }
    }
    if (mixed) printf("kv=%d/%d ref diff warpgrp %.1e hmma %.1e  ", kvt, vt, ref_w, ref_h);
    printf("kv=%d start=%-5d n=%-5d heads=%d/%d swa=%-4d  warpgrp %8.2f ms  hmma %7.2f ms (%5.1fx)  max_abs_diff %.1e (max |o| %.2f) %s%s\n",
           kvt, start_pos, n_tokens, n_heads, n_kv, n_swa, ms0, ms1, ms0 / ms1, max_abs, max_ref, err != cudaSuccess ? cudaGetErrorString(err) : fail ? "FAIL" : "ok", gq);
    cudaFree(dk); cudaFree(dv); cudaFree(dq); cudaFree(dy); free(hk); free(hv); free(hq); free(o0); free(o1);
    return fail;
}
int main(void) {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    if (!(prop.major == 7 && prop.minor == 0)) { printf("not a Volta GPU: skipped\n"); return 0; }
    int f = 0;
for (int kvt = 0; kvt < 3; kvt++) f |= run(0, 64, 4, 2, 0, kvt);
    for (int kvt = 0; kvt < 3; kvt++) f |= run(0, 100, 4, 1, 0, kvt);
    for (int kvt = 0; kvt < 3; kvt++) f |= run(37, 200, 8, 2, 0, kvt);
    for (int kvt = 0; kvt < 3; kvt++) f |= run(0, 300, 4, 4, 64, kvt);
    for (int kvt = 0; kvt < 3; kvt++) f |= run(500, 129, 8, 8, 100, kvt);
    for (int kvt = 0; kvt < 3; kvt++) f |= run(0, 1900, 32, 8, 0, kvt);
    for (int kvt = 0; kvt < 3; kvt++) f |= run(0, 5500, 32, 8, 0, kvt);
    /* short chunks: a chat turn on a long cached history, and a short prompt */
    for (int kvt = 0; kvt < 3; kvt++) f |= run(2048, 5, 32, 8, 0, kvt);
    for (int kvt = 0; kvt < 3; kvt++) f |= run(2048, 27, 32, 8, 0, kvt);
    for (int kvt = 0; kvt < 3; kvt++) f |= run(6000, 33, 32, 8, 0, kvt);
    for (int kvt = 0; kvt < 3; kvt++) f |= run(0, 5, 32, 8, 0, kvt);
    for (int kvt = 0; kvt < 3; kvt++) f |= run(0, 27, 32, 8, 0, kvt);
    for (int kvt = 0; kvt < 3; kvt++) f |= run(100, 2, 32, 8, 0, kvt);
    /* GQA kernel shapes: sliding window, G = 1/2/8, spec-verify batches at depth */
    for (int kvt = 0; kvt < 3; kvt++) f |= run(4000, 700, 32, 8, 1024, kvt);
    for (int kvt = 0; kvt < 3; kvt++) f |= run(300, 333, 16, 16, 0, kvt);
    for (int kvt = 0; kvt < 3; kvt++) f |= run(300, 333, 16, 8, 50, kvt);
    for (int kvt = 0; kvt < 3; kvt++) f |= run(300, 333, 64, 8, 0, kvt);
    for (int kvt = 0; kvt < 3; kvt++) f |= run(6000, 3, 32, 8, 0, kvt);
    /* G not a power of two (QT = 128/G rounded down to 16, idle warps): 6, 3, 5, 7 */
    for (int kvt = 0; kvt < 3; kvt++) f |= run(300, 333, 24, 4, 0, kvt);
    for (int kvt = 0; kvt < 3; kvt++) f |= run(4000, 700, 24, 8, 512, kvt);
    for (int kvt = 0; kvt < 3; kvt++) f |= run(0, 1000, 20, 4, 0, kvt);
    for (int kvt = 0; kvt < 3; kvt++) f |= run(37, 450, 28, 4, 0, kvt);
    /* head_dim 256 (Qwen3.5/3.6: 16 query heads on 2 KV heads) */
    g_D = 256;
    for (int kvt = 0; kvt < 3; kvt++) f |= run(0, 64, 4, 2, 0, kvt);
    for (int kvt = 0; kvt < 3; kvt++) f |= run(37, 200, 16, 2, 0, kvt);
    for (int kvt = 0; kvt < 3; kvt++) f |= run(0, 1585, 16, 2, 0, kvt);
    for (int kvt = 0; kvt < 3; kvt++) f |= run(2048, 27, 16, 2, 0, kvt);
    for (int kvt = 0; kvt < 3; kvt++) f |= run(500, 129, 8, 8, 100, kvt);
    /* head_dim 256 GQA kernel shapes: G = 1/2/4/8, sliding window (Gemma 4),
     * ragged tails, long prompts and short batches at depth */
    for (int kvt = 0; kvt < 3; kvt++) f |= run(0, 4000, 16, 2, 0, kvt);
    for (int kvt = 0; kvt < 3; kvt++) f |= run(300, 333, 16, 16, 0, kvt);
    for (int kvt = 0; kvt < 3; kvt++) f |= run(300, 333, 16, 4, 50, kvt);
    for (int kvt = 0; kvt < 3; kvt++) f |= run(0, 1000, 16, 8, 0, kvt);
    for (int kvt = 0; kvt < 3; kvt++) f |= run(4000, 700, 32, 16, 1024, kvt);
    for (int kvt = 0; kvt < 3; kvt++) f |= run(0, 2100, 16, 8, 512, kvt);
    for (int kvt = 0; kvt < 3; kvt++) f |= run(6000, 3, 16, 2, 0, kvt);
    for (int kvt = 0; kvt < 3; kvt++) f |= run(6000, 33, 16, 2, 0, kvt);
    for (int kvt = 0; kvt < 3; kvt++) f |= run(200, 61, 16, 2, 0, kvt);
    /* head_dim 256, G = 6 (Qwen3.5/3.6 27B: 24 query heads on 4 KV heads) and 3:
     * long prompt, ragged tails, short batches at depth, sliding window */
    for (int kvt = 0; kvt < 3; kvt++) f |= run(0, 2048, 24, 4, 0, kvt);
    for (int kvt = 0; kvt < 3; kvt++) f |= run(0, 5500, 24, 4, 0, kvt);
    for (int kvt = 0; kvt < 3; kvt++) f |= run(4000, 700, 24, 4, 0, kvt);
    for (int kvt = 0; kvt < 3; kvt++) f |= run(2048, 27, 24, 4, 0, kvt);
    for (int kvt = 0; kvt < 3; kvt++) f |= run(6000, 3, 24, 4, 0, kvt);
    for (int kvt = 0; kvt < 3; kvt++) f |= run(300, 333, 24, 4, 100, kvt);
    for (int kvt = 0; kvt < 3; kvt++) f |= run(300, 333, 12, 4, 0, kvt);
    /* Mixed K/V cache types, D = 256 then D = 128: every ordered pair of F16/Q8_0/Q4_0.
     * Ragged tails, start_pos > 0, sliding window, G = 1/4/6. */
    for (int dd = 0; dd < 2; dd++) {
        g_D = dd ? 128 : 256;
        for (int kt = 0; kt < 3; kt++) for (int vt = 0; vt < 3; vt++) if (kt != vt) {
            f |= run(0, 100, 8, 2, 0, kt, vt);
            f |= run(37, 129, 24, 4, 0, kt, vt);
            f |= run(300, 70, 8, 8, 64, kt, vt);
        }
    }
    printf(f ? "FAILED\n" : "all ok\n");
    return f;
}
