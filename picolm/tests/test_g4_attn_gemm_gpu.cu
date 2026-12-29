/* test_g4_attn_gemm_gpu: g4gpu_attn_gemm (the Gemma 4 GEMM prefill attention:
 * S = Q K^T, P = masked exp(S - max), O = P V / sum) against a double CPU
 * softmax over the same f16 Q, K and V. Covers a global layer deep in the
 * context with diffuse attention (where f16 weights near 1/n go subnormal),
 * the same with a few dominant keys, and a sliding-window ring that has
 * wrapped. The error is relative to the RMS of the reference output.
 *
 *   make test-g4-attn-gemm-gpu && ./test_g4_attn_gemm_gpu */
#include "backend_gpu.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

/* Link stubs for host-object paths this test never takes (see test_glm5_kda_gpu.cu). */
extern "C" void quantize_row_tq3(const float *x, void *dst, int n) { (void)x; (void)dst; (void)n; }
extern "C" {
#define STUB_DQ(n) void n(const void *src, float *dst, int k) { (void)src; (void)dst; (void)k; abort(); }
STUB_DQ(dequantize_row_q2_K) STUB_DQ(dequantize_row_q3_K) STUB_DQ(dequantize_row_q4_K)
STUB_DQ(dequantize_row_q5_K) STUB_DQ(dequantize_row_q6_K) STUB_DQ(dequantize_row_iq4_nl)
void quantize_row_q8_0(const float *x, void *dst, int n) { (void)x; (void)dst; (void)n; abort(); }
int g4gpu_attn_gemm(float *out, const void *qh, const void *kc, const void *vc, int Sc, int p0, int H, int nkv,
                    int HD, int slots, int n_swa, void *scratch, size_t scratch_bytes, int device);
}

static uint32_t rng = 12345;
static float frand(void) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return (rng % 20001) / 10000.0f - 1.0f; }

/* Sc queries at positions p0.., H heads over nkv KV heads; keys 0 .. p0+Sc-1
 * (ring: position j in slot j % slots). qa scales Q (score spread); hot > 0
 * makes every 4096th key align with each query (a few dominant keys). */
static int run(const char *name, int HD, int H, int nkv, int Sc, int p0, int n_swa, int slots, float qa, int hot,
               double tol, int dev) {
    const int last = p0 + Sc - 1, gqa = H / nkv;
    const size_t qn = (size_t)Sc * H * HD, kvn = (size_t)slots * nkv * HD;
    __half *q = (__half *)malloc(qn * 2), *k = (__half *)malloc(kvn * 2), *v = (__half *)malloc(kvn * 2);
    float *o = (float *)malloc(qn * 4);
    for (size_t i = 0; i < qn; i++) q[i] = __float2half(frand() * qa);
    for (size_t i = 0; i < kvn; i++) { k[i] = __float2half(frand()); v[i] = __float2half(frand()); }
    if (hot)   /* key rows that point along query 0 of each KV group: high scores */
        for (int j = 0; j <= last; j += 4096)
            for (int kh = 0; kh < nkv; kh++)
                for (int d = 0; d < HD; d++)
                    k[((size_t)(j % slots) * nkv + kh) * HD + d] = __float2half(__half2float(q[(size_t)kh * gqa * HD + d]) > 0 ? 1.0f : -1.0f);
    void *dq, *dk, *dv, *scr; float *dout;
    const int ncols = ((p0 + Sc + 31) / 32) * 32 < slots ? ((p0 + Sc + 31) / 32) * 32 : slots;
    const size_t scr_n = (size_t)H * ((size_t)Sc * ncols * 6 + (size_t)Sc * 4);
    cudaMalloc(&dq, qn * 2); cudaMalloc(&dk, kvn * 2); cudaMalloc(&dv, kvn * 2);
    cudaMalloc(&dout, qn * 4); cudaMalloc(&scr, scr_n);
    cudaMemcpy(dq, q, qn * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, k, kvn * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dv, v, kvn * 2, cudaMemcpyHostToDevice);
    int ok = g4gpu_attn_gemm(dout, dq, dk, dv, Sc, p0, H, nkv, HD, slots, n_swa, scr, scr_n, dev);
    cudaError_t e = cudaDeviceSynchronize();
    cudaMemcpy(o, dout, qn * 4, cudaMemcpyDeviceToHost);

    double se = 0, sr = 0, worst = 0;
    double *s = (double *)malloc((size_t)(last + 1) * sizeof(double)), *acc = (double *)malloc((size_t)HD * sizeof(double));
    for (int t = 0; t < Sc; t += 7) {               /* every 7th query keeps the CPU side short */
        const int p = p0 + t, lo = n_swa > 0 && p - n_swa + 1 > 0 ? p - n_swa + 1 : 0;
        for (int h = 0; h < H; h++) {
            const int kh = h / gqa;
            const __half *qr = q + ((size_t)t * H + h) * HD;
            double mx = -1e300;
            for (int j = lo; j <= p; j++) {
                const __half *kr = k + ((size_t)(j % slots) * nkv + kh) * HD;
                double d = 0; for (int c = 0; c < HD; c++) d += (double)__half2float(qr[c]) * __half2float(kr[c]);
                s[j] = d; if (d > mx) mx = d;
            }
            double sum = 0; for (int c = 0; c < HD; c++) acc[c] = 0;
            for (int j = lo; j <= p; j++) {
                const double w = exp(s[j] - mx); sum += w;
                const __half *vr = v + ((size_t)(j % slots) * nkv + kh) * HD;
                for (int c = 0; c < HD; c++) acc[c] += w * __half2float(vr[c]);
            }
            const float *og = o + ((size_t)t * H + h) * HD;
            double re = 0, rr = 0;
            for (int c = 0; c < HD; c++) { const double r = acc[c] / sum, d = og[c] - r; re += d * d; rr += r * r; }
            se += re; sr += rr;
            if (sqrt(re / rr) > worst) worst = sqrt(re / rr);
        }
    }
    const double rel = sqrt(se / sr);
    const int fail = !ok || e != cudaSuccess || rel > tol;
    printf("%-34s HD=%d keys=%5d: %s, rel RMS err %.2e (worst row %.2e, limit %.0e)%s\n", name, HD, last + 1,
           fail ? "FAIL" : "ok", rel, worst, tol, !ok ? " (launch refused)" : e != cudaSuccess ? " (CUDA error)" : "");
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout); cudaFree(scr);
    free(q); free(k); free(v); free(o); free(s); free(acc);
    return fail;
}

int main(void) {
    int dev0 = 0;
    if (!picolm_gpu_init(&dev0, 1)) { printf("no GPU: skipped\n"); return 0; }
    const int dev = picolm_gpu_device_at(0);
    int fail = 0;
    /* global layers (slots = whole context), 512 queries ending near 28k keys */
    fail |= run("global, diffuse", 512, 4, 1, 512, 27648, 0, 28672, 0.06f, 0, 3e-4, dev);
    fail |= run("global, diffuse, 8k keys", 512, 4, 1, 512, 7680, 0, 8192, 0.06f, 0, 3e-4, dev);
    fail |= run("global, sharper", 512, 4, 1, 512, 27648, 0, 28672, 0.25f, 0, 3e-4, dev);
    fail |= run("global, a few dominant keys", 512, 4, 1, 512, 27648, 0, 28672, 0.06f, 1, 3e-4, dev);
    /* sliding window 1024 in a wrapped ring of 1024 + 512 slots */
    fail |= run("sliding window, wrapped ring", 256, 8, 2, 512, 20000, 1024, 1536, 0.1f, 0, 3e-4, dev);
    printf(fail ? "FAILED\n" : "all passed\n");
    return fail;
}
