/* test_gqa_universal: experimental/gqa_attn_universal.cu against a double
 * precision CPU reference computed from the same stored KV cache (F16 values,
 * or Q8_0 blocks dequantised), the f32 queries, and the same mask, scale and
 * softcap. Tolerance: max |diff| <= 1e-3 with an F16 cache, 5e-3 with Q8_0.
 *
 *   make test-gqa-universal        builds, then runs the full sweep
 *   ./test_gqa_universal small     reduced set (for compute-sanitizer)
 *   ./test_gqa_universal bench     kernel ms against the engine's prompt
 *                                  attention kernels on the same inputs
 *
 * Full sweep: head_dim {64,128,256,512} x G 1..16 x {F16, Q8_0} x six
 * scenarios (ragged causal prompt, sliding window, short batch at depth,
 * single-token decode, softcap + custom scale + forced split, non-causal),
 * then model-sized shapes checked on sampled rows. */
#include "experimental/gqa_attn_universal.h"
#include "backend_gpu_kernels.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

static uint32_t rng = 12345;
static float frand(void) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return (rng % 20001) / 10000.0f - 1.0f; }

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(2); } } while (0)

static size_t row_bytes(int kvt, int D) { return kvt == 0 ? (size_t)D * 2 : (size_t)(D / 32) * 34; }

/* Encode one row; write back the exact values the cache now holds. */
static void encode_row(uint8_t *dst, float *x, int D, int kvt) {
    if (kvt == 0) {
        for (int i = 0; i < D; i++) { __half h = __float2half(x[i]); memcpy(dst + 2 * i, &h, 2); x[i] = __half2float(h); }
        return;
    }
    for (int b = 0; b < D / 32; b++) {
        float *v = x + 32 * b; uint8_t *o = dst + (size_t)b * 34;
        float amax = 0;
        for (int j = 0; j < 32; j++) if (fabsf(v[j]) > amax) amax = fabsf(v[j]);
        const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        __half hd = __float2half(d); memcpy(o, &hd, 2);
        const float dd = __half2float(hd);
        for (int j = 0; j < 32; j++) {
            int8_t q = (int8_t)lroundf(v[j] * id);
            o[2 + j] = (uint8_t)q;
            v[j] = dd * (float)q;
        }
    }
}

struct Case {
    int D, n_heads, n_kv, start_pos, n_tokens, kvt, causal, n_swa;
    float scale, softcap, q_amp;
    int n_split;          /* 0 = automatic */
    int row_stride;       /* check every row_stride-th query (and the last 3) */
};

struct Bufs {
    std::vector<float> kf, vf, q;  /* exact stored K/V values, f32 queries */
    std::vector<uint8_t> kc, vc;
    size_t head_stride, pos_stride;
    int ctx;
};

static void make_bufs(const Case &c, Bufs &b) {
    const int D = c.D;
    b.ctx = c.start_pos + c.n_tokens;
    b.head_stride = row_bytes(c.kvt, D);
    b.pos_stride = (size_t)c.n_kv * b.head_stride;
    const size_t nrows = (size_t)b.ctx * c.n_kv;
    b.kf.resize(nrows * D); b.vf.resize(nrows * D);
    b.kc.assign((size_t)b.ctx * b.pos_stride, 0); b.vc.assign((size_t)b.ctx * b.pos_stride, 0);
    for (size_t i = 0; i < nrows * D; i++) { b.kf[i] = frand() * 2.0f; b.vf[i] = frand(); }
    for (size_t r = 0; r < nrows; r++) {   /* row r = position * n_kv + head */
        encode_row(b.kc.data() + r * b.head_stride, &b.kf[r * D], D, c.kvt);
        encode_row(b.vc.data() + r * b.head_stride, &b.vf[r * D], D, c.kvt);
    }
    b.q.resize((size_t)c.n_tokens * c.n_heads * D);
    for (size_t i = 0; i < b.q.size(); i++) b.q[i] = frand() * c.q_amp;
}

static void reference_row(const Case &c, const Bufs &b, int qi, int h, double *out) {
    const int D = c.D, G = c.n_heads / c.n_kv, kh = h / G, qp = c.start_pos + qi;
    const double scale = c.scale > 0 ? c.scale : 1.0 / sqrt((double)D);
    const float *q = &b.q[((size_t)qi * c.n_heads + h) * D];
    std::vector<double> s(b.ctx);
    double mx = -INFINITY;
    for (int p = 0; p < b.ctx; p++) {
        bool vis = !c.causal || (p <= qp && (c.n_swa <= 0 || p > qp - c.n_swa));
        if (!vis) { s[p] = -INFINITY; continue; }
        const float *k = &b.kf[((size_t)p * c.n_kv + kh) * D];
        double d = 0;
        for (int i = 0; i < D; i++) d += (double)q[i] * k[i];
        d *= scale;
        if (c.softcap > 0) d = c.softcap * tanh(d / c.softcap);
        s[p] = d;
        if (d > mx) mx = d;
    }
    for (int i = 0; i < D; i++) out[i] = 0;
    if (mx == -INFINITY) return;
    double sum = 0;
    for (int p = 0; p < b.ctx; p++) {
        if (s[p] == -INFINITY) continue;
        const double w = exp(s[p] - mx);
        sum += w;
        const float *v = &b.vf[((size_t)p * c.n_kv + kh) * D];
        for (int i = 0; i < D; i++) out[i] += w * v[i];
    }
    for (int i = 0; i < D; i++) out[i] /= sum;
}

struct Dev {
    uint8_t *k = 0, *v = 0; float *q = 0, *o = 0; void *ws = 0; size_t ws_bytes = 0;
};

static void to_dev(const Case &c, const Bufs &b, Dev &d) {
    CK(cudaMalloc(&d.k, b.kc.size())); CK(cudaMalloc(&d.v, b.vc.size()));
    CK(cudaMalloc(&d.q, b.q.size() * 4)); CK(cudaMalloc(&d.o, b.q.size() * 4));
    CK(cudaMemcpy(d.k, b.kc.data(), b.kc.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.v, b.vc.data(), b.vc.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.q, b.q.data(), b.q.size() * 4, cudaMemcpyHostToDevice));
}
static void free_dev(Dev &d) { cudaFree(d.k); cudaFree(d.v); cudaFree(d.q); cudaFree(d.o); if (d.ws) cudaFree(d.ws); d = Dev(); }

static gqa_uni_params params_of(const Case &c, const Bufs &b, Dev &d) {
    gqa_uni_params p;
    memset(&p, 0, sizeof p);
    p.q = d.q; p.out = d.o; p.k = d.k; p.v = d.v;
    p.k_pos_stride = p.v_pos_stride = b.pos_stride;
    p.k_head_stride = p.v_head_stride = b.head_stride;
    p.start_pos = c.start_pos; p.n_tokens = c.n_tokens;
    p.n_heads = c.n_heads; p.n_kv_heads = c.n_kv; p.head_dim = c.D;
    p.kv_type = c.kvt; p.causal = c.causal; p.n_swa = c.n_swa;
    p.scale = c.scale; p.softcap = c.softcap; p.n_split = c.n_split;
    size_t need = gqa_uni_workspace_bytes(&p);
    if (need > d.ws_bytes) { if (d.ws) cudaFree(d.ws); CK(cudaMalloc(&d.ws, need)); d.ws_bytes = need; }
    p.workspace = d.ws; p.workspace_bytes = d.ws_bytes;
    return p;
}

static int n_fail = 0, n_run = 0;
static double worst[2] = {0, 0};

static void check(const Case &c, const char *tag) {
    Bufs b; make_bufs(c, b);
    Dev d; to_dev(c, b, d);
    gqa_uni_params p = params_of(c, b, d);
    CK(cudaMemset(d.o, 0xFF, b.q.size() * 4));   /* NaN: catches unwritten rows */
    int dec = -1, ns = -1;
    int rc = gqa_uni_plan(&p, &dec, &ns);
    if (rc == GQA_UNI_OK) rc = gqa_uni_launch(&p, 0);
    cudaError_t e = cudaDeviceSynchronize();
    std::vector<float> out(b.q.size());
    CK(cudaMemcpy(out.data(), d.o, out.size() * 4, cudaMemcpyDeviceToHost));
    std::vector<int> qs;
    for (int qi = 0; qi < c.n_tokens; qi++)
        if (c.row_stride <= 1 || qi % c.row_stride == 0 || qi >= c.n_tokens - 3) qs.push_back(qi);
    const int D = c.D;
    double max_abs = 0;
    #pragma omp parallel for schedule(dynamic) reduction(max:max_abs)
    for (int t = 0; t < (int)qs.size() * c.n_heads; t++) {
        const int qi = qs[t / c.n_heads], h = t % c.n_heads;
        std::vector<double> ref(D);
        reference_row(c, b, qi, h, ref.data());
        const float *g = &out[((size_t)qi * c.n_heads + h) * D];
        for (int i = 0; i < D; i++) {
            double err = fabs((double)g[i] - ref[i]);
            if (!(err <= max_abs)) max_abs = isnan(err) ? INFINITY : err;
        }
    }
    const double tol = c.kvt == 0 ? 1e-3 : 5e-3;
    const bool fail = rc != GQA_UNI_OK || e != cudaSuccess || !(max_abs <= tol);
    n_run++;
    if (fail) n_fail++;
    if (max_abs > worst[c.kvt] || max_abs != max_abs) worst[c.kvt] = max_abs;
    if (fail || tag[0] == '*')
        printf("%s %-10s D=%3d H=%2d/%d G=%2d start=%5d n=%4d %s causal=%d swa=%d scale=%.3g cap=%g split=%d(%s %d) max_abs=%.3g%s\n",
               fail ? "FAIL" : "ok  ", tag, D, c.n_heads, c.n_kv, c.n_heads / c.n_kv, c.start_pos, c.n_tokens,
               c.kvt ? "q8_0" : "f16 ", c.causal, c.n_swa, c.scale, c.softcap, c.n_split, dec ? "dec" : "pre", ns,
               max_abs, rc != GQA_UNI_OK ? " (launch error)" : e != cudaSuccess ? cudaGetErrorString(e) : "");
    fflush(stdout);
    free_dev(d);
}

static Case mk(int D, int H, int KV, int start, int n, int kvt) {
    Case c; c.D = D; c.n_heads = H; c.n_kv = KV; c.start_pos = start; c.n_tokens = n; c.kvt = kvt;
    c.causal = 1; c.n_swa = 0; c.scale = 0; c.softcap = 0; c.q_amp = 2.0f; c.n_split = 0; c.row_stride = 1;
    return c;
}

static void sweep(void) {
    const int Ds[4] = {64, 128, 256, 512};
    for (int di = 0; di < 4; di++)
        for (int G = 1; G <= 16; G++)
            for (int kvt = 0; kvt < 2; kvt++) {
                const int D = Ds[di], H = 2 * G;
                Case c;
                c = mk(D, H, 2, 0, 203 + 3 * G, kvt); check(c, "prompt");                  /* ragged causal */
                c = mk(D, H, 2, 0, 301, kvt); c.n_swa = 57 + G; check(c, "swa");
                c = mk(D, H, 2, 1500 + 13 * G, 5, kvt); check(c, "depth");                 /* short batch */
                c = mk(D, H, 2, 2047 + G, 1, kvt); check(c, "decode");
                c = mk(D, H, 2, 200, 77, kvt); c.n_swa = 64; c.scale = 0.37f / sqrtf((float)D) * 4;
                c.softcap = 8.0f; c.n_split = 3; check(c, "softcap");
                c = mk(D, H, 2, 100, 50, kvt); c.causal = 0; c.n_split = 2; check(c, "full");
            }
    printf("sweep: %d cases, %d failed; worst max_abs f16 %.3g, q8_0 %.3g\n", n_run, n_fail, worst[0], worst[1]);
}

/* Model-sized shapes (rows sampled). */
static void big(void) {
    for (int kvt = 0; kvt < 2; kvt++) {
        Case c;
        c = mk(256, 24, 4, 0, 4000, kvt); c.row_stride = 97; check(c, "*q27-pp");      /* G = 6 */
        c = mk(256, 24, 4, 6000, 33, kvt); c.row_stride = 5; check(c, "*q27-depth");
        c = mk(256, 24, 4, 16000, 1, kvt); check(c, "*q27-dec");
        c = mk(256, 24, 4, 16000, 2, kvt); check(c, "*q27-dec2");
        c = mk(128, 32, 8, 0, 4096, kvt); c.row_stride = 101; check(c, "*c24-pp");     /* G = 4 */
        c = mk(128, 32, 8, 8000, 512, kvt); c.row_stride = 31; check(c, "*c24-depth");
        c = mk(128, 32, 8, 16000, 1, kvt); check(c, "*c24-dec");
        c = mk(512, 32, 4, 0, 2048, kvt); c.row_stride = 67; c.softcap = 50; check(c, "*g512-pp"); /* G = 8 */
        c = mk(512, 32, 4, 8000, 1, kvt); check(c, "*g512-dec");
        c = mk(256, 32, 16, 4000, 700, kvt); c.n_swa = 1024; c.row_stride = 23; check(c, "*swa-pp");
        c = mk(256, 48, 4, 3000, 300, kvt); c.row_stride = 17; c.q_amp = 6.0f; check(c, "*g12-sharp"); /* G = 12 */
        c = mk(64, 80, 5, 2500, 200, kvt); c.row_stride = 11; check(c, "*g16-d64");
    }
    printf("total: %d cases, %d failed; worst max_abs f16 %.3g, q8_0 %.3g\n", n_run, n_fail, worst[0], worst[1]);
}

/* Reduced set for compute-sanitizer: every variant, splits, odd G. */
static void small(void) {
    const int Ds[4] = {64, 128, 256, 512}, Gs[3] = {3, 6, 16};
    for (int di = 0; di < 4; di++)
        for (int gi = 0; gi < 3; gi++)
            for (int kvt = 0; kvt < 2; kvt++) {
                const int D = Ds[di], G = Gs[gi];
                Case c;
                c = mk(D, G, 1, 0, 70, kvt); c.n_split = 1; check(c, "prompt");
                c = mk(D, G, 1, 90, 40, kvt); c.n_swa = 33; c.n_split = 2; c.softcap = 10; check(c, "swa-split");
                c = mk(D, G, 1, 300, 1, kvt); check(c, "decode");
                c = mk(D, G, 1, 40, 3, kvt); c.causal = 0; c.n_split = 2; check(c, "full-dec");
            }
    printf("small: %d cases, %d failed\n", n_run, n_fail);
}

/* ---- timing ---- */

static float time_ms(void (*fn)(void *), void *ctx, int reps) {
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    for (int i = 0; i < 3; i++) fn(ctx);
    CK(cudaDeviceSynchronize());
    cudaEventRecord(a);
    for (int i = 0; i < reps; i++) fn(ctx);
    cudaEventRecord(b); cudaEventSynchronize(b);
    float ms; cudaEventElapsedTime(&ms, a, b);
    CK(cudaGetLastError());
    cudaEventDestroy(a); cudaEventDestroy(b);
    return ms / reps;
}

struct BenchCtx { const Case *c; const Bufs *b; Dev *d; gqa_uni_params p; };
static void run_uni(void *x) { BenchCtx *t = (BenchCtx *)x; if (gqa_uni_launch(&t->p, 0)) { fprintf(stderr, "launch failed\n"); exit(2); } }
static void run_merged(void *x) {
    BenchCtx *t = (BenchCtx *)x; const Case &c = *t->c;
    if (!picolm_gpu_attention_prefill_gqa_launch(0, 0, t->d->o, t->d->q, (const uint16_t *)t->d->k, (const uint16_t *)t->d->v,
            0, c.start_pos, c.n_tokens, c.n_heads, c.n_kv, c.D, t->b->ctx, t->b->pos_stride, t->b->head_stride,
            t->b->head_stride, c.n_swa, c.kvt)) { fprintf(stderr, "merged kernel does not apply\n"); exit(2); }
}
static void run_perhead(void *x) {   /* the per-head Volta kernel, used where the GQA kernel does not apply */
    BenchCtx *t = (BenchCtx *)x; const Case &c = *t->c; Dev *d = t->d;
    dim3 grid(c.n_heads, (c.n_tokens + 63) / 64);
    if (c.D == 128)
        picolm_gpu_attention_prefill_hmma_kernel<<<grid, 128>>>(d->o, d->q, (const uint16_t *)d->k, (const uint16_t *)d->v, 0,
            c.start_pos, c.n_tokens, c.n_heads, c.n_kv, t->b->ctx, t->b->pos_stride, t->b->head_stride, t->b->head_stride, c.n_swa, c.kvt);
    else {
        static int set = 0; size_t sm = picolm_attn_hmma_smem(256);
        if (!set) { CK(cudaFuncSetAttribute((const void *)picolm_gpu_attention_prefill_hmma_kernel_t<256>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm)); set = 1; }
        picolm_gpu_attention_prefill_hmma_kernel_t<256><<<grid, 128, sm>>>(d->o, d->q, (const uint16_t *)d->k, (const uint16_t *)d->v, 0,
            c.start_pos, c.n_tokens, c.n_heads, c.n_kv, t->b->ctx, t->b->pos_stride, t->b->head_stride, t->b->head_stride, c.n_swa, c.kvt);
    }
}

static void bench_one(const char *name, Case c, int base /* 1 merged GQA, 2 per-head, 0 none */) {
    Bufs b; make_bufs(c, b);
    Dev d; to_dev(c, b, d);
    BenchCtx t; t.c = &c; t.b = &b; t.d = &d; t.p = params_of(c, b, d);
    int dec = 0, ns = 0; gqa_uni_plan(&t.p, &dec, &ns);
    const int reps = c.n_tokens >= 1024 ? 10 : 50;
    float mu = time_ms(run_uni, &t, reps);
    std::vector<float> ou(b.q.size()), ob(b.q.size());
    CK(cudaMemcpy(ou.data(), d.o, ou.size() * 4, cudaMemcpyDeviceToHost));
    float mb = -1; double diff = 0;
    if (base) {
        mb = time_ms(base == 1 ? run_merged : run_perhead, &t, reps);
        CK(cudaMemcpy(ob.data(), d.o, ob.size() * 4, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < ou.size(); i++) { double e = fabs(ou[i] - ob[i]); if (!(e <= diff)) diff = e; }
    }
    /* KV bytes the new kernel must read at least once per KV head (visible range). */
    double kvbytes = 0;
    {
        const int lo = c.n_swa > 0 ? (c.start_pos - c.n_swa + 1 > 0 ? c.start_pos - c.n_swa + 1 : 0) : 0;
        kvbytes = 2.0 * (c.start_pos + c.n_tokens - lo) * b.pos_stride;
    }
    char bs[32] = "-", sp[16] = "-", df[16] = "-";
    if (base) {
        snprintf(bs, sizeof bs, "%.3f", mb); snprintf(sp, sizeof sp, "%.2f", mb / mu); snprintf(df, sizeof df, "%.1e", diff);
    }
    printf("| %-26s | %3d | %2d/%-2d | %5d | %5d | %4s | %4d | %s %2d | %-13s %8s | %8.3f | %5s | %5.0f | %7s |\n",
           name, c.D, c.n_heads, c.n_kv, c.start_pos, c.n_tokens, c.kvt ? "q8_0" : "f16", c.n_swa,
           dec ? "dec" : "pre", ns, base == 1 ? "merged-gqa" : base == 2 ? "per-head" : "-", bs, mu, sp,
           kvbytes / (mu * 1e6), df);
    fflush(stdout);
    free_dev(d);
}

static void bench(void) {
    printf("| shape | D | H/KV | start | n | KV | swa | plan split | base kernel ms | new ms | speedup | KV GB/s | max diff vs base |\n");
    for (int kvt = 0; kvt < 2; kvt++) {
        Case c;
        /* Shapes the merged GQA kernel supports (head_dim 128/256, G in {1,2,4,8}). */
        c = mk(128, 32, 8, 0, 512, kvt); bench_one("c24 pp512", c, 1);
        c = mk(128, 32, 8, 0, 2048, kvt); bench_one("c24 pp2048", c, 1);
        c = mk(128, 32, 8, 0, 5500, kvt); bench_one("c24 pp5500", c, 1);
        c = mk(128, 32, 8, 8000, 512, kvt); bench_one("c24 512@8000", c, 1);
        c = mk(128, 32, 8, 6000, 33, kvt); bench_one("c24 33@6000", c, 1);
        c = mk(256, 16, 2, 0, 4000, kvt); bench_one("g8 d256 pp4000", c, 1);
        c = mk(256, 16, 2, 0, 1585, kvt); bench_one("g8 d256 pp1585", c, 1);
        c = mk(256, 32, 16, 4000, 700, kvt); c.n_swa = 1024; bench_one("g2 d256 700@4000 swa1024", c, 1);
        c = mk(256, 16, 8, 0, 2100, kvt); c.n_swa = 512; bench_one("g2 d256 pp2100 swa512", c, 1);
        c = mk(256, 16, 2, 6000, 33, kvt); bench_one("g8 d256 33@6000", c, 1);
        c = mk(256, 16, 2, 200, 61, kvt); bench_one("g8 d256 61@200", c, 1);
        /* G = 6, head_dim 256 (24 heads on 4 KV heads): today the per-head kernel. */
        c = mk(256, 24, 4, 0, 512, kvt); bench_one("g6 d256 pp512", c, 2);
        c = mk(256, 24, 4, 0, 2048, kvt); bench_one("g6 d256 pp2048", c, 2);
        c = mk(256, 24, 4, 0, 4000, kvt); bench_one("g6 d256 pp4000", c, 2);
        c = mk(256, 24, 4, 0, 8192, kvt); bench_one("g6 d256 pp8192", c, 2);
        c = mk(256, 24, 4, 6000, 33, kvt); bench_one("g6 d256 33@6000", c, 2);
        c = mk(256, 24, 4, 16000, 512, kvt); bench_one("g6 d256 512@16000", c, 2);
        /* Decode and other shapes: new kernel only. */
        c = mk(256, 24, 4, 4096, 1, kvt); bench_one("g6 d256 dec@4096", c, 0);
        c = mk(256, 24, 4, 16384, 1, kvt); bench_one("g6 d256 dec@16384", c, 0);
        c = mk(256, 24, 4, 16384, 2, kvt); bench_one("g6 d256 2@16384", c, 0);
        c = mk(128, 32, 8, 16384, 1, kvt); bench_one("c24 dec@16384", c, 0);
        c = mk(512, 32, 4, 0, 2048, kvt); bench_one("g8 d512 pp2048", c, 0);
        c = mk(512, 32, 4, 16384, 1, kvt); bench_one("g8 d512 dec@16384", c, 0);
        c = mk(64, 64, 4, 0, 2048, kvt); bench_one("g16 d64 pp2048", c, 0);
    }
}

/* Decode-only timings (single token and tiny batches at depth). */
static void bench_decode(void) {
    printf("| shape | D | H/KV | start | n | KV | swa | plan split | base kernel ms | new ms | speedup | KV GB/s | max diff vs base |\n");
    const int ctxs[3] = {4096, 16384, 32768};
    for (int kvt = 0; kvt < 2; kvt++)
        for (int ci = 0; ci < 3; ci++) {
            Case c; char nm[48];
            c = mk(256, 24, 4, ctxs[ci], 1, kvt); snprintf(nm, sizeof nm, "g6 d256 dec@%d", ctxs[ci]); bench_one(nm, c, 0);
            c = mk(128, 32, 8, ctxs[ci], 1, kvt); snprintf(nm, sizeof nm, "g4 d128 dec@%d", ctxs[ci]); bench_one(nm, c, 0);
            c = mk(512, 32, 4, ctxs[ci], 1, kvt); snprintf(nm, sizeof nm, "g8 d512 dec@%d", ctxs[ci]); bench_one(nm, c, 0);
            c = mk(64, 32, 2, ctxs[ci], 1, kvt); snprintf(nm, sizeof nm, "g16 d64 dec@%d", ctxs[ci]); bench_one(nm, c, 0);
            c = mk(256, 16, 2, ctxs[ci], 1, kvt); snprintf(nm, sizeof nm, "g8 d256 dec@%d", ctxs[ci]); bench_one(nm, c, 0);
        }
}

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "all";
    if (!strcmp(mode, "bench")) { bench(); return 0; }
    if (!strcmp(mode, "bench-decode")) { bench_decode(); return 0; }
    if (!strcmp(mode, "bench-one") && argc >= 7) {   /* bench-one D n_heads n_kv start kvt [n_tokens] */
        Case c = mk(atoi(argv[2]), atoi(argv[3]), atoi(argv[4]), atoi(argv[5]), argc > 7 ? atoi(argv[7]) : 1, atoi(argv[6]));
        bench_one("one", c, 0);
        return 0;
    }
    if (!strcmp(mode, "small")) { small(); }
    else { sweep(); big(); }
    printf(n_fail ? "FAILED\n" : "all ok\n");
    return n_fail ? 1 : 0;
}
