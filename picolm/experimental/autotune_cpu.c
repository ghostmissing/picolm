/* autotune_cpu.c -- standalone CPU sweep for picolm's matmul dispatch knobs.
 *
 * Measures, on the machine it runs on, the knobs tensor.c and sgemm.c already
 * have (it adds none and changes none):
 *
 *   gemv_chunk  decode GEMV (S=1) row split: thread count x dynamic chunk size.
 *               tensor.c hands each thread one static chunk of
 *               PICOLM_MATMUL_CHUNK rows (default 32) and lets the rest be
 *               claimed from a shared cursor; 0 = plain static split.
 *   min_rows    narrow, wide-k decode matmuls (d small, n large): below which d
 *               threading loses to one thread (PICOLM_MATMUL_MIN_ROWS, default 16).
 *   kq_cols     Q4_K x Q8_K multi-column dot: columns decoded per weight-block
 *               pass (vec_dot_q4_K_q8_K_cols groups by 8; candidates 1/2/4/8).
 *
 * The compute kernels are picolm's own (quant.c: vec_dot_q8_0_q8_0_deltas,
 * vec_dot_q4_K_q8_K, vec_dot_q4_K_q8_K_ptrs). The thread pool is the tuner's:
 * a spin pool with the same static-then-dynamic split as tensor.c, because
 * tensor.c's pool is not reachable without linking the whole engine. Absolute
 * pool overheads can therefore differ from picolm's; the chunk and thread
 * trends are what transfers.
 *
 * Every candidate is checked numerically before it is timed: outputs against a
 * double-precision reference on the dequantised operands, and threaded outputs
 * against the single-thread kernel bit for bit. A candidate that fails is
 * reported as rejected and never timed. Timing: warmup runs, then the median of
 * N runs.
 *
 * Output: one JSON document (stdout or --out FILE), read by autotune_emit.py.
 *
 *   ./picolm-autotune-cpu [--out cpu.json] [--quick] [--threads N] [--reps N]
 *                         [--inject-bad]   (smoke test: adds a deliberately
 *                                           wrong candidate that must be rejected)
 */
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "quant.h"

/* ---------------------------------------------------------------- utils */

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static uint64_t rng_state = 0x9E3779B97F4A7C15ull;
static uint32_t rng_u32(void) {
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17;
    return (uint32_t)(rng_state >> 11);
}
static float rng_f(void) { return (float)rng_u32() / 2147483648.0f - 1.0f; }   /* [-1, 1) */

static uint16_t f2h(float f) {   /* fp32 -> fp16, round to nearest, normal range only */
    union { float f; uint32_t u; } v = { f };
    const uint32_t sign = (v.u >> 16) & 0x8000u;
    int e = (int)((v.u >> 23) & 0xff) - 127 + 15;
    uint32_t m = v.u & 0x7fffffu;
    if (e <= 0) return (uint16_t)sign;
    if (e >= 31) return (uint16_t)(sign | 0x7bffu);
    m += 0x1000u;
    if (m & 0x800000u) { m = 0; e++; }
    if (e >= 31) return (uint16_t)(sign | 0x7bffu);
    return (uint16_t)(sign | ((uint32_t)e << 10) | (m >> 13));
}

static int cmp_d(const void *a, const void *b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}
static double median(double *v, int n) {
    qsort(v, (size_t)n, sizeof(double), cmp_d);
    return n & 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static void *xalloc(size_t n) {
    void *p = NULL;
    if (posix_memalign(&p, 64, n ? n : 64) != 0 || !p) { fprintf(stderr, "autotune-cpu: out of memory\n"); exit(2); }
    return p;
}

/* ---------------------------------------------------------------- operands */

typedef struct {
    int qtype;          /* 8 = Q8_0 weights x Q8_0 acts, 12 = Q4_K weights x Q8_K acts */
    int n, d, nb;       /* input dim, output rows, activation columns */
    size_t row_bytes;
    uint8_t *W;         /* d rows */
    uint8_t *X;         /* nb activation rows (block_q8_0[] or block_q8_K[]) */
    size_t x_stride;    /* bytes per activation row */
    float *xd;          /* Q8_0 only: fp32 deltas, nb * n/32 */
    double *ref;        /* nb * d reference outputs */
    double *mag;        /* nb * d: sum |w*x|, scale for the tolerance */
} operands_t;

static void make_q8_0_row(block_q8_0 *b, int n, float amp) {
    for (int i = 0; i < n / 32; i++) {
        b[i].d = f2h(amp * (0.5f + 0.5f * fabsf(rng_f())) / 127.0f);
        for (int j = 0; j < 32; j++) b[i].qs[j] = (int8_t)((int)(rng_u32() % 255u) - 127);
    }
}

static void make_q4_K_row(block_q4_K *b, int n) {
    for (int i = 0; i < n / 256; i++) {
        b[i].d = f2h(0.002f + 0.002f * fabsf(rng_f()));
        b[i].dmin = f2h(0.001f + 0.001f * fabsf(rng_f()));
        for (int j = 0; j < 12; j++) b[i].scales[j] = (uint8_t)rng_u32();
        for (int j = 0; j < 128; j++) b[i].qs[j] = (uint8_t)rng_u32();
    }
}

static void operands_init(operands_t *op, int qtype, int n, int d, int nb) {
    memset(op, 0, sizeof *op);
    op->qtype = qtype; op->n = n; op->d = d; op->nb = nb;
    float *tmp = xalloc((size_t)n * sizeof(float));
    if (qtype == 8) {
        op->row_bytes = (size_t)(n / 32) * sizeof(block_q8_0);
        op->x_stride = op->row_bytes;
        op->W = xalloc(op->row_bytes * (size_t)d);
        for (int r = 0; r < d; r++) make_q8_0_row((block_q8_0 *)(op->W + (size_t)r * op->row_bytes), n, 0.05f);
        op->X = xalloc(op->x_stride * (size_t)nb);
        op->xd = xalloc((size_t)nb * (size_t)(n / 32) * sizeof(float));
        for (int c = 0; c < nb; c++) {
            for (int i = 0; i < n; i++) tmp[i] = rng_f();
            block_q8_0 *xb = (block_q8_0 *)(op->X + (size_t)c * op->x_stride);
            quantize_row_q8_0(tmp, xb, n);
            for (int i = 0; i < n / 32; i++) op->xd[(size_t)c * (size_t)(n / 32) + (size_t)i] = fp16_to_fp32(xb[i].d);
        }
    } else {
        op->row_bytes = (size_t)(n / 256) * sizeof(block_q4_K);
        op->x_stride = (size_t)(n / 256) * sizeof(block_q8_K);
        op->W = xalloc(op->row_bytes * (size_t)d);
        for (int r = 0; r < d; r++) make_q4_K_row((block_q4_K *)(op->W + (size_t)r * op->row_bytes), n);
        op->X = xalloc(op->x_stride * (size_t)nb);
        for (int c = 0; c < nb; c++) {
            for (int i = 0; i < n; i++) tmp[i] = rng_f();
            quantize_row_q8_K(tmp, op->X + (size_t)c * op->x_stride, n);
        }
    }
    /* Reference: double dot of the dequantised weight row with the dequantised activations. */
    float *wf = xalloc((size_t)n * sizeof(float));
    double *xf = xalloc((size_t)nb * (size_t)n * sizeof(double));
    for (int c = 0; c < nb; c++) {
        double *xr = xf + (size_t)c * (size_t)n;
        if (qtype == 8) {
            const block_q8_0 *xb = (const block_q8_0 *)(op->X + (size_t)c * op->x_stride);
            for (int i = 0; i < n; i++) xr[i] = (double)fp16_to_fp32(xb[i / 32].d) * xb[i / 32].qs[i % 32];
        } else {
            const block_q8_K *xb = (const block_q8_K *)(op->X + (size_t)c * op->x_stride);
            for (int i = 0; i < n; i++) xr[i] = (double)xb[i / 256].d * xb[i / 256].qs[i % 256];
        }
    }
    op->ref = xalloc((size_t)nb * (size_t)d * sizeof(double));
    op->mag = xalloc((size_t)nb * (size_t)d * sizeof(double));
    for (int r = 0; r < d; r++) {
        const uint8_t *wr = op->W + (size_t)r * op->row_bytes;
        if (qtype == 8) dequantize_row_q8_0(wr, wf, n); else dequantize_row_q4_K(wr, wf, n);
        for (int c = 0; c < nb; c++) {
            const double *xr = xf + (size_t)c * (size_t)n;
            double s = 0, m = 0;
            for (int i = 0; i < n; i++) { s += (double)wf[i] * xr[i]; m += fabs((double)wf[i] * xr[i]); }
            op->ref[(size_t)c * (size_t)d + (size_t)r] = s;
            op->mag[(size_t)c * (size_t)d + (size_t)r] = m;
        }
    }
    free(wf); free(xf); free(tmp);
}

static void operands_free(operands_t *op) {
    free(op->W); free(op->X); free(op->xd); free(op->ref); free(op->mag);
    memset(op, 0, sizeof *op);
}

/* Worst |got - ref| / (mag * 1e-4 + 1e-6) over the outputs; <= 1 passes. The
 * kernels accumulate in fp32 over n terms, so 1e-4 of sum|w*x| is generous
 * for a correct kernel and far below what a dropped block or row produces. */
static double check_out(const operands_t *op, const float *y, int nb_used) {
    double worst = 0;
    for (int c = 0; c < nb_used; c++)
        for (int r = 0; r < op->d; r++) {
            const size_t k = (size_t)c * (size_t)op->d + (size_t)r;
            const double e = fabs((double)y[k] - op->ref[k]) / (op->mag[k] * 1e-4 + 1e-6);
            if (e != e) return 1e30;        /* NaN output */
            if (e > worst) worst = e;
        }
    return worst;
}

/* ---------------------------------------------------------------- pool */

typedef void (*rows_fn)(void *ctx, int r0, int r1);

typedef struct {
    pthread_t th[64];
    int n;                       /* worker threads (excluding the caller) */
    atomic_int gen, done, stop;
    /* current job */
    rows_fn fn; void *ctx;
    int d, active, chunk;
    atomic_int cursor;
    int inject_skip;             /* smoke test: thread 1 drops its static chunk */
} pool_t;

static pool_t P;

static void job_run(int t) {
    if (t >= P.active) return;
    if (P.chunk <= 0) {                       /* static equal split */
        const int per = (P.d + P.active - 1) / P.active;
        const int r0 = t * per, r1 = r0 + per < P.d ? r0 + per : P.d;
        if (r0 < r1 && !(P.inject_skip && t == 1)) P.fn(P.ctx, r0, r1);
        return;
    }
    /* tensor.c matmul_arm_dynamic: thread t owns [t*c, t*c+c), then claims
     * chunks from the cursor that starts at active*c. */
    const int c = P.chunk;
    int r0 = t * c, r1 = r0 + c < P.d ? r0 + c : P.d;
    if (r0 < r1 && !(P.inject_skip && t == 1)) P.fn(P.ctx, r0, r1);
    for (;;) {
        r0 = atomic_fetch_add_explicit(&P.cursor, c, memory_order_relaxed);
        if (r0 >= P.d) break;
        r1 = r0 + c < P.d ? r0 + c : P.d;
        P.fn(P.ctx, r0, r1);
    }
}

static void *worker(void *arg) {
    const int t = (int)(intptr_t)arg;
    int seen = 0;
    for (;;) {
        int g;
        unsigned spins = 0;
        while ((g = atomic_load_explicit(&P.gen, memory_order_acquire)) == seen) {
            if (atomic_load(&P.stop)) return NULL;
            if (++spins > 4096) { sched_yield(); spins = 0; }
        }
        seen = g;
        job_run(t);
        atomic_fetch_add_explicit(&P.done, 1, memory_order_acq_rel);
    }
}

static void pool_start(int nthreads) {
    memset(&P, 0, sizeof P);
    P.n = nthreads - 1;
    for (int i = 0; i < P.n; i++) pthread_create(&P.th[i], NULL, worker, (void *)(intptr_t)(i + 1));
}

static void pool_stop(void) {
    atomic_store(&P.stop, 1);
    for (int i = 0; i < P.n; i++) pthread_join(P.th[i], NULL);
}

/* Runs fn over [0, d) on `active` threads (caller is thread 0). */
static void pool_run(rows_fn fn, void *ctx, int d, int active, int chunk) {
    if (active <= 1) { fn(ctx, 0, d); return; }
    P.fn = fn; P.ctx = ctx; P.d = d; P.active = active; P.chunk = chunk;
    atomic_store_explicit(&P.cursor, active * (chunk > 0 ? chunk : 0), memory_order_relaxed);
    atomic_store_explicit(&P.done, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&P.gen, 1, memory_order_release);
    job_run(0);
    while (atomic_load_explicit(&P.done, memory_order_acquire) < P.n) { /* spin */ }
}

/* ---------------------------------------------------------------- row kernels */

typedef struct { const operands_t *op; float *y; int group; } rows_ctx_t;

static void rows_gemv(void *vctx, int r0, int r1) {
    const rows_ctx_t *c = vctx;
    const operands_t *op = c->op;
    for (int r = r0; r < r1; r++) {
        const uint8_t *wr = op->W + (size_t)r * op->row_bytes;
        c->y[r] = op->qtype == 8 ? vec_dot_q8_0_q8_0_deltas(op->X, op->xd, wr, op->n)
                                 : vec_dot_q4_K_q8_K(wr, op->X, op->n);
    }
}

/* Q4_K multi-column: each weight row against nb activation rows, `group`
 * columns per vec_dot_q4_K_q8_K_ptrs pass (the candidate). */
static void rows_cols(void *vctx, int r0, int r1) {
    const rows_ctx_t *c = vctx;
    const operands_t *op = c->op;
    float tmp[8];
    for (int r = r0; r < r1; r++) {
        const uint8_t *wr = op->W + (size_t)r * op->row_bytes;
        for (int c0 = 0; c0 < op->nb; c0 += c->group) {
            const int g = op->nb - c0 < c->group ? op->nb - c0 : c->group;
            const block_q8_K *ptrs[8];
            for (int j = 0; j < g; j++) ptrs[j] = (const block_q8_K *)(op->X + (size_t)(c0 + j) * op->x_stride);
            vec_dot_q4_K_q8_K_ptrs(wr, ptrs, g, op->n, tmp);
            for (int j = 0; j < g; j++) c->y[(size_t)(c0 + j) * (size_t)op->d + (size_t)r] = tmp[j];
        }
    }
}

/* ---------------------------------------------------------------- timing */

static int g_reps = 15, g_warm = 3;

static double time_run(rows_fn fn, rows_ctx_t *ctx, int d, int active, int chunk) {
    double t[64];
    const int reps = g_reps < 64 ? g_reps : 64;
    for (int i = 0; i < g_warm; i++) pool_run(fn, ctx, d, active, chunk);
    for (int i = 0; i < reps; i++) {
        const double t0 = now_ms();
        pool_run(fn, ctx, d, active, chunk);
        t[i] = now_ms() - t0;
    }
    return median(t, reps);
}

/* ---------------------------------------------------------------- JSON */

static FILE *J;
static int j_first;
static void jsep(void) { if (!j_first) fputs(",\n", J); j_first = 0; }

/* ---------------------------------------------------------------- sections */

static int g_threads, g_inject;

/* One candidate: validate (reference + bitwise vs single thread), then time.
 * Returns the median ms, or -1 when the candidate was rejected. */
static double gemv_candidate(const operands_t *op, const float *y1, int th, int chunk, int inject, const char *qname) {
    float *y = xalloc((size_t)op->d * sizeof(float));
    for (int i = 0; i < op->d; i++) y[i] = NAN;
    rows_ctx_t ctx = { op, y, 1 };
    P.inject_skip = inject;
    pool_run(rows_gemv, &ctx, op->d, th, chunk);
    P.inject_skip = 0;
    const double err = check_out(op, y, 1);
    const int bitwise = memcmp(y, y1, (size_t)op->d * sizeof(float)) == 0;
    jsep();
    if (err > 1.0 || !bitwise) {
        fprintf(J, "      {\"qtype\": \"%s\", \"threads\": %d, \"chunk\": %d, \"valid\": false, \"err\": %.3g, \"bitwise\": %s%s}",
                qname, th, chunk, err, bitwise ? "true" : "false", inject ? ", \"injected_bug\": true" : "");
        free(y);
        return -1;
    }
    const double ms = time_run(rows_gemv, &ctx, op->d, th, chunk);
    const double gbs = (double)op->row_bytes * op->d / (ms * 1e6);
    fprintf(J, "      {\"qtype\": \"%s\", \"threads\": %d, \"chunk\": %d, \"valid\": true, \"err\": %.3g, \"ms\": %.4f, \"gbps\": %.2f}",
            qname, th, chunk, err, ms, gbs);
    free(y);
    return ms;
}

/* The chunk is picked at the full thread count (picolm runs every GEMV on its
 * whole pool); the fastest thread count is reported on its own. The winner and
 * the default are then re-timed alternately (5 rounds, median of each) so a
 * noisy moment during the sweep cannot pick the winner. */
static void section_gemv_chunk(int quick) {
    enum { NCH = 6 };
    static const int chunks[NCH] = { 0, 8, 16, 32, 64, 128 };
    const int qts[2] = { 8, 12 };
    const char *qn[2] = { "Q8_0", "Q4_K" };
    const int n = 4096, d = quick ? 2048 : 11008;
    fputs("  \"gemv_chunk\": {\n    \"shape\": {\"n\": ", J);
    fprintf(J, "%d, \"d\": %d},\n    \"default\": {\"chunk\": 32, \"threads\": %d},\n    \"candidates\": [\n", n, d, g_threads);
    j_first = 1;
    int bch[2], bth[2]; double bms[2], dms[2], thms[2];
    for (int q = 0; q < 2; q++) {
        operands_t op;
        operands_init(&op, qts[q], n, d, 1);
        float *y1 = xalloc((size_t)d * sizeof(float));
        rows_ctx_t c1 = { &op, y1, 1 };
        rows_gemv(&c1, 0, d);
        double full[NCH];
        bth[q] = 1; thms[q] = 1e300;
        for (int th = 1; th <= g_threads; th++)
            for (int k = 0; k < NCH; k++) {
                if (th == 1 && k > 0) continue;          /* chunking is moot on one thread */
                const double ms = gemv_candidate(&op, y1, th, chunks[k], 0, qn[q]);
                if (th == g_threads) full[k] = ms;
                if (ms > 0 && ms < thms[q]) { thms[q] = ms; bth[q] = th; }
            }
        if (g_inject && g_threads >= 2) (void)gemv_candidate(&op, y1, g_threads, 0, 1, qn[q]);
        int bk = 3;                                      /* chunk 32 */
        for (int k = 0; k < NCH; k++) if (full[k] > 0 && (full[bk] <= 0 || full[k] < full[bk])) bk = k;
        bch[q] = chunks[bk];
        float *yd = xalloc((size_t)d * sizeof(float));
        rows_ctx_t cd = { &op, yd, 1 };
        double tb[5], td[5];
        for (int r = 0; r < 5; r++) {
            td[r] = time_run(rows_gemv, &cd, d, g_threads, 32);
            tb[r] = time_run(rows_gemv, &cd, d, g_threads, bch[q]);
        }
        dms[q] = median(td, 5); bms[q] = median(tb, 5);
        free(yd); free(y1);
        operands_free(&op);
    }
    fputs("\n    ],\n    \"best\": [\n", J);
    for (int q = 0; q < 2; q++) {
        const double rb = (double)(qts[q] == 8 ? (size_t)(n / 32) * sizeof(block_q8_0) : (size_t)(n / 256) * sizeof(block_q4_K));
        fprintf(J, "      {\"qtype\": \"%s\", \"threads\": %d, \"chunk\": %d, \"ms\": %.4f, \"default_ms\": %.4f, \"gbps\": %.2f,"
                   " \"best_threads\": %d, \"best_threads_ms\": %.4f, \"best_threads_gbps\": %.2f}%s\n",
                qn[q], g_threads, bch[q], bms[q], dms[q], rb * d / (bms[q] * 1e6),
                bth[q], thms[q], rb * d / (thms[q] * 1e6), q ? "" : ",");
    }
    fputs("    ]\n  },\n", J);
}

static void section_min_rows(int quick) {
    static const int ds[] = { 1, 2, 4, 8, 12, 16, 24, 32, 48, 64 };
    const int n = quick ? 8192 : 16384;
    fprintf(J, "  \"min_rows\": {\n    \"qtype\": \"Q8_0\", \"n\": %d, \"threads\": %d, \"default\": 16,\n    \"points\": [\n", n, g_threads);
    j_first = 1;
    int win_from = -1;
    for (size_t k = 0; k < sizeof ds / sizeof ds[0]; k++) {
        operands_t op;
        operands_init(&op, 8, n, ds[k], 1);
        float *y1 = xalloc((size_t)op.d * sizeof(float)), *yt = xalloc((size_t)op.d * sizeof(float));
        rows_ctx_t c1 = { &op, y1, 1 }, ct = { &op, yt, 1 };
        rows_gemv(&c1, 0, op.d);
        pool_run(rows_gemv, &ct, op.d, g_threads, 0);
        const double err = check_out(&op, y1, 1);
        const int ok = err <= 1.0 && memcmp(y1, yt, (size_t)op.d * sizeof(float)) == 0;
        double t1 = 0, tn = 0;
        if (ok) {
            t1 = time_run(rows_gemv, &c1, op.d, 1, 0);
            tn = time_run(rows_gemv, &ct, op.d, g_threads, 0);
        }
        const int wins = ok && tn < t1;
        if (wins && win_from < 0) win_from = ds[k];
        if (!wins) win_from = -1;                        /* must win for every larger d too */
        jsep();
        fprintf(J, "      {\"d\": %d, \"valid\": %s, \"single_us\": %.2f, \"threaded_us\": %.2f, \"threading_wins\": %s}",
                ds[k], ok ? "true" : "false", t1 * 1e3, tn * 1e3, wins ? "true" : "false");
        free(y1); free(yt);
        operands_free(&op);
    }
    fprintf(J, "\n    ],\n    \"best\": {\"min_rows\": %d}\n  },\n", win_from > 0 ? win_from : 0);
}

static void section_kq_cols(int quick) {
    static const int nbs[] = { 2, 4, 8, 16 };
    static const int groups[] = { 1, 2, 4, 8 };
    const int n = 4096, d = quick ? 512 : 2048;
    fprintf(J, "  \"kq_cols\": {\n    \"qtype\": \"Q4_K\", \"n\": %d, \"d\": %d, \"threads\": 1, \"default_group\": 8,\n    \"candidates\": [\n", n, d);
    j_first = 1;
    int best_g[4]; double best_ms[4], def_ms[4];
    for (size_t b = 0; b < sizeof nbs / sizeof nbs[0]; b++) {
        operands_t op;
        operands_init(&op, 12, n, d, nbs[b]);
        best_ms[b] = 1e300; best_g[b] = 8; def_ms[b] = 0;
        float *y = xalloc((size_t)nbs[b] * (size_t)d * sizeof(float));
        for (size_t g = 0; g < sizeof groups / sizeof groups[0]; g++) {
            rows_ctx_t ctx = { &op, y, groups[g] };
            for (size_t i = 0; i < (size_t)nbs[b] * (size_t)d; i++) y[i] = NAN;
            rows_cols(&ctx, 0, d);
            const double err = check_out(&op, y, nbs[b]);
            jsep();
            if (err > 1.0) {
                fprintf(J, "      {\"nb\": %d, \"group\": %d, \"valid\": false, \"err\": %.3g}", nbs[b], groups[g], err);
                continue;
            }
            const double ms = time_run(rows_cols, &ctx, d, 1, 0);
            fprintf(J, "      {\"nb\": %d, \"group\": %d, \"valid\": true, \"err\": %.3g, \"ms\": %.4f}", nbs[b], groups[g], err, ms);
            if (groups[g] == 8) def_ms[b] = ms;
            if (ms < best_ms[b]) { best_ms[b] = ms; best_g[b] = groups[g]; }
        }
        free(y);
        operands_free(&op);
    }
    fputs("\n    ],\n    \"best\": [\n", J);
    for (size_t b = 0; b < sizeof nbs / sizeof nbs[0]; b++)
        fprintf(J, "      {\"nb\": %d, \"group\": %d, \"ms\": %.4f, \"default_ms\": %.4f}%s\n",
                nbs[b], best_g[b], best_ms[b], def_ms[b], b + 1 < sizeof nbs / sizeof nbs[0] ? "," : "");
    fputs("    ]\n  }\n", J);
}

/* ---------------------------------------------------------------- main */

static void cpu_model(char *buf, size_t n) {
    snprintf(buf, n, "unknown");
    FILE *f = fopen("/proc/cpuinfo", "r");
    if (!f) return;
    char line[512];
    while (fgets(line, sizeof line, f))
        if (!strncmp(line, "model name", 10)) {
            char *p = strchr(line, ':');
            if (p) {
                p++;
                while (*p == ' ') p++;
                p[strcspn(p, "\n")] = 0;
                for (char *q = p; *q; q++) if (*q == '"' || *q == '\\') *q = ' ';
                snprintf(buf, n, "%s", p);
            }
            break;
        }
    fclose(f);
}

int main(int argc, char **argv) {
    const char *out = NULL;
    int quick = 0;
    g_threads = (int)sysconf(_SC_NPROCESSORS_ONLN);
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--quick")) quick = 1;
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) g_threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--reps") && i + 1 < argc) g_reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--inject-bad")) g_inject = 1;
        else { fprintf(stderr, "usage: %s [--out FILE] [--quick] [--threads N] [--reps N] [--inject-bad]\n", argv[0]); return 2; }
    }
    if (g_threads < 1) g_threads = 1;
    if (g_threads > 64) g_threads = 64;
    if (g_reps < 3) g_reps = 3;
    if (quick && g_reps > 7) g_reps = 7;
    J = out ? fopen(out, "w") : stdout;
    if (!J) { perror(out); return 2; }
    char model[256];
    cpu_model(model, sizeof model);
    const char *isa =
#if defined(__AVX512F__)
        "avx512";
#elif defined(__AVX2__)
        "avx2";
#elif defined(__ARM_NEON)
        "neon";
#else
        "scalar";
#endif
    pool_start(g_threads);
    fprintf(J, "{\n  \"tool\": \"autotune_cpu\",\n  \"cpu\": {\"model\": \"%s\", \"threads\": %d, \"isa\": \"%s\"},\n"
               "  \"timing\": {\"warmup\": %d, \"reps\": %d, \"stat\": \"median\"},\n", model, g_threads, isa, g_warm, g_reps);
    section_gemv_chunk(quick);
    section_min_rows(quick);
    section_kq_cols(quick);
    fputs("}\n", J);
    pool_stop();
    if (out) fclose(J);
    return 0;
}
