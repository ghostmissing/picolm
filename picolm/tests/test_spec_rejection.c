/* test_spec_rejection.c -- speculative decoding with a sampling temperature.
 *
 * Runs the real spec_decode.c verify loop and the real sampler.c against a
 * stub model (a small bigram table with a position term) and a deterministic
 * stub drafter that proposes a mix of likely and wrong tokens. No model file.
 *
 * Both picolm drafters propose deterministically, so the proposal q is a
 * point mass on the drafted token x. The speculative rejection rule (accept x
 * with probability min(1, p(x)/q(x)), else sample from norm(max(0, p - q)))
 * then reduces to "sample y ~ p, keep x iff y == x", which is what the
 * generation loop does with the rows spec_advance() returns. Checks:
 *
 *  1. Sampled (temperature 0.8, min_p 0.05): the speculative loop commits
 *     exactly the tokens plain decoding samples, seed by seed, over 50000
 *     seeds; again with top-k, top-p and a repeat penalty on.
 *  2. Distribution: the 3-token sequences of the speculative loop match the
 *     exact target distribution (chi-squared and L1 over 50000 draws), and
 *     so does an explicit min(1, p/q) + residual reference sampler driven by
 *     the same drafter (the textbook rule the loop is equivalent to).
 *  3. Greedy (temperature 0): identical to plain decoding, batched and with
 *     --spec-verify-seq.
 *  Drafts must be both accepted and rejected in every run, or the check
 *  proves nothing.
 *
 * Build: make test-spec-rejection */
#include "spec_decode.h"
#include "sampler.h"
#include "tensor.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define V     6        /* vocabulary */
#define DIM   4        /* stub residual width: [token, pos, 0, 0] */
#define NGEN  3        /* generated tokens per run (distribution check) */
#define NLONG 8        /* generated tokens per run (identity checks) */
#define NRUN  50000

/* ---- stub model ---- */

static float g_table[V][V];

static void target_logits(int token, int pos, float *out) {
    for (int v = 0; v < V; v++)
        out[v] = g_table[token][v] + 0.35f * (float)((pos * 7 + v * 3) % 5 == 0);
}

static float g_fwd[V];
float *model_forward(model_t *m, int token, int pos) {
    (void)m;
    target_logits(token, pos, g_fwd);
    return g_fwd;
}

float *model_forward_prefill_range(model_t *m, const int *tokens, int n_tokens, int start_pos,
                                   volatile int *interrupt, int l_lo, int l_hi,
                                   int do_embed, int do_output,
                                   const float *x_in, int x_in_stride, float *x_out) {
    (void)m; (void)interrupt; (void)l_lo; (void)l_hi; (void)do_embed; (void)do_output;
    (void)x_in; (void)x_in_stride;
    for (int i = 0; i < n_tokens; i++) {
        float *x = x_out + (size_t)i * DIM;
        x[0] = (float)tokens[i];
        x[1] = (float)(start_pos + i);
        x[2] = x[3] = 0.0f;
    }
    return x_out;
}

void rmsnorm(float *out, const float *x, const float *w, int size, float eps) {
    (void)w; (void)eps;
    memcpy(out, x, (size_t)size * sizeof(float));
}
void layernorm(float *out, const float *x, const float *w, const float *b, int size, float eps) {
    (void)b;
    rmsnorm(out, x, w, size, eps);
}
void matmul_batch(float *out, const float *x, int n_batch, const void *W, int n, int d, gguf_type_t qtype) {
    (void)W; (void)qtype;
    for (int b = 0; b < n_batch; b++)
        target_logits((int)x[(size_t)b * n], (int)x[(size_t)b * n + 1], out + (size_t)b * d);
}
void tensor_set_repacked(const void *ptr) { (void)ptr; }
void softmax(float *x, int size) {
    float mx = x[0];
    for (int i = 1; i < size; i++) if (x[i] > mx) mx = x[i];
    float sum = 0.0f;
    for (int i = 0; i < size; i++) { x[i] = expf(x[i] - mx); sum += x[i]; }
    for (int i = 0; i < size; i++) x[i] /= sum;
}
int model_has_recurrent_state(const model_t *m) { (void)m; return 0; }
size_t model_recurrent_state_size(const model_t *m) { (void)m; return 0; }
size_t model_recurrent_state_save(const model_t *m, uint8_t *b, size_t n) { (void)m; (void)b; (void)n; return 0; }
size_t model_recurrent_state_restore(model_t *m, const uint8_t *b, size_t n) { (void)m; (void)b; (void)n; return 0; }
int picolm_prefill_ubatch(void) { return 512; }

/* ---- stub drafter: deterministic in the history ---- */

static int argmax_next(int token, int pos) {
    float l[V];
    target_logits(token, pos, l);
    int b = 0;
    for (int v = 1; v < V; v++) if (l[v] > l[b]) b = v;
    return b;
}

/* Follows the target's greedy chain, but every third proposal (by history
 * length) is deliberately a less likely token, so rejections happen too. */
static int mock_draft(spec_drafter_t *d, const int *hist, int n_hist, int *out, int max_draft) {
    (void)d;
    int tok = hist[n_hist - 1], n = max_draft < 3 ? max_draft : 3;
    for (int i = 0; i < n; i++) {
        int pos = n_hist - 1 + i;            /* position of tok */
        int x = argmax_next(tok, pos);
        if ((n_hist + i) % 3 == 0) x = (x + 2) % V;
        out[i] = x;
        tok = x;
    }
    return n;
}
static spec_drafter_t *mock_drafter(void) {
    static spec_drafter_t d;
    memset(&d, 0, sizeof(d));
    d.name = "mock";
    d.draft = mock_draft;
    return &d;
}

/* ---- generation loops ---- */

static const int PROMPT[] = { 1, 4, 2 };
#define NPROMPT 3

static uint64_t splitmix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

static void gen_plain(const sampling_params_t *sp, uint64_t seed, int *out, int ngen) {
    sampler_t s;
    sampler_init(&s, sp, seed);
    sampler_set_history(&s, PROMPT, NPROMPT);
    float l[V];
    target_logits(PROMPT[NPROMPT - 1], NPROMPT - 1, l);
    for (int i = 0; i < ngen; i++) {
        out[i] = sampler_sample(&s, l, V);
        target_logits(out[i], NPROMPT + i, l);
    }
    sampler_free(&s);
}

/* As server.c: prefill logits first, then sample -> spec_advance(). */
static int gen_spec(spec_engine_t *e, const sampling_params_t *sp, uint64_t seed, int *out, int ngen) {
    sampler_t s;
    sampler_init(&s, sp, seed);
    sampler_set_history(&s, PROMPT, NPROMPT);
    spec_set_history(e, PROMPT, NPROMPT);
    float l0[V];
    target_logits(PROMPT[NPROMPT - 1], NPROMPT - 1, l0);
    float *l = l0;
    for (int i = 0; i < ngen; i++) {
        out[i] = sampler_sample(&s, l, V);
        if (i + 1 < ngen) {
            l = spec_advance(e, out[i], NPROMPT + i, NPROMPT + ngen);
            if (!l) { sampler_free(&s); return -1; }
        }
    }
    sampler_free(&s);
    return 0;
}

/* Target distribution of one step with top-k/top-p off: softmax, min_p
 * filter, p^(1/T), renormalize (sampler.c's order). */
static void target_probs(int token, int pos, double T, double min_p, double *p) {
    float l[V];
    target_logits(token, pos, l);
    double mx = l[0], sum = 0.0, pmax = 0.0;
    for (int v = 1; v < V; v++) if (l[v] > mx) mx = l[v];
    for (int v = 0; v < V; v++) { p[v] = exp(l[v] - mx); sum += p[v]; }
    for (int v = 0; v < V; v++) { p[v] /= sum; if (p[v] > pmax) pmax = p[v]; }
    sum = 0.0;
    for (int v = 0; v < V; v++) {
        p[v] = p[v] >= min_p * pmax ? pow(p[v], 1.0 / T) : 0.0;
        sum += p[v];
    }
    for (int v = 0; v < V; v++) p[v] /= sum;
}

static double urand(uint64_t *st) {
    *st = splitmix(*st);
    return (double)(*st >> 11) / (double)(1ull << 53);
}
static int draw(const double *p, uint64_t *st) {
    double r = urand(st), acc = 0.0;
    for (int v = 0; v < V; v++) { acc += p[v]; if (acc > r) return v; }
    for (int v = V - 1; v >= 0; v--) if (p[v] > 0.0) return v;
    return 0;
}

/* The textbook rule with the same drafter: accept x with min(1, p(x)/q(x)),
 * q = point mass on x, else sample the normalized residual max(0, p - q). */
static void gen_reference(double T, double min_p, uint64_t seed, int *out, long *acc, long *rej) {
    int hist[NPROMPT + NGEN + 8];
    memcpy(hist, PROMPT, sizeof(PROMPT));
    int n = NPROMPT, i = 0;
    uint64_t st = seed;
    while (i < NGEN) {
        int dr[4];
        int k = mock_draft(NULL, hist, n, dr, NGEN - i);
        int j = 0;
        for (; j <= k && i < NGEN; j++) {
            double p[V];
            target_probs(hist[n - 1], n - 1, T, min_p, p);
            if (j == k) { hist[n++] = out[i++] = draw(p, &st); break; }   /* bonus token */
            int x = dr[j];
            if (urand(&st) < (p[x] < 1.0 ? p[x] : 1.0)) { hist[n++] = out[i++] = x; (*acc)++; continue; }
            (*rej)++;
            double res[V], sum = 0.0;
            for (int v = 0; v < V; v++) { res[v] = p[v] - (v == x ? 1.0 : 0.0); if (res[v] < 0) res[v] = 0; sum += res[v]; }
            for (int v = 0; v < V; v++) res[v] /= sum;
            hist[n++] = out[i++] = draw(res, &st);
            break;
        }
    }
}

static int seq_index(const int *t) { return (t[0] * V + t[1]) * V + t[2]; }

/* Pearson chi-squared of observed counts against expected probabilities,
 * pooling cells with expected count < 5. Returns the statistic, df in *df. */
static double chi2(const long *obs, const double *prob, int ncell, long total, int *df, double *l1) {
    double stat = 0.0, pool_e = 0.0, pool_o = 0.0;
    int cells = 0;
    *l1 = 0.0;
    for (int c = 0; c < ncell; c++) {
        double e = prob[c] * (double)total;
        *l1 += fabs((double)obs[c] / (double)total - prob[c]);
        if (e < 5.0) { pool_e += e; pool_o += (double)obs[c]; continue; }
        stat += ((double)obs[c] - e) * ((double)obs[c] - e) / e;
        cells++;
    }
    if (pool_e > 0.0) { stat += (pool_o - pool_e) * (pool_o - pool_e) / (pool_e > 1e-9 ? pool_e : 1e-9); cells++; }
    *df = cells - 1;
    return stat;
}

/* Upper 0.1% point of chi-squared (Wilson-Hilferty). */
static double chi2_crit(int df) {
    double z = 3.090232, a = 2.0 / (9.0 * df), t = 1.0 - a + z * sqrt(a);
    return df * t * t * t;
}

static int failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { failures++; printf("FAIL: "); printf(__VA_ARGS__); printf("\n"); } } while (0)

static model_t *stub_model(void) {
    model_t *m = (model_t *)calloc(1, sizeof(model_t));
    if (!m) { perror("calloc"); exit(1); }
    m->config.vocab_size = V;
    m->config.n_embd = DIM;
    m->config.n_layers = 1;
    m->config.max_seq_len = 64;
    m->config.logit_scale = 1.0f;
    m->config.rms_norm_eps = 1e-5f;
    return m;
}

/* Spec vs plain, seed by seed. Returns the number of differing runs and
 * fills the sequence histogram when hist != NULL. */
static long compare_runs(model_t *m, const sampling_params_t *sp, int seq_verify, long nrun,
                         int ngen, long *hist, const char *tag) {
    spec_engine_t *e = spec_create(m, mock_drafter(), 4);
    if (!e) { printf("FAIL: spec_create\n"); exit(1); }
    spec_set_seq_verify(e, seq_verify);
    long diff = 0;
    for (long r = 0; r < nrun; r++) {
        uint64_t seed = splitmix((uint64_t)r + 1);
        int a[NLONG], b[NLONG];
        gen_plain(sp, seed, a, ngen);
        if (gen_spec(e, sp, seed, b, ngen)) { printf("FAIL: spec_advance returned NULL\n"); exit(1); }
        if (memcmp(a, b, (size_t)ngen * sizeof(int))) diff++;
        if (hist) hist[seq_index(b)]++;
    }
    char line[512] = "";
    FILE *f = tmpfile();
    if (f) {
        spec_print_stats(e, f);
        rewind(f);
        if (!fgets(line, sizeof(line), f)) line[0] = 0;
        fclose(f);
    }
    long drafted = 0, accepted = 0;
    const char *d = strstr(line, "drafted "), *ac = strstr(line, "accepted ");
    if (d) drafted = atol(d + 8);
    if (ac) accepted = atol(ac + 9);
    printf("%-28s %ld runs x %d tokens, %ld differ from plain | drafted %ld, accepted %ld\n",
           tag, nrun, ngen, diff, drafted, accepted);
    CHECK(accepted > 0 && nrun * (ngen - 1) - accepted > nrun,
          "%s: drafts were not both accepted and rejected", tag);
    spec_free(e);
    return diff;
}

int main(void) {
    uint64_t st = 12345;
    for (int a = 0; a < V; a++)
        for (int b = 0; b < V; b++) g_table[a][b] = (float)(3.0 * urand(&st));

    model_t *m = stub_model();
    char why[160];
    CHECK(spec_supported(m, 0.8f, why, sizeof(why)), "spec_supported refuses temperature 0.8: %s", why);

    /* 1 + 2: temperature 0.8, min_p 0.05, top-k/top-p off */
    sampling_params_t sp = sampling_params_default();
    sp.temperature = 0.8f; sp.top_k = 0; sp.top_p = 1.0f; sp.min_p = 0.05f;
    sp.repeat_penalty = 1.0f;
    static long hist_spec[V * V * V], hist_ref[V * V * V];
    long diff = compare_runs(m, &sp, 0, NRUN, NGEN, hist_spec, "temp 0.8 min_p 0.05");
    CHECK(diff == 0, "sampled spec differs from plain in %ld runs", diff);
    diff = compare_runs(m, &sp, 0, NRUN, NLONG, NULL, "temp 0.8 min_p 0.05");
    CHECK(diff == 0, "sampled spec differs from plain in %ld runs", diff);

    static double prob[V * V * V];
    for (int t0 = 0; t0 < V; t0++) for (int t1 = 0; t1 < V; t1++) for (int t2 = 0; t2 < V; t2++) {
        double p0[V], p1[V], p2[V];
        target_probs(PROMPT[NPROMPT - 1], NPROMPT - 1, 0.8, 0.05, p0);
        target_probs(t0, NPROMPT, 0.8, 0.05, p1);
        target_probs(t1, NPROMPT + 1, 0.8, 0.05, p2);
        int t[3] = { t0, t1, t2 };
        prob[seq_index(t)] = p0[t0] * p1[t1] * p2[t2];
    }
    int df; double l1;
    double x2 = chi2(hist_spec, prob, V * V * V, NRUN, &df, &l1);
    printf("spec vs exact target:        chi2 %.1f (df %d, 0.1%% limit %.1f), L1 %.4f\n", x2, df, chi2_crit(df), l1);
    CHECK(x2 < chi2_crit(df), "spec sequence distribution differs from the target");
    CHECK(l1 < 0.08, "spec L1 distance %.4f too large", l1);

    long racc = 0, rrej = 0;
    for (long r = 0; r < NRUN; r++) {
        int t[NGEN];
        gen_reference(0.8, 0.05, splitmix((uint64_t)r + 1000003), t, &racc, &rrej);
        hist_ref[seq_index(t)]++;
    }
    x2 = chi2(hist_ref, prob, V * V * V, NRUN, &df, &l1);
    printf("min(1,p/q) reference:        chi2 %.1f (df %d, 0.1%% limit %.1f), L1 %.4f | accepted %ld, rejected %ld\n",
           x2, df, chi2_crit(df), l1, racc, rrej);
    CHECK(x2 < chi2_crit(df), "reference sampler distribution differs from the target");

    /* 1b: top-k, top-p and a repeat penalty on the committed history */
    sampling_params_t sp2 = sp;
    sp2.top_k = 4; sp2.top_p = 0.9f; sp2.min_p = 0.0f; sp2.repeat_penalty = 1.3f; sp2.repeat_last_n = 8;
    diff = compare_runs(m, &sp2, 0, NRUN, NLONG, NULL, "top_k 4 top_p 0.9 rep 1.3");
    CHECK(diff == 0, "sampled spec with penalties differs from plain in %ld runs", diff);

    /* 3: greedy, batched and verified row by row */
    sampling_params_t g = sp;
    g.temperature = 0.0f;
    diff = compare_runs(m, &g, 0, 2000, NLONG, NULL, "greedy batched");
    CHECK(diff == 0, "greedy spec differs from plain in %ld runs", diff);
    diff = compare_runs(m, &g, 1, 2000, NLONG, NULL, "greedy --spec-verify-seq");
    CHECK(diff == 0, "greedy seq-verify spec differs from plain in %ld runs", diff);

    free(m);
    printf("%s\n", failures ? "FAILED" : "all spec rejection checks passed");
    return failures ? 1 : 0;
}
