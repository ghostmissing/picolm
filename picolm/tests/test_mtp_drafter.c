/* test_mtp_drafter.c: experimental/mtp_drafter.{c,h} (no model file needed).
 *
 *  1. Forward pass: mtp_forward (KV cache, incremental) against a separate
 *     double-precision reference in this file that recomputes every position
 *     from scratch, for a dense layer (gated attention, Q/K norm, partial
 *     RoPE) and two MoE layers (shared expert with and without its gate,
 *     top-k renormalised or not). Also a rewind (rows overwritten at a
 *     smaller pos) and k-step greedy drafting (h_out chained).
 *  2. GGUF: a synthetic fixture with the llama.cpp MTP tensor names
 *     (blk.<L>.nextn.*, the layer's attn_* / ffn_*_exps / *_shexp) in
 *     F32 / F16 / BF16 / Q8_0, per-layer head_count_kv array and a skipped
 *     string array, loads to the same logits as the drafter built from the
 *     same (rounded) weights; mtp_gguf_inspect accepts it. A second fixture
 *     with hyper-connection tensors is reported as unsupported and refused.
 *  3. Greedy verification: unit cases, and equality with the stochastic rule
 *     when p and q are one-hot.
 *  4. Stochastic verification: the committed 3-token sequences of the
 *     speculative loop (Markov target p, different Markov draft q, 3 drafts
 *     per round, zeros in p where q has mass and in q where p has mass)
 *     match the exact target distribution (chi-squared over 400000 runs);
 *     the first-draft acceptance rate matches sum(min(p, q)); two broken
 *     rules (accept every draft; resample from p instead of the residual)
 *     must fail the same test, or it would prove nothing. p == q accepts
 *     every draft.
 *
 * Optional: test_mtp_drafter inspect FILE.gguf [layer] lists the MTP tensors
 * of a real model and says what the loader cannot map.
 *
 * Build: make test-mtp-drafter */
#include "experimental/mtp_drafter.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int n_fail = 0, n_check = 0;
#define CHECK(cond, ...) do { n_check++; if (!(cond)) { n_fail++; printf("FAIL %s:%d: ", __FILE__, __LINE__); \
    printf(__VA_ARGS__); printf("\n"); } } while (0)

static mtp_rng R = {12345};
static float frand(float a) { return (float)((mtp_rng_uniform(&R) * 2.0 - 1.0) * a); }
static float *rvec(size_t n, float a) {
    float *p = (float *)malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) p[i] = frand(a);
    return p;
}
static float *nvec(size_t n) {   /* norm gammas around 1 */
    float *p = (float *)malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) p[i] = 1.0f + frand(0.3f);
    return p;
}

/* ---- random layers ---- */

typedef struct { mtp_config c; mtp_weights w; float *mem[32]; int n; } layer;

static const float *keep(layer *L, float *p) { L->mem[L->n++] = p; return p; }

static void make_layer(layer *L, int moe, int gate, int qkn, int shexp, int shexp_gate, int norm_topk) {
    memset(L, 0, sizeof *L);
    mtp_config *c = &L->c;
    c->n_embd = 32; c->n_vocab = 50; c->n_head = 4; c->n_head_kv = moe ? 1 : 2; c->head_dim = moe ? 8 : 16;
    c->rope_dim = moe ? 8 : 8; c->rope_base = 10000.0f; c->eps = 1e-6f;
    c->qk_norm = qkn; c->attn_gate = gate; c->n_ctx = 16;
    if (moe) { c->n_expert = 6; c->n_expert_used = 2; c->n_ff_exp = 16; c->norm_topk = norm_topk; }
    else c->n_ff = 48;
    c->n_ff_shexp = shexp ? 24 : 0;
    const size_t E = 32, V = 50, QD = (size_t)c->n_head * c->head_dim, KV = (size_t)c->n_head_kv * c->head_dim;
    const float s = 0.25f;
    mtp_weights *w = &L->w;
    w->tok_embd = keep(L, rvec(V * E, 1.0f));
    w->output = keep(L, rvec(V * E, s));
    w->head_norm = keep(L, nvec(E));
    w->enorm = keep(L, nvec(E));
    w->hnorm = keep(L, nvec(E));
    w->eh_proj = keep(L, rvec(E * 2 * E, s));
    w->attn_norm = keep(L, nvec(E));
    w->wq = keep(L, rvec(QD * (gate ? 2 : 1) * E, s));
    w->wk = keep(L, rvec(KV * E, s));
    w->wv = keep(L, rvec(KV * E, s));
    w->wo = keep(L, rvec(E * QD, s));
    if (qkn) { w->q_norm = keep(L, nvec((size_t)c->head_dim)); w->k_norm = keep(L, nvec((size_t)c->head_dim)); }
    w->ffn_norm = keep(L, nvec(E));
    if (moe) {
        const size_t NE = 6, F = 16;
        w->router = keep(L, rvec(NE * E, 1.0f));
        w->ffn_gate = keep(L, rvec(NE * F * E, s));
        w->ffn_up = keep(L, rvec(NE * F * E, s));
        w->ffn_down = keep(L, rvec(NE * E * F, s));
    } else {
        w->ffn_gate = keep(L, rvec(48 * E, s));
        w->ffn_up = keep(L, rvec(48 * E, s));
        w->ffn_down = keep(L, rvec(E * 48, s));
    }
    if (shexp) {
        w->shexp_gate = keep(L, rvec(24 * E, s));
        w->shexp_up = keep(L, rvec(24 * E, s));
        w->shexp_down = keep(L, rvec(E * 24, s));
        if (shexp_gate) w->shexp_inp = keep(L, rvec(E, 0.5f));
    }
}
static void free_layer(layer *L) { for (int i = 0; i < L->n; i++) free(L->mem[i]); }

/* ---- reference (double, recomputes all positions) ---- */

static void r_mv(double *o, const float *W, const double *x, int rows, int cols) {
    for (int r = 0; r < rows; r++) { double s = 0; for (int i = 0; i < cols; i++) s += (double)W[(size_t)r * cols + i] * x[i]; o[r] = s; }
}
static void r_norm(double *y, const double *x, const float *w, int n, double eps) {
    double ss = 0; for (int i = 0; i < n; i++) ss += x[i] * x[i];
    const double inv = 1.0 / sqrt(ss / n + eps);
    for (int i = 0; i < n; i++) y[i] = x[i] * inv * (w ? (double)w[i] : 1.0);
}
static void r_rope(double *v, int rd, int pos, double base) {
    for (int i = 0; i < rd / 2; i++) {
        const double th = pos * pow(base, -2.0 * i / rd), a = v[i], b = v[i + rd / 2];
        v[i] = a * cos(th) - b * sin(th); v[i + rd / 2] = a * sin(th) + b * cos(th);
    }
}
static double r_sig(double x) { return 1.0 / (1.0 + exp(-x)); }
static void r_swiglu(double *out, const float *g, const float *u, const float *d, const double *x, int E, int F, double sc) {
    double *a = (double *)malloc((size_t)F * 8), *b = (double *)malloc((size_t)F * 8), *o = (double *)malloc((size_t)E * 8);
    r_mv(a, g, x, F, E); r_mv(b, u, x, F, E);
    for (int i = 0; i < F; i++) a[i] = a[i] * r_sig(a[i]) * b[i];
    r_mv(o, d, a, E, F);
    for (int i = 0; i < E; i++) out[i] += sc * o[i];
    free(a); free(b); free(o);
}

/* x after eh_proj, q (all heads, gate kept), k, v of position t. */
static void r_pre(const layer *L, const float *h, int tok, int t, double *x, double *q, double *k, double *v) {
    const mtp_config *c = &L->c; const mtp_weights *w = &L->w;
    const int E = c->n_embd, HD = c->head_dim, QD = c->n_head * HD, KV = c->n_head_kv * HD;
    double cat[64], xn[32], e[32], hh[32];
    for (int i = 0; i < E; i++) { e[i] = w->tok_embd[(size_t)tok * E + i]; hh[i] = h[i]; }
    r_norm(cat, e, w->enorm, E, c->eps); r_norm(cat + E, hh, w->hnorm, E, c->eps);
    r_mv(x, w->eh_proj, cat, E, 2 * E);
    r_norm(xn, x, w->attn_norm, E, c->eps);
    r_mv(q, w->wq, xn, c->attn_gate ? 2 * QD : QD, E);
    r_mv(k, w->wk, xn, KV, E); r_mv(v, w->wv, xn, KV, E);
    const int qs = c->attn_gate ? 2 * HD : HD;
    for (int hd = 0; hd < c->n_head; hd++) {
        if (c->qk_norm) r_norm(q + hd * qs, q + hd * qs, w->q_norm, HD, c->eps);
        if (c->rope_dim) r_rope(q + hd * qs, c->rope_dim, t, c->rope_base);
    }
    for (int hd = 0; hd < c->n_head_kv; hd++) {
        if (c->qk_norm) r_norm(k + hd * HD, k + hd * HD, w->k_norm, HD, c->eps);
        if (c->rope_dim) r_rope(k + hd * HD, c->rope_dim, t, c->rope_base);
    }
}

static void r_step(const layer *L, float (*hs)[32], const int *toks, int pos, double *logits, double *hout) {
    const mtp_config *c = &L->c; const mtp_weights *w = &L->w;
    const int E = c->n_embd, HD = c->head_dim, QD = c->n_head * HD;
    static double K[16][64], Vv[16][64], q[128], x[32], xn[32], att[64], o[32];
    for (int t = 0; t <= pos; t++) r_pre(L, hs[t], toks[t], t, x, q, K[t], Vv[t]);   /* leaves x, q of pos */
    const int qs = c->attn_gate ? 2 * HD : HD, G = c->n_head / c->n_head_kv;
    for (int hd = 0; hd < c->n_head; hd++) {
        double s[16], mx = -1e300, sum = 0;
        for (int t = 0; t <= pos; t++) {
            double d = 0; for (int i = 0; i < HD; i++) d += q[hd * qs + i] * K[t][(hd / G) * HD + i];
            s[t] = d / sqrt((double)HD); if (s[t] > mx) mx = s[t];
        }
        for (int t = 0; t <= pos; t++) { s[t] = exp(s[t] - mx); sum += s[t]; }
        for (int i = 0; i < HD; i++) {
            double a = 0; for (int t = 0; t <= pos; t++) a += s[t] * Vv[t][(hd / G) * HD + i];
            att[hd * HD + i] = a / sum * (c->attn_gate ? r_sig(q[hd * qs + HD + i]) : 1.0);
        }
    }
    r_mv(o, w->wo, att, E, QD);
    for (int i = 0; i < E; i++) x[i] += o[i];
    r_norm(xn, x, w->ffn_norm, E, c->eps);
    if (c->n_expert) {
        double rl[8], mx = -1e300, sum = 0; int used[8] = {0};
        r_mv(rl, w->router, xn, c->n_expert, E);
        for (int e = 0; e < c->n_expert; e++) if (rl[e] > mx) mx = rl[e];
        for (int e = 0; e < c->n_expert; e++) { rl[e] = exp(rl[e] - mx); sum += rl[e]; }
        for (int e = 0; e < c->n_expert; e++) rl[e] /= sum;
        int sel[8]; double ws = 0;
        for (int j = 0; j < c->n_expert_used; j++) {
            int b = -1; for (int e = 0; e < c->n_expert; e++) if (!used[e] && (b < 0 || rl[e] > rl[b])) b = e;
            used[b] = 1; sel[j] = b; ws += rl[b];
        }
        const size_t F = (size_t)c->n_ff_exp;
        for (int j = 0; j < c->n_expert_used; j++)
            r_swiglu(x, w->ffn_gate + sel[j] * F * E, w->ffn_up + sel[j] * F * E, w->ffn_down + sel[j] * E * F, xn, E,
                     (int)F, c->norm_topk ? rl[sel[j]] / ws : rl[sel[j]]);
    } else r_swiglu(x, w->ffn_gate, w->ffn_up, w->ffn_down, xn, E, c->n_ff, 1.0);
    if (c->n_ff_shexp) {
        double g = 1.0;
        if (w->shexp_inp) { double d = 0; for (int i = 0; i < E; i++) d += w->shexp_inp[i] * xn[i]; g = r_sig(d); }
        r_swiglu(x, w->shexp_gate, w->shexp_up, w->shexp_down, xn, E, c->n_ff_shexp, g);
    }
    for (int i = 0; i < E; i++) hout[i] = x[i];
    r_norm(xn, x, w->head_norm, E, c->eps);
    r_mv(logits, w->output, xn, c->n_vocab, E);
}

static double maxdiff(const float *a, const double *b, int n, double *bmax) {
    double m = 0, bm = 0;
    for (int i = 0; i < n; i++) { const double d = fabs(a[i] - b[i]); if (d > m) m = d; if (fabs(b[i]) > bm) bm = fabs(b[i]); }
    if (bmax) *bmax = bm;
    return m;
}

static void test_forward(const char *name, int moe, int gate, int qkn, int shexp, int shg, int ntk) {
    layer L;
    make_layer(&L, moe, gate, qkn, shexp, shg, ntk);
    mtp_drafter *d = mtp_create(&L.c, &L.w);
    CHECK(d != NULL, "%s: create", name);
    if (!d) { free_layer(&L); return; }
    float hs[16][32], lg[50], ho[32];
    int toks[16];
    double rl[50], rh[32], worst = 0;
    for (int t = 0; t < 12; t++) {
        for (int i = 0; i < 32; i++) hs[t][i] = frand(2.0f);
        toks[t] = (int)(mtp_rng_uniform(&R) * 50);
        CHECK(mtp_forward(d, hs[t], toks[t], t, lg, ho) == 0, "%s: forward %d", name, t);
        r_step(&L, hs, toks, t, rl, rh);
        double bm, bh;
        const double dl = maxdiff(lg, rl, 50, &bm) / (bm > 1 ? bm : 1), dh = maxdiff(ho, rh, 32, &bh) / (bh > 1 ? bh : 1);
        if (dl > worst) worst = dl;
        if (dh > worst) worst = dh;
    }
    CHECK(worst < 2e-5, "%s: forward vs reference rel err %.3g", name, worst);
    CHECK(mtp_n_past(d) == 12, "%s: n_past", name);
    /* rewind to 5 with new inputs */
    double w2 = 0;
    for (int t = 5; t < 12; t++) {
        for (int i = 0; i < 32; i++) hs[t][i] = frand(2.0f);
        toks[t] = (int)(mtp_rng_uniform(&R) * 50);
        mtp_forward(d, hs[t], toks[t], t, lg, NULL);
        r_step(&L, hs, toks, t, rl, rh);
        double bm;
        const double dl = maxdiff(lg, rl, 50, &bm) / (bm > 1 ? bm : 1);
        if (dl > w2) w2 = dl;
    }
    CHECK(w2 < 2e-5, "%s: rewind rel err %.3g", name, w2);
    CHECK(mtp_forward(d, hs[0], 0, 13, lg, NULL) != 0, "%s: pos past n_past must fail", name);
    CHECK(mtp_forward(d, hs[0], 50, 3, lg, NULL) != 0, "%s: bad token must fail", name);
    /* greedy drafting from pos 3: chain h_out and argmax */
    int dr[4];
    float q[4 * 50];
    CHECK(mtp_draft(d, hs[3], toks[3], 3, 4, 0.0f, NULL, dr, q) == 4, "%s: draft", name);
    {
        float hc[16][32]; int tc[16];
        memcpy(hc, hs, sizeof hc); memcpy(tc, toks, sizeof tc);
        int okd = 1;
        for (int i = 0; i < 4; i++) {
            r_step(&L, hc, tc, 3 + i, rl, rh);
            int b = 0; for (int v = 1; v < 50; v++) if (rl[v] > rl[b]) b = v;
            okd &= dr[i] == b && q[i * 50 + b] == 1.0f;
            for (int j = 0; j < 32; j++) hc[4 + i][j] = (float)rh[j];
            tc[4 + i] = b;
        }
        CHECK(okd, "%s: greedy draft chain differs from reference", name);
    }
    printf("ok   forward %-22s rel err %.2g (rewind %.2g)\n", name, worst, w2);
    mtp_free(d);
    free_layer(&L);
}

/* ---- GGUF fixture ---- */

enum { T_F32 = 0, T_F16 = 1, T_Q8 = 8, T_BF16 = 30 };

static uint16_t f2h(float f) {   /* round to nearest even, normal range + zero */
    uint32_t b; memcpy(&b, &f, 4);
    const uint32_t s = (b >> 16) & 0x8000; int e = (int)((b >> 23) & 0xFF) - 127 + 15; uint32_t m = b & 0x7FFFFF;
    if (e <= 0) return (uint16_t)s;
    uint32_t r = ((uint32_t)e << 10) | (m >> 13);
    const uint32_t rest = m & 0x1FFF;
    if (rest > 0x1000 || (rest == 0x1000 && (r & 1))) r++;
    return (uint16_t)(s | r);
}
static float h2f(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1F, m = h & 0x3FF;
    uint32_t b = e ? s | ((e + 112) << 23) | (m << 13) : s;
    float f; memcpy(&f, &b, 4); return f;
}
static uint16_t f2bf(float f) { uint32_t b; memcpy(&b, &f, 4); return (uint16_t)((b + 0x7FFF + ((b >> 16) & 1)) >> 16); }
static float bf2f(uint16_t h) { uint32_t b = (uint32_t)h << 16; float f; memcpy(&f, &b, 4); return f; }

/* Round a tensor in place to what its GGUF type stores; returns the bytes. */
static unsigned char *encode(float *x, size_t n, int type, size_t *bytes) {
    unsigned char *o;
    if (type == T_F32) { *bytes = n * 4; o = (unsigned char *)malloc(*bytes); memcpy(o, x, *bytes); return o; }
    if (type == T_F16 || type == T_BF16) {
        *bytes = n * 2; o = (unsigned char *)malloc(*bytes);
        for (size_t i = 0; i < n; i++) {
            const uint16_t h = type == T_F16 ? f2h(x[i]) : f2bf(x[i]);
            memcpy(o + 2 * i, &h, 2); x[i] = type == T_F16 ? h2f(h) : bf2f(h);
        }
        return o;
    }
    *bytes = n / 32 * 34; o = (unsigned char *)malloc(*bytes);
    for (size_t b = 0; b < n / 32; b++) {
        float amax = 0; for (int i = 0; i < 32; i++) if (fabsf(x[b * 32 + i]) > amax) amax = fabsf(x[b * 32 + i]);
        const uint16_t dh = f2h(amax / 127.0f); const float dd = h2f(dh), id = dd > 0 ? 1.0f / dd : 0.0f;
        memcpy(o + b * 34, &dh, 2);
        for (int i = 0; i < 32; i++) {
            const int qv = (int)lrintf(x[b * 32 + i] * id);
            const int8_t q8 = (int8_t)(qv > 127 ? 127 : qv < -127 ? -127 : qv);
            o[b * 34 + 2 + i] = (unsigned char)q8; x[b * 32 + i] = dd * (float)q8;
        }
    }
    return o;
}

typedef struct { const char *name; float *data; int nd; uint64_t ne[3]; int type; unsigned char *enc; size_t bytes; } ftensor;

static void w_str(FILE *f, const char *s) { uint64_t n = strlen(s); fwrite(&n, 8, 1, f); fwrite(s, 1, n, f); }
static void w_kv_u32(FILE *f, const char *k, uint32_t v) { uint32_t t = 4; w_str(f, k); fwrite(&t, 4, 1, f); fwrite(&v, 4, 1, f); }
static void w_kv_f32(FILE *f, const char *k, float v) { uint32_t t = 6; w_str(f, k); fwrite(&t, 4, 1, f); fwrite(&v, 4, 1, f); }

static int write_fixture(const char *path, ftensor *ts, int nt, const layer *L) {
    FILE *f = fopen(path, "wb");
    if (!f) return 0;
    const uint32_t magic = 0x46554747u, ver = 3;
    const uint64_t n_t = (uint64_t)nt, n_kv = 14;
    fwrite(&magic, 4, 1, f); fwrite(&ver, 4, 1, f); fwrite(&n_t, 8, 1, f); fwrite(&n_kv, 8, 1, f);
    { uint32_t t = 8; w_str(f, "general.architecture"); fwrite(&t, 4, 1, f); w_str(f, "testmtp"); }
    w_kv_u32(f, "general.alignment", 64);
    { /* a string array to skip */
        uint32_t t = 9, et = 8; uint64_t n = 3; w_str(f, "tokenizer.ggml.tokens"); fwrite(&t, 4, 1, f);
        fwrite(&et, 4, 1, f); fwrite(&n, 8, 1, f); w_str(f, "a"); w_str(f, "bb"); w_str(f, "ccc");
    }
    w_kv_u32(f, "testmtp.block_count", 3);
    w_kv_u32(f, "testmtp.nextn_predict_layers", 1);
    w_kv_u32(f, "testmtp.embedding_length", (uint32_t)L->c.n_embd);
    w_kv_u32(f, "testmtp.attention.head_count", (uint32_t)L->c.n_head);
    { /* per-layer kv heads: only element 2 (the MTP layer) is right */
        uint32_t t = 9, et = 5; uint64_t n = 3; int32_t v[3] = {4, 4, L->c.n_head_kv};
        w_str(f, "testmtp.attention.head_count_kv"); fwrite(&t, 4, 1, f); fwrite(&et, 4, 1, f); fwrite(&n, 8, 1, f);
        fwrite(v, 4, 3, f);
    }
    w_kv_u32(f, "testmtp.attention.key_length", (uint32_t)L->c.head_dim);
    w_kv_u32(f, "testmtp.rope.dimension_count", (uint32_t)L->c.rope_dim);
    w_kv_f32(f, "testmtp.rope.freq_base", L->c.rope_base);
    w_kv_f32(f, "testmtp.attention.layer_norm_rms_epsilon", L->c.eps);
    w_kv_u32(f, "testmtp.expert_used_count", (uint32_t)L->c.n_expert_used);
    w_kv_u32(f, "testmtp.expert_count", (uint32_t)L->c.n_expert);
    uint64_t off = 0;
    for (int i = 0; i < nt; i++) {
        w_str(f, ts[i].name);
        const uint32_t nd = (uint32_t)ts[i].nd, ty = (uint32_t)ts[i].type;
        fwrite(&nd, 4, 1, f); fwrite(ts[i].ne, 8, nd, f); fwrite(&ty, 4, 1, f); fwrite(&off, 8, 1, f);
        off += (ts[i].bytes + 63) / 64 * 64;
    }
    long here = ftell(f);
    while (here % 64) { fputc(0, f); here++; }
    for (int i = 0; i < nt; i++) {
        fwrite(ts[i].enc, 1, ts[i].bytes, f);
        for (size_t p = ts[i].bytes; p % 64; p++) fputc(0, f);
    }
    fclose(f);
    return 1;
}

static void test_gguf(void) {
    layer L;
    make_layer(&L, 1, 1, 1, 1, 1, 1);
    const int E = 32, V = 50, QD = 32, KV = 8, NE = 6, F = 16, SF = 24;
    /* writable copies: encode() rounds them to the stored type */
#define DUP(p, n) ((float *)memcpy(malloc((size_t)(n) * 4), (p), (size_t)(n) * 4))
    ftensor ts[] = {
        {"token_embd.weight", DUP(L.w.tok_embd, V * E), 2, {E, V, 1}, T_F16, 0, 0},
        {"output.weight", DUP(L.w.output, V * E), 2, {E, V, 1}, T_Q8, 0, 0},
        {"output_norm.weight", DUP(L.w.head_norm, E), 1, {E, 1, 1}, T_F32, 0, 0},
        {"blk.0.attn_q.weight", DUP(L.w.wq, 2 * QD * E), 2, {E, 2 * QD, 1}, T_F32, 0, 0},   /* decoy */
        {"blk.2.nextn.eh_proj.weight", DUP(L.w.eh_proj, 2 * E * E), 2, {2 * E, E, 1}, T_BF16, 0, 0},
        {"blk.2.nextn.enorm.weight", DUP(L.w.enorm, E), 1, {E, 1, 1}, T_F32, 0, 0},
        {"blk.2.nextn.hnorm.weight", DUP(L.w.hnorm, E), 1, {E, 1, 1}, T_F32, 0, 0},
        {"blk.2.attn_norm.weight", DUP(L.w.attn_norm, E), 1, {E, 1, 1}, T_F32, 0, 0},
        {"blk.2.attn_q.weight", DUP(L.w.wq, 2 * QD * E), 2, {E, 2 * QD, 1}, T_Q8, 0, 0},
        {"blk.2.attn_k.weight", DUP(L.w.wk, KV * E), 2, {E, KV, 1}, T_F16, 0, 0},
        {"blk.2.attn_v.weight", DUP(L.w.wv, KV * E), 2, {E, KV, 1}, T_F32, 0, 0},
        {"blk.2.attn_output.weight", DUP(L.w.wo, E * QD), 2, {QD, E, 1}, T_Q8, 0, 0},
        {"blk.2.attn_q_norm.weight", DUP(L.w.q_norm, 8), 1, {8, 1, 1}, T_F32, 0, 0},
        {"blk.2.attn_k_norm.weight", DUP(L.w.k_norm, 8), 1, {8, 1, 1}, T_F32, 0, 0},
        {"blk.2.post_attention_norm.weight", DUP(L.w.ffn_norm, E), 1, {E, 1, 1}, T_F32, 0, 0},
        {"blk.2.ffn_gate_inp.weight", DUP(L.w.router, NE * E), 2, {E, NE, 1}, T_F32, 0, 0},
        {"blk.2.ffn_gate_exps.weight", DUP(L.w.ffn_gate, NE * F * E), 3, {E, F, NE}, T_Q8, 0, 0},
        {"blk.2.ffn_up_exps.weight", DUP(L.w.ffn_up, NE * F * E), 3, {E, F, NE}, T_F16, 0, 0},
        {"blk.2.ffn_down_exps.weight", DUP(L.w.ffn_down, NE * E * F), 3, {F, E, NE}, T_F32, 0, 0},
        {"blk.2.ffn_gate_shexp.weight", DUP(L.w.shexp_gate, SF * E), 2, {E, SF, 1}, T_F32, 0, 0},
        {"blk.2.ffn_up_shexp.weight", DUP(L.w.shexp_up, SF * E), 2, {E, SF, 1}, T_BF16, 0, 0},
        {"blk.2.ffn_down_shexp.weight", DUP(L.w.shexp_down, E * SF), 2, {SF, E, 1}, T_F32, 0, 0},
        {"blk.2.ffn_gate_inp_shexp.weight", DUP(L.w.shexp_inp, E), 1, {E, 1, 1}, T_F32, 0, 0},
    };
    const int nt = (int)(sizeof ts / sizeof ts[0]);
    for (int i = 0; i < nt; i++) {
        size_t n = (size_t)(ts[i].ne[0] * ts[i].ne[1] * ts[i].ne[2]);
        ts[i].enc = encode(ts[i].data, n, ts[i].type, &ts[i].bytes);
    }
    /* the direct drafter uses the same rounded values */
    mtp_weights w = L.w;
    w.tok_embd = ts[0].data; w.output = ts[1].data; w.head_norm = ts[2].data; w.eh_proj = ts[4].data;
    w.enorm = ts[5].data; w.hnorm = ts[6].data; w.attn_norm = ts[7].data; w.wq = ts[8].data; w.wk = ts[9].data;
    w.wv = ts[10].data; w.wo = ts[11].data; w.q_norm = ts[12].data; w.k_norm = ts[13].data; w.ffn_norm = ts[14].data;
    w.router = ts[15].data; w.ffn_gate = ts[16].data; w.ffn_up = ts[17].data; w.ffn_down = ts[18].data;
    w.shexp_gate = ts[19].data; w.shexp_up = ts[20].data; w.shexp_down = ts[21].data; w.shexp_inp = ts[22].data;
    char path[] = "/tmp/test_mtp_fixture_XXXXXX";
    const int fd = mkstemp(path);
    CHECK(fd >= 0, "mkstemp");
    if (fd >= 0) close(fd);
    CHECK(write_fixture(path, ts, nt, &L), "write fixture");
    char why[256] = "";
    FILE *devnull = fopen("/dev/null", "w");
    CHECK(mtp_gguf_inspect(path, -1, devnull) == 0, "inspect fixture");
    mtp_drafter *a = mtp_load_gguf(path, -1, 16, why, sizeof why);
    CHECK(a != NULL, "load fixture: %s", why);
    mtp_drafter *b = mtp_create(&L.c, &w);
    if (a && b) {
        float h[32], la[50], lb[50], ha[32], hb[32];
        int same = 1;
        for (int t = 0; t < 10; t++) {
            for (int i = 0; i < 32; i++) h[i] = frand(2.0f);
            const int tok = (int)(mtp_rng_uniform(&R) * 50);
            mtp_forward(a, h, tok, t, la, ha);
            mtp_forward(b, h, tok, t, lb, hb);
            same &= !memcmp(la, lb, sizeof la) && !memcmp(ha, hb, sizeof ha);
        }
        CHECK(same, "GGUF-loaded drafter differs from the direct one");
        printf("ok   gguf fixture: F32/F16/BF16/Q8_0, per-layer kv heads, MoE + gated shared expert, logits identical\n");
    }
    mtp_free(a); mtp_free(b);
    /* hyper-connection style fixture: hnorm over 4 streams + an hc tensor */
    float *hc = rvec(4 * E, 1.0f), *hcu = rvec(256, 1.0f);
    size_t bh, bu;
    ftensor bad[sizeof ts / sizeof ts[0] + 1];
    memcpy(bad, ts, sizeof ts);
    bad[6].data = hc; bad[6].ne[0] = 4 * E; bad[6].enc = encode(hc, 4 * E, T_F32, &bh); bad[6].bytes = bh;
    bad[nt] = (ftensor){"blk.2.hc_attn_up.weight", hcu, 2, {32, 8, 1}, T_F32, encode(hcu, 256, T_F32, &bu), bu};
    CHECK(write_fixture(path, bad, nt + 1, &L), "write hc fixture");
    const int nbad = mtp_gguf_inspect(path, -1, devnull);
    CHECK(nbad == 2, "inspect hc fixture: %d problems, want 2", nbad);
    a = mtp_load_gguf(path, -1, 16, why, sizeof why);
    CHECK(a == NULL && strstr(why, "hnorm"), "hc fixture must be refused (got %s)", why);
    printf("ok   gguf hc fixture refused: %s\n", why);
    mtp_free(a);
    free(bad[6].enc); free(bad[nt].enc); free(hc); free(hcu);
    fclose(devnull);
    remove(path);
    for (int i = 0; i < nt; i++) { free(ts[i].data); free(ts[i].enc); }
    free_layer(&L);
#undef DUP
}

/* ---- verification ---- */

static void test_greedy(void) {
    const int V = 7;
    float lg[4 * 7];
    int out[4];
    for (int i = 0; i < 4 * V; i++) lg[i] = 0;
    lg[0 * V + 3] = 1; lg[1 * V + 5] = 1; lg[2 * V + 1] = 1; lg[3 * V + 6] = 1;   /* target argmax 3 5 1 6 */
    int d1[3] = {3, 5, 1}, d2[3] = {3, 4, 1}, d3[3] = {2, 5, 1};
    int n = mtp_verify_greedy(d1, 3, lg, V, out);
    CHECK(n == 4 && out[0] == 3 && out[1] == 5 && out[2] == 1 && out[3] == 6, "greedy all accepted + bonus");
    n = mtp_verify_greedy(d2, 3, lg, V, out);
    CHECK(n == 2 && out[0] == 3 && out[1] == 5, "greedy reject at 1");
    n = mtp_verify_greedy(d3, 3, lg, V, out);
    CHECK(n == 1 && out[0] == 3, "greedy reject at 0");
    n = mtp_verify_greedy(d1, 0, lg, V, out);
    CHECK(n == 1 && out[0] == 3, "greedy no drafts");
    /* stochastic rule with one-hot p and q == greedy rule */
    int agree = 1;
    float p[5 * 9], q[4 * 9], sc[9];
    for (int it = 0; it < 20000; it++) {
        const int k = 1 + it % 4;
        float tl[5 * 9];
        int dr[4], o1[5], o2[5];
        for (int i = 0; i < (k + 1) * 9; i++) tl[i] = (float)(int)(mtp_rng_uniform(&R) * 4);   /* ties too */
        for (int i = 0; i < k; i++) dr[i] = mtp_rng_uniform(&R) < 0.7 ? mtp_argmax(tl + i * 9, 9) : (int)(mtp_rng_uniform(&R) * 9);
        for (int i = 0; i <= k; i++) mtp_softmax(tl + i * 9, 9, 0.0f, p + i * 9);
        for (int i = 0; i < k; i++) { for (int v = 0; v < 9; v++) q[i * 9 + v] = 0; q[i * 9 + dr[i]] = 1; }
        const int n1 = mtp_verify_greedy(dr, k, tl, 9, o1);
        const int n2 = mtp_verify_stochastic(dr, k, q, p, 9, &R, o2, sc, NULL);
        agree &= n1 == n2 && !memcmp(o1, o2, (size_t)n1 * sizeof(int));
    }
    CHECK(agree, "stochastic rule with one-hot p, q differs from greedy");
    printf("ok   greedy verification (units + one-hot stochastic == greedy over 20000 cases)\n");
}

#define SV 5       /* vocabulary */
#define SL 3       /* committed tokens per run */
#define SK 3       /* drafts per round */
#define SN 400000  /* runs */

static float P[SV][SV], Q[SV][SV];   /* P[prev][x] target, Q[prev][x] draft */

static void make_chains(void) {
    for (int a = 0; a < SV; a++) {
        double sp = 0, sq = 0;
        for (int x = 0; x < SV; x++) {
            P[a][x] = (float)(0.2 + mtp_rng_uniform(&R));
            Q[a][x] = (float)(0.2 + mtp_rng_uniform(&R) * mtp_rng_uniform(&R) * 3);
        }
        P[a][4] = 0.0f;              /* q drafts 4, p never takes it: always rejected */
        Q[a][(a + 1) % 4] = 0.0f;    /* p has mass q never drafts: only the residual reaches it */
        for (int x = 0; x < SV; x++) { sp += P[a][x]; sq += Q[a][x]; }
        for (int x = 0; x < SV; x++) { P[a][x] = (float)(P[a][x] / sp); Q[a][x] = (float)(Q[a][x] / sq); }
    }
}

/* mode 0: correct rule; 1: accept every draft; 2: resample from p, not the residual */
static double run_dist(int mode, double *l1, double *acc_rate, double *acc_expect) {
    static long cnt[SV * SV * SV];
    memset(cnt, 0, sizeof cnt);
    long first_acc = 0, first_n = 0;
    mtp_rng rr = {777 + (uint64_t)mode};
    float sc[SV];
    for (long run = 0; run < SN; run++) {
        int seq[SL + SK + 1], n = 0, prev = 0;   /* context token 0 */
        while (n < SL) {
            int dr[SK];
            float q[SK * SV], p[(SK + 1) * SV];
            int a = prev;
            for (int i = 0; i < SK; i++) {
                memcpy(q + i * SV, Q[a], sizeof Q[a]);
                memcpy(p + i * SV, P[a], sizeof P[a]);
                dr[i] = mtp_sample(Q[a], SV, &rr);
                a = dr[i];
            }
            memcpy(p + SK * SV, P[a], sizeof P[a]);
            int out[SK + 1], na = 0, c;
            if (mode == 0) c = mtp_verify_stochastic(dr, SK, q, p, SV, &rr, out, sc, &na);
            else if (mode == 1) { for (int i = 0; i < SK; i++) out[i] = dr[i]; out[SK] = mtp_sample(p + SK * SV, SV, &rr); c = SK + 1; na = SK; }
            else {
                c = 0;
                for (int i = 0; i <= SK; i++) {
                    if (i == SK) { out[c++] = mtp_sample(p + i * SV, SV, &rr); break; }
                    const double px = p[i * SV + dr[i]], qx = q[i * SV + dr[i]];
                    if (px >= qx || mtp_rng_uniform(&rr) * qx < px) { out[c++] = dr[i]; continue; }
                    out[c++] = mtp_sample(p + i * SV, SV, &rr);
                    break;
                }
                na = c - 1;
            }
            if (n == 0) { first_n++; first_acc += na > 0; }
            for (int i = 0; i < c; i++) seq[n++] = out[i];
            prev = seq[n - 1];
        }
        cnt[(seq[0] * SV + seq[1]) * SV + seq[2]]++;
    }
    /* exact target probabilities; cells with expected < 5 pooled */
    double chi = 0, pool_e = 0, pool_o = 0, zero_hits = 0;
    int df = -1;
    *l1 = 0;
    for (int i = 0; i < SV * SV * SV; i++) {
        const int x0 = i / (SV * SV), x1 = (i / SV) % SV, x2 = i % SV;
        const double pr = (double)P[0][x0] * P[x0][x1] * P[x1][x2], e = pr * SN;
        *l1 += fabs((double)cnt[i] / SN - pr);
        if (pr == 0.0) { zero_hits += (double)cnt[i]; continue; }
        if (e < 5) { pool_e += e; pool_o += (double)cnt[i]; continue; }
        chi += ((double)cnt[i] - e) * ((double)cnt[i] - e) / e; df++;
    }
    if (pool_e > 0) { chi += (pool_o - pool_e) * (pool_o - pool_e) / pool_e; df++; }
    double ae = 0;
    for (int x = 0; x < SV; x++) ae += fmin(P[0][x], Q[0][x]);
    *acc_rate = (double)first_acc / (double)first_n;
    *acc_expect = ae;
    if (zero_hits > 0) return 1e9;   /* a zero-probability sequence is an outright failure */
    return (chi - df) / sqrt(2.0 * df);   /* ~N(0,1) for large df */
}

static void test_stochastic(void) {
    make_chains();
    double l1, ar, ae;
    const double z = run_dist(0, &l1, &ar, &ae);
    const double se = sqrt(ae * (1 - ae) / SN);
    CHECK(z < 4.0, "speculative sequences do not match the target (chi2 z %.2f, L1 %.4f)", z, l1);
    CHECK(fabs(ar - ae) < 5 * se, "first-draft acceptance %.4f, expected %.4f", ar, ae);
    printf("ok   stochastic: %d runs x %d tokens, chi2 z %.2f, L1 %.4f, first-draft acceptance %.4f (exact %.4f)\n",
           SN, SL, z, l1, ar, ae);
    double l1b, l1c;
    const double zb = run_dist(1, &l1b, &ar, &ae), zc = run_dist(2, &l1c, &ar, &ae);
    CHECK(zb > 20.0, "control 'accept every draft' not detected (z %.2f)", zb);
    CHECK(zc > 20.0, "control 'resample from p' not detected (z %.2f)", zc);
    printf("ok   controls fail as they must: accept-all z %s%.0f (L1 %.3f), resample-from-p z %.0f (L1 %.3f)\n",
           zb >= 1e9 ? ">" : "", zb >= 1e9 ? 1e9 : zb, l1b, zc, l1c);
    /* p == q: every draft accepted */
    int all = 1;
    float sc[SV];
    for (int it = 0; it < 20000; it++) {
        int dr[SK], out[SK + 1], na = -1, a = it % SV;
        float q[SK * SV], p[(SK + 1) * SV];
        for (int i = 0; i < SK; i++) { memcpy(q + i * SV, Q[a], sizeof Q[a]); memcpy(p + i * SV, Q[a], sizeof Q[a]); dr[i] = mtp_sample(Q[a], SV, &R); a = dr[i]; }
        memcpy(p + SK * SV, Q[a], sizeof Q[a]);
        const int c = mtp_verify_stochastic(dr, SK, q, p, SV, &R, out, sc, &na);
        all &= c == SK + 1 && na == SK && !memcmp(out, dr, sizeof dr);
    }
    CHECK(all, "p == q must accept every draft");
    /* sampled drafts from the MTP head itself, verified against their own q */
    layer L;
    make_layer(&L, 0, 1, 1, 0, 0, 1);
    mtp_drafter *d = mtp_create(&L.c, &L.w);
    float h[32], q[4 * 50], p[5 * 50], sc2[50];
    int dr[4], out[5], okd = 1;
    for (int it = 0; it < 200 && d; it++) {
        for (int i = 0; i < 32; i++) h[i] = frand(2.0f);
        okd &= mtp_draft(d, h, it % 50, it % 8, 4, 0.9f, &R, dr, q) == 4;
        for (int i = 0; i < 4; i++) okd &= q[i * 50 + dr[i]] > 0.0f;
        memcpy(p, q, sizeof q);
        for (int v = 0; v < 50; v++) p[4 * 50 + v] = 1.0f / 50;
        int na = -1;
        mtp_verify_stochastic(dr, 4, q, p, 50, &R, out, sc2, &na);
        okd &= na == 4;
    }
    CHECK(d && okd, "sampled MTP drafts verified against their own q must all be accepted");
    printf("ok   p == q accepts every draft (Markov and sampled MTP drafts)\n");
    mtp_free(d);
    free_layer(&L);
}

int main(int argc, char **argv) {
    if (argc >= 3 && !strcmp(argv[1], "inspect")) {
        const int r = mtp_gguf_inspect(argv[2], argc > 3 ? atoi(argv[3]) : -1, stdout);
        return r == 0 ? 0 : 1;
    }
    test_forward("dense gate+qknorm", 0, 1, 1, 0, 0, 1);
    test_forward("dense plain", 0, 0, 0, 0, 0, 1);
    test_forward("moe shexp gated", 1, 0, 0, 1, 1, 1);
    test_forward("moe shexp, topk raw", 1, 1, 1, 1, 0, 0);
    test_gguf();
    test_greedy();
    test_stochastic();
    printf("%d checks, %d failed\n%s\n", n_check, n_fail, n_fail ? "FAILED" : "all ok");
    return n_fail != 0;
}
