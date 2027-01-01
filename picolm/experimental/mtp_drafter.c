/* mtp_drafter.c: standalone MTP draft head + exact speculative verification.
 * See mtp_drafter.h. Plain C11, CPU, F32 math (dot products accumulate in
 * double so results do not depend on the summation order of a build). */
#include "mtp_drafter.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct mtp_drafter {
    mtp_config c;
    mtp_weights w;
    int n_past;
    float *kc, *vc;              /* [n_ctx][n_head_kv * head_dim] */
    float *e, *cat, *x, *xn, *q, *k, *v, *att, *sc, *h1, *h2, *h3, *rl;
    float **owned;               /* weights loaded by mtp_load_gguf */
    int n_owned;
};

/* ---- small math ---- */

static void matvec(float *out, const float *W, const float *x, int rows, int cols) {
    for (int r = 0; r < rows; r++) {
        const float *w = W + (size_t)r * cols;
        double s = 0.0;
        for (int i = 0; i < cols; i++) s += (double)w[i] * (double)x[i];
        out[r] = (float)s;
    }
}

static void rmsnorm(float *y, const float *x, const float *w, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    const float inv = (float)(1.0 / sqrt(ss / n + (double)eps));
    for (int i = 0; i < n; i++) y[i] = x[i] * inv * (w ? w[i] : 1.0f);
}

static float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }
static float siluf_(float x) { return x / (1.0f + expf(-x)); }

static void rope_neox(float *v, int rope_dim, int pos, float base) {
    const int half = rope_dim / 2;
    for (int i = 0; i < half; i++) {
        const double theta = (double)pos * pow((double)base, -2.0 * i / rope_dim);
        const float c = (float)cos(theta), s = (float)sin(theta);
        const float x0 = v[i], x1 = v[i + half];
        v[i] = x0 * c - x1 * s;
        v[i + half] = x0 * s + x1 * c;
    }
}

/* out += scale * down . (silu(gate . x) * (up . x)) */
static void swiglu_add(float *out, const float *gate, const float *up, const float *down,
                       const float *x, int n_embd, int n_ff, float scale, float *h1, float *h2, float *h3) {
    matvec(h1, gate, x, n_ff, n_embd);
    matvec(h2, up, x, n_ff, n_embd);
    for (int i = 0; i < n_ff; i++) h1[i] = siluf_(h1[i]) * h2[i];
    matvec(h3, down, h1, n_embd, n_ff);
    for (int i = 0; i < n_embd; i++) out[i] += scale * h3[i];
}

/* ---- drafter ---- */

static int cfg_ok(const mtp_config *c, const mtp_weights *w) {
    if (c->n_embd <= 0 || c->n_vocab <= 0 || c->n_head <= 0 || c->n_head_kv <= 0 || c->head_dim <= 0) return 0;
    if (c->n_head % c->n_head_kv) return 0;
    if (c->rope_dim < 0 || c->rope_dim > c->head_dim || (c->rope_dim & 1)) return 0;
    if (c->n_ctx <= 0) return 0;
    if (c->n_expert > 0) {
        if (c->n_expert_used <= 0 || c->n_expert_used > c->n_expert || c->n_expert_used > 64 || c->n_ff_exp <= 0
            || !w->router) return 0;
    } else if (c->n_ff <= 0) return 0;
    if (c->n_ff_shexp < 0 || (c->n_ff_shexp > 0 && (!w->shexp_gate || !w->shexp_up || !w->shexp_down))) return 0;
    if (!w->tok_embd || !w->output || !w->enorm || !w->hnorm || !w->eh_proj || !w->attn_norm) return 0;
    if (!w->wq || !w->wk || !w->wv || !w->wo || !w->ffn_norm || !w->ffn_gate || !w->ffn_up || !w->ffn_down) return 0;
    if (c->qk_norm && (!w->q_norm || !w->k_norm)) return 0;
    return 1;
}

mtp_drafter *mtp_create(const mtp_config *cfg, const mtp_weights *w) {
    if (!cfg || !w || !cfg_ok(cfg, w)) return NULL;
    mtp_drafter *d = (mtp_drafter *)calloc(1, sizeof *d);
    if (!d) return NULL;
    d->c = *cfg;
    d->w = *w;
    const mtp_config *c = &d->c;
    const size_t E = (size_t)c->n_embd, KV = (size_t)c->n_head_kv * c->head_dim;
    const size_t QD = (size_t)c->n_head * c->head_dim;
    int ff = c->n_ff;
    if (c->n_ff_exp > ff) ff = c->n_ff_exp;
    if (c->n_ff_shexp > ff) ff = c->n_ff_shexp;
    d->kc = (float *)calloc((size_t)c->n_ctx * KV, sizeof(float));
    d->vc = (float *)calloc((size_t)c->n_ctx * KV, sizeof(float));
    d->e = (float *)malloc(E * sizeof(float));
    d->cat = (float *)malloc(2 * E * sizeof(float));
    d->x = (float *)malloc(E * sizeof(float));
    d->xn = (float *)malloc(E * sizeof(float));
    d->q = (float *)malloc(2 * QD * sizeof(float));
    d->k = (float *)malloc(KV * sizeof(float));
    d->v = (float *)malloc(KV * sizeof(float));
    d->att = (float *)malloc(QD * sizeof(float));
    d->sc = (float *)malloc((size_t)c->n_ctx * sizeof(float));
    d->h1 = (float *)malloc((size_t)ff * sizeof(float));
    d->h2 = (float *)malloc((size_t)ff * sizeof(float));
    d->h3 = (float *)malloc(E * sizeof(float));
    d->rl = (float *)malloc((size_t)(c->n_expert > 0 ? c->n_expert : 1) * sizeof(float));
    if (!d->kc || !d->vc || !d->e || !d->cat || !d->x || !d->xn || !d->q || !d->k || !d->v || !d->att
        || !d->sc || !d->h1 || !d->h2 || !d->h3 || !d->rl) { mtp_free(d); return NULL; }
    return d;
}

void mtp_free(mtp_drafter *d) {
    if (!d) return;
    free(d->kc); free(d->vc); free(d->e); free(d->cat); free(d->x); free(d->xn); free(d->q);
    free(d->k); free(d->v); free(d->att); free(d->sc); free(d->h1); free(d->h2); free(d->h3); free(d->rl);
    for (int i = 0; i < d->n_owned; i++) free(d->owned[i]);
    free(d->owned);
    free(d);
}

int mtp_n_past(const mtp_drafter *d) { return d ? d->n_past : 0; }

int mtp_forward(mtp_drafter *d, const float *h_prev, int tok, int pos, float *logits, float *h_out) {
    if (!d || !h_prev) return -1;
    const mtp_config *c = &d->c;
    const mtp_weights *w = &d->w;
    if (tok < 0 || tok >= c->n_vocab || pos < 0 || pos >= c->n_ctx || pos > d->n_past) return -1;
    const int E = c->n_embd, HD = c->head_dim, NH = c->n_head, NKV = c->n_head_kv;
    const int KV = NKV * HD, QD = NH * HD, GQ = NH / NKV;

    /* x = eh_proj . [enorm(embed(tok)) ; hnorm(h_prev)] */
    rmsnorm(d->cat, w->tok_embd + (size_t)tok * E, w->enorm, E, c->eps);
    rmsnorm(d->cat + E, h_prev, w->hnorm, E, c->eps);
    matvec(d->x, w->eh_proj, d->cat, E, 2 * E);

    /* attention */
    rmsnorm(d->xn, d->x, w->attn_norm, E, c->eps);
    matvec(d->q, w->wq, d->xn, c->attn_gate ? 2 * QD : QD, E);
    matvec(d->k, w->wk, d->xn, KV, E);
    matvec(d->v, w->wv, d->xn, KV, E);
    const int qstride = c->attn_gate ? 2 * HD : HD;   /* per head [q ; gate] */
    for (int h = 0; h < NH; h++) {
        float *qh = d->q + (size_t)h * qstride;
        if (c->qk_norm) rmsnorm(qh, qh, w->q_norm, HD, c->eps);
        if (c->rope_dim) rope_neox(qh, c->rope_dim, pos, c->rope_base);
    }
    for (int h = 0; h < NKV; h++) {
        float *kh = d->k + (size_t)h * HD;
        if (c->qk_norm) rmsnorm(kh, kh, w->k_norm, HD, c->eps);
        if (c->rope_dim) rope_neox(kh, c->rope_dim, pos, c->rope_base);
    }
    memcpy(d->kc + (size_t)pos * KV, d->k, (size_t)KV * sizeof(float));
    memcpy(d->vc + (size_t)pos * KV, d->v, (size_t)KV * sizeof(float));
    d->n_past = pos + 1;
    const double scale = 1.0 / sqrt((double)HD);
    for (int h = 0; h < NH; h++) {
        const float *qh = d->q + (size_t)h * qstride;
        const int kvh = h / GQ;
        double mx = -INFINITY;
        for (int t = 0; t <= pos; t++) {
            const float *kt = d->kc + (size_t)t * KV + (size_t)kvh * HD;
            double s = 0.0;
            for (int i = 0; i < HD; i++) s += (double)qh[i] * (double)kt[i];
            s *= scale;
            d->sc[t] = (float)s;
            if (s > mx) mx = s;
        }
        double sum = 0.0;
        for (int t = 0; t <= pos; t++) { const double e = exp((double)d->sc[t] - mx); d->sc[t] = (float)e; sum += e; }
        float *oh = d->att + (size_t)h * HD;
        for (int i = 0; i < HD; i++) {
            double acc = 0.0;
            for (int t = 0; t <= pos; t++) acc += (double)d->sc[t] * (double)d->vc[(size_t)t * KV + (size_t)kvh * HD + i];
            oh[i] = (float)(acc / sum);
        }
        if (c->attn_gate) {
            const float *g = qh + HD;
            for (int i = 0; i < HD; i++) oh[i] *= sigmoidf_(g[i]);
        }
    }
    matvec(d->h3, w->wo, d->att, E, QD);
    for (int i = 0; i < E; i++) d->x[i] += d->h3[i];

    /* FFN */
    rmsnorm(d->xn, d->x, w->ffn_norm, E, c->eps);
    if (c->n_expert > 0) {
        const int NE = c->n_expert, K = c->n_expert_used, F = c->n_ff_exp;
        matvec(d->rl, w->router, d->xn, NE, E);
        float mx = d->rl[0];
        for (int e = 1; e < NE; e++) if (d->rl[e] > mx) mx = d->rl[e];
        double sum = 0.0;
        for (int e = 0; e < NE; e++) { d->rl[e] = expf(d->rl[e] - mx); sum += d->rl[e]; }
        for (int e = 0; e < NE; e++) d->rl[e] = (float)(d->rl[e] / sum);
        int sel[64];
        float wsel[64];
        double wsum = 0.0;
        for (int j = 0; j < K; j++) {   /* top-k, lower index first on ties */
            int best = -1;
            for (int e = 0; e < NE; e++) {
                int used = 0;
                for (int u = 0; u < j; u++) used |= sel[u] == e;
                if (!used && (best < 0 || d->rl[e] > d->rl[best])) best = e;
            }
            sel[j] = best; wsel[j] = d->rl[best]; wsum += wsel[j];
        }
        for (int j = 0; j < K; j++) {
            const float wj = c->norm_topk ? (float)(wsel[j] / wsum) : wsel[j];
            const size_t e = (size_t)sel[j];
            swiglu_add(d->x, w->ffn_gate + e * F * E, w->ffn_up + e * F * E, w->ffn_down + e * E * F,
                       d->xn, E, F, wj, d->h1, d->h2, d->h3);
        }
    } else {
        swiglu_add(d->x, w->ffn_gate, w->ffn_up, w->ffn_down, d->xn, E, c->n_ff, 1.0f, d->h1, d->h2, d->h3);
    }
    if (c->n_ff_shexp > 0) {
        float g = 1.0f;
        if (w->shexp_inp) {
            double s = 0.0;
            for (int i = 0; i < E; i++) s += (double)w->shexp_inp[i] * (double)d->xn[i];
            g = sigmoidf_((float)s);
        }
        swiglu_add(d->x, w->shexp_gate, w->shexp_up, w->shexp_down, d->xn, E, c->n_ff_shexp, g, d->h1, d->h2, d->h3);
    }

    if (h_out) memcpy(h_out, d->x, (size_t)E * sizeof(float));
    if (logits) {
        rmsnorm(d->xn, d->x, w->head_norm, E, c->eps);
        matvec(logits, w->output, d->xn, c->n_vocab, E);
    }
    return 0;
}

int mtp_draft(mtp_drafter *d, const float *h_prev, int tok, int pos, int k, float temp,
              mtp_rng *rng, int *draft, float *q) {
    if (!d || k < 0 || (temp > 0.0f && !rng)) return -1;
    const int E = d->c.n_embd, V = d->c.n_vocab;
    float *h = (float *)malloc((size_t)E * sizeof(float));
    float *lg = (float *)malloc((size_t)V * sizeof(float));
    float *pr = (float *)malloc((size_t)V * sizeof(float));
    int rc = k;
    if (!h || !lg || !pr) rc = -1;
    else memcpy(h, h_prev, (size_t)E * sizeof(float));
    for (int i = 0; i < k && rc >= 0; i++) {
        if (mtp_forward(d, h, tok, pos + i, lg, h)) { rc = -1; break; }
        mtp_softmax(lg, V, temp, pr);
        tok = temp > 0.0f ? mtp_sample(pr, V, rng) : mtp_argmax(lg, V);
        draft[i] = tok;
        if (q) memcpy(q + (size_t)i * V, pr, (size_t)V * sizeof(float));
    }
    free(h); free(lg); free(pr);
    return rc;
}

/* ---- sampling and verification ---- */

double mtp_rng_uniform(mtp_rng *r) {
    uint64_t z = (r->s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return (double)(z >> 11) * (1.0 / 9007199254740992.0);
}

int mtp_argmax(const float *x, int n) {
    int b = 0;
    for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i;
    return b;
}

void mtp_softmax(const float *logits, int n, float temp, float *probs) {
    if (temp <= 0.0f) {
        const int b = mtp_argmax(logits, n);
        for (int i = 0; i < n; i++) probs[i] = i == b ? 1.0f : 0.0f;
        return;
    }
    float mx = logits[0];
    for (int i = 1; i < n; i++) if (logits[i] > mx) mx = logits[i];
    double sum = 0.0;
    for (int i = 0; i < n; i++) { probs[i] = expf((logits[i] - mx) / temp); sum += probs[i]; }
    for (int i = 0; i < n; i++) probs[i] = (float)(probs[i] / sum);
}

int mtp_sample(const float *probs, int n, mtp_rng *r) {
    double tot = 0.0;
    for (int i = 0; i < n; i++) tot += probs[i] > 0.0f ? probs[i] : 0.0f;
    const double u = mtp_rng_uniform(r) * tot;
    double acc = 0.0;
    int last = -1;
    for (int i = 0; i < n; i++) {
        if (probs[i] <= 0.0f) continue;
        acc += probs[i];
        last = i;
        if (u < acc) return i;
    }
    return last >= 0 ? last : 0;   /* rounding at the top end */
}

int mtp_verify_greedy(const int *draft, int n_draft, const float *target_logits, int n_vocab, int *out) {
    int n = 0;
    for (int i = 0; i <= n_draft; i++) {
        const int t = mtp_argmax(target_logits + (size_t)i * n_vocab, n_vocab);
        out[n++] = t;
        if (i == n_draft || t != draft[i]) break;
    }
    return n;
}

int mtp_verify_stochastic(const int *draft, int n_draft, const float *q, const float *p, int V,
                          mtp_rng *r, int *out, float *scratch, int *n_accepted) {
    int n = 0;
    for (int i = 0; i < n_draft; i++) {
        const float *pi = p + (size_t)i * V, *qi = q + (size_t)i * V;
        const int x = draft[i];
        const double px = pi[x], qx = qi[x];
        /* qx == 0 cannot happen for a token drawn from q; treat it as a reject. */
        const int accept = qx > 0.0 && (px >= qx || mtp_rng_uniform(r) * qx < px);
        if (accept) { out[n++] = x; continue; }
        double tot = 0.0;
        for (int v = 0; v < V; v++) { const float d = pi[v] - qi[v]; scratch[v] = d > 0.0f ? d : 0.0f; tot += scratch[v]; }
        /* tot == 0 means p == q on the support, where a reject has probability 0. */
        out[n++] = tot > 0.0 ? mtp_sample(scratch, V, r) : mtp_sample(pi, V, r);
        if (n_accepted) *n_accepted = n - 1;
        return n;
    }
    out[n++] = mtp_sample(p + (size_t)n_draft * V, V, r);
    if (n_accepted) *n_accepted = n - 1;
    return n;
}

/* ---- GGUF ---- */

enum { GG_F32 = 0, GG_F16 = 1, GG_Q8_0 = 8, GG_BF16 = 30 };

typedef struct {
    char name[96];
    int nd;
    uint64_t ne[4];
    uint32_t type;
    uint64_t off;
} gg_tensor;

typedef struct {
    FILE *f;
    char arch[64];
    uint64_t align, data;
    int n_t;
    gg_tensor *t;
    /* the scalar keys we need, -1 when absent */
    long long block_count, nextn, n_embd, n_head, n_head_kv, key_len, rope_dim, n_ff, n_exp, n_exp_used,
              n_ff_exp, n_ff_shexp, norm_w;
    double rope_base, eps;
} gg_file;

static int rd(FILE *f, void *p, size_t n) { return fread(p, 1, n, f) == n; }
static uint64_t rd_u64(FILE *f, int *ok) { uint64_t v = 0; if (!rd(f, &v, 8)) *ok = 0; return v; }
static uint32_t rd_u32(FILE *f, int *ok) { uint32_t v = 0; if (!rd(f, &v, 4)) *ok = 0; return v; }

static size_t gg_scalar_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
    }
    return 0;
}

static int gg_read_str(FILE *f, char *buf, size_t cap, int *ok) {
    const uint64_t n = rd_u64(f, ok);
    if (!*ok) return 0;
    if (n < cap) { if (!rd(f, buf, (size_t)n)) *ok = 0; buf[n] = 0; }
    else { if (fseek(f, (long)n, SEEK_CUR)) *ok = 0; if (cap) buf[0] = 0; }
    return *ok;
}

/* Reads a scalar of type t as double (arrays: element idx, or the first). */
static double gg_scalar(const unsigned char *b, uint32_t t) {
    switch (t) {
        case 0: return *(const uint8_t *)b;
        case 1: return *(const int8_t *)b;
        case 2: { uint16_t v; memcpy(&v, b, 2); return v; }
        case 3: { int16_t v; memcpy(&v, b, 2); return v; }
        case 4: { uint32_t v; memcpy(&v, b, 4); return v; }
        case 5: { int32_t v; memcpy(&v, b, 4); return v; }
        case 6: { float v; memcpy(&v, b, 4); return v; }
        case 7: return *b != 0;
        case 10: { uint64_t v; memcpy(&v, b, 8); return (double)v; }
        case 11: { int64_t v; memcpy(&v, b, 8); return (double)v; }
        case 12: { double v; memcpy(&v, b, 8); return v; }
    }
    return 0.0;
}

static void gg_close(gg_file *g) { if (g->f) fclose(g->f); free(g->t); memset(g, 0, sizeof *g); }

static int gg_open(gg_file *g, const char *path, int layer_hint, char *why, size_t wl) {
    memset(g, 0, sizeof *g);
    g->block_count = g->nextn = g->n_embd = g->n_head = g->n_head_kv = g->key_len = g->rope_dim = -1;
    g->n_ff = g->n_exp = g->n_exp_used = g->n_ff_exp = g->n_ff_shexp = g->norm_w = -1;
    g->rope_base = 10000.0; g->eps = 1e-6;
    g->align = 32;
    g->f = fopen(path, "rb");
    if (!g->f) { snprintf(why, wl, "cannot open %s", path); return 0; }
    int ok = 1;
    uint32_t magic = rd_u32(g->f, &ok), ver = rd_u32(g->f, &ok);
    if (!ok || magic != 0x46554747u || ver < 2) { snprintf(why, wl, "not a GGUF v2+ file"); gg_close(g); return 0; }
    const uint64_t nt = rd_u64(g->f, &ok), nkv = rd_u64(g->f, &ok);
    if (!ok || nt > 1000000 || nkv > 1000000) { snprintf(why, wl, "bad GGUF header"); gg_close(g); return 0; }
    /* Keys arrive before we know the arch prefix only if general.architecture
     * comes first, which writers do; match the suffix after the first dot
     * otherwise. Per-layer arrays use element layer_hint (or 0). */
    for (uint64_t i = 0; i < nkv && ok; i++) {
        char key[256];
        gg_read_str(g->f, key, sizeof key, &ok);
        const uint32_t t = rd_u32(g->f, &ok);
        if (!ok) break;
        double val = 0.0;
        int have = 0;
        if (t == 8) {
            char s[64];
            gg_read_str(g->f, s, sizeof s, &ok);
            if (!strcmp(key, "general.architecture")) snprintf(g->arch, sizeof g->arch, "%s", s);
            continue;
        } else if (t == 9) {
            const uint32_t et = rd_u32(g->f, &ok);
            const uint64_t n = rd_u64(g->f, &ok);
            if (!ok) break;
            if (et == 8) {
                for (uint64_t j = 0; j < n && ok; j++) { char s[8]; gg_read_str(g->f, s, 0, &ok); (void)s; }
                continue;
            }
            const size_t es = gg_scalar_size(et);
            if (!es) { ok = 0; break; }
            const uint64_t idx = layer_hint >= 0 && (uint64_t)layer_hint < n ? (uint64_t)layer_hint : 0;
            long start = ftell(g->f);
            if (n) {
                unsigned char b[8];
                if (fseek(g->f, start + (long)(idx * es), SEEK_SET) || !rd(g->f, b, es)) { ok = 0; break; }
                val = gg_scalar(b, et); have = 1;
            }
            if (fseek(g->f, start + (long)(n * es), SEEK_SET)) { ok = 0; break; }
        } else {
            const size_t es = gg_scalar_size(t);
            unsigned char b[8];
            if (!es || !rd(g->f, b, es)) { ok = 0; break; }
            val = gg_scalar(b, t); have = 1;
        }
        if (!have) continue;
        if (!strcmp(key, "general.alignment")) { g->align = (uint64_t)val; continue; }
        const char *dot = strchr(key, '.');
        if (!dot) continue;
        const char *k = dot + 1;
#define KEY(s, field) else if (!strcmp(k, s)) g->field = (long long)val
        if (0) {}
        KEY("block_count", block_count);
        KEY("nextn_predict_layers", nextn);
        KEY("embedding_length", n_embd);
        KEY("attention.head_count", n_head);
        KEY("attention.head_count_kv", n_head_kv);
        KEY("attention.key_length", key_len);
        KEY("rope.dimension_count", rope_dim);
        KEY("feed_forward_length", n_ff);
        KEY("expert_count", n_exp);
        KEY("expert_used_count", n_exp_used);
        KEY("expert_feed_forward_length", n_ff_exp);
        KEY("expert_shared_feed_forward_length", n_ff_shexp);
        KEY("expert_weights_norm", norm_w);
        else if (!strcmp(k, "rope.freq_base")) g->rope_base = val;
        else if (!strcmp(k, "attention.layer_norm_rms_epsilon")) g->eps = val;
#undef KEY
    }
    if (!ok) { snprintf(why, wl, "truncated GGUF metadata"); gg_close(g); return 0; }
    g->t = (gg_tensor *)calloc((size_t)nt ? (size_t)nt : 1, sizeof(gg_tensor));
    if (!g->t) { snprintf(why, wl, "out of memory"); gg_close(g); return 0; }
    for (uint64_t i = 0; i < nt && ok; i++) {
        gg_tensor *t = &g->t[i];
        gg_read_str(g->f, t->name, sizeof t->name, &ok);
        t->nd = (int)rd_u32(g->f, &ok);
        if (!ok || t->nd < 1 || t->nd > 4) { ok = 0; break; }
        for (int j = 0; j < t->nd; j++) t->ne[j] = rd_u64(g->f, &ok);
        for (int j = t->nd; j < 4; j++) t->ne[j] = 1;
        t->type = rd_u32(g->f, &ok);
        t->off = rd_u64(g->f, &ok);
    }
    if (!ok) { snprintf(why, wl, "truncated GGUF tensor table"); gg_close(g); return 0; }
    g->n_t = (int)nt;
    const uint64_t here = (uint64_t)ftell(g->f);
    if (!g->align) g->align = 32;
    g->data = (here + g->align - 1) / g->align * g->align;
    return 1;
}

static const gg_tensor *gg_find(const gg_file *g, const char *name) {
    for (int i = 0; i < g->n_t; i++) if (!strcmp(g->t[i].name, name)) return &g->t[i];
    return NULL;
}

static float f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 0x1F, m = h & 0x3FF;
    uint32_t bits;
    if (e == 0) {
        if (m == 0) bits = s;
        else { float v = ldexpf((float)m, -24); memcpy(&bits, &v, 4); bits |= s; }
    } else if (e == 31) bits = s | 0x7F800000u | (m << 13);
    else bits = s | ((e + 112) << 23) | (m << 13);
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static uint64_t gg_nelem(const gg_tensor *t) { return t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3]; }

/* Reads a whole tensor as F32. NULL on an unsupported type or I/O error. */
static float *gg_load(gg_file *g, const gg_tensor *t) {
    const uint64_t n = gg_nelem(t);
    size_t bytes;
    switch (t->type) {
        case GG_F32: bytes = (size_t)n * 4; break;
        case GG_F16: case GG_BF16: bytes = (size_t)n * 2; break;
        case GG_Q8_0: if (n % 32) return NULL; bytes = (size_t)(n / 32) * 34; break;
        default: return NULL;
    }
    unsigned char *raw = (unsigned char *)malloc(bytes);
    float *out = (float *)malloc((size_t)n * sizeof(float));
    if (!raw || !out || fseek(g->f, (long)(g->data + t->off), SEEK_SET) || !rd(g->f, raw, bytes)) {
        free(raw); free(out); return NULL;
    }
    for (uint64_t i = 0; i < n; i++) {
        switch (t->type) {
            case GG_F32: memcpy(&out[i], raw + 4 * i, 4); break;
            case GG_F16: { uint16_t h; memcpy(&h, raw + 2 * i, 2); out[i] = f16_to_f32(h); } break;
            case GG_BF16: { uint16_t h; memcpy(&h, raw + 2 * i, 2); uint32_t b = (uint32_t)h << 16; memcpy(&out[i], &b, 4); } break;
            case GG_Q8_0: {
                const unsigned char *blk = raw + (i / 32) * 34;
                uint16_t h; memcpy(&h, blk, 2);
                out[i] = f16_to_f32(h) * (float)(int8_t)blk[2 + i % 32];
            } break;
        }
    }
    free(raw);
    return out;
}

/* The tensors of the MTP layer the loader maps, by suffix after "blk.<L>.". */
typedef enum { R_REQ, R_OPT, R_MOE, R_DENSE, R_SHEXP } gg_role;
typedef struct { const char *suffix; gg_role role; } gg_name;
static const gg_name GG_NAMES[] = {
    {"nextn.eh_proj.weight", R_REQ}, {"nextn.enorm.weight", R_REQ}, {"nextn.hnorm.weight", R_REQ},
    {"nextn.shared_head_norm.weight", R_OPT}, {"nextn.shared_head_head.weight", R_OPT},
    {"nextn.embed_tokens.weight", R_OPT},
    {"attn_norm.weight", R_REQ}, {"attn_q.weight", R_REQ}, {"attn_k.weight", R_REQ}, {"attn_v.weight", R_REQ},
    {"attn_output.weight", R_REQ}, {"attn_q_norm.weight", R_OPT}, {"attn_k_norm.weight", R_OPT},
    {"ffn_norm.weight", R_OPT}, {"post_attention_norm.weight", R_OPT},
    {"ffn_gate.weight", R_DENSE}, {"ffn_up.weight", R_DENSE}, {"ffn_down.weight", R_DENSE},
    {"ffn_gate_inp.weight", R_MOE}, {"ffn_gate_exps.weight", R_MOE}, {"ffn_up_exps.weight", R_MOE},
    {"ffn_down_exps.weight", R_MOE},
    {"ffn_gate_shexp.weight", R_SHEXP}, {"ffn_up_shexp.weight", R_SHEXP}, {"ffn_down_shexp.weight", R_SHEXP},
    {"ffn_gate_inp_shexp.weight", R_SHEXP},
};

static int gg_layer(const gg_file *g, int layer) {
    if (layer >= 0) return layer;
    if (g->block_count > 0 && g->nextn > 0) return (int)(g->block_count - g->nextn);
    return -1;
}

static int gg_known(const char *suffix) {
    for (size_t i = 0; i < sizeof GG_NAMES / sizeof GG_NAMES[0]; i++) if (!strcmp(suffix, GG_NAMES[i].suffix)) return 1;
    return 0;
}

static const char *gg_type_name(uint32_t t) {
    switch (t) {
        case 0: return "F32"; case 1: return "F16"; case 8: return "Q8_0"; case 30: return "BF16";
        case 12: return "Q4_K"; case 13: return "Q5_K"; case 14: return "Q6_K";
    }
    return "other";
}

int mtp_gguf_inspect(const char *path, int layer, void *out_file) {
    FILE *o = out_file ? (FILE *)out_file : stdout;
    char why[256];
    gg_file g;
    if (!gg_open(&g, path, layer, why, sizeof why)) { fprintf(o, "inspect: %s\n", why); return -1; }
    const int L = gg_layer(&g, layer);
    fprintf(o, "arch %s, block_count %lld, nextn_predict_layers %lld, MTP layer %d, n_embd %lld\n",
            g.arch, g.block_count, g.nextn, L, g.n_embd);
    if (L < 0) { fprintf(o, "no MTP layer (nextn_predict_layers missing)\n"); gg_close(&g); return -1; }
    char pre[32];
    snprintf(pre, sizeof pre, "blk.%d.", L);
    const size_t pl = strlen(pre);
    int bad = 0;
    for (int i = 0; i < g.n_t; i++) {
        const gg_tensor *t = &g.t[i];
        if (strncmp(t->name, pre, pl)) continue;
        const int known = gg_known(t->name + pl);
        int shape_bad = 0;
        /* norms over n_embd must be n_embd wide (hyper-connection norms are hc x n_embd) */
        if (known && strstr(t->name, "norm.weight") && !strstr(t->name, "_q_norm") && !strstr(t->name, "_k_norm")
            && g.n_embd > 0 && t->ne[0] != (uint64_t)g.n_embd) shape_bad = 1;
        fprintf(o, "  %-40s [%llu, %llu, %llu] %-5s %s\n", t->name, (unsigned long long)t->ne[0],
                (unsigned long long)t->ne[1], (unsigned long long)t->ne[2], gg_type_name(t->type),
                !known ? "UNSUPPORTED" : shape_bad ? "SHAPE (not n_embd: hyper-connection streams?)"
                : (t->type == GG_F32 || t->type == GG_F16 || t->type == GG_BF16 || t->type == GG_Q8_0) ? "ok"
                : "TYPE (loader reads F32/F16/BF16/Q8_0)");
        bad += !known || shape_bad;
    }
    const int moe = g.n_exp > 0;
    for (size_t j = 0; j < sizeof GG_NAMES / sizeof GG_NAMES[0]; j++) {
        const gg_role r = GG_NAMES[j].role;
        if (!(r == R_REQ || (moe && r == R_MOE) || (!moe && r == R_DENSE))) continue;
        char nm[128];
        snprintf(nm, sizeof nm, "%s%s", pre, GG_NAMES[j].suffix);
        if (!gg_find(&g, nm)) { fprintf(o, "  MISSING %s\n", nm); bad++; }
    }
    {
        char a[128], b[128];
        snprintf(a, sizeof a, "%sffn_norm.weight", pre);
        snprintf(b, sizeof b, "%spost_attention_norm.weight", pre);
        if (!gg_find(&g, a) && !gg_find(&g, b)) { fprintf(o, "  MISSING %s (or post_attention_norm)\n", a); bad++; }
    }
    const char *shared[3][2] = {{"token_embd.weight", "nextn.embed_tokens.weight"},
                                {"output.weight", "nextn.shared_head_head.weight"},
                                {"output_norm.weight", "nextn.shared_head_norm.weight"}};
    for (int j = 0; j < 3; j++) {
        char nm[128];
        snprintf(nm, sizeof nm, "%s%s", pre, shared[j][1]);
        if (!gg_find(&g, shared[j][0]) && !gg_find(&g, nm)) { fprintf(o, "  MISSING %s (or %s)\n", shared[j][0], nm); bad++; }
    }
    fprintf(o, "%d unsupported or missing\n", bad);
    gg_close(&g);
    return bad;
}

mtp_drafter *mtp_load_gguf(const char *path, int layer, int n_ctx, char *why, size_t wl) {
    gg_file g;
    if (!gg_open(&g, path, layer, why, wl)) return NULL;
    const int L = gg_layer(&g, layer);
    if (L < 0) { snprintf(why, wl, "no MTP layer (nextn_predict_layers missing)"); gg_close(&g); return NULL; }
    /* Head-count arrays are per layer: reopen with the layer index known. */
    if (layer < 0) { gg_close(&g); if (!gg_open(&g, path, L, why, wl)) return NULL; }

    float *own[32];
    int n_own = 0;
    mtp_config c;
    mtp_weights w;
    memset(&c, 0, sizeof c);
    memset(&w, 0, sizeof w);
    char pre[32], nm[160];
    snprintf(pre, sizeof pre, "blk.%d.", L);
    mtp_drafter *d = NULL;
    const gg_tensor *t;

#define FAIL(...) do { snprintf(why, wl, __VA_ARGS__); goto fail; } while (0)
#define LOAD(dst, tensor) do { float *p_ = gg_load(&g, tensor); \
        if (!p_) FAIL("cannot read %s (type %u)", (tensor)->name, (unsigned)(tensor)->type); \
        own[n_own++] = p_; (dst) = p_; } while (0)
#define TL(suffix) (snprintf(nm, sizeof nm, "%s%s", pre, suffix), gg_find(&g, nm))
#define NEED(dst, suffix, n0, n1, n2) do { t = TL(suffix); if (!t) FAIL("missing %s", nm); \
        if (t->ne[0] != (uint64_t)(n0) || t->ne[1] != (uint64_t)(n1) || t->ne[2] != (uint64_t)(n2)) \
            FAIL("%s is [%llu,%llu,%llu], want [%lld,%lld,%lld]", nm, (unsigned long long)t->ne[0], \
                 (unsigned long long)t->ne[1], (unsigned long long)t->ne[2], (long long)(n0), (long long)(n1), (long long)(n2)); \
        LOAD(dst, t); } while (0)

    if (g.n_embd <= 0 || g.n_head <= 0) FAIL("missing embedding_length / head_count");
    c.n_embd = (int)g.n_embd;
    c.n_head = (int)g.n_head;
    c.n_head_kv = g.n_head_kv > 0 ? (int)g.n_head_kv : c.n_head;
    c.head_dim = g.key_len > 0 ? (int)g.key_len : c.n_embd / c.n_head;
    c.rope_dim = g.rope_dim >= 0 ? (int)g.rope_dim : c.head_dim;
    c.rope_base = (float)g.rope_base;
    c.eps = (float)g.eps;
    c.n_ctx = n_ctx;
    const int E = c.n_embd, QD = c.n_head * c.head_dim, KV = c.n_head_kv * c.head_dim;

    snprintf(nm, sizeof nm, "%snextn.embed_tokens.weight", pre);
    t = gg_find(&g, nm);
    if (!t) t = gg_find(&g, "token_embd.weight");
    if (!t || t->ne[0] != (uint64_t)E) FAIL("missing or mis-shaped token embedding");
    c.n_vocab = (int)t->ne[1];
    LOAD(w.tok_embd, t);
    snprintf(nm, sizeof nm, "%snextn.shared_head_head.weight", pre);
    t = gg_find(&g, nm);
    if (!t) t = gg_find(&g, "output.weight");
    if (!t) t = gg_find(&g, "token_embd.weight");   /* tied embeddings */
    if (!t || t->ne[0] != (uint64_t)E || t->ne[1] != (uint64_t)c.n_vocab) FAIL("missing or mis-shaped lm head");
    LOAD(w.output, t);
    snprintf(nm, sizeof nm, "%snextn.shared_head_norm.weight", pre);
    t = gg_find(&g, nm);
    if (!t) t = gg_find(&g, "output_norm.weight");
    if (!t || t->ne[0] != (uint64_t)E) FAIL("missing or mis-shaped head norm");
    LOAD(w.head_norm, t);

    NEED(w.eh_proj, "nextn.eh_proj.weight", 2 * E, E, 1);
    NEED(w.enorm, "nextn.enorm.weight", E, 1, 1);
    NEED(w.hnorm, "nextn.hnorm.weight", E, 1, 1);
    NEED(w.attn_norm, "attn_norm.weight", E, 1, 1);
    t = TL("attn_q.weight");
    if (!t) FAIL("missing %s", nm);
    c.attn_gate = t->ne[1] == (uint64_t)(2 * QD);
    NEED(w.wq, "attn_q.weight", E, c.attn_gate ? 2 * QD : QD, 1);
    NEED(w.wk, "attn_k.weight", E, KV, 1);
    NEED(w.wv, "attn_v.weight", E, KV, 1);
    NEED(w.wo, "attn_output.weight", QD, E, 1);
    if (TL("attn_q_norm.weight")) {
        c.qk_norm = 1;
        NEED(w.q_norm, "attn_q_norm.weight", c.head_dim, 1, 1);
        NEED(w.k_norm, "attn_k_norm.weight", c.head_dim, 1, 1);
    }
    if (TL("ffn_norm.weight")) NEED(w.ffn_norm, "ffn_norm.weight", E, 1, 1);
    else NEED(w.ffn_norm, "post_attention_norm.weight", E, 1, 1);
    if (TL("ffn_gate_inp.weight")) {
        t = TL("ffn_gate_exps.weight");
        if (!t) FAIL("missing %s", nm);
        c.n_expert = (int)t->ne[2];
        c.n_ff_exp = (int)t->ne[1];
        c.n_expert_used = g.n_exp_used > 0 ? (int)g.n_exp_used : 1;
        if (c.n_expert_used > 64) FAIL("expert_used_count %d > 64", c.n_expert_used);
        c.norm_topk = g.norm_w >= 0 ? (int)g.norm_w : 1;
        NEED(w.router, "ffn_gate_inp.weight", E, c.n_expert, 1);
        NEED(w.ffn_gate, "ffn_gate_exps.weight", E, c.n_ff_exp, c.n_expert);
        NEED(w.ffn_up, "ffn_up_exps.weight", E, c.n_ff_exp, c.n_expert);
        NEED(w.ffn_down, "ffn_down_exps.weight", c.n_ff_exp, E, c.n_expert);
        if ((t = TL("ffn_gate_shexp.weight")) != NULL) {
            c.n_ff_shexp = (int)t->ne[1];
            NEED(w.shexp_gate, "ffn_gate_shexp.weight", E, c.n_ff_shexp, 1);
            NEED(w.shexp_up, "ffn_up_shexp.weight", E, c.n_ff_shexp, 1);
            NEED(w.shexp_down, "ffn_down_shexp.weight", c.n_ff_shexp, E, 1);
            if (TL("ffn_gate_inp_shexp.weight")) NEED(w.shexp_inp, "ffn_gate_inp_shexp.weight", E, 1, 1);
        }
    } else {
        t = TL("ffn_gate.weight");
        if (!t) FAIL("missing %s", nm);
        c.n_ff = (int)t->ne[1];
        NEED(w.ffn_gate, "ffn_gate.weight", E, c.n_ff, 1);
        NEED(w.ffn_up, "ffn_up.weight", E, c.n_ff, 1);
        NEED(w.ffn_down, "ffn_down.weight", c.n_ff, E, 1);
    }
    d = mtp_create(&c, &w);
    if (!d) FAIL("bad MTP config (n_embd %d, heads %d/%d, head_dim %d)", c.n_embd, c.n_head, c.n_head_kv, c.head_dim);
    d->owned = (float **)malloc((size_t)n_own * sizeof(float *));
    if (!d->owned) { mtp_free(d); d = NULL; FAIL("out of memory"); }
    memcpy(d->owned, own, (size_t)n_own * sizeof(float *));
    d->n_owned = n_own;
    gg_close(&g);
    return d;
fail:
    for (int i = 0; i < n_own; i++) free(own[i]);
    gg_close(&g);
    return NULL;
#undef FAIL
#undef LOAD
#undef TL
#undef NEED
}
