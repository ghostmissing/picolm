/* test_quantize_tool.c - tests for experimental/picolm_quantize (make test-quantize-tool)
 *
 *  1. GGUF writer/reader round trip on a synthetic llama-shaped F32 model.
 *  2. Quantize it to every supported type, run the existing ./picolm binary on
 *     each result (PICOLM_DUMP_LOGITS) and compare logits with the F32 run.
 *  3. imatrix I/O: GGUF and legacy .dat round trips.
 *  4. Importance weighting: weighted MSE with the imatrix is lower than without.
 *  5. Planner: dense and MoE shapes stay inside the budget; infeasible budgets
 *     are reported; more budget never gives fewer bytes.
 *  6. Calibration collector: picolm's forward pass fills every 2-D matmul weight.
 *
 * Everything is synthetic and small (the model is < 2 MB). Run from the
 * directory that holds ./picolm and ./picolm-quantize.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "../experimental/picolm_quantize.h"
#include "../quant.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_fail = 0, g_pass = 0;
#define CHECK(cond, ...) do { if (cond) g_pass++; else { g_fail++; fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
    fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); } } while (0)

static char g_dir[64];

/* ---------------------------------------------------------------- rng */
static uint64_t rs = 0x9e3779b97f4a7c15ull;
static double urand(void) {
    rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17;
    return ((rs >> 11) + 0.5) / 9007199254740992.0;
}
static float nrand(void) { return (float)(sqrt(-2.0 * log(urand())) * cos(6.283185307179586 * urand())); }

/* ---------------------------------------------------------------- synthetic model */
enum { E = 128, FF = 256, HD = 32, NH = 4, NKV = 2, NL = 2, V = 300 };

typedef struct { pq_tensor_t info; float *data; } mk_t;
static mk_t mk[64];
static int n_mk;

static void add_t(const char *name, int64_t ne0, int64_t ne1, float scale, int ones) {
    mk_t *t = &mk[n_mk++];
    memset(t, 0, sizeof(*t));
    t->info.name = strdup(name);
    t->info.n_dims = ne1 > 1 ? 2 : 1;
    t->info.ne[0] = ne0; t->info.ne[1] = ne1; t->info.ne[2] = t->info.ne[3] = 1;
    t->info.type = GGUF_TYPE_F32;
    t->info.nbytes = (uint64_t)(ne0 * ne1) * 4;
    t->data = malloc((size_t)(ne0 * ne1) * sizeof(float));
    for (int64_t i = 0; i < ne0 * ne1; i++) t->data[i] = ones ? 1.0f : scale * nrand();
    if (!ones && ne1 > 1) {
        /* a few input columns with large weights, as real models have */
        for (int64_t c = 0; c < ne0; c += 37)
            for (int64_t r = 0; r < ne1; r++) t->data[r * ne0 + c] *= 4.0f;
    }
}

static void put_utf8(char *o, unsigned cp) {
    if (cp < 0x80) { o[0] = (char)cp; o[1] = 0; }
    else if (cp < 0x800) { o[0] = (char)(0xC0 | (cp >> 6)); o[1] = (char)(0x80 | (cp & 63)); o[2] = 0; }
    else { o[0] = (char)(0xE0 | (cp >> 12)); o[1] = (char)(0x80 | ((cp >> 6) & 63)); o[2] = (char)(0x80 | (cp & 63)); o[3] = 0; }
}

static void kv_i32_arr(pq_buf_t *b, const char *key, const int32_t *v, int n) {
    uint64_t kl = strlen(key), c = (uint64_t)n;
    uint32_t t = PQ_GGUF_ARR, et = PQ_GGUF_I32;
    pq_buf_raw(b, &kl, 8); pq_buf_raw(b, key, kl);
    pq_buf_raw(b, &t, 4); pq_buf_raw(b, &et, 4); pq_buf_raw(b, &c, 8);
    pq_buf_raw(b, v, (size_t)n * 4);
    b->count++;
}

static int write_model(const char *path) {
    rs = 0x1234567ull;
    n_mk = 0;
    add_t("token_embd.weight", E, V, 0.5f, 0);
    add_t("output_norm.weight", E, 1, 0, 1);
    add_t("output.weight", E, V, 0.08f, 0);
    for (int l = 0; l < NL; l++) {
        char n[64];
#define T(s, a, b, sc, one) snprintf(n, sizeof(n), "blk.%d." s, l), add_t(n, a, b, sc, one)
        T("attn_norm.weight", E, 1, 0, 1);
        T("ffn_norm.weight", E, 1, 0, 1);
        T("attn_q.weight", E, NH * HD, 0.06f, 0);
        T("attn_k.weight", E, NKV * HD, 0.06f, 0);
        T("attn_v.weight", E, NKV * HD, 0.06f, 0);
        T("attn_output.weight", NH * HD, E, 0.06f, 0);
        T("ffn_gate.weight", E, FF, 0.06f, 0);
        T("ffn_up.weight", E, FF, 0.06f, 0);
        T("ffn_down.weight", FF, E, 0.06f, 0);
#undef T
    }
    pq_buf_t kv = {0};
    pq_kv_put_str(&kv, "general.architecture", "llama");
    pq_kv_put_str(&kv, "general.name", "quantize-test-random");
    pq_kv_put_u32(&kv, "general.file_type", 0);
    pq_kv_put_u32(&kv, "llama.block_count", NL);
    pq_kv_put_u32(&kv, "llama.context_length", 512);
    pq_kv_put_u32(&kv, "llama.embedding_length", E);
    pq_kv_put_u32(&kv, "llama.feed_forward_length", FF);
    pq_kv_put_u32(&kv, "llama.attention.head_count", NH);
    pq_kv_put_u32(&kv, "llama.attention.head_count_kv", NKV);
    pq_kv_put_f32(&kv, "llama.rope.freq_base", 10000.0f);
    pq_kv_put_f32(&kv, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    pq_kv_put_u32(&kv, "llama.vocab_size", V);
    pq_kv_put_u32(&kv, "llama.rope.dimension_count", HD);
    /* byte-level BPE vocabulary (gpt2 style): 256 byte tokens + 2 specials + fillers */
    static char tokbuf[V][16];
    const char *toks[V];
    int32_t ttype[V];
    unsigned extra = 0;
    for (int b = 0; b < 256; b++) {
        int keep = (b >= 33 && b < 127) || (b >= 0xA1 && b < 0xAD) || (b >= 0xAE);
        put_utf8(tokbuf[b], keep ? (unsigned)b : 256 + extra++);
        toks[b] = tokbuf[b];
        ttype[b] = 1;
    }
    toks[256] = "<|endoftext|>"; ttype[256] = 3;
    toks[257] = "<|im_start|>"; ttype[257] = 3;
    for (int i = 258; i < V; i++) { snprintf(tokbuf[i], 16, "<f%d>", i - 258); toks[i] = tokbuf[i]; ttype[i] = 1; }
    pq_kv_put_str(&kv, "tokenizer.ggml.model", "gpt2");
    pq_kv_put_str(&kv, "tokenizer.ggml.pre", "smollm");
    pq_kv_put_u32(&kv, "tokenizer.ggml.bos_token_id", 256);
    pq_kv_put_u32(&kv, "tokenizer.ggml.eos_token_id", 257);
    pq_kv_put_str_arr(&kv, "tokenizer.ggml.tokens", toks, V);
    kv_i32_arr(&kv, "tokenizer.ggml.token_type", ttype, V);
    char merge[40];
    snprintf(merge, sizeof(merge), "%s %s", tokbuf['t'], tokbuf['h']);
    const char *merges[1] = { merge };
    pq_kv_put_str_arr(&kv, "tokenizer.ggml.merges", merges, 1);

    pq_tensor_t infos[64];
    for (int i = 0; i < n_mk; i++) infos[i] = mk[i].info;
    pq_writer_t w;
    if (pq_writer_begin(&w, path, &kv, infos, n_mk, 32) != 0) return -1;
    for (int i = 0; i < n_mk; i++) pq_writer_data(&w, mk[i].data, mk[i].info.nbytes);
    pq_buf_free(&kv);
    return pq_writer_end(&w);
}

static void test_reader(const char *path) {
    pq_gguf_t g;
    CHECK(pq_gguf_open(&g, path) == 0, "open synthetic model");
    if (!g.map) return;
    CHECK(g.n_tensors == n_mk, "tensor count %lld", (long long)g.n_tensors);
    int ok = 1;
    for (int i = 0; i < n_mk && ok; i++) {
        int k = pq_gguf_find_tensor(&g, mk[i].info.name);
        ok = k >= 0 && g.t[k].ne[0] == mk[i].info.ne[0] && g.t[k].ne[1] == mk[i].info.ne[1] &&
             memcmp(pq_gguf_tensor_data(&g, k), mk[i].data, mk[i].info.nbytes) == 0;
    }
    CHECK(ok, "tensor data round trip");
    uint64_t v = 0;
    CHECK(pq_gguf_kv_uint(&g, "llama.attention.head_count_kv", &v) == 0 && v == NKV, "kv uint");
    char s[32];
    CHECK(pq_gguf_kv_str(&g, "tokenizer.ggml.model", s, sizeof(s)) == 0 && !strcmp(s, "gpt2"), "kv str");
    CHECK(pq_gguf_kv_arr_len(&g, "tokenizer.ggml.tokens") == V, "kv arr len");
    pq_gguf_close(&g);
}

/* ---------------------------------------------------------------- logits via ./picolm */

static float *run_picolm(const char *model, int *n_out) {
    char dump[400], cmd[1200];
    snprintf(dump, sizeof(dump), "%s/logits.txt", g_dir);
    unlink(dump);
    snprintf(cmd, sizeof(cmd),
             "PICOLM_DUMP_LOGITS=%s ./picolm %s -p 'the cat sat on the mat' -n 4 -t 0 -j 2 > %s/run.out 2>&1",
             dump, model, g_dir);
    int rc = system(cmd);
    if (rc != 0) { fprintf(stderr, "picolm exited with %d on %s (log: %s/run.out)\n", rc, model, g_dir); return NULL; }
    FILE *f = fopen(dump, "r");
    if (!f) return NULL;
    float *v = malloc(sizeof(float) * V * 16);
    int n = 0;
    char line[128];
    while (fgets(line, sizeof(line), f) && n < V * 16) {
        if (!strncmp(line, "pos=", 4)) continue;
        int id; float x;
        if (sscanf(line, "%d %f", &id, &x) == 2) v[n++] = x;
    }
    fclose(f);
    *n_out = n;
    return v;
}

/* Relative RMS error of b against a at the first dumped step (the last
 * prompt position). Later steps are not compared: once greedy decoding picks
 * a different token the two runs no longer see the same context. */
static double logit_err(const float *a, const float *b, int n, int *argmax_agree, int *finite) {
    double worst = 0;
    *argmax_agree = 1;
    *finite = 1;
    for (int s = 0; s + V <= n && s < V; s += V) {
        double ma = 0, d2 = 0, v2 = 0;
        int ia = 0, ib = 0;
        for (int i = 0; i < V; i++) ma += a[s + i];
        ma /= V;
        for (int i = 0; i < V; i++) {
            if (!isfinite(b[s + i])) *finite = 0;
            double d = (double)b[s + i] - a[s + i], c = a[s + i] - ma;
            d2 += d * d; v2 += c * c;
            if (a[s + i] > a[s + ia]) ia = i;
            if (b[s + i] > b[s + ib]) ib = i;
        }
        if (s == 0 && ia != ib) *argmax_agree = 0;
        double e = sqrt(d2 / (v2 > 0 ? v2 : 1));
        if (e > worst) worst = e;
    }
    return worst;
}

static void test_quantize_and_run(const char *f32, const pq_imatrix_t *im) {
    int nref = 0;
    float *ref = run_picolm(f32, &nref);
    CHECK(ref && nref >= V, "picolm runs the F32 synthetic model (%d logits)", nref);
    if (!ref) return;
    int fin = 1;
    for (int i = 0; i < nref; i++) if (!isfinite(ref[i])) fin = 0;
    CHECK(fin, "F32 logits finite");
    static const struct { uint32_t t; double tol; } cases[] = {
        { GGUF_TYPE_F16, 0.01 }, { GGUF_TYPE_BF16, 0.05 }, { GGUF_TYPE_Q8_0, 0.05 },
        { GGUF_TYPE_IQ4_NL, 0.35 }, { GGUF_TYPE_Q4_0, 0.45 },
    };
    for (int pass = 0; pass < (im ? 2 : 1); pass++) {
        for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
            if (pass == 1 && (cases[c].t == GGUF_TYPE_F16 || cases[c].t == GGUF_TYPE_BF16)) continue;
            char out[400];
            snprintf(out, sizeof(out), "%s/m-%s%s.gguf", g_dir, pq_type_name(cases[c].t), pass ? "-imat" : "");
            pq_opts_t o;
            memset(&o, 0, sizeof(o));
            o.in_path = f32; o.out_path = out;
            o.default_type = cases[c].t;
            o.output_type = o.embd_type = -1;
            o.n_threads = 2;
            o.reserve_gb = -1;
            o.imatrix = pass ? im : NULL;
            int rc = pq_quantize_file(&o);
            CHECK(rc == 0, "quantize to %s", out);
            if (rc) continue;
            pq_gguf_t g;
            if (pq_gguf_open(&g, out) == 0) {
                int k = pq_gguf_find_tensor(&g, "blk.0.attn_q.weight");
                int on = pq_gguf_find_tensor(&g, "output_norm.weight");
                int oh = pq_gguf_find_tensor(&g, "output.weight");
                CHECK(k >= 0 && g.t[k].type == cases[c].t, "%s: attn_q has type %u", out, k >= 0 ? g.t[k].type : 0);
                CHECK(on >= 0 && g.t[on].type == GGUF_TYPE_F32, "%s: norms stay F32", out);
                uint32_t want_oh = (cases[c].t == GGUF_TYPE_Q4_0 || cases[c].t == GGUF_TYPE_IQ4_NL) ? GGUF_TYPE_Q8_0 : cases[c].t;
                CHECK(oh >= 0 && g.t[oh].type == want_oh, "%s: output head type %u", out, oh >= 0 ? g.t[oh].type : 0);
                uint64_t ft = 99;
                pq_gguf_kv_uint(&g, "general.file_type", &ft);
                CHECK(ft != 0 || cases[c].t == GGUF_TYPE_F32, "%s: file_type rewritten (%llu)", out, (unsigned long long)ft);
                if (pass) CHECK(pq_gguf_find_kv(&g, "quantize.imatrix.entries_count") >= 0, "imatrix KV recorded");
                pq_gguf_close(&g);
            }
            int n = 0;
            float *q = run_picolm(out, &n);
            CHECK(q && n == nref, "picolm runs %s (%d logits)", out, n);
            if (!q) continue;
            int agree, finite;
            double e = logit_err(ref, q, n, &agree, &finite);
            CHECK(finite, "%s: logits finite", out);
            CHECK(e < cases[c].tol, "%s: logit rel-rms error %.4f >= %.2f", out, e, cases[c].tol);
            printf("  logits %-8s%-6s rel-rms err vs f32 %.4f  first argmax %s\n", pq_type_name(cases[c].t),
                   pass ? "+imat" : "", e, agree ? "same" : "differs");
            free(q);
        }
    }
    free(ref);
}

/* ---------------------------------------------------------------- imatrix I/O */

static void fill_imatrix(pq_imatrix_t *im) {
    pq_imatrix_init(im);
    float x[3][64];
    for (int r = 0; r < 3; r++) for (int j = 0; j < 64; j++) x[r][j] = nrand() * (1 + j % 5);
    pq_imatrix_add(im, "blk.0.attn_q.weight", 0, 1, x[0], 64, 3);
    for (int m = 0; m < 4; m++) pq_imatrix_add(im, "blk.0.ffn_up_exps.weight", m, 4, x[0], 32, 1 + m);
    im->chunk_count = 7;
    im->chunk_size = 16;
    im->datasets = malloc(sizeof(char *));
    im->datasets[0] = strdup("calib.txt");
    im->n_datasets = 1;
}

static int same_importance(const pq_imatrix_t *a, const pq_imatrix_t *b, const char *name, int mat, int64_t n, double tol) {
    float *x = malloc(n * sizeof(float)), *y = malloc(n * sizeof(float));
    int ok = pq_imatrix_importance(a, name, mat, n, x) == 0 && pq_imatrix_importance(b, name, mat, n, y) == 0;
    for (int64_t j = 0; ok && j < n; j++) ok = fabs(x[j] - y[j]) <= tol * (fabs(x[j]) + 1e-12);
    free(x); free(y);
    return ok;
}

static void test_imatrix_io(void) {
    pq_imatrix_t a, b, c;
    fill_imatrix(&a);
    char p1[400], p2[400];
    snprintf(p1, sizeof(p1), "%s/im.gguf", g_dir);
    snprintf(p2, sizeof(p2), "%s/im.dat", g_dir);
    CHECK(pq_imatrix_save(&a, p1) == 0, "save imatrix gguf");
    CHECK(pq_imatrix_save(&a, p2) == 0, "save imatrix legacy");
    pq_imatrix_init(&b);
    pq_imatrix_init(&c);
    CHECK(pq_imatrix_load(&b, p1) == 0, "load imatrix gguf");
    CHECK(pq_imatrix_load(&c, p2) == 0, "load imatrix legacy");
    CHECK(b.n == 2 && c.n == 2, "entry counts %d %d", b.n, c.n);
    CHECK(b.chunk_count == 7 && b.chunk_size == 16, "gguf chunk info %d %d", b.chunk_count, b.chunk_size);
    CHECK(b.n_datasets == 1 && !strcmp(b.datasets[0], "calib.txt"), "gguf dataset name");
    CHECK(c.chunk_count == 7 && c.n_datasets == 1 && !strcmp(c.datasets[0], "calib.txt"), "legacy trailer");
    pq_imat_entry_t *e = pq_imatrix_get(&b, "blk.0.ffn_up_exps.weight", 0, 0, 0);
    CHECK(e && e->nmat == 4 && e->nval == 128 && e->counts[3] == 4, "gguf keeps per-expert counts");
    CHECK(same_importance(&a, &b, "blk.0.attn_q.weight", 0, 64, 1e-6), "gguf importance 2-D");
    CHECK(same_importance(&a, &c, "blk.0.attn_q.weight", 0, 64, 1e-6), "legacy importance 2-D");
    int ok_b = 1, ok_c = 1;
    for (int m = 0; m < 4; m++) {
        ok_b &= same_importance(&a, &b, "blk.0.ffn_up_exps.weight", m, 32, 1e-6);
        ok_c &= same_importance(&a, &c, "blk.0.ffn_up_exps.weight", m, 32, 1e-6);
    }
    CHECK(ok_b, "gguf importance per expert");
    CHECK(ok_c, "legacy importance per expert (after llama.cpp's sum/count*ncall scaling)");
    /* convert legacy -> gguf -> compare again */
    char p3[400];
    snprintf(p3, sizeof(p3), "%s/im2.gguf", g_dir);
    CHECK(pq_imatrix_save(&c, p3) == 0, "legacy -> gguf");
    pq_imatrix_t d;
    pq_imatrix_init(&d);
    CHECK(pq_imatrix_load(&d, p3) == 0 && same_importance(&a, &d, "blk.0.attn_q.weight", 0, 64, 1e-6), "converted file");
    pq_imatrix_free(&a); pq_imatrix_free(&b); pq_imatrix_free(&c); pq_imatrix_free(&d);
}

/* ---------------------------------------------------------------- weighted error */

static void test_weighted_error(void) {
    enum { NC = 512, NR = 256 };
    float *imp = malloc(NC * sizeof(float)), *x = malloc(NC * sizeof(float));
    uint8_t *q = malloc(NC * 4);
    /* heavy-tailed importance: most columns small, a few dominant */
    for (int j = 0; j < NC; j++) { float g = nrand(); imp[j] = expf(1.5f * g); }
    static const uint32_t types[] = { GGUF_TYPE_Q4_0, GGUF_TYPE_IQ4_NL, GGUF_TYPE_Q8_0 };
    for (int t = 0; t < 3; t++) {
        double e0 = 0, e1 = 0, u0 = 0, u1 = 0;
        int worse = 0;
        for (int r = 0; r < NR; r++) {
            for (int j = 0; j < NC; j++) x[j] = nrand() * (j % 53 == 0 ? 5.0f : 1.0f);
            pq_quantize_row(types[t], x, q, NC, NULL);
            double a = pq_row_weighted_err(types[t], x, q, NC, imp);
            u0 += pq_row_weighted_err(types[t], x, q, NC, NULL);
            pq_quantize_row(types[t], x, q, NC, imp);
            double b = pq_row_weighted_err(types[t], x, q, NC, imp);
            u1 += pq_row_weighted_err(types[t], x, q, NC, NULL);
            if (b > a * (1 + 1e-6)) worse++;
            e0 += a; e1 += b;
        }
        printf("  weighted mse %-7s without %.5g  with imatrix %.5g  ratio %.3f  (unweighted ratio %.3f)\n",
               pq_type_name(types[t]), e0 / NR, e1 / NR, e1 / e0, u1 / u0);
        CHECK(e1 < e0 * (types[t] == GGUF_TYPE_Q8_0 ? 0.999 : 0.97), "%s: weighted mse not lower (%.4f)", pq_type_name(types[t]), e1 / e0);
        CHECK(worse == 0, "%s: %d rows got worse with the imatrix", pq_type_name(types[t]), worse);
    }
    /* no imatrix: identical bytes to the stock quantizer */
    for (int j = 0; j < NC; j++) x[j] = nrand();
    uint8_t *q2 = malloc(NC * 4);
    pq_quantize_row(GGUF_TYPE_Q4_0, x, q, NC, NULL);
    quantize_row_q4_0(x, q2, NC);
    CHECK(memcmp(q, q2, pq_row_size(GGUF_TYPE_Q4_0, NC)) == 0, "no imatrix == stock q4_0");
    free(q2); free(imp); free(x); free(q);
}

/* ---------------------------------------------------------------- planner */

typedef struct { pq_plan_tensor_t *t; int n, cap; } tl_t;
static void tl_add(tl_t *l, const char *name, int nd, int64_t a, int64_t b, int64_t c) {
    if (l->n == l->cap) { l->cap = l->cap ? 2 * l->cap : 256; l->t = realloc(l->t, l->cap * sizeof(*l->t)); }
    pq_plan_tensor_t *t = &l->t[l->n++];
    memset(t, 0, sizeof(*t));
    t->name = strdup(name);
    t->n_dims = nd;
    t->ne[0] = a; t->ne[1] = b; t->ne[2] = c; t->ne[3] = 1;
    t->src_type = nd == 1 ? GGUF_TYPE_F32 : GGUF_TYPE_BF16;
}
static void tl_free(tl_t *l) { for (int i = 0; i < l->n; i++) free((char *)l->t[i].name); free(l->t); }

/* dense, about 27B parameters */
static void mk_dense(tl_t *l, pq_plan_cfg_t *c) {
    const int L = 62, Ed = 5376, F = 21504, H = 32, KV = 16, Hd = 128, Vv = 262144;
    char n[96];
    tl_add(l, "token_embd.weight", 2, Ed, Vv, 1);
    tl_add(l, "output_norm.weight", 1, Ed, 1, 1);
    for (int i = 0; i < L; i++) {
#define A(s, nd, a, b, cc) snprintf(n, sizeof(n), "blk.%d." s, i), tl_add(l, n, nd, a, b, cc)
        A("attn_norm.weight", 1, Ed, 1, 1);
        A("attn_q.weight", 2, Ed, H * Hd, 1);
        A("attn_k.weight", 2, Ed, KV * Hd, 1);
        A("attn_v.weight", 2, Ed, KV * Hd, 1);
        A("attn_output.weight", 2, H * Hd, Ed, 1);
        A("ffn_norm.weight", 1, Ed, 1, 1);
        A("ffn_gate.weight", 2, Ed, F, 1);
        A("ffn_up.weight", 2, Ed, F, 1);
        A("ffn_down.weight", 2, F, Ed, 1);
    }
    memset(c, 0, sizeof(*c));
    c->n_layer = L; c->n_kv_layers = L; c->n_head_kv = KV; c->head_dim_k = c->head_dim_v = Hd;
    c->kv_bytes_per_elem = 2;
}

/* MoE, about 30B total / 3B active */
static void mk_moe(tl_t *l, pq_plan_cfg_t *c) {
    const int L = 48, Ed = 2048, Fe = 768, NE = 128, H = 32, KV = 4, Hd = 128, Vv = 151936;
    char n[96];
    tl_add(l, "token_embd.weight", 2, Ed, Vv, 1);
    tl_add(l, "output.weight", 2, Ed, Vv, 1);
    tl_add(l, "output_norm.weight", 1, Ed, 1, 1);
    for (int i = 0; i < L; i++) {
        A("attn_norm.weight", 1, Ed, 1, 1);
        A("attn_q.weight", 2, Ed, H * Hd, 1);
        A("attn_k.weight", 2, Ed, KV * Hd, 1);
        A("attn_v.weight", 2, Ed, KV * Hd, 1);
        A("attn_output.weight", 2, H * Hd, Ed, 1);
        A("ffn_norm.weight", 1, Ed, 1, 1);
        A("ffn_gate_inp.weight", 2, Ed, NE, 1);
        A("ffn_gate_exps.weight", 3, Ed, Fe, NE);
        A("ffn_up_exps.weight", 3, Ed, Fe, NE);
        A("ffn_down_exps.weight", 3, Fe, Ed, NE);
#undef A
    }
    memset(c, 0, sizeof(*c));
    c->n_layer = L; c->n_kv_layers = L; c->n_head_kv = KV; c->head_dim_k = c->head_dim_v = Hd;
    c->kv_bytes_per_elem = 2;
}

static double recount(const tl_t *l, const pq_plan_cfg_t *c, double *host) {
    double v = 0;
    *host = 0;
    for (int i = 0; i < l->n; i++) {
        const pq_plan_tensor_t *t = &l->t[i];
        int64_t rows = t->ne[1] * t->ne[2] * t->ne[3];
        double b = (double)pq_row_size(t->type, t->ne[0]) * rows;
        if (c->experts_on_host && pq_plan_is_expert(t->name)) *host += b; else v += b;
    }
    return v;
}

static void plan_case(const char *label, tl_t *l, pq_plan_cfg_t *c, double gib, int ctx, int expect_fit) {
    static const uint32_t lad[] = { GGUF_TYPE_IQ4_NL, GGUF_TYPE_Q8_0, GGUF_TYPE_F16 };
    const double G = 1024.0 * 1024.0 * 1024.0;
    c->ladder = lad; c->n_ladder = 3;
    c->n_ctx = ctx;
    c->target_bytes = gib * G;
    c->reserve_bytes = 1.0 * G;
    for (int i = 0; i < l->n; i++) l->t[i].sensitivity = 0;
    pq_plan_result_t r;
    int rc = pq_plan_run(l->t, l->n, c, NULL, &r);
    double host, v = recount(l, c, &host);
    double kv = (double)c->n_kv_layers * ctx * c->n_head_kv * (c->head_dim_k + c->head_dim_v) * c->kv_bytes_per_elem;
    int n8 = 0, n4 = 0, n16 = 0;
    for (int i = 0; i < l->n; i++) {
        n4 += l->t[i].type == GGUF_TYPE_IQ4_NL; n8 += l->t[i].type == GGUF_TYPE_Q8_0; n16 += l->t[i].type == GGUF_TYPE_F16;
    }
    printf("  plan %-28s budget %5.1f GiB ctx %6d: weights %6.2f + kv %5.2f + reserve 1.00 = %6.2f GiB%s"
           "  [iq4_nl %d, q8_0 %d, f16 %d]%s\n",
           label, gib, ctx, r.weights_bytes / G, r.kv_bytes / G, r.total_bytes / G,
           r.feasible ? "" : " (over)", n4, n8, n16, "");
    if (r.host_bytes > 0) printf("       experts on host: %.2f GiB\n", r.host_bytes / G);
    CHECK(fabs(v - r.weights_bytes) < 1, "%s: reported weights match chosen types", label);
    CHECK(fabs(kv - r.kv_bytes) < 1, "%s: KV cache bytes %.0f vs %.0f", label, kv, r.kv_bytes);
    CHECK(fabs(r.total_bytes - (v + kv + c->reserve_bytes)) < 1, "%s: total = weights + kv + reserve", label);
    if (expect_fit) {
        CHECK(rc == 0 && r.feasible && r.total_bytes <= c->target_bytes, "%s: fits", label);
    } else {
        CHECK(rc == 1 && !r.feasible, "%s: reported as not fitting", label);
    }
}

static void test_planner(void) {
    tl_t d = {0}, m = {0};
    pq_plan_cfg_t c;
    mk_dense(&d, &c);
    plan_case("dense ~27B", &d, &c, 24, 8192, 1);
    double w24 = 0, h;
    w24 = recount(&d, &c, &h);
    plan_case("dense ~27B", &d, &c, 32, 8192, 1);
    double w32 = recount(&d, &c, &h);
    CHECK(w32 >= w24, "more budget never gives fewer weight bytes");
    plan_case("dense ~27B, long ctx", &d, &c, 32, 32768, 1);
    plan_case("dense ~27B", &d, &c, 12, 8192, 0);
    mk_moe(&m, &c);
    plan_case("MoE ~30B-A3B", &m, &c, 24, 32768, 1);
    plan_case("MoE ~30B-A3B", &m, &c, 12, 32768, 0);
    c.experts_on_host = 1;
    plan_case("MoE ~30B-A3B experts on host", &m, &c, 6, 32768, 1);
    int host_floor = 1;
    for (int i = 0; i < m.n; i++)
        if (pq_plan_is_expert(m.t[i].name) && m.t[i].type != GGUF_TYPE_IQ4_NL) host_floor = 0;
    CHECK(host_floor, "host experts stay at the ladder floor");
    int gate_inp_kept = 1;
    for (int i = 0; i < m.n; i++)
        if (strstr(m.t[i].name, "ffn_gate_inp") && m.t[i].type != GGUF_TYPE_BF16) gate_inp_kept = 0;
    CHECK(gate_inp_kept, "router weights are never quantized");
    tl_free(&d);
    tl_free(&m);
}

/* ---------------------------------------------------------------- collector */

static void test_collect(const char *model, pq_imatrix_t *im) {
    char txt[400];
    snprintf(txt, sizeof(txt), "%s/calib.txt", g_dir);
    FILE *f = fopen(txt, "w");
    for (int i = 0; i < 40; i++)
        fprintf(f, "the quick brown fox jumps over the lazy dog while the cat sat on the mat %d. ", i);
    fclose(f);
    pq_imatrix_init(im);
    int rc = pq_collect_imatrix(model, txt, 64, 4, 2, im);
    CHECK(rc == 0, "collect imatrix");
    int want = 0, got = 0;
    for (int i = 0; i < n_mk; i++) {
        const char *nm = mk[i].info.name;
        if (mk[i].info.n_dims < 2 || !strcmp(nm, "token_embd.weight")) continue;
        want++;
        pq_imat_entry_t *e = pq_imatrix_get(im, nm, 0, 0, 0);
        if (e && e->nval == mk[i].info.ne[0] && e->counts[0] == 64.0 * im->chunk_count) got++;
        else fprintf(stderr, "  collect: %s missing or wrong count (%g)\n", nm, e ? e->counts[0] : -1.0);
    }
    printf("  collect: %d/%d matmul weights recorded over %d chunks of %d tokens\n", got, want, im->chunk_count, im->chunk_size);
    CHECK(im->chunk_count == 4 && im->chunk_size == 64, "chunk bookkeeping %d x %d", im->chunk_count, im->chunk_size);
    CHECK(got == want, "collector covers every 2-D matmul weight");
    /* the outlier input columns (every 37th) are amplified in the weights, not in
     * the inputs; but the inputs of attn_output / ffn_down depend on the model:
     * just check the statistics are positive and finite */
    float imp[FF];
    int ok = pq_imatrix_importance(im, "blk.1.ffn_down.weight", 0, FF, imp) == 0;
    for (int j = 0; ok && j < FF; j++) ok = isfinite(imp[j]) && imp[j] >= 0;
    CHECK(ok, "collected importance is finite and non-negative");
}

/* the CLI once, end to end */
static void test_cli(const char *f32) {
    if (access("./picolm-quantize", X_OK) != 0) { printf("  (./picolm-quantize not built, CLI test skipped)\n"); return; }
    char cmd[4096];
    snprintf(cmd, sizeof(cmd),
             "./picolm-quantize collect -m %s -f %s/calib.txt -o %s/cli-im.dat --ctx 64 --chunks 2 -j 2 > %s/cli.log 2>&1 && "
             "./picolm-quantize imatrix-info %s/cli-im.dat --convert %s/cli-im.gguf >> %s/cli.log 2>&1 && "
             "./picolm-quantize --imatrix %s/cli-im.gguf -j 2 %s %s/cli-q4.gguf q4_0 >> %s/cli.log 2>&1 && "
             "./picolm-quantize %s --plan-only --target-vram-gb 0.5 --reserve-gb 0.1 --ctx 512 --plan-out %s/cli.plan >> %s/cli.log 2>&1 && "
             "./picolm-quantize --plan %s/cli.plan %s %s/cli-plan.gguf >> %s/cli.log 2>&1",
             f32, g_dir, g_dir, g_dir, g_dir, g_dir, g_dir, g_dir, f32, g_dir, g_dir, f32, g_dir, g_dir,
             g_dir, f32, g_dir, g_dir);
    int rc = system(cmd);
    CHECK(rc == 0, "CLI collect / imatrix-info / quantize / plan (log %s/cli.log)", g_dir);
    snprintf(cmd, sizeof(cmd), "./picolm-quantize %s %s/x.gguf q6_k > /dev/null 2>&1", f32, g_dir);
    CHECK(system(cmd) != 0, "CLI refuses a type it has no quantizer for");
}

int main(void) {
    fp16_table_init();
    snprintf(g_dir, sizeof(g_dir), "/tmp/pq-test-XXXXXX");
    if (!mkdtemp(g_dir)) { perror("mkdtemp"); return 1; }
    char f32[400];
    snprintf(f32, sizeof(f32), "%s/m-f32.gguf", g_dir);
    printf("test_quantize_tool (files in %s)\n", g_dir);
    CHECK(write_model(f32) == 0, "write synthetic model");
    test_reader(f32);
    test_imatrix_io();
    test_weighted_error();
    test_planner();
    pq_imatrix_t im;
    test_collect(f32, &im);
    int have_picolm = access("./picolm", X_OK) == 0;
    if (have_picolm) test_quantize_and_run(f32, im.n ? &im : NULL);
    else { printf("  ./picolm not found: logits tests skipped\n"); g_fail++; }
    test_cli(f32);
    pq_imatrix_free(&im);
    printf("%d passed, %d failed\n", g_pass, g_fail);
    if (!g_fail) {
        char cmd[320];
        snprintf(cmd, sizeof(cmd), "rm -rf %s", g_dir);
        if (system(cmd) != 0) fprintf(stderr, "could not remove %s\n", g_dir);
    }
    return g_fail ? 1 : 0;
}
