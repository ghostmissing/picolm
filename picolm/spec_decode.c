/* spec_decode.c -- batched verification for speculative decoding.
 * See spec_decode.h for the contract. */
#include "spec_decode.h"
#include "tensor.h"
#ifdef PICOLM_GPU
#include "backend_gpu.h"
#endif
#include <stdlib.h>
#include <string.h>

struct spec_engine {
    model_t        *m;
    spec_drafter_t *drafter;
    int             max_draft;
    int             seq_verify;    /* debug: verify with single-token forwards */
    int             gpu;           /* decode through the device pipeline */
    int             vocab;
    /* committed history */
    int            *hist;
    int             n_hist, cap_hist;
    /* the current batch: rows[i] are the logits after batch token i;
     * draft[i] is the drafted token that row i+1 was computed for */
    float          *rows;          /* [SPEC_MAX_DRAFT + 1][vocab] */
    float          *xrows;         /* [SPEC_MAX_DRAFT + 1][dim] residuals */
    int             draft[SPEC_MAX_DRAFT];
    int             n_draft;       /* drafted tokens in the current batch */
    int             cur;           /* row handed out last */
    /* stats */
    long            n_batches, n_drafted, n_accepted, n_plain, n_committed;
    long            n_gpu_seq;     /* GPU batches verified row by row (no all-rows path) */
};

int spec_supported(const model_t *m, float temperature, char *why, size_t why_len) {
    const model_config_t *c = &m->config;
    const char *r = NULL;
    if (temperature > 0.0f)
        r = "needs greedy sampling (--temp 0)";
    else if (model_has_recurrent_state(m))
        r = "model has recurrent (SSM / linear-attention) state; a rejected draft would leave it advanced";
    else if (c->is_gemma4 || c->is_qwen4 || c->is_gemma3n || c->is_muse_glimmer ||
             c->is_deepseek2 || c->is_glm5 || c->is_gpt2 || c->is_gptneox ||
             c->is_spark25 || c->is_ergo || c->is_deepseek41 || c->is_sensenova_loop)
        r = "architecture has no all-rows batched forward yet";
    else if (c->n_mtp_layers > 0)
        r = "models with MTP layers are not supported yet";
#ifdef PICOLM_GPU
    else if (m->gpu.active && !m->gpu.kv_active)
        r = "GPU weights without a device KV cache have no all-rows batched forward";
    else if (m->gpu.kv_active && (getenv("PICOLM_ATTN_PREFILL_CPU") || getenv("PICOLM_PREFILL_CPU")))
        r = "GPU verify needs the GPU prefill pipeline (PICOLM_*PREFILL_CPU is set)";
#endif
    if (r) {
        if (why && why_len) snprintf(why, why_len, "%s", r);
        return 0;
    }
    return 1;
}

/* Final norm + lm_head on every row, as model_forward_range() does for one. */
static void spec_output_rows(model_t *m, const float *x, int n, float *logits_out, float *xn) {
    model_config_t *c = &m->config;
    run_state_t *s = &m->state;
    const int dim = c->n_embd, vocab = c->vocab_size;
    for (int i = 0; i < n; i++) {
        const float *xi = x + (size_t)i * dim;
        float *oi = xn + (size_t)i * dim;
        if (s->output_norm_b) layernorm(oi, xi, s->output_norm_w, s->output_norm_b, dim, c->rms_norm_eps);
        else                  rmsnorm(oi, xi, s->output_norm_w, dim, c->rms_norm_eps);
    }
    tensor_set_repacked(m->repack_used[1] ? m->repack_buffers[1] : NULL);
    matmul_batch(logits_out, xn, n, m->weights.output, dim, vocab, m->weights.type_output);
    tensor_set_repacked(NULL);
    if (c->logit_scale != 1.0f)
        for (size_t i = 0; i < (size_t)n * vocab; i++) logits_out[i] *= c->logit_scale;
}

/* One decode step, through the same path the plain generation loop uses:
 * the device pipeline when the KV cache lives on the GPU (falling back to
 * model_forward like the loop does), model_forward otherwise. */
static float *spec_decode_one(model_t *m, int gpu, int token, int pos) {
#ifdef PICOLM_GPU
    if (gpu && m->gpu.kv_active) {
        float *l = model_forward_gpu(m, token, pos);
        if (l) return l;
    }
#else
    (void)gpu;
#endif
    return model_forward(m, token, pos);
}

/* spec_forward_rows with caller-owned scratch: xrows and xn hold n*dim floats each.
 * *seq is set when a GPU batch had to be verified one row at a time. */
static int spec_forward_rows_x(model_t *m, int gpu, const int *tokens, int n, int start,
                               float *logits_out, float *xrows, float *xn, int *seq) {
    const int vocab = m->config.vocab_size;
    if (seq) *seq = 0;
    if (n <= 0 || start + n > m->config.max_seq_len) return -1;
    if (n == 1) {
        /* A one-token batch is a decode step (model_forward_prefill_range
         * delegates it to model_forward and ignores x_out). */
        float *l = spec_decode_one(m, gpu, tokens[0], start);
        if (!l) return -1;
        memcpy(logits_out, l, (size_t)vocab * sizeof(float));
        return 0;
    }
#ifdef PICOLM_GPU
    if (gpu && m->gpu.kv_active) {
        /* Device prefill of the batch with every row's logits. Rejected rows
         * leave KV entries past the committed position on the device; the
         * next batch or decode step overwrites them before any query
         * attends that far. */
        if (model_forward_prefill_gpu_rows(m, tokens, n, start, logits_out)) return 0;
        /* No all-rows path for this batch: one decode step per row. Exact,
         * just no speedup. */
        for (int i = 0; i < n; i++) {
            float *l = spec_decode_one(m, gpu, tokens[i], start + i);
            if (!l) return -1;
            memcpy(logits_out + (size_t)i * vocab, l, (size_t)vocab * sizeof(float));
        }
        if (seq) *seq = 1;
        return 0;
    }
#endif
    const int n_active = m->config.n_layers - m->config.n_mtp_layers;
    if (!model_forward_prefill_range(m, tokens, n, start, NULL, 0, n_active,
                                     1, 0, NULL, 0, xrows))
        return -1;
    spec_output_rows(m, xrows, n, logits_out, xn);
    return 0;
}

int spec_forward_rows(model_t *m, const int *tokens, int n, int start, float *logits_out) {
    const int dim = m->config.n_embd;
    float *x = (float *)malloc((size_t)2 * n * dim * sizeof(float));
    if (!x) return -1;
    int rc = spec_forward_rows_x(m, 1, tokens, n, start, logits_out, x, x + (size_t)n * dim, NULL);
    free(x);
    return rc;
}

spec_engine_t *spec_create(model_t *m, spec_drafter_t *d, int max_draft) {
    if (!d) return NULL;
    spec_engine_t *e = (spec_engine_t *)calloc(1, sizeof(*e));
    if (!e) { if (d->destroy) d->destroy(d); return NULL; }
    if (max_draft < 1) max_draft = 1;
    if (max_draft > SPEC_MAX_DRAFT) max_draft = SPEC_MAX_DRAFT;
    e->m = m;
    e->drafter = d;
    e->max_draft = max_draft;
    e->vocab = m->config.vocab_size;
    const size_t nrow = (size_t)SPEC_MAX_DRAFT + 1;
    e->rows  = (float *)malloc(nrow * (size_t)e->vocab * sizeof(float));
    e->xrows = (float *)malloc(2 * nrow * (size_t)m->config.n_embd * sizeof(float));
    if (!e->rows || !e->xrows) { spec_free(e); return NULL; }
    return e;
}

static int hist_push(spec_engine_t *e, int tok) {
    if (e->n_hist == e->cap_hist) {
        int nc = e->cap_hist ? e->cap_hist * 2 : 1024;
        int *nh = (int *)realloc(e->hist, (size_t)nc * sizeof(int));
        if (!nh) return -1;
        e->hist = nh;
        e->cap_hist = nc;
    }
    e->hist[e->n_hist++] = tok;
    return 0;
}

void spec_set_history(spec_engine_t *e, const int *tokens, int n) {
    e->n_hist = 0;
    e->n_draft = 0;
    e->cur = 0;
    for (int i = 0; i < n; i++) if (hist_push(e, tokens[i])) break;
}

float *spec_advance(spec_engine_t *e, int token, int pos, int max_pos) {
    model_t *m = e->m;
    const int vocab = e->vocab;
    if (hist_push(e, token)) return NULL;
    e->n_committed++;

    /* Still inside a verified batch, and the sampler picked the drafted
     * token: its row is already computed. */
    if (e->cur < e->n_draft && e->draft[e->cur] == token) {
        e->cur++;
        e->n_accepted++;
        return e->rows + (size_t)e->cur * vocab;
    }
    e->n_draft = 0;
    e->cur = 0;

    int k = e->max_draft;
    if (max_pos > m->config.max_seq_len) max_pos = m->config.max_seq_len;
    if (pos + 1 + k > max_pos) k = max_pos - pos - 1;
    if (e->gpu && k + 1 > picolm_prefill_ubatch()) k = picolm_prefill_ubatch() - 1;  /* one device ubatch */
    if (k > 0) k = e->drafter->draft(e->drafter, e->hist, e->n_hist, e->draft, k);
    if (k <= 0) {
        e->n_plain++;
        return spec_decode_one(m, e->gpu, token, pos);
    }

    int batch[SPEC_MAX_DRAFT + 1];
    batch[0] = token;
    memcpy(batch + 1, e->draft, (size_t)k * sizeof(int));
    const size_t nrow = (size_t)SPEC_MAX_DRAFT + 1;
    if (e->seq_verify) {
        /* Same accept logic, decode numerics: isolates the engine from
         * batched-vs-single-token rounding differences. No speedup. */
        for (int i = 0; i <= k; i++) {
            float *l = spec_decode_one(m, e->gpu, batch[i], pos + i);
            if (!l) return NULL;
            memcpy(e->rows + (size_t)i * vocab, l, (size_t)vocab * sizeof(float));
        }
    } else {
        int seq = 0;
        if (spec_forward_rows_x(m, e->gpu, batch, k + 1, pos, e->rows, e->xrows,
                                e->xrows + nrow * m->config.n_embd, &seq))
            return NULL;
        e->n_gpu_seq += seq;
    }
    e->n_draft = k;
    e->n_batches++;
    e->n_drafted += k;
    return e->rows;
}

void spec_set_seq_verify(spec_engine_t *e, int on) { e->seq_verify = on; }
void spec_set_gpu(spec_engine_t *e, int on) { e->gpu = on; }

void spec_print_stats(const spec_engine_t *e, FILE *f) {
    if (!e) return;
    long forwards = e->n_batches + e->n_plain;
    fprintf(f, "spec[%s]: %ld tokens in %ld forwards (%.2f tok/forward) | %ld batches, "
               "drafted %ld, accepted %ld (%.1f%%)\n",
            e->drafter->name, e->n_committed, forwards,
            forwards ? (double)e->n_committed / (double)forwards : 0.0,
            e->n_batches, e->n_drafted, e->n_accepted,
            e->n_drafted ? 100.0 * (double)e->n_accepted / (double)e->n_drafted : 0.0);
    if (e->n_gpu_seq)
        fprintf(f, "spec[%s]: %ld GPU batches verified row by row (no all-rows forward for them)\n",
                e->drafter->name, e->n_gpu_seq);
}

void spec_free(spec_engine_t *e) {
    if (!e) return;
    if (e->drafter && e->drafter->destroy) e->drafter->destroy(e->drafter);
    free(e->hist);
    free(e->rows);
    free(e->xrows);
    free(e);
}
