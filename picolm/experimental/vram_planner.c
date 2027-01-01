/* vram_planner.c - mixed-precision quantization plan within a VRAM budget.
 *
 * Inputs: the tensor list of a model (names, shapes), its attention shape for
 * the KV cache, a context length, a budget, and optionally an importance
 * matrix. Output: one type per tensor such that
 *     sum(tensor bytes) + KV cache bytes + reserve  <=  budget
 * while spending the bytes where they buy the most.
 *
 * Method: every quantizable tensor starts at the lowest type of the ladder.
 * Then, greedily, the upgrade (one ladder step for one tensor) with the best
 * (estimated error removed) / (bytes added) ratio is applied, as long as it
 * still fits. The error estimate of a tensor at type T is
 *     sensitivity * n_elements * rel_mse(T)
 * where rel_mse() is a fixed per-type constant (roughly 4x per bit removed)
 * and sensitivity combines the tensor's role (output head, attn_v and
 * ffn_down weigh more; routed experts, which see only a share of the tokens,
 * less), its depth (first and last layers weigh more), and, when an
 * importance matrix is given, how large its input activations are compared
 * to other tensors of the same role.
 *
 * Tensors that cannot be quantized (norms, biases, routers, rows not a
 * multiple of 32) keep a fixed type and are counted as is.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "picolm_quantize.h"
#include "../quant.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static int has(const char *s, const char *sub) { return strstr(s, sub) != NULL; }

int pq_plan_is_expert(const char *name) {
    return has(name, "_exps.") || has(name, "_exps_");
}

int pq_plan_is_quantizable(const char *name, int n_dims, const int64_t *ne) {
    size_t L = strlen(name);
    if (n_dims < 2 || L < 7 || strcmp(name + L - 7, ".weight") != 0) return 0;
    if (ne[0] % 32 != 0) return 0;
    static const char *const keep[] = {
        "norm", "ffn_gate_inp", "ssm_conv", "ssm_a", "ssm_d", "ssm_dt", "ssm_alpha",
        "ssm_beta", "pos_embd", "token_types", "attn_sinks", "altup", "laurel",
        "per_layer_token", "exp_probs_b", "rope_freqs", NULL
    };
    for (int i = 0; keep[i]; i++) if (has(name, keep[i])) return 0;
    return 1;
}

/* Type of a tensor that is not quantized: float 2-D weights whose rows do
 * not fit the 32-value blocks become F16, everything else keeps its type. */
uint32_t pq_plan_keep_type(const char *name, int n_dims, const int64_t *ne, uint32_t src) {
    size_t L = strlen(name);
    int is_weight = L >= 7 && strcmp(name + L - 7, ".weight") == 0;
    if (n_dims >= 2 && is_weight && ne[0] % 32 != 0 && ne[1] > 1 &&
        (src == GGUF_TYPE_F32 || src == GGUF_TYPE_BF16) &&
        !has(name, "norm") && !has(name, "ffn_gate_inp"))
        return GGUF_TYPE_F16;
    return src;
}

static double tensor_bytes(const int64_t *ne, int n_dims, uint32_t type) {
    int64_t rows = 1;
    for (int d = 1; d < n_dims; d++) rows *= ne[d];
    size_t rs = pq_row_size(type, ne[0]);
    if (!rs) rs = gguf_type_row_size((gguf_type_t)type, (int)ne[0]);
    return (double)rs * (double)rows;
}

static double nelem(const int64_t *ne, int n_dims) {
    double e = 1;
    for (int d = 0; d < n_dims; d++) e *= (double)ne[d];
    return e;
}

static double rel_mse(uint32_t t) {
    switch (t) {
    case GGUF_TYPE_F32:    return 0.0;
    case GGUF_TYPE_F16:    return 1e-5;
    case GGUF_TYPE_BF16:   return 4e-5;
    case GGUF_TYPE_Q8_0:   return 4e-3;
    case GGUF_TYPE_Q6_K:   return 1.6e-2;
    case GGUF_TYPE_Q5_K:   return 3.2e-2;
    case GGUF_TYPE_IQ4_NL: return 6.0e-2;
    case GGUF_TYPE_Q4_K:   return 6.5e-2;
    case GGUF_TYPE_Q4_0:   return 7.5e-2;
    case GGUF_TYPE_IQ3_S:  return 0.16;
    case GGUF_TYPE_IQ2_XS: return 0.45;
    default:               return pow(2.0, -1.0 * pq_type_bpw(t)) * 1.2;
    }
}

static int layer_of(const char *name) {
    const char *p = strstr(name, "blk.");
    if (!p) return -1;
    return atoi(p + 4);
}

static double role_weight(const char *name) {
    double w = 1.0;
    if (strncmp(name, "output.", 7) == 0)            w = 3.0;
    else if (strncmp(name, "token_embd.", 11) == 0)  w = 0.6;
    else if (has(name, "attn_v.") || has(name, "attn_kv_b") || has(name, "attn_v_b")) w = 2.0;
    else if (has(name, "attn_output."))              w = 1.2;
    else if (has(name, "attn_k.") || has(name, "attn_k_b")) w = 1.2;
    else if (has(name, "ffn_down"))                  w = 1.5;
    if (pq_plan_is_expert(name)) w *= 0.5;
    return w;
}

/* role key used to compare importance between tensors of the same kind */
static void role_key(const char *name, char *out, size_t n) {
    const char *p = strstr(name, "blk.");
    if (p) { p = strchr(p + 4, '.'); p = p ? p + 1 : name; } else p = name;
    snprintf(out, n, "%s", p);
}

static double imat_mean(const pq_imatrix_t *im, const char *name) {
    if (!im) return -1;
    for (int i = 0; i < im->n; i++) {
        const pq_imat_entry_t *e = &im->e[i];
        if (strcmp(e->name, name) != 0) continue;
        double s = 0, c = 0;
        for (int m = 0; m < e->nmat; m++) c += e->counts[m];
        for (int64_t j = 0; j < e->nval; j++) s += e->sums[j];
        if (c <= 0) return -1;
        return s / c / (double)(e->nval / e->nmat);
    }
    return -1;
}

double pq_plan_kv_bytes(const pq_plan_cfg_t *c) {
    int nl = c->n_kv_layers > 0 ? c->n_kv_layers : c->n_layer;
    double per_tok = (double)c->n_head_kv * (double)(c->head_dim_k + c->head_dim_v);
    return (double)nl * (double)c->n_ctx * per_tok * c->kv_bytes_per_elem;
}

int pq_plan_run(pq_plan_tensor_t *t, int n, const pq_plan_cfg_t *cfg,
                const pq_imatrix_t *im, pq_plan_result_t *res) {
    if (!t || n <= 0 || !cfg || !cfg->ladder || cfg->n_ladder <= 0 || !res) return -1;
    memset(res, 0, sizeof(*res));
    int *step = calloc((size_t)n, sizeof(int));     /* ladder index, -1 = fixed */
    double *imean = calloc((size_t)n, sizeof(double));
    if (!step || !imean) { free(step); free(imean); return -1; }

    /* sensitivity */
    for (int i = 0; i < n; i++) {
        imean[i] = imat_mean(im, t[i].name);
        if (t[i].sensitivity > 0) continue;
        double s = role_weight(t[i].name);
        int l = layer_of(t[i].name);
        if (l >= 0 && cfg->n_layer > 0) {
            int edge = cfg->n_layer / 8 > 0 ? cfg->n_layer / 8 : 1;
            if (l < edge || l >= cfg->n_layer - edge) s *= 1.5;
        }
        t[i].sensitivity = (float)s;
    }
    if (im) {
        /* relative importance within a role, squashed to [0.5, 2] */
        for (int i = 0; i < n; i++) {
            if (imean[i] <= 0) continue;
            char ki[128], kj[128];
            role_key(t[i].name, ki, sizeof(ki));
            double sum = 0; int cnt = 0;
            for (int j = 0; j < n; j++) {
                if (imean[j] <= 0) continue;
                role_key(t[j].name, kj, sizeof(kj));
                if (strcmp(ki, kj) == 0) { sum += log(imean[j]); cnt++; }
            }
            if (cnt < 2) continue;
            double r = exp(0.5 * (log(imean[i]) - sum / cnt));
            if (r < 0.5) r = 0.5;
            if (r > 2.0) r = 2.0;
            t[i].sensitivity *= (float)r;
        }
    }

    /* starting point */
    double vram = 0, host = 0;
    for (int i = 0; i < n; i++) {
        int q = pq_plan_is_quantizable(t[i].name, t[i].n_dims, t[i].ne);
        if (q) {
            step[i] = 0;
            t[i].type = cfg->ladder[0];
        } else {
            step[i] = -1;
            t[i].type = pq_plan_keep_type(t[i].name, t[i].n_dims, t[i].ne, t[i].src_type);
        }
        double b = tensor_bytes(t[i].ne, t[i].n_dims, t[i].type);
        if (cfg->experts_on_host && pq_plan_is_expert(t[i].name)) host += b;
        else vram += b;
    }
    res->kv_bytes = pq_plan_kv_bytes(cfg);
    double fixed = res->kv_bytes + cfg->reserve_bytes;
    res->min_total_bytes = vram + fixed;

    /* greedy upgrades */
    for (;;) {
        int best = -1;
        double best_ratio = 0, best_db = 0;
        for (int i = 0; i < n; i++) {
            if (step[i] < 0 || step[i] + 1 >= cfg->n_ladder) continue;
            uint32_t a = cfg->ladder[step[i]], b = cfg->ladder[step[i] + 1];
            double ba = tensor_bytes(t[i].ne, t[i].n_dims, a);
            double bb = tensor_bytes(t[i].ne, t[i].n_dims, b);
            double db = bb - ba;
            if (cfg->experts_on_host && pq_plan_is_expert(t[i].name)) continue; /* host: no VRAM cost */
            if (vram + db + fixed > cfg->target_bytes) continue;
            double gain = t[i].sensitivity * nelem(t[i].ne, t[i].n_dims) * (rel_mse(a) - rel_mse(b));
            double ratio = db > 0 ? gain / db : gain * 1e30;
            if (best < 0 || ratio > best_ratio) { best = i; best_ratio = ratio; best_db = db; }
        }
        if (best < 0) break;
        step[best]++;
        t[best].type = cfg->ladder[step[best]];
        vram += best_db;
        res->n_upgraded++;
    }

    res->weights_bytes = vram;
    res->host_bytes = host;
    res->total_bytes = vram + fixed;
    res->feasible = res->total_bytes <= cfg->target_bytes;
    free(step);
    free(imean);
    return res->feasible ? 0 : 1;
}

int pq_plan_write(const char *path, const pq_plan_tensor_t *t, int n, const pq_plan_result_t *r) {
    FILE *f = fopen(path, "w");
    if (!f) return -1;
    const double G = 1024.0 * 1024.0 * 1024.0;
    fprintf(f, "# picolm-quantize plan: weights %.3f GiB, kv %.3f GiB, total %.3f GiB%s\n",
            r->weights_bytes / G, r->kv_bytes / G, r->total_bytes / G,
            r->feasible ? "" : " (OVER BUDGET)");
    if (r->host_bytes > 0) fprintf(f, "# experts on host: %.3f GiB\n", r->host_bytes / G);
    for (int i = 0; i < n; i++)
        fprintf(f, "%s=%s\n", t[i].name, pq_type_name(t[i].type));
    int err = ferror(f);
    if (fclose(f) != 0) err = 1;
    return err ? -1 : 0;
}
