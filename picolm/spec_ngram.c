/* spec_ngram.c -- n-gram lookup drafter for speculative decoding.
 *
 * For each n in [n_min, n_max] a hash table maps an n-gram of the committed
 * history to the position right after its most recent occurrence. A draft
 * looks up the last n committed tokens (longest n first), checks the
 * candidate really matches (hash slots are shared), and proposes the tokens
 * that followed it. If the continuation runs into the end of the history
 * the copy keeps reading from the draft itself, so a repeating cycle drafts
 * in full. Positions are indexed lazily, so the cost is O(n_max) per
 * committed token plus O(k) per draft. */
#include "spec_decode.h"
#include <stdlib.h>
#include <string.h>

#define NG_MAX_N   8
#define NG_BITS    16
#define NG_SLOTS   (1u << NG_BITS)

typedef struct {
    int  n_min, n_max;
    int  n_indexed;              /* history positions already indexed */
    int  hist_first;             /* hist[0] at the time of indexing (reset check) */
    int *table[NG_MAX_N + 1];    /* table[n][slot] = continuation position + 1 (0 = empty) */
} ngram_ctx_t;

static unsigned ng_hash(const int *t, int n) {
    unsigned h = 2166136261u;
    for (int i = 0; i < n; i++) {
        h ^= (unsigned)t[i];
        h *= 16777619u;
    }
    return (h ^ (h >> NG_BITS)) & (NG_SLOTS - 1);
}

static void ng_reset(ngram_ctx_t *g) {
    for (int n = g->n_min; n <= g->n_max; n++)
        memset(g->table[n], 0, NG_SLOTS * sizeof(int));
    g->n_indexed = 0;
}

static int ng_draft(spec_drafter_t *d, const int *hist, int n_hist, int *out, int max_draft) {
    ngram_ctx_t *g = (ngram_ctx_t *)d->ctx;
    if (n_hist < g->n_indexed || (n_hist > 0 && g->n_indexed > 0 && hist[0] != g->hist_first))
        ng_reset(g);
    if (n_hist > 0) g->hist_first = hist[0];

    /* Index every n-gram whose continuation token is known: the n-gram ending
     * at e-1 maps to e, for e < n_hist. The current suffix (e == n_hist) is
     * not indexed yet, so it cannot match itself. */
    int e0 = g->n_indexed > 0 ? g->n_indexed : 1;
    for (int e = e0; e < n_hist; e++)
        for (int n = g->n_min; n <= g->n_max && n <= e; n++)
            g->table[n][ng_hash(hist + e - n, n)] = e + 1;
    if (n_hist > g->n_indexed) g->n_indexed = n_hist;

    for (int n = g->n_max; n >= g->n_min; n--) {
        if (n > n_hist) continue;
        const int *suf = hist + n_hist - n;
        int cont = g->table[n][ng_hash(suf, n)] - 1;
        if (cont < n || cont >= n_hist) continue;
        if (memcmp(hist + cont - n, suf, (size_t)n * sizeof(int)) != 0) continue;
        int k = 0;
        for (; k < max_draft; k++) {
            int src = cont + k;
            out[k] = src < n_hist ? hist[src] : out[src - n_hist];
        }
        return k;
    }
    return 0;
}

static void ng_forget(spec_drafter_t *d) {
    ngram_ctx_t *g = (ngram_ctx_t *)d->ctx;
    if (g->n_indexed > 0) ng_reset(g);
}

static void ng_destroy(spec_drafter_t *d) {
    if (!d) return;
    ngram_ctx_t *g = (ngram_ctx_t *)d->ctx;
    if (g) {
        for (int n = 0; n <= NG_MAX_N; n++) free(g->table[n]);
        free(g);
    }
    free(d);
}

spec_drafter_t *spec_drafter_ngram_create(int n_min, int n_max) {
    if (n_min < 1) n_min = 1;
    if (n_min > NG_MAX_N) n_min = NG_MAX_N;
    if (n_max > NG_MAX_N) n_max = NG_MAX_N;
    if (n_max < n_min) n_max = n_min;
    spec_drafter_t *d = (spec_drafter_t *)calloc(1, sizeof(*d));
    ngram_ctx_t *g = (ngram_ctx_t *)calloc(1, sizeof(*g));
    if (!d || !g) { free(d); free(g); return NULL; }
    g->n_min = n_min;
    g->n_max = n_max;
    d->name = "ngram";
    d->draft = ng_draft;
    d->destroy = ng_destroy;
    d->reset = ng_forget;
    d->ctx = g;
    for (int n = n_min; n <= n_max; n++) {
        g->table[n] = (int *)calloc(NG_SLOTS, sizeof(int));
        if (!g->table[n]) { ng_destroy(d); return NULL; }
    }
    return d;
}
