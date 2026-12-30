/* check_spec_trie.c -- special-token prefix trie in qwen_tokenize.c.
 *
 * Builds the trie for a synthetic vocab (2048 reserved tokens plus
 * overlapping prefixes, a duplicate string and an empty string) and checks:
 *   - the node/edge arrays grow geometrically (a handful of reallocs, not
 *     one per insert);
 *   - spec_trie_longest() matches the old memcmp scan (longest wins, first
 *     in spec order on a tie) at every position of a mixed text;
 *   - an allocation failure at any point returns -1 without leaking (run it
 *     under -fsanitize=address to check the leak half).
 * No model file needed. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_reallocs, g_fail_at;
static void *test_realloc(void *p, size_t n) {
    if (++g_reallocs == g_fail_at) return NULL;
    return realloc(p, n);
}
#define realloc test_realloc
#include "../qwen_tokenize.c"
#undef realloc

#define N_RESERVED 2048
#define N_EXTRA    6
#define N_TOK      (N_RESERVED + N_EXTRA)

static char *g_str[N_TOK];
static const char *g_vocab[N_TOK];
static int g_len[N_TOK], g_spec[N_TOK];

static void make_enc(qwen_enc_t *enc) {
    static const char *extra[N_EXTRA] = {
        "<|im_start|>", "<|im", "<|im_start|>sys", "<|im_end|>", "<|im", ""
    };
    for (int i = 0; i < N_TOK; i++) {
        char buf[64];
        if (i < N_RESERVED) snprintf(buf, sizeof buf, "<|reserved_token_%d|>", i);
        else snprintf(buf, sizeof buf, "%s", extra[i - N_RESERVED]);
        g_str[i] = strdup(buf);
        g_vocab[i] = g_str[i];
        g_len[i] = (int)strlen(buf);
        g_spec[i] = i;
    }
    memset(enc, 0, sizeof(*enc));
    enc->vocab = g_vocab;
    enc->vocab_len = g_len;
    enc->vocab_size = N_TOK;
    enc->spec = g_spec;
    enc->n_spec = N_TOK;
}

static void free_trie(qwen_enc_t *enc) {
    free(enc->spec_nodes); enc->spec_nodes = NULL;
    free(enc->spec_edges); enc->spec_edges = NULL;
}

/* The scan the trie replaced. */
static int ref_longest(const qwen_enc_t *enc, const char *s, int n, int *out_id) {
    int sid = -1, slen = 0;
    for (int si = 0; si < enc->n_spec; si++) {
        int id = enc->spec[si], l = enc->vocab_len[id];
        if (l > slen && l <= n && memcmp(s, enc->vocab[id], l) == 0) { sid = id; slen = l; }
    }
    *out_id = sid;
    return slen;
}

int main(void) {
    int fails = 0;
    qwen_enc_t enc;
    make_enc(&enc);

    g_reallocs = 0; g_fail_at = 0;
    if (spec_trie_build(&enc) != 0) { printf("FAIL: build\n"); return 1; }
    printf("trie: %d nodes, %d edges, %d reallocs\n", enc.spec_n_nodes, enc.spec_n_edges, g_reallocs);
    if (g_reallocs > 16) { printf("FAIL: %d reallocs (want geometric growth)\n", g_reallocs); fails++; }

    /* Text: every token, plus prefixes cut short, glued with plain bytes. */
    size_t cap = 1 << 18, len = 0;
    char *text = malloc(cap);
    unsigned rng = 12345;
    for (int k = 0; k < 6000; k++) {
        rng = rng * 1103515245u + 12345u;
        int id = (int)((rng >> 8) % N_TOK);
        int l = g_len[id];
        if ((rng >> 4) & 1) l = l ? (int)((rng >> 12) % (unsigned)l) : 0;
        if (len + l + 2 > cap) break;
        memcpy(text + len, g_str[id], l); len += l;
        text[len++] = (rng >> 20) & 1 ? 'x' : '<';
    }
    int checked = 0, matched = 0;
    for (size_t p = 0; p < len; p++) {
        int a_id, b_id;
        int a = spec_trie_longest(&enc, text + p, (int)(len - p), &a_id);
        int b = ref_longest(&enc, text + p, (int)(len - p), &b_id);
        checked++;
        if (b) matched++;
        if (a != b || a_id != b_id) {
            if (fails < 10) printf("FAIL: pos %zu trie (%d, id %d) vs scan (%d, id %d)\n", p, a, a_id, b, b_id);
            fails++;
        }
    }
    printf("longest match: %d positions, %d with a special token\n", checked, matched);
    free(text);
    free_trie(&enc);

    /* Fail each allocation in turn (skipped if growth already failed above). */
    int total = g_reallocs > 16 ? 0 : g_reallocs;
    for (int k = 1; k <= total; k++) {
        g_reallocs = 0; g_fail_at = k;
        if (spec_trie_build(&enc) != -1) { printf("FAIL: realloc %d failed but build succeeded\n", k); fails++; }
        free_trie(&enc);
    }
    g_fail_at = 0;
    printf("OOM: %d injected failures handled\n", total);

    for (int i = 0; i < N_TOK; i++) free(g_str[i]);
    printf(fails ? "check_spec_trie: %d FAILED\n" : "check_spec_trie: all OK\n", fails);
    return fails != 0;
}
