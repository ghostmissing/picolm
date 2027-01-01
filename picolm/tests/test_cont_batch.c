/* Tests for experimental/prefix_kv_cache.c and experimental/cont_batch_engine.c.
 *
 * No model is involved. A stub "model" stands in for the forward pass: the
 * K/V value of a token is a hash of the value at the previous position and
 * the token itself, read back from the KV buffer exactly where the engine
 * says it lives. The next token is a function of that value. So a KV row
 * that was shared, copied, moved, evicted or rolled back wrongly changes
 * every later value and every later token, and shows up twice: in a direct
 * check of every cached row against a sequential reference, and in the
 * generated text, which must equal plain sequential generation.
 *
 * Parts:
 *   1. allocator unit tests (match, commit, dedup, fork/COW, truncate,
 *      LRU order, all-or-nothing append);
 *   2. engine unit tests (cancel, bad results, prefix reuse, full-prompt
 *      hits, a request that can never fit);
 *   3. speculative parity: the same workload without drafts, with flat
 *      drafts and with draft trees produces identical tokens;
 *   4. a deterministic 64-client stress run with shared system prompts,
 *      multi-turn follow-ups, cancels (also while a batch is in flight) and
 *      a pool far smaller than the demand, checked every iteration.
 *
 * Exit status 0 on success. */
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../experimental/cont_batch_engine.h"
#include "../experimental/prefix_kv_cache.h"

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                    #cond);                                                  \
            exit(1);                                                         \
        }                                                                    \
    } while (0)

/* ---- deterministic RNG --------------------------------------------------- */

static uint64_t rng_state;

static uint32_t rnd(void)
{
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t)(rng_state >> 33);
}

static int32_t rnd_range(int32_t lo, int32_t hi) /* inclusive */
{
    return lo + (int32_t)(rnd() % (uint32_t)(hi - lo + 1));
}

/* ---- stub model ---------------------------------------------------------- */

#define VOCAB 512
#define EOS VOCAB
#define SEED 0x243f6a8885a308d3ULL

static uint64_t kv_hash(uint64_t prev, int32_t tok, int32_t pos)
{
    uint64_t x = prev ^ ((uint64_t)(uint32_t)tok * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)pos << 40);
    x ^= x >> 31;
    x *= 0x7fb5d329728ea185ULL;
    x ^= x >> 27;
    x *= 0x81dadef4bc2dd44dULL;
    x ^= x >> 33;
    return x;
}

static int32_t next_tok(uint64_t v)
{
    if ((v >> 32) % 97 == 0)
        return EOS;
    return (int32_t)(v % VOCAB);
}

static uint64_t ref_chain(const int32_t *t, int32_t n)
{
    uint64_t v = SEED;
    for (int32_t p = 0; p < n; p++)
        v = kv_hash(v, t[p], p);
    return v;
}

/* Plain sequential greedy generation: the reference for every output. */
static int32_t ref_generate(const int32_t *prompt, int32_t n_prompt, int32_t max_new, int32_t *out)
{
    uint64_t v = ref_chain(prompt, n_prompt);
    int32_t k = 0;
    for (;;) {
        int32_t t = next_tok(v);
        out[k++] = t;
        if (t == EOS || k == max_new)
            return k;
        v = kv_hash(v, t, n_prompt + k - 1);
    }
}

/* ---- allocator unit tests ------------------------------------------------ */

static void check_cache(const pkv_cache *c, const pkv_seq *const *s, int32_t n)
{
    const char *why = NULL;
    int rc = pkv_check(c, s, n, &why);
    if (rc != PKV_OK)
        fprintf(stderr, "pkv_check: %s\n", why);
    CHECK(rc == PKV_OK);
}

static void seq_tokens_equal(const pkv_cache *c, const pkv_seq *s, const int32_t *t)
{
    int32_t bs = pkv_block_size(c);
    for (int32_t p = 0; p < s->len; p++)
        CHECK(pkv_block_tokens(c, s->table[p / bs])[p % bs] == t[p]);
}

static void test_pkv_basic(void)
{
    pkv_cache *c = pkv_create(8, 4);
    pkv_copy_list ops = { 0 };
    pkv_seq a, b;
    CHECK(c && pkv_seq_init(&a, 8) == PKV_OK && pkv_seq_init(&b, 8) == PKV_OK);
    const pkv_seq *both[2] = { &a, &b };
    int32_t t[12] = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 };

    CHECK(pkv_seq_append(c, &a, t, 10, &ops) == PKV_OK);
    CHECK(a.len == 10 && a.n_table == 3 && ops.n == 0);
    CHECK(pkv_seq_commit(c, &a) == PKV_OK && a.n_committed == 2);
    check_cache(c, both, 2);

    int32_t u[12] = { 0, 1, 2, 3, 4, 5, 6, 7, 100, 101, 102, 103 };
    CHECK(pkv_seq_match(c, &b, u, 12) == 8);
    CHECK(b.table[0] == a.table[0] && b.table[1] == a.table[1]);
    CHECK(pkv_block_refcount(c, a.table[0]) == 2);
    CHECK(pkv_seq_append(c, &b, u + 8, 4, &ops) == PKV_OK && ops.n == 0);
    seq_tokens_equal(c, &b, u);
    check_cache(c, both, 2);

    pkv_seq_release(c, &a);
    CHECK(pkv_n_free(c) == 8 - 3 && pkv_n_cached(c) == 0); /* B holds 2 shared + 1 */
    pkv_seq_release(c, &b);
    CHECK(pkv_n_cached(c) == 2 && pkv_n_free(c) == 6); /* B's full tail block was never committed */
    check_cache(c, both, 2);

    pkv_seq_free(&a);
    pkv_seq_free(&b);
    pkv_copy_list_free(&ops);
    pkv_destroy(c);
}

static void test_pkv_dedup(void)
{
    pkv_cache *c = pkv_create(8, 4);
    pkv_copy_list ops = { 0 };
    pkv_seq a, b;
    CHECK(pkv_seq_init(&a, 4) == PKV_OK && pkv_seq_init(&b, 4) == PKV_OK);
    const pkv_seq *both[2] = { &a, &b };
    int32_t t[8] = { 9, 8, 7, 6, 5, 4, 3, 2 };
    CHECK(pkv_seq_append(c, &a, t, 8, &ops) == PKV_OK);
    CHECK(pkv_seq_append(c, &b, t, 8, &ops) == PKV_OK); /* computed twice */
    CHECK(pkv_n_free(c) == 4);
    CHECK(pkv_seq_commit(c, &a) == PKV_OK && pkv_seq_commit(c, &b) == PKV_OK);
    CHECK(a.table[0] == b.table[0] && a.table[1] == b.table[1]);
    CHECK(pkv_get_stats(c)->dedups == 2 && pkv_n_free(c) == 6);
    check_cache(c, both, 2);
    pkv_seq_release(c, &a);
    pkv_seq_release(c, &b);
    check_cache(c, both, 2);
    pkv_seq_free(&a);
    pkv_seq_free(&b);
    pkv_copy_list_free(&ops);
    pkv_destroy(c);
}

static void test_pkv_fork_cow(void)
{
    pkv_cache *c = pkv_create(8, 4);
    pkv_copy_list ops = { 0 };
    pkv_seq a, b;
    CHECK(pkv_seq_init(&a, 4) == PKV_OK && pkv_seq_init(&b, 4) == PKV_OK);
    const pkv_seq *both[2] = { &a, &b };
    int32_t t[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    CHECK(pkv_seq_append(c, &a, t, 6, &ops) == PKV_OK);
    CHECK(pkv_seq_fork(c, &b, &a) == PKV_OK);
    int32_t shared = a.table[1];
    CHECK(pkv_block_refcount(c, shared) == 2);

    int32_t x = 50;
    CHECK(pkv_seq_append(c, &b, &x, 1, &ops) == PKV_OK);
    CHECK(ops.n == 1 && b.table[1] != shared);
    CHECK(ops.ops[0].src_row == shared * 4 && ops.ops[0].dst_row == b.table[1] * 4 &&
          ops.ops[0].n_rows == 2);
    CHECK(pkv_block_tokens(c, shared)[1] == 6); /* A's block untouched */
    CHECK(pkv_block_tokens(c, b.table[1])[0] == 5 && pkv_block_tokens(c, b.table[1])[2] == 50);
    CHECK(pkv_block_refcount(c, shared) == 1 && pkv_block_refcount(c, a.table[0]) == 2);

    int32_t y = 60; /* A is the only holder now: writes in place */
    CHECK(pkv_seq_append(c, &a, &y, 1, &ops) == PKV_OK && ops.n == 1 && a.table[1] == shared);
    CHECK(pkv_get_stats(c)->cow_copies == 1);
    check_cache(c, both, 2);
    pkv_seq_release(c, &a);
    pkv_seq_release(c, &b);
    check_cache(c, both, 2);
    pkv_seq_free(&a);
    pkv_seq_free(&b);
    pkv_copy_list_free(&ops);
    pkv_destroy(c);
}

static void test_pkv_truncate_into_tree(void)
{
    pkv_cache *c = pkv_create(8, 4);
    pkv_copy_list ops = { 0 };
    pkv_seq a, b;
    CHECK(pkv_seq_init(&a, 4) == PKV_OK && pkv_seq_init(&b, 4) == PKV_OK);
    const pkv_seq *both[2] = { &a, &b };
    int32_t t[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    CHECK(pkv_seq_append(c, &a, t, 8, &ops) == PKV_OK && pkv_seq_commit(c, &a) == PKV_OK);
    int32_t tree_blk = a.table[1];
    CHECK(pkv_seq_truncate(c, &a, 6) == PKV_OK && a.n_committed == 1);
    int32_t x = 70; /* the tree block is immutable: copy its first 2 rows */
    CHECK(pkv_seq_append(c, &a, &x, 1, &ops) == PKV_OK);
    CHECK(ops.n == 1 && ops.ops[0].n_rows == 2 && a.table[1] != tree_blk);
    CHECK(pkv_block_tokens(c, tree_blk)[2] == 7); /* cached block intact */
    CHECK(pkv_n_cached(c) == 1);
    CHECK(pkv_seq_match(c, &b, t, 8) == 8 && b.table[1] == tree_blk);
    check_cache(c, both, 2);
    pkv_seq_release(c, &a);
    pkv_seq_release(c, &b);
    check_cache(c, both, 2);
    pkv_seq_free(&a);
    pkv_seq_free(&b);
    pkv_copy_list_free(&ops);
    pkv_destroy(c);
}

static void test_pkv_lru(void)
{
    pkv_cache *c = pkv_create(6, 2);
    pkv_copy_list ops = { 0 };
    pkv_seq s[3], n;
    int32_t tok[3][4] = { { 1, 2, 3, 4 }, { 5, 6, 7, 8 }, { 9, 10, 11, 12 } };
    CHECK(pkv_seq_init(&n, 4) == PKV_OK);
    for (int i = 0; i < 3; i++) {
        CHECK(pkv_seq_init(&s[i], 4) == PKV_OK);
        CHECK(pkv_seq_append(c, &s[i], tok[i], 4, &ops) == PKV_OK);
        CHECK(pkv_seq_commit(c, &s[i]) == PKV_OK);
    }
    for (int i = 0; i < 3; i++)
        pkv_seq_release(c, &s[i]); /* LRU: X2 X1 Y2 Y1 Z2 Z1 */
    CHECK(pkv_n_cached(c) == 6 && pkv_n_free(c) == 0);

    /* Touch Y: it becomes the most recent chain. */
    CHECK(pkv_seq_match(c, &s[1], tok[1], 4) == 4);
    pkv_seq_release(c, &s[1]);
    const pkv_seq *one[1] = { &n };
    check_cache(c, one, 1);

    int32_t z[4] = { 40, 41, 42, 43 };
    CHECK(pkv_seq_append(c, &n, z, 4, &ops) == PKV_OK); /* evicts X, leaf first */
    CHECK(pkv_get_stats(c)->evictions == 2);
    check_cache(c, one, 1);
    CHECK(pkv_seq_match(c, &s[0], tok[0], 4) == 0);
    CHECK(pkv_seq_match(c, &s[2], tok[2], 4) == 4); /* Z still cached */
    pkv_seq_release(c, &s[2]);                      /* Z now newer than Y */
    pkv_seq_release(c, &n);
    int32_t w[4] = { 50, 51, 52, 53 };
    CHECK(pkv_seq_append(c, &n, w, 4, &ops) == PKV_OK); /* takes the 2 free blocks */
    CHECK(pkv_get_stats(c)->evictions == 2);
    int32_t w2[2] = { 54, 55 };
    CHECK(pkv_seq_append(c, &n, w2, 2, &ops) == PKV_OK); /* evicts Y's leaf */
    CHECK(pkv_seq_match(c, &s[1], tok[1], 4) == 2);      /* Y's root block survives */
    pkv_seq_release(c, &s[1]);
    CHECK(pkv_seq_match(c, &s[2], tok[2], 4) == 4);
    pkv_seq_release(c, &s[2]);
    check_cache(c, one, 1);

    pkv_seq_release(c, &n);
    pkv_seq_free(&n);
    for (int i = 0; i < 3; i++)
        pkv_seq_free(&s[i]);
    pkv_copy_list_free(&ops);
    pkv_destroy(c);
}

static void test_pkv_nomem_atomic(void)
{
    pkv_cache *c = pkv_create(4, 4);
    pkv_copy_list ops = { 0 };
    pkv_seq a, b;
    CHECK(pkv_seq_init(&a, 8) == PKV_OK && pkv_seq_init(&b, 2) == PKV_OK);
    const pkv_seq *both[2] = { &a, &b };
    int32_t t[16] = { 0 };
    CHECK(pkv_seq_append(c, &a, t, 10, &ops) == PKV_OK);
    CHECK(pkv_seq_fork(c, &b, &a) == PKV_ERR_ARG); /* b's table is too small */
    CHECK(pkv_seq_append(c, &b, t, 4, &ops) == PKV_OK && pkv_n_free(c) == 0);
    /* a writes its own last block in place but needs 2 new ones: none left. */
    CHECK(pkv_seq_append(c, &a, t, 8, &ops) == PKV_ERR_NOMEM);
    CHECK(a.len == 10 && a.n_table == 3 && pkv_n_free(c) == 0 && ops.n == 0);
    CHECK(pkv_seq_append(c, &b, t, 5, &ops) == PKV_ERR_CAPACITY && b.len == 4);
    CHECK(pkv_seq_move(c, &a, 9, 4, &ops) == PKV_OK && ops.n == 1);
    CHECK(ops.ops[0].src_row == a.table[2] * 4 + 1 && ops.ops[0].dst_row == a.table[1] * 4);
    CHECK(pkv_seq_move(c, &a, 4, 9, &ops) == PKV_ERR_ARG);
    CHECK(pkv_block_tokens(c, a.table[1])[0] == t[9]);
    check_cache(c, both, 2);
    pkv_seq_release(c, &a);
    pkv_seq_release(c, &b);
    pkv_seq_free(&a);
    pkv_seq_free(&b);
    pkv_copy_list_free(&ops);
    pkv_destroy(c);
}

/* ---- driver around the engine ------------------------------------------- */

typedef enum { DRAFT_NONE = 0, DRAFT_FLAT, DRAFT_TREE } draft_mode;

typedef struct {
    cbe_engine *e;
    uint64_t *kv; /* n_blocks * block_size rows */
    int32_t n_rows;
    draft_mode mode;
    int32_t max_draft;
    int check_every_step;
    /* scratch */
    uint64_t *vals;
    cbe_result *res;
    int32_t *accept;
    int64_t kv_rows_checked;
} harness;

static void h_init(harness *h, const cbe_config *cfg, draft_mode mode)
{
    memset(h, 0, sizeof(*h));
    h->e = cbe_create(cfg);
    CHECK(h->e != NULL);
    h->n_rows = cfg->n_blocks * cfg->block_size;
    h->kv = calloc((size_t)h->n_rows, sizeof(*h->kv));
    h->vals = malloc((size_t)cfg->max_batch_tokens * sizeof(*h->vals));
    h->res = malloc((size_t)cfg->max_slots * sizeof(*h->res));
    h->accept = malloc((size_t)cfg->max_slots * (size_t)(cfg->max_draft + 1) * sizeof(*h->accept));
    CHECK(h->kv && h->vals && h->res && h->accept);
    h->mode = mode;
    h->max_draft = cfg->max_draft;
    h->check_every_step = 1;
}

static void h_free(harness *h)
{
    cbe_destroy(h->e);
    free(h->kv);
    free(h->vals);
    free(h->res);
    free(h->accept);
}

/* Every cached row of every running request must hold the reference value,
 * and the allocator's token metadata must match the request's tokens. */
static void h_check_kv(harness *h, const int32_t *ids, int32_t n_ids)
{
    const pkv_cache *c = cbe_cache(h->e);
    int32_t bs = pkv_block_size(c);
    for (int32_t i = 0; i < n_ids; i++) {
        int32_t id = ids[i];
        if (id < 0 || cbe_req_state(h->e, id) != CBE_RUNNING)
            continue;
        int32_t n_tok;
        const int32_t *t = cbe_req_tokens(h->e, id, &n_tok);
        const pkv_seq *s = cbe_req_kv_seq(h->e, id);
        int32_t n_kv = cbe_req_n_kv(h->e, id);
        CHECK(s && n_kv < n_tok && s->len >= n_kv); /* rows past n_kv: batch in flight */
        uint64_t v = SEED;
        for (int32_t p = 0; p < n_kv; p++) {
            v = kv_hash(v, t[p], p);
            int32_t row = cbe_kv_row(h->e, id, p);
            CHECK(row >= 0 && row < h->n_rows);
            CHECK(h->kv[row] == v);
            CHECK(pkv_block_tokens(c, s->table[p / bs])[p % bs] == t[p]);
        }
        h->kv_rows_checked += n_kv;
    }
    const char *why = NULL;
    int rc = cbe_check(h->e, &why);
    if (rc != PKV_OK)
        fprintf(stderr, "cbe_check: %s\n", why);
    CHECK(rc == PKV_OK);
}

/* Draft proposals for every decoding request: the true continuation with
 * mistakes, as a flat list or a small tree. */
static void h_draft(harness *h, const int32_t *ids, int32_t n_ids)
{
    if (h->mode == DRAFT_NONE)
        return;
    int32_t tok[64], par[64];
    CHECK(h->max_draft <= 64);
    for (int32_t i = 0; i < n_ids; i++) {
        int32_t id = ids[i];
        if (id < 0 || cbe_req_state(h->e, id) != CBE_RUNNING)
            continue;
        int32_t n_tok;
        const int32_t *t = cbe_req_tokens(h->e, id, &n_tok);
        if (n_tok - cbe_req_n_kv(h->e, id) != 1 || rnd() % 4 == 0)
            continue;
        uint64_t v = ref_chain(t, n_tok);
        int32_t n = 0;
        int32_t cur = -1; /* node on the true path so far */
        int32_t depth_pos = n_tok;
        int on_track = 1;
        while (n < h->max_draft) {
            int32_t truth = next_tok(v);
            int32_t kids = h->mode == DRAFT_TREE ? rnd_range(1, 3) : 1;
            if (kids > h->max_draft - n)
                kids = h->max_draft - n;
            int32_t hit = on_track && rnd() % 100 < 75 ? rnd_range(0, kids - 1) : -1;
            int32_t next_cur = n; /* follow the first child if no hit */
            for (int32_t k = 0; k < kids; k++) {
                int32_t x = k == hit ? truth : (int32_t)(rnd() % VOCAB);
                if (k != hit && x == truth)
                    x = (x + 1) % VOCAB;
                tok[n] = x;
                par[n] = cur;
                if (k == hit)
                    next_cur = n;
                n++;
            }
            if (hit < 0)
                on_track = 0;
            cur = next_cur;
            v = kv_hash(v, tok[cur], depth_pos++);
            if (tok[cur] == EOS)
                break;
        }
        CHECK(cbe_set_draft(h->e, id, tok, par, n) == CBE_OK);
    }
}

/* Execute the batch: copies, then the stub forward, then greedy sampling
 * and greedy tree acceptance. */
static void h_forward(harness *h, const cbe_batch *b)
{
    for (int32_t i = 0; i < b->n_copies; i++) {
        const pkv_copy *op = &b->copies[i];
        CHECK(op->src_row >= 0 && op->dst_row >= 0 && op->n_rows > 0);
        CHECK(op->src_row + op->n_rows <= h->n_rows && op->dst_row + op->n_rows <= h->n_rows);
        memmove(h->kv + op->dst_row, h->kv + op->src_row, (size_t)op->n_rows * sizeof(*h->kv));
    }
    for (int32_t i = 0; i < b->n_entries; i++) {
        const cbe_entry *en = &b->entries[i];
        const cbe_span *sp = &b->spans[en->span];
        uint64_t prev;
        if (en->parent >= 0) {
            CHECK(en->parent < i && b->entries[en->parent].span == en->span);
            prev = h->vals[en->parent];
        } else if (en->pos == 0) {
            prev = SEED;
        } else {
            CHECK(en->pos == sp->pos0);
            int32_t row = cbe_kv_row(h->e, sp->req, en->pos - 1);
            CHECK(row >= 0);
            prev = h->kv[row];
        }
        h->vals[i] = kv_hash(prev, en->token, en->pos);
        h->kv[en->kv_row] = h->vals[i];
    }
    int32_t *acc = h->accept;
    for (int32_t s = 0; s < b->n_spans; s++) {
        const cbe_span *sp = &b->spans[s];
        cbe_result *r = &h->res[s];
        memset(r, 0, sizeof(*r));
        int32_t last = sp->first + sp->n - 1;
        if (!b->entries[last].logits)
            continue;
        if (sp->kind != CBE_SPAN_VERIFY) {
            r->next_token = next_tok(h->vals[last]);
            continue;
        }
        int32_t cur = sp->first;
        r->accept = acc;
        for (;;) {
            int32_t want = next_tok(h->vals[cur]);
            int32_t child = -1;
            for (int32_t j = sp->first + 1; j <= last; j++) {
                if (b->entries[j].parent == cur && b->entries[j].token == want) {
                    child = j;
                    break;
                }
            }
            if (child < 0) {
                r->next_token = want;
                break;
            }
            acc[r->n_accept++] = child - sp->first - 1;
            cur = child;
        }
        acc += r->n_accept;
    }
}

/* One iteration; returns 0 when the engine had nothing to do. */
static int h_step(harness *h, const int32_t *ids, int32_t n_ids, void (*in_flight)(harness *))
{
    h_draft(h, ids, n_ids);
    cbe_batch b;
    CHECK(cbe_build(h->e, &b) == CBE_OK);
    /* Pending copies run even for an empty batch. */
    for (int32_t i = 0; i < b.n_copies; i++)
        memmove(h->kv + b.copies[i].dst_row, h->kv + b.copies[i].src_row,
                (size_t)b.copies[i].n_rows * sizeof(*h->kv));
    if (h->check_every_step)
        h_check_kv(h, ids, n_ids);
    if (b.n_spans == 0)
        return 0;
    cbe_batch nb = b;
    nb.n_copies = 0; /* already applied */
    h_forward(h, &nb);
    if (in_flight)
        in_flight(h);
    CHECK(cbe_complete(h->e, h->res, b.n_spans) == CBE_OK);
    return 1;
}

static int32_t gen_of(const cbe_engine *e, int32_t id, const int32_t **out)
{
    int32_t n;
    const int32_t *t = cbe_req_tokens(e, id, &n);
    int32_t np = cbe_req_n_prompt(e, id);
    *out = t + np;
    return n - np;
}

static void check_output(const cbe_engine *e, int32_t id, int32_t max_new)
{
    int32_t n_tok, ref[1024];
    const int32_t *t = cbe_req_tokens(e, id, &n_tok);
    int32_t np = cbe_req_n_prompt(e, id);
    CHECK(max_new <= 1024);
    int32_t n_ref = ref_generate(t, np, max_new, ref);
    const int32_t *g;
    int32_t n_gen = gen_of(e, id, &g);
    cbe_state st = cbe_req_state(e, id);
    if (st == CBE_FINISHED)
        CHECK(n_gen == n_ref);
    else
        CHECK(st == CBE_CANCELLED && n_gen <= n_ref);
    CHECK(memcmp(g, ref, (size_t)n_gen * sizeof(*g)) == 0);
}

/* ---- engine unit tests --------------------------------------------------- */

static cbe_config small_cfg(void)
{
    cbe_config c = { 0 };
    c.n_blocks = 64;
    c.block_size = 4;
    c.max_slots = 4;
    c.max_batch_tokens = 32;
    c.prefill_chunk = 8;
    c.max_ctx = 128;
    c.max_draft = 4;
    c.eos_token = EOS;
    return c;
}

static void run_until_idle(harness *h, const int32_t *ids, int32_t n)
{
    int guard = 0;
    while (h_step(h, ids, n, NULL))
        CHECK(++guard < 100000);
}

static void test_engine_prefix_reuse(void)
{
    cbe_config cfg = small_cfg();
    harness h;
    h_init(&h, &cfg, DRAFT_NONE);
    int32_t p[24];
    for (int i = 0; i < 24; i++)
        p[i] = (i * 37) % VOCAB;
    /* First request: 24-token prompt, cold. */
    int32_t ids[3];
    ids[0] = cbe_submit(h.e, p, 24, 6);
    CHECK(ids[0] >= 0);
    run_until_idle(&h, ids, 1);
    check_output(h.e, ids[0], 6);
    CHECK(cbe_get_stats(h.e)->cached_prompt_tokens == 0);
    /* Same prompt again: every block is cached, but one token must still be
     * fed, so the hit is capped at 23 and the last block is copied on write. */
    ids[1] = cbe_submit(h.e, p, 24, 6);
    run_until_idle(&h, ids + 1, 1);
    check_output(h.e, ids[1], 6);
    CHECK(cbe_get_stats(h.e)->cached_prompt_tokens == 23);
    CHECK(pkv_get_stats(cbe_cache(h.e))->cow_copies >= 1);
    /* A follow-up turn: prompt + answer + more reuses prompt and answer. */
    int32_t n_tok;
    const int32_t *t = cbe_req_tokens(h.e, ids[0], &n_tok);
    int32_t q[40];
    memcpy(q, t, (size_t)n_tok * sizeof(*q));
    for (int i = n_tok; i < n_tok + 5; i++)
        q[i] = (i * 11) % VOCAB;
    int64_t before = cbe_get_stats(h.e)->cached_prompt_tokens;
    ids[2] = cbe_submit(h.e, q, n_tok + 5, 6);
    run_until_idle(&h, ids + 2, 1);
    check_output(h.e, ids[2], 6);
    CHECK(cbe_get_stats(h.e)->cached_prompt_tokens - before == (n_tok / 4) * 4);
    h_check_kv(&h, ids, 0);
    h_free(&h);
}

static int32_t g_cancel_id = -1;
static void cancel_in_flight(harness *h)
{
    if (g_cancel_id >= 0) {
        CHECK(cbe_cancel(h->e, g_cancel_id) == CBE_OK);
        CHECK(cbe_req_state(h->e, g_cancel_id) == CBE_RUNNING); /* deferred */
        g_cancel_id = -1;
    }
}

static void test_engine_cancel_and_errors(void)
{
    cbe_config cfg = small_cfg();
    harness h;
    h_init(&h, &cfg, DRAFT_NONE);
    int32_t p[10] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    CHECK(cbe_submit(h.e, p, 0, 4) == CBE_ERR_ARG);
    CHECK(cbe_submit(h.e, p, 10, 200) == CBE_ERR_ARG); /* over max_ctx */
    int32_t ids[6];
    for (int i = 0; i < 6; i++)
        ids[i] = cbe_submit(h.e, p, 10, 20);
    /* Cancel while waiting. */
    CHECK(cbe_cancel(h.e, ids[5]) == CBE_OK && cbe_req_state(h.e, ids[5]) == CBE_CANCELLED);
    CHECK(cbe_cancel(h.e, ids[5]) == CBE_ERR_STATE);
    CHECK(h_step(&h, ids, 6, NULL));
    CHECK(cbe_n_running(h.e) == 4 && cbe_n_waiting(h.e) == 1);
    /* Cancel while running, outside a batch. */
    CHECK(cbe_cancel(h.e, ids[0]) == CBE_OK && cbe_req_state(h.e, ids[0]) == CBE_CANCELLED);
    /* Cancel while in flight: takes effect in cbe_complete(). */
    g_cancel_id = ids[1];
    CHECK(h_step(&h, ids, 6, cancel_in_flight));
    CHECK(cbe_req_state(h.e, ids[1]) == CBE_CANCELLED);
    CHECK(cbe_release(h.e, ids[2]) == CBE_ERR_STATE);

    /* A result with a broken accept path is rejected and changes nothing.
     * Drive until ids[2] decodes, then offer a 2-node draft tree. */
    int32_t tok[2] = { 3, 4 }, par[2] = { -1, -1 };
    for (int guard = 0; cbe_req_state(h.e, ids[2]) == CBE_RUNNING; guard++) {
        int32_t n_tok;
        cbe_req_tokens(h.e, ids[2], &n_tok);
        if (n_tok - cbe_req_n_kv(h.e, ids[2]) == 1)
            break;
        CHECK(h_step(&h, ids, 6, NULL) && guard < 1000);
    }
    CHECK(cbe_req_state(h.e, ids[2]) == CBE_RUNNING);
    CHECK(cbe_set_draft(h.e, ids[2], tok, par, 2) == CBE_OK);
    int32_t badpar[1] = { 3 };
    CHECK(cbe_set_draft(h.e, ids[3], tok, badpar, 1) == CBE_ERR_ARG);
    cbe_batch b;
    CHECK(cbe_build(h.e, &b) == CBE_OK && b.n_spans > 0);
    CHECK(cbe_build(h.e, &b) == CBE_ERR_STATE);
    for (int32_t i = 0; i < b.n_copies; i++)
        memmove(h.kv + b.copies[i].dst_row, h.kv + b.copies[i].src_row,
                (size_t)b.copies[i].n_rows * sizeof(*h.kv));
    cbe_batch nb = b;
    nb.n_copies = 0;
    h_forward(&h, &nb);
    int32_t vs = -1;
    for (int32_t s = 0; s < b.n_spans; s++)
        if (b.spans[s].kind == CBE_SPAN_VERIFY)
            vs = s;
    CHECK(vs >= 0 && b.spans[vs].n_draft == 2);
    cbe_result saved = h.res[vs];
    int32_t bad[2] = { 0, 1 }; /* node 1 is a sibling of node 0, not a child */
    h.res[vs].n_accept = 2;
    h.res[vs].accept = bad;
    CHECK(cbe_complete(h.e, h.res, b.n_spans) == CBE_ERR_RESULT);
    CHECK(cbe_complete(h.e, h.res, b.n_spans - 1) == CBE_ERR_ARG);
    h.res[vs] = saved;
    CHECK(cbe_complete(h.e, h.res, b.n_spans) == CBE_OK);
    CHECK(cbe_complete(h.e, h.res, b.n_spans) == CBE_ERR_STATE);

    run_until_idle(&h, ids, 6);
    for (int i = 2; i < 5; i++)
        check_output(h.e, ids[i], 20);
    for (int i = 0; i < 6; i++)
        CHECK(cbe_release(h.e, ids[i]) == CBE_OK);
    CHECK(cbe_req_state(h.e, ids[0]) == CBE_FAILED && cbe_req_tokens(h.e, ids[0], NULL) == NULL);
    h_check_kv(&h, ids, 0);
    h_free(&h);
}

static void test_engine_cannot_fit(void)
{
    cbe_config cfg = small_cfg();
    cfg.n_blocks = 4; /* 16 tokens */
    cfg.eos_token = -1;
    harness h;
    h_init(&h, &cfg, DRAFT_NONE);
    int32_t p[20];
    for (int i = 0; i < 20; i++)
        p[i] = i;
    int32_t ids[2];
    ids[0] = cbe_submit(h.e, p, 20, 10); /* needs 29 rows */
    ids[1] = cbe_submit(h.e, p, 6, 4);   /* fits */
    run_until_idle(&h, ids, 2);
    CHECK(cbe_req_state(h.e, ids[0]) == CBE_FAILED);
    CHECK(cbe_req_state(h.e, ids[1]) == CBE_FINISHED);
    check_output(h.e, ids[1], 4);
    CHECK(cbe_get_stats(h.e)->failures == 1);
    h_check_kv(&h, ids, 0);
    h_free(&h);
}

/* ---- workload shared by the parity and stress runs ----------------------- */

#define N_SYS 4

typedef struct {
    int32_t *sys[N_SYS];
    int32_t sys_len[N_SYS];
} prompts;

static void make_prompts(prompts *pr)
{
    static const int32_t lens[N_SYS] = { 37, 64, 90, 123 };
    for (int i = 0; i < N_SYS; i++) {
        pr->sys_len[i] = lens[i];
        pr->sys[i] = malloc((size_t)lens[i] * sizeof(int32_t));
        CHECK(pr->sys[i]);
        for (int j = 0; j < lens[i]; j++)
            pr->sys[i][j] = (int32_t)(rnd() % VOCAB);
    }
}

static void free_prompts(prompts *pr)
{
    for (int i = 0; i < N_SYS; i++)
        free(pr->sys[i]);
}

/* ---- speculative parity -------------------------------------------------- */

#define PAR_N 48

static void parity_run(draft_mode mode, const prompts *pr, int32_t out[PAR_N][256],
                       int32_t n_out[PAR_N], cbe_stats *st)
{
    cbe_config cfg = { 0 };
    cfg.n_blocks = 256;
    cfg.block_size = 16;
    cfg.max_slots = 16;
    cfg.max_batch_tokens = 128;
    cfg.prefill_chunk = 32;
    cfg.max_ctx = 512;
    cfg.max_draft = 8;
    cfg.eos_token = EOS;
    harness h;
    h_init(&h, &cfg, mode);
    rng_state = 777; /* same prompts in every mode; drafts use the stream too */
    int32_t ids[PAR_N];
    int32_t max_new[PAR_N];
    int32_t buf[256];
    for (int i = 0; i < PAR_N; i++) {
        int s = i % N_SYS;
        int32_t n = pr->sys_len[s];
        memcpy(buf, pr->sys[s], (size_t)n * sizeof(*buf));
        int32_t u = 3 + (i * 7) % 29;
        for (int j = 0; j < u; j++)
            buf[n++] = (i * 131 + j * 17) % VOCAB;
        max_new[i] = 16 + (i * 13) % 80;
        ids[i] = cbe_submit(h.e, buf, n, max_new[i]);
        CHECK(ids[i] >= 0);
    }
    run_until_idle(&h, ids, PAR_N);
    for (int i = 0; i < PAR_N; i++) {
        CHECK(cbe_req_state(h.e, ids[i]) == CBE_FINISHED);
        check_output(h.e, ids[i], max_new[i]);
        const int32_t *g;
        n_out[i] = gen_of(h.e, ids[i], &g);
        memcpy(out[i], g, (size_t)n_out[i] * sizeof(*g));
    }
    h_check_kv(&h, ids, 0);
    CHECK(pkv_n_available(cbe_cache(h.e)) == cfg.n_blocks);
    *st = *cbe_get_stats(h.e);
    h_free(&h);
}

static void test_spec_parity(const prompts *pr)
{
    static int32_t out[3][PAR_N][256];
    int32_t n_out[3][PAR_N];
    cbe_stats st[3];
    static const char *name[3] = { "none", "flat", "tree" };
    for (int m = 0; m < 3; m++)
        parity_run((draft_mode)m, pr, out[m], n_out[m], &st[m]);
    for (int m = 1; m < 3; m++) {
        for (int i = 0; i < PAR_N; i++) {
            CHECK(n_out[m][i] == n_out[0][i]);
            CHECK(memcmp(out[m][i], out[0][i], (size_t)n_out[0][i] * sizeof(int32_t)) == 0);
        }
        CHECK(st[m].draft_accepted > 0);
        CHECK(st[m].decode_steps < st[0].decode_steps);
    }
    for (int m = 0; m < 3; m++)
        printf("  parity %-4s: %" PRId64 " batches, %" PRId64 " decode steps, %" PRId64
               " drafted, %" PRId64 " accepted\n",
               name[m], st[m].batches, st[m].decode_steps, st[m].draft_nodes,
               st[m].draft_accepted);
}

/* ---- 64-client stress ---------------------------------------------------- */

#define N_CLIENTS 64
#define N_TURNS 3
#define CTX_CAP 640

typedef struct {
    int32_t turn;
    int32_t req;      /* -1 when idle */
    int32_t arrival;  /* step of the next submit */
    int32_t max_new;
    int32_t cancel_after; /* generated tokens, -1 for none */
    int cancel_in_flight;
    int32_t hist[CTX_CAP];
    int32_t n_hist;
} client;

static client g_cl[N_CLIENTS];
static int32_t g_ids[N_CLIENTS];

static void stress_cancel_in_flight(harness *h)
{
    for (int c = 0; c < N_CLIENTS; c++) {
        client *cl = &g_cl[c];
        if (cl->req < 0 || cl->cancel_after < 0 || !cl->cancel_in_flight)
            continue;
        const int32_t *g;
        if (gen_of(h->e, cl->req, &g) >= cl->cancel_after &&
            cbe_req_state(h->e, cl->req) == CBE_RUNNING) {
            CHECK(cbe_cancel(h->e, cl->req) == CBE_OK);
            cl->cancel_after = -1;
        }
    }
}

typedef struct {
    int64_t submitted, finished, cancelled, steps, rows_checked, tokens;
    cbe_stats es;
    pkv_stats ks;
} stress_result;

static void stress_run(uint64_t seed, draft_mode mode, const prompts *pr, stress_result *out)
{
    cbe_config cfg = { 0 };
    cfg.n_blocks = 128; /* 2048 rows for a demand of ~64 x 350 */
    cfg.block_size = 16;
    cfg.max_slots = 24;
    cfg.max_batch_tokens = 192;
    cfg.prefill_chunk = 48;
    cfg.max_ctx = CTX_CAP + 128;
    cfg.max_draft = 8;
    cfg.eos_token = EOS;
    harness h;
    h_init(&h, &cfg, mode);
    rng_state = seed;
    memset(out, 0, sizeof(*out));
    for (int c = 0; c < N_CLIENTS; c++) {
        g_cl[c].turn = 0;
        g_cl[c].req = -1;
        g_cl[c].arrival = rnd_range(0, 40);
        int s = c % N_SYS;
        memcpy(g_cl[c].hist, pr->sys[s], (size_t)pr->sys_len[s] * sizeof(int32_t));
        g_cl[c].n_hist = pr->sys_len[s];
    }
    int32_t step = 0;
    for (;;) {
        int active = 0;
        for (int c = 0; c < N_CLIENTS; c++) {
            client *cl = &g_cl[c];
            g_ids[c] = cl->req;
            if (cl->turn >= N_TURNS)
                continue;
            active = 1;
            if (cl->req >= 0 || step < cl->arrival)
                continue;
            /* New turn: history + a user message, or (1 in 5) a retry of
             * the history cut to a block boundary, which is then cached
             * in full and exercises the one-token cap plus copy-on-write. */
            cl->max_new = rnd_range(16, 128);
            if (cl->turn > 0 && rnd() % 5 == 0) {
                cl->n_hist -= cl->n_hist % cfg.block_size;
            } else {
                int32_t u = rnd_range(3, 40);
                if (cl->n_hist + u > CTX_CAP)
                    u = CTX_CAP - cl->n_hist;
                for (int j = 0; j < u; j++)
                    cl->hist[cl->n_hist++] = (int32_t)(rnd() % VOCAB);
            }
            int r = (int)(rnd() % 100);
            cl->cancel_after = r < 12 ? rnd_range(0, cl->max_new) : -1;
            cl->cancel_in_flight = r < 6;
            cl->req = cbe_submit(h.e, cl->hist, cl->n_hist, cl->max_new);
            CHECK(cl->req >= 0);
            g_ids[c] = cl->req;
            out->submitted++;
        }
        if (!active)
            break;
        /* Cancels outside a batch (also hits waiting requests). */
        for (int c = 0; c < N_CLIENTS; c++) {
            client *cl = &g_cl[c];
            if (cl->req < 0 || cl->cancel_after < 0 || cl->cancel_in_flight)
                continue;
            const int32_t *g;
            if (gen_of(h.e, cl->req, &g) >= cl->cancel_after) {
                CHECK(cbe_cancel(h.e, cl->req) == CBE_OK);
                cl->cancel_after = -1;
            }
        }
        h_step(&h, g_ids, N_CLIENTS, stress_cancel_in_flight);
        step++;
        CHECK(step < 200000);
        /* Harvest finished requests. */
        for (int c = 0; c < N_CLIENTS; c++) {
            client *cl = &g_cl[c];
            if (cl->req < 0)
                continue;
            cbe_state st = cbe_req_state(h.e, cl->req);
            if (st == CBE_WAITING || st == CBE_RUNNING)
                continue;
            CHECK(st != CBE_FAILED);
            check_output(h.e, cl->req, cl->max_new);
            const int32_t *g;
            int32_t n = gen_of(h.e, cl->req, &g);
            out->tokens += n;
            if (st == CBE_FINISHED)
                out->finished++;
            else
                out->cancelled++;
            /* The next turn continues from what the client received. */
            if (cl->n_hist + n > CTX_CAP)
                n = CTX_CAP - cl->n_hist;
            memcpy(cl->hist + cl->n_hist, g, (size_t)n * sizeof(*g));
            cl->n_hist += n;
            CHECK(cbe_release(h.e, cl->req) == CBE_OK);
            cl->req = -1;
            g_ids[c] = -1;
            cl->turn++;
            cl->arrival = step + rnd_range(0, 6);
            if (cl->n_hist >= CTX_CAP - 40)
                cl->turn = N_TURNS;
        }
    }
    CHECK(cbe_n_running(h.e) == 0 && cbe_n_waiting(h.e) == 0);
    CHECK(pkv_n_available(cbe_cache(h.e)) == cfg.n_blocks);
    h_check_kv(&h, g_ids, 0);
    out->steps = step;
    out->rows_checked = h.kv_rows_checked;
    out->es = *cbe_get_stats(h.e);
    out->ks = *pkv_get_stats(cbe_cache(h.e));
    h_free(&h);
}

static void test_stress(const prompts *pr)
{
    static const char *name[3] = { "none", "flat", "tree" };
    for (uint64_t seed = 1; seed <= 2; seed++) {
        for (int m = 0; m < 3; m++) {
            stress_result r;
            stress_run(seed * 1000003ULL, (draft_mode)m, pr, &r);
            CHECK(r.finished + r.cancelled == r.submitted && r.submitted > N_CLIENTS * 2);
            CHECK(r.es.preemptions > 0 && r.ks.evictions > 0);
            CHECK(r.es.cached_prompt_tokens > 0 && r.ks.dedups + r.ks.cow_copies > 0);
            CHECK(r.cancelled > 0);
            if (m)
                CHECK(r.es.draft_accepted > 0);
            printf("  stress seed %" PRIu64 " %-4s: %" PRId64 " steps, %" PRId64
                   " finished, %" PRId64 " cancelled, %" PRId64 " tokens out, %" PRId64
                   " preemptions, %" PRId64 " evictions, %" PRId64 " cached prompt tokens, %" PRId64
                   " COW, %" PRId64 " dedups, %" PRId64 "/%" PRId64 " drafts accepted, %" PRId64
                   " KV rows verified\n",
                   seed, name[m], r.steps, r.finished, r.cancelled, r.tokens,
                   r.es.preemptions, r.ks.evictions, r.es.cached_prompt_tokens,
                   r.ks.cow_copies, r.ks.dedups, r.es.draft_accepted, r.es.draft_nodes,
                   r.rows_checked);
        }
    }
}

int main(void)
{
    test_pkv_basic();
    test_pkv_dedup();
    test_pkv_fork_cow();
    test_pkv_truncate_into_tree();
    test_pkv_lru();
    test_pkv_nomem_atomic();
    printf("prefix_kv_cache unit tests: ok\n");

    test_engine_prefix_reuse();
    test_engine_cancel_and_errors();
    test_engine_cannot_fit();
    printf("cont_batch_engine unit tests: ok\n");

    prompts pr;
    rng_state = 12345;
    make_prompts(&pr);
    test_spec_parity(&pr);
    printf("speculative parity (none / flat / tree): ok\n");
    test_stress(&pr);
    printf("64-client stress: ok\n");
    free_prompts(&pr);
    printf("test_cont_batch: all passed\n");
    return 0;
}
