/* Paged KV block allocator with prefix sharing. See prefix_kv_cache.h. */
#include "prefix_kv_cache.h"

#include <stdlib.h>
#include <string.h>

#define PKV_NONE (-1) /* no block / not in tree / end of list */
#define PKV_ROOT (-2) /* tree parent of a first-level block */

struct pkv_cache {
    int32_t n_blocks;
    int32_t bs;
    int32_t *tokens;     /* n_blocks * bs token ids */
    int32_t *ref;        /* reference count */
    int32_t *parent;     /* tree parent, PKV_ROOT, or PKV_NONE if not in tree */
    int32_t *n_children; /* tree children */
    uint64_t *key;       /* hash of (parent, tokens) while in tree */
    int32_t *hnext;      /* hash chain */
    int32_t *buckets;
    uint32_t bucket_mask;
    /* Free list and LRU list share the link arrays: a block is on at most one. */
    int32_t *prev;
    int32_t *next;
    int32_t free_head;
    int32_t n_free;
    int32_t lru_head; /* oldest: evicted first */
    int32_t lru_tail;
    int32_t n_lru;
    pkv_stats stats;
};

/* ---- small helpers ------------------------------------------------------ */

static uint64_t mix64(uint64_t x)
{
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

static uint64_t block_key(int32_t parent, const int32_t *tok, int32_t bs)
{
    uint64_t h = mix64((uint64_t)(uint32_t)parent + 0x9e3779b97f4a7c15ULL);
    for (int32_t i = 0; i < bs; i++)
        h = mix64(h ^ (uint32_t)tok[i]);
    return h;
}

static int32_t *blk_tok(const pkv_cache *c, int32_t b)
{
    return c->tokens + (size_t)b * (size_t)c->bs;
}

static int in_tree(const pkv_cache *c, int32_t b)
{
    return c->parent[b] != PKV_NONE;
}

static int writable(const pkv_cache *c, int32_t b)
{
    return c->ref[b] == 1 && !in_tree(c, b);
}

static int list_reserve(pkv_copy_list *l, int32_t extra)
{
    if (l->n + extra <= l->cap)
        return PKV_OK;
    int32_t cap = l->cap ? l->cap : 16;
    while (cap < l->n + extra)
        cap *= 2;
    pkv_copy *ops = realloc(l->ops, (size_t)cap * sizeof(*ops));
    if (!ops)
        return PKV_ERR_ALLOC;
    l->ops = ops;
    l->cap = cap;
    return PKV_OK;
}

void pkv_copy_list_free(pkv_copy_list *l)
{
    free(l->ops);
    l->ops = NULL;
    l->n = l->cap = 0;
}

/* ---- free list / LRU list ---------------------------------------------- */

static void free_push(pkv_cache *c, int32_t b)
{
    c->prev[b] = PKV_NONE;
    c->next[b] = c->free_head;
    c->free_head = b;
    c->n_free++;
}

static int32_t free_pop(pkv_cache *c)
{
    int32_t b = c->free_head;
    if (b != PKV_NONE) {
        c->free_head = c->next[b];
        c->next[b] = PKV_NONE;
        c->n_free--;
    }
    return b;
}

static void lru_push_tail(pkv_cache *c, int32_t b)
{
    c->prev[b] = c->lru_tail;
    c->next[b] = PKV_NONE;
    if (c->lru_tail != PKV_NONE)
        c->next[c->lru_tail] = b;
    else
        c->lru_head = b;
    c->lru_tail = b;
    c->n_lru++;
}

static void lru_unlink(pkv_cache *c, int32_t b)
{
    if (c->prev[b] != PKV_NONE)
        c->next[c->prev[b]] = c->next[b];
    else
        c->lru_head = c->next[b];
    if (c->next[b] != PKV_NONE)
        c->prev[c->next[b]] = c->prev[b];
    else
        c->lru_tail = c->prev[b];
    c->prev[b] = c->next[b] = PKV_NONE;
    c->n_lru--;
}

/* ---- prefix tree -------------------------------------------------------- */

static int32_t tree_find(const pkv_cache *c, int32_t parent, const int32_t *tok)
{
    uint64_t k = block_key(parent, tok, c->bs);
    for (int32_t b = c->buckets[k & c->bucket_mask]; b != PKV_NONE; b = c->hnext[b])
        if (c->key[b] == k && c->parent[b] == parent &&
            memcmp(blk_tok(c, b), tok, (size_t)c->bs * sizeof(*tok)) == 0)
            return b;
    return PKV_NONE;
}

static void tree_insert(pkv_cache *c, int32_t b, int32_t parent)
{
    uint64_t k = block_key(parent, blk_tok(c, b), c->bs);
    uint32_t h = (uint32_t)(k & c->bucket_mask);
    c->key[b] = k;
    c->parent[b] = parent;
    c->n_children[b] = 0;
    c->hnext[b] = c->buckets[h];
    c->buckets[h] = b;
    if (parent >= 0)
        c->n_children[parent]++;
    c->stats.commits++;
}

static void tree_remove(pkv_cache *c, int32_t b)
{
    int32_t *pp = &c->buckets[c->key[b] & c->bucket_mask];
    while (*pp != b)
        pp = &c->hnext[*pp];
    *pp = c->hnext[b];
    c->hnext[b] = PKV_NONE;
    if (c->parent[b] >= 0)
        c->n_children[c->parent[b]]--;
    c->parent[b] = PKV_NONE;
}

/* ---- reference counting ------------------------------------------------- */

static void ref_block(pkv_cache *c, int32_t b)
{
    if (c->ref[b] == 0 && in_tree(c, b))
        lru_unlink(c, b);
    c->ref[b]++;
}

static void unref_block(pkv_cache *c, int32_t b)
{
    if (--c->ref[b] > 0)
        return;
    if (in_tree(c, b))
        lru_push_tail(c, b);
    else
        free_push(c, b);
}

/* Caller has checked pkv_n_available() > 0. */
static int32_t alloc_block(pkv_cache *c)
{
    int32_t b = free_pop(c);
    if (b == PKV_NONE) {
        b = c->lru_head;
        /* The LRU head is a leaf (see header); evicting it orphans nothing. */
        lru_unlink(c, b);
        tree_remove(c, b);
        c->stats.evictions++;
    }
    c->ref[b] = 1;
    return b;
}

/* ---- cache lifetime ----------------------------------------------------- */

pkv_cache *pkv_create(int32_t n_blocks, int32_t block_size)
{
    if (n_blocks <= 0 || block_size <= 0 || n_blocks > INT32_MAX / block_size)
        return NULL;
    pkv_cache *c = calloc(1, sizeof(*c));
    if (!c)
        return NULL;
    uint32_t nb = 1;
    while (nb < (uint32_t)n_blocks)
        nb <<= 1;
    size_t n = (size_t)n_blocks;
    c->n_blocks = n_blocks;
    c->bs = block_size;
    c->bucket_mask = nb - 1;
    c->tokens = calloc(n * (size_t)block_size, sizeof(*c->tokens));
    c->ref = calloc(n, sizeof(*c->ref));
    c->parent = malloc(n * sizeof(*c->parent));
    c->n_children = calloc(n, sizeof(*c->n_children));
    c->key = calloc(n, sizeof(*c->key));
    c->hnext = malloc(n * sizeof(*c->hnext));
    c->buckets = malloc((size_t)nb * sizeof(*c->buckets));
    c->prev = malloc(n * sizeof(*c->prev));
    c->next = malloc(n * sizeof(*c->next));
    if (!c->tokens || !c->ref || !c->parent || !c->n_children || !c->key ||
        !c->hnext || !c->buckets || !c->prev || !c->next) {
        pkv_destroy(c);
        return NULL;
    }
    for (uint32_t i = 0; i < nb; i++)
        c->buckets[i] = PKV_NONE;
    c->free_head = c->lru_head = c->lru_tail = PKV_NONE;
    /* Push in reverse so block 0 is handed out first (reproducible runs). */
    for (int32_t b = n_blocks - 1; b >= 0; b--) {
        c->parent[b] = PKV_NONE;
        c->hnext[b] = PKV_NONE;
        free_push(c, b);
    }
    return c;
}

void pkv_destroy(pkv_cache *c)
{
    if (!c)
        return;
    free(c->tokens);
    free(c->ref);
    free(c->parent);
    free(c->n_children);
    free(c->key);
    free(c->hnext);
    free(c->buckets);
    free(c->prev);
    free(c->next);
    free(c);
}

int32_t pkv_block_size(const pkv_cache *c) { return c->bs; }
int32_t pkv_n_blocks(const pkv_cache *c) { return c->n_blocks; }
int32_t pkv_n_free(const pkv_cache *c) { return c->n_free; }
int32_t pkv_n_cached(const pkv_cache *c) { return c->n_lru; }
int32_t pkv_n_available(const pkv_cache *c) { return c->n_free + c->n_lru; }
const pkv_stats *pkv_get_stats(const pkv_cache *c) { return &c->stats; }
const int32_t *pkv_block_tokens(const pkv_cache *c, int32_t b) { return blk_tok(c, b); }
int32_t pkv_block_refcount(const pkv_cache *c, int32_t b) { return c->ref[b]; }

/* ---- sequences ---------------------------------------------------------- */

int pkv_seq_init(pkv_seq *s, int32_t max_blocks)
{
    memset(s, 0, sizeof(*s));
    if (max_blocks <= 0)
        return PKV_ERR_ARG;
    s->table = malloc((size_t)max_blocks * sizeof(*s->table));
    if (!s->table)
        return PKV_ERR_ALLOC;
    s->cap = max_blocks;
    return PKV_OK;
}

void pkv_seq_free(pkv_seq *s)
{
    free(s->table);
    memset(s, 0, sizeof(*s));
}

int32_t pkv_seq_match(pkv_cache *c, pkv_seq *s, const int32_t *tokens, int32_t n)
{
    if (s->n_table != 0 || s->len != 0 || n < 0)
        return 0;
    int32_t parent = PKV_ROOT;
    int32_t i = 0;
    c->stats.match_calls++;
    while ((i + 1) * c->bs <= n && i < s->cap) {
        int32_t b = tree_find(c, parent, tokens + (size_t)i * (size_t)c->bs);
        if (b == PKV_NONE)
            break;
        ref_block(c, b);
        s->table[i++] = b;
        parent = b;
    }
    /* Matched blocks left the LRU in ref_block() and re-enter it at the
     * tail (most recent) when released. */
    s->n_table = s->n_committed = i;
    s->len = i * c->bs;
    c->stats.match_tokens += s->len;
    return s->len;
}

int pkv_seq_append(pkv_cache *c, pkv_seq *s, const int32_t *tokens, int32_t n,
                   pkv_copy_list *ops)
{
    if (n < 0 || (n > 0 && !tokens))
        return PKV_ERR_ARG;
    if (n == 0)
        return PKV_OK;
    int32_t bs = c->bs;
    if (s->len > INT32_MAX - n)
        return PKV_ERR_CAPACITY;
    int32_t new_len = s->len + n;
    int32_t off = s->len % bs;
    int32_t want = (int32_t)(((int64_t)new_len + bs - 1) / bs);
    if (want > s->cap)
        return PKV_ERR_CAPACITY;
    int cow = off != 0 && !writable(c, s->table[s->n_table - 1]);
    int32_t need = (want - s->n_table) + cow;
    if (need > pkv_n_available(c))
        return PKV_ERR_NOMEM;
    /* Reserve the op slot first so a failed realloc leaves everything as is. */
    if (cow && list_reserve(ops, 1) != PKV_OK)
        return PKV_ERR_ALLOC;
    if (cow) {
        int32_t old = s->table[s->n_table - 1];
        int32_t nb = alloc_block(c);
        memcpy(blk_tok(c, nb), blk_tok(c, old), (size_t)off * sizeof(*tokens));
        ops->ops[ops->n++] = (pkv_copy){ old * bs, nb * bs, off };
        s->table[s->n_table - 1] = nb;
        unref_block(c, old);
        c->stats.cow_copies++;
    }
    while (s->n_table < want)
        s->table[s->n_table++] = alloc_block(c);
    for (int32_t i = 0; i < n; i++) {
        int32_t p = s->len + i;
        blk_tok(c, s->table[p / bs])[p % bs] = tokens[i];
    }
    s->len = new_len;
    return PKV_OK;
}

int pkv_seq_move(pkv_cache *c, pkv_seq *s, int32_t src_pos, int32_t dst_pos,
                 pkv_copy_list *ops)
{
    int32_t bs = c->bs;
    if (dst_pos < 0 || dst_pos >= src_pos || src_pos >= s->len)
        return PKV_ERR_ARG;
    int32_t db = s->table[dst_pos / bs];
    int32_t sb = s->table[src_pos / bs];
    if (!writable(c, db))
        return PKV_ERR_ARG;
    int rc = list_reserve(ops, 1);
    if (rc != PKV_OK)
        return rc;
    ops->ops[ops->n++] = (pkv_copy){ sb * bs + src_pos % bs, db * bs + dst_pos % bs, 1 };
    blk_tok(c, db)[dst_pos % bs] = blk_tok(c, sb)[src_pos % bs];
    return PKV_OK;
}

int pkv_seq_truncate(pkv_cache *c, pkv_seq *s, int32_t new_len)
{
    if (new_len < 0 || new_len > s->len)
        return PKV_ERR_ARG;
    int32_t keep = (new_len + c->bs - 1) / c->bs;
    /* Release from the tail: children reach the LRU before their parents. */
    while (s->n_table > keep)
        unref_block(c, s->table[--s->n_table]);
    s->len = new_len;
    if (s->n_committed > new_len / c->bs)
        s->n_committed = new_len / c->bs;
    return PKV_OK;
}

int pkv_seq_commit(pkv_cache *c, pkv_seq *s)
{
    int32_t full = s->len / c->bs;
    for (int32_t i = s->n_committed; i < full; i++) {
        int32_t b = s->table[i];
        int32_t parent = i ? s->table[i - 1] : PKV_ROOT;
        if (in_tree(c, b)) {
            if (c->parent[b] != parent)
                return PKV_ERR_CORRUPT;
            continue;
        }
        int32_t twin = tree_find(c, parent, blk_tok(c, b));
        if (twin != PKV_NONE) {
            ref_block(c, twin);
            s->table[i] = twin;
            unref_block(c, b);
            c->stats.dedups++;
        } else {
            tree_insert(c, b, parent);
        }
    }
    if (s->n_committed < full)
        s->n_committed = full;
    return PKV_OK;
}

int pkv_seq_fork(pkv_cache *c, pkv_seq *dst, const pkv_seq *src)
{
    if (dst->n_table != 0 || dst->len != 0 || dst->cap < src->n_table)
        return PKV_ERR_ARG;
    for (int32_t i = 0; i < src->n_table; i++) {
        dst->table[i] = src->table[i];
        ref_block(c, src->table[i]);
    }
    dst->n_table = src->n_table;
    dst->len = src->len;
    dst->n_committed = src->n_committed;
    return PKV_OK;
}

void pkv_seq_release(pkv_cache *c, pkv_seq *s)
{
    pkv_seq_truncate(c, s, 0);
}

/* ---- audit --------------------------------------------------------------- */

#define FAIL(msg)              \
    do {                       \
        if (why)               \
            *why = (msg);      \
        rc = PKV_ERR_CORRUPT;  \
        goto out;              \
    } while (0)

int pkv_check(const pkv_cache *c, const pkv_seq *const *seqs, int32_t n_seqs,
              const char **why)
{
    int rc = PKV_OK;
    size_t n = (size_t)c->n_blocks;
    int32_t *cnt = calloc(n, sizeof(*cnt));
    int32_t *kids = calloc(n, sizeof(*kids));
    int32_t *lru_pos = malloc(n * sizeof(*lru_pos));
    uint8_t *where = calloc(n, 1); /* 1 free, 2 lru */
    if (!cnt || !kids || !lru_pos || !where) {
        if (why)
            *why = "out of host memory";
        rc = PKV_ERR_ALLOC;
        goto out;
    }
    if (why)
        *why = "ok";

    for (int32_t i = 0; i < n_seqs; i++) {
        const pkv_seq *s = seqs[i];
        int32_t want = (s->len + c->bs - 1) / c->bs;
        if (s->n_table != want || s->n_table > s->cap)
            FAIL("sequence table size does not match its length");
        if (s->n_committed > s->len / c->bs)
            FAIL("sequence commits past its full blocks");
        for (int32_t j = 0; j < s->n_table; j++) {
            int32_t b = s->table[j];
            if (b < 0 || b >= c->n_blocks)
                FAIL("block id out of range");
            cnt[b]++;
            if (j < s->n_committed) {
                if (!in_tree(c, b))
                    FAIL("committed block is not in the tree");
                if (c->parent[b] != (j ? s->table[j - 1] : PKV_ROOT))
                    FAIL("committed block has the wrong tree parent");
            }
        }
    }

    int32_t k = 0;
    for (int32_t b = c->free_head; b != PKV_NONE; b = c->next[b]) {
        if (where[b] || ++k > c->n_blocks)
            FAIL("free list loops");
        where[b] = 1;
    }
    if (k != c->n_free)
        FAIL("free count mismatch");
    k = 0;
    for (int32_t b = c->lru_head, p = PKV_NONE; b != PKV_NONE; p = b, b = c->next[b]) {
        if (where[b] || c->prev[b] != p)
            FAIL("LRU list broken");
        where[b] = 2;
        lru_pos[b] = k++;
    }
    if (k != c->n_lru)
        FAIL("LRU count mismatch");

    for (int32_t b = 0; b < c->n_blocks; b++) {
        if (c->ref[b] != cnt[b])
            FAIL("reference count differs from table holders");
        if (where[b] == 1 && (c->ref[b] != 0 || in_tree(c, b)))
            FAIL("free block is referenced or in the tree");
        if (where[b] == 2 && (c->ref[b] != 0 || !in_tree(c, b)))
            FAIL("LRU block is referenced or not in the tree");
        if (where[b] == 0 && c->ref[b] == 0)
            FAIL("unreferenced block leaked (on no list)");
        if (in_tree(c, b)) {
            int32_t p = c->parent[b];
            if (p != PKV_ROOT) {
                if (p < 0 || p >= c->n_blocks || !in_tree(c, p))
                    FAIL("tree parent is not a tree block");
                kids[p]++;
                if (c->ref[b] > 0 && c->ref[p] == 0)
                    FAIL("referenced block under an unreferenced parent");
                if (where[b] == 2 && where[p] == 2 && lru_pos[b] > lru_pos[p])
                    FAIL("LRU parent would be evicted before its child");
            }
            if (c->key[b] != block_key(p, blk_tok(c, b), c->bs) ||
                tree_find(c, p, blk_tok(c, b)) != b)
                FAIL("hash index does not find a tree block");
        }
    }
    for (int32_t b = 0; b < c->n_blocks; b++)
        if (in_tree(c, b) && kids[b] != c->n_children[b])
            FAIL("child count mismatch");
out:
    free(cnt);
    free(kids);
    free(lru_pos);
    free(where);
    return rc;
}
