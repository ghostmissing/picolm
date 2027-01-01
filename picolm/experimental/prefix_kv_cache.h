#ifndef PICOLM_PREFIX_KV_CACHE_H
#define PICOLM_PREFIX_KV_CACHE_H
/* Paged KV block allocator with prefix sharing (experimental, standalone).
 *
 * The cache manages METADATA only. The KV rows themselves live in a buffer
 * the caller owns, n_blocks * block_size rows long; row r of that buffer
 * belongs to block r / block_size. This module decides which rows a
 * sequence uses and tells the caller which rows to copy; it never touches
 * KV data.
 *
 * Model
 * -----
 * - The pool holds n_blocks fixed-size blocks of block_size token slots.
 *   Every block has a reference count: the number of sequence block tables
 *   that hold it.
 * - A sequence (pkv_seq) is a block table plus a length. Position p of the
 *   sequence lives in row table[p / bs] * bs + p % bs.
 * - Full blocks whose contents are final are COMMITTED into a prefix tree.
 *   A tree node is one block; its key is (parent block, the block's
 *   block_size token ids), so a path from the root spells a token prefix
 *   whose length is a multiple of block_size. A new sequence whose tokens
 *   start with such a prefix attaches to those blocks instead of computing
 *   them (pkv_seq_match). Committing a block whose twin is already in the
 *   tree drops the private copy and shares the twin.
 * - Tree blocks are immutable. A sequence may write into a block only if it
 *   holds the only reference and the block is not in the tree; otherwise the
 *   first write copies the valid part into a fresh block (copy-on-write) and
 *   the copy is reported as a pkv_copy for the caller to execute.
 * - A tree block whose count drops to zero stays cached on an LRU list and
 *   is evicted (oldest first) only when the free list is empty. A holder of
 *   a block always holds its whole tree path, so the LRU head is always a
 *   leaf: eviction never orphans a subtree. Non-tree blocks go straight back
 *   to the free list.
 *
 * Copy ops must be executed in the order they were emitted, and before any
 * forward pass that reads or writes the rows involved.
 *
 * Not thread-safe: one owner drives a cache. */
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    PKV_OK = 0,
    PKV_ERR_NOMEM = -1,    /* not enough free + evictable blocks */
    PKV_ERR_CAPACITY = -2, /* sequence block table is full */
    PKV_ERR_ARG = -3,      /* invalid argument */
    PKV_ERR_ALLOC = -4,    /* host malloc failed */
    PKV_ERR_CORRUPT = -5   /* pkv_check found an inconsistency */
};

/* Copy n_rows KV rows from src_row.. to dst_row.. (ranges never overlap). */
typedef struct {
    int32_t src_row;
    int32_t dst_row;
    int32_t n_rows;
} pkv_copy;

/* Growable list of copy ops, owned by the caller. Zero-init is valid. */
typedef struct {
    pkv_copy *ops;
    int32_t n;
    int32_t cap;
} pkv_copy_list;

typedef struct {
    int32_t *table;      /* block ids, n_table used, cap allocated */
    int32_t n_table;
    int32_t cap;
    int32_t len;         /* tokens whose KV rows the sequence owns */
    int32_t n_committed; /* leading table entries known to be tree blocks */
} pkv_seq;

typedef struct {
    int64_t match_calls;
    int64_t match_tokens;   /* tokens attached from the tree */
    int64_t commits;        /* blocks inserted into the tree */
    int64_t dedups;         /* committed blocks replaced by an existing twin */
    int64_t cow_copies;     /* copy-on-write block copies */
    int64_t evictions;      /* LRU tree blocks reclaimed */
} pkv_stats;

typedef struct pkv_cache pkv_cache;

pkv_cache *pkv_create(int32_t n_blocks, int32_t block_size);
void pkv_destroy(pkv_cache *c);

int32_t pkv_block_size(const pkv_cache *c);
int32_t pkv_n_blocks(const pkv_cache *c);
int32_t pkv_n_free(const pkv_cache *c);      /* on the free list */
int32_t pkv_n_cached(const pkv_cache *c);    /* unreferenced tree blocks (LRU) */
int32_t pkv_n_available(const pkv_cache *c); /* free + cached */
const pkv_stats *pkv_get_stats(const pkv_cache *c);
/* Token ids stored in a block (block_size entries; only the valid prefix of
 * a partial block is meaningful). */
const int32_t *pkv_block_tokens(const pkv_cache *c, int32_t block);
int32_t pkv_block_refcount(const pkv_cache *c, int32_t block);

/* Sequences. max_blocks bounds the block table. */
int pkv_seq_init(pkv_seq *s, int32_t max_blocks);
void pkv_seq_free(pkv_seq *s); /* table memory only: release first */

static inline int32_t pkv_seq_row(const pkv_cache *c, const pkv_seq *s, int32_t pos)
{
    int32_t bs = pkv_block_size(c);
    return s->table[pos / bs] * bs + pos % bs;
}

/* Attach the longest committed prefix of tokens[0..n) to the empty sequence
 * s. Returns the matched token count (a multiple of block_size). */
int32_t pkv_seq_match(pkv_cache *c, pkv_seq *s, const int32_t *tokens, int32_t n);

/* Reserve rows for n more tokens and record their ids. Copy-on-write ops go
 * to ops. All or nothing: on PKV_ERR_NOMEM / PKV_ERR_CAPACITY the sequence
 * and the pool are unchanged. */
int pkv_seq_append(pkv_cache *c, pkv_seq *s, const int32_t *tokens, int32_t n,
                   pkv_copy_list *ops);

/* Move the token at src_pos to dst_pos (dst_pos < src_pos < len, both in
 * blocks the sequence may write). Emits a one-row copy op. Used to compact
 * an accepted speculative path. */
int pkv_seq_move(pkv_cache *c, pkv_seq *s, int32_t src_pos, int32_t dst_pos,
                 pkv_copy_list *ops);

/* Drop positions >= new_len, releasing blocks no longer used. */
int pkv_seq_truncate(pkv_cache *c, pkv_seq *s, int32_t new_len);

/* Commit every full block of s into the prefix tree (or share its twin). */
int pkv_seq_commit(pkv_cache *c, pkv_seq *s);

/* Make empty dst share all of src's blocks (copy-on-write on next write). */
int pkv_seq_fork(pkv_cache *c, pkv_seq *dst, const pkv_seq *src);

/* Release all of s's blocks (s stays initialised and empty). */
void pkv_seq_release(pkv_cache *c, pkv_seq *s);

/* Full consistency audit: every block is on exactly one of free list, LRU
 * list or in use; reference counts equal the number of table slots holding
 * each block across seqs[0..n_seqs) (which must be ALL live sequences);
 * tree links, child counts and the hash index agree; no LRU block comes
 * before one of its tree descendants. Returns PKV_OK or PKV_ERR_CORRUPT, with a short
 * reason in why (if non-NULL). O(n_blocks + total table size). */
int pkv_check(const pkv_cache *c, const pkv_seq *const *seqs, int32_t n_seqs,
              const char **why);

void pkv_copy_list_free(pkv_copy_list *l);

#ifdef __cplusplus
}
#endif
#endif
