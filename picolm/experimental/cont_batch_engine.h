#ifndef PICOLM_CONT_BATCH_ENGINE_H
#define PICOLM_CONT_BATCH_ENGINE_H
/* Continuous-batching scheduler over the paged prefix KV cache
 * (experimental, standalone; not used by the server or CLI yet).
 *
 * The engine owns requests, slots and KV block tables, and once per
 * iteration packs one unified batch: decode steps of running sequences,
 * speculative draft trees to verify, and prefill chunks of new or resumed
 * requests. It never runs a model. The caller:
 *
 *   cbe_build()    -> batch: copy ops + token entries + per-sequence spans
 *   execute the batch's copy ops in order, then the forward pass, writing
 *   each entry's K/V into its kv_row and computing logits where asked
 *   cbe_complete() <- one cbe_result per span (sampled token, accepted path)
 *
 * Exactly one batch is in flight at a time.
 *
 * Attention contract for entry e of span s (sequence q):
 *   e attends to q's KV positions [0, span.pos0) (rows from cbe_kv_row())
 *   plus the chain e, parent(e), parent(parent(e)), ... inside the batch.
 * For prefill and decode spans the parent is simply the previous entry.
 * For a verify span the first entry is the pending token (parent -1) and
 * every draft node's parent is its tree parent; pos is the logical position
 * (pos0 + depth) used for RoPE, while kv_row is a private scratch row.
 *
 * Scheduling policy, per iteration:
 *   1. running sequences, oldest admission first: a decoding sequence feeds
 *      its pending token, plus draft nodes while spare budget lasts; a
 *      prefilling one feeds a chunk of at most prefill_chunk tokens. One
 *      token of budget per decoding sequence still to come is held back, so
 *      prefill never starves decode.
 *   2. admission of waiting requests (FIFO; preempted requests go first)
 *      while slots, budget and KV blocks allow. A new request attaches the
 *      longest cached prefix of its tokens and prefills only the rest.
 * When a running sequence cannot get a KV block, the most recently admitted
 * running sequence is preempted (it is younger and has no span in this
 * batch yet): its blocks are released (committed ones stay cached for its
 * return) and it goes back to the head of the queue, to be recomputed from
 * its prompt plus the tokens it has generated. The oldest sequence is never
 * preempted, so progress is guaranteed whenever one sequence fits in the
 * pool; one that does not fit even alone fails with CBE_FAILED. To never
 * fail, size the pool for max_ctx + max_draft tokens.
 *
 * Speculative verification is greedy-exact: the caller samples the target
 * token at every node and accepts the longest root-to-node path whose draft
 * tokens match, so the output equals plain decoding. The engine compacts
 * the accepted path's KV rows into place (queued copy ops, executed at the
 * head of the next batch) and rolls back the rest.
 *
 * Not thread-safe. */
#include <stdint.h>

#include "prefix_kv_cache.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
    CBE_OK = 0,
    CBE_ERR_ARG = -1,
    CBE_ERR_STATE = -2,  /* wrong request state or a batch is (not) in flight */
    CBE_ERR_ALLOC = -3,  /* host malloc failed */
    CBE_ERR_RESULT = -4  /* result does not match the batch (bad accept path) */
};

typedef enum {
    CBE_WAITING = 0,
    CBE_RUNNING,
    CBE_FINISHED,  /* hit max_new or the EOS token */
    CBE_CANCELLED,
    CBE_FAILED     /* can never fit in the KV pool */
} cbe_state;

typedef enum {
    CBE_SPAN_PREFILL = 0, /* a prompt chunk; logits only on the final chunk */
    CBE_SPAN_DECODE,      /* the pending token */
    CBE_SPAN_VERIFY       /* the pending token plus a draft tree */
} cbe_span_kind;

typedef struct {
    int32_t n_blocks;         /* KV pool size in blocks */
    int32_t block_size;       /* tokens per block */
    int32_t max_slots;        /* concurrently running sequences */
    int32_t max_batch_tokens; /* entries per batch; must be >= max_slots */
    int32_t prefill_chunk;    /* max prompt tokens per sequence per batch */
    int32_t max_ctx;          /* max prompt + generated tokens per request */
    int32_t max_draft;        /* max draft nodes per sequence per batch */
    int32_t eos_token;        /* stops a request; -1 for none */
} cbe_config;

typedef struct {
    int32_t token;
    int32_t pos;    /* logical position */
    int32_t kv_row; /* where this entry's K/V goes */
    int32_t parent; /* batch entry index, or -1 (see attention contract) */
    int32_t span;   /* index into cbe_batch.spans */
    uint8_t logits; /* 1 if the caller must produce logits for this entry */
} cbe_entry;

typedef struct {
    int32_t req;       /* request id */
    cbe_span_kind kind;
    int32_t first;     /* first entry index */
    int32_t n;         /* entries (verify: 1 + n_draft) */
    int32_t pos0;      /* position of the first entry */
    int32_t n_draft;
} cbe_span;

typedef struct {
    const pkv_copy *copies; /* execute in order before the forward pass */
    int32_t n_copies;
    const cbe_entry *entries;
    int32_t n_entries;
    const cbe_span *spans;
    int32_t n_spans;
} cbe_batch;

/* Outcome of one span. Ignored for spans without logits.
 * accept[0..n_accept) are draft node indices (0-based within the span's
 * drafts) forming a root-to-node path, i.e. accept[d] is a child of
 * accept[d-1] (of the pending token for d = 0). next_token is the token the
 * target samples after the last accepted node. */
typedef struct {
    int32_t next_token;
    int32_t n_accept;
    const int32_t *accept;
} cbe_result;

typedef struct {
    int64_t batches;
    int64_t entries;
    int64_t prefill_tokens;
    int64_t decode_steps;
    int64_t draft_nodes;      /* draft nodes sent for verification */
    int64_t draft_accepted;
    int64_t admissions;
    int64_t preemptions;
    int64_t cancels;
    int64_t failures;
    int64_t cached_prompt_tokens; /* prompt tokens served from the prefix tree */
} cbe_stats;

typedef struct cbe_engine cbe_engine;

cbe_engine *cbe_create(const cbe_config *cfg);
void cbe_destroy(cbe_engine *e);

/* Queue a request. Returns its id (>= 0) or a negative CBE_ERR_*. */
int32_t cbe_submit(cbe_engine *e, const int32_t *prompt, int32_t n_prompt, int32_t max_new);

/* Cancel a waiting or running request. If it is in the batch in flight its
 * blocks are released in cbe_complete() and its result there is ignored. */
int cbe_cancel(cbe_engine *e, int32_t id);

/* Offer draft nodes for the next batch: parents[i] is -1 (child of the
 * pending token) or an index < i. A flat draft uses parents[i] = i - 1.
 * Used only if the request is decoding when the batch is built; trimmed to
 * max_draft and the token budget (a prefix of a topologically ordered tree
 * is a tree). Consumed by the next cbe_build(). */
int cbe_set_draft(cbe_engine *e, int32_t id, const int32_t *tokens,
                  const int32_t *parents, int32_t n);

/* Build the next batch. Returns CBE_OK with n_spans == 0 when idle (copies
 * may still be pending and must be executed). */
int cbe_build(cbe_engine *e, cbe_batch *out);

/* Finish the batch in flight: results[i] belongs to spans[i]. */
int cbe_complete(cbe_engine *e, const cbe_result *results, int32_t n_results);

/* Request queries. Tokens are prompt followed by generated tokens. */
/* CBE_FAILED for an unknown or released id. */
cbe_state cbe_req_state(const cbe_engine *e, int32_t id);
const int32_t *cbe_req_tokens(const cbe_engine *e, int32_t id, int32_t *n_tokens);
int32_t cbe_req_n_prompt(const cbe_engine *e, int32_t id);
int32_t cbe_req_n_kv(const cbe_engine *e, int32_t id); /* positions with KV */
int32_t cbe_kv_row(const cbe_engine *e, int32_t id, int32_t pos);
const pkv_seq *cbe_req_kv_seq(const cbe_engine *e, int32_t id); /* NULL unless running */
/* Forget a finished, cancelled or failed request. */
int cbe_release(cbe_engine *e, int32_t id);

int32_t cbe_n_waiting(const cbe_engine *e);
int32_t cbe_n_running(const cbe_engine *e);
const cbe_stats *cbe_get_stats(const cbe_engine *e);
const pkv_cache *cbe_cache(const cbe_engine *e);
/* pkv_check() over every running sequence. */
int cbe_check(const cbe_engine *e, const char **why);

#ifdef __cplusplus
}
#endif
#endif
