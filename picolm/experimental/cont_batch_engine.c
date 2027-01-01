/* Continuous-batching scheduler. See cont_batch_engine.h. */
#include "cont_batch_engine.h"

#include <stdlib.h>
#include <string.h>

typedef struct {
    cbe_state state;
    int32_t *tokens; /* prompt + generated */
    int32_t n_tokens;
    int32_t n_prompt;
    int32_t max_new;
    int32_t n_kv;     /* positions whose KV rows are final */
    int32_t slot;     /* -1 unless running */
    int32_t *draft_tok;
    int32_t *draft_par;
    int32_t n_draft;
    uint8_t in_batch;       /* has a span in the batch in flight */
    uint8_t cancel_pending; /* cancelled while in flight */
} cbe_req;

struct cbe_engine {
    cbe_config cfg;
    pkv_cache *kv;
    pkv_seq *seqs;      /* one block table per slot */
    int32_t *slot_free; /* stack of free slot indices */
    int32_t n_slot_free;

    cbe_req **reqs; /* by id; NULL once released */
    int32_t n_reqs;
    int32_t cap_reqs;

    int32_t *waiting; /* FIFO of request ids, head at index 0 */
    int32_t n_waiting;
    int32_t cap_waiting;
    int32_t *running; /* request ids in admission order */
    int32_t n_running;
    int32_t n_live; /* waiting + running */
    int32_t *order; /* scratch snapshot of running */

    /* Batch under construction / in flight. */
    cbe_entry *entries;
    int32_t n_entries;
    cbe_span *spans;
    int32_t n_spans;
    pkv_copy_list copies;  /* ops of the batch in flight */
    pkv_copy_list pending; /* ops queued by cbe_complete() for the next batch */
    int32_t *scratch;      /* max_draft + 1 tokens for a verify span */
    int in_flight;

    cbe_stats stats;
};

/* ---- lookup helpers ------------------------------------------------------ */

static cbe_req *get_req(const cbe_engine *e, int32_t id)
{
    if (id < 0 || id >= e->n_reqs)
        return NULL;
    return e->reqs[id];
}

static int is_decoding(const cbe_req *r)
{
    return r->n_tokens - r->n_kv == 1;
}

/* ---- queues -------------------------------------------------------------- */

/* Every live request is waiting or running, so a queue with room for all of
 * them never needs to grow on preemption. */
static int waiting_reserve(cbe_engine *e, int32_t n)
{
    if (n <= e->cap_waiting)
        return CBE_OK;
    int32_t cap = e->cap_waiting ? e->cap_waiting : 64;
    while (cap < n)
        cap = cap > INT32_MAX / 2 ? INT32_MAX : cap * 2;
    int32_t *w = realloc(e->waiting, (size_t)cap * sizeof(*w));
    if (!w)
        return CBE_ERR_ALLOC;
    e->waiting = w;
    e->cap_waiting = cap;
    return CBE_OK;
}

static void waiting_insert(cbe_engine *e, int32_t id, int at_head)
{
    if (at_head) {
        memmove(e->waiting + 1, e->waiting, (size_t)e->n_waiting * sizeof(*e->waiting));
        e->waiting[0] = id;
    } else {
        e->waiting[e->n_waiting] = id;
    }
    e->n_waiting++;
}

static void remove_id(int32_t *arr, int32_t *n, int32_t id)
{
    for (int32_t i = 0; i < *n; i++) {
        if (arr[i] == id) {
            memmove(arr + i, arr + i + 1, (size_t)(*n - i - 1) * sizeof(*arr));
            (*n)--;
            return;
        }
    }
}

/* ---- slot lifetime ------------------------------------------------------- */

static void release_slot(cbe_engine *e, int32_t id, cbe_req *r)
{
    if (r->slot < 0)
        return;
    pkv_seq_release(e->kv, &e->seqs[r->slot]);
    e->slot_free[e->n_slot_free++] = r->slot;
    r->slot = -1;
    remove_id(e->running, &e->n_running, id);
}

/* Back to the head of the queue; recomputed from its tokens on return. */
static void preempt(cbe_engine *e, int32_t id)
{
    cbe_req *r = e->reqs[id];
    release_slot(e, id, r);
    r->state = CBE_WAITING;
    r->n_kv = 0;
    r->n_draft = 0;
    waiting_insert(e, id, 1);
    e->stats.preemptions++;
}

static void finish(cbe_engine *e, int32_t id, cbe_state st)
{
    cbe_req *r = e->reqs[id];
    if (r->slot >= 0 && st == CBE_FINISHED) {
        /* Keep the finished sequence's full blocks cached for a next turn.
         * Rows past the last token (accepted drafts beyond a stop) go. */
        pkv_seq *s = &e->seqs[r->slot];
        if (s->len > r->n_tokens)
            pkv_seq_truncate(e->kv, s, r->n_tokens);
        pkv_seq_commit(e->kv, s);
    }
    release_slot(e, id, r);
    if (r->state == CBE_WAITING)
        remove_id(e->waiting, &e->n_waiting, id);
    if (r->state == CBE_WAITING || r->state == CBE_RUNNING)
        e->n_live--;
    r->state = st;
    r->n_draft = 0;
    r->in_batch = r->cancel_pending = 0;
    if (st == CBE_CANCELLED)
        e->stats.cancels++;
    else if (st == CBE_FAILED)
        e->stats.failures++;
}

/* ---- create / destroy ---------------------------------------------------- */

cbe_engine *cbe_create(const cbe_config *cfg)
{
    if (!cfg || cfg->n_blocks < 2 || cfg->block_size <= 0 || cfg->max_slots <= 0 ||
        cfg->max_batch_tokens < cfg->max_slots || cfg->prefill_chunk <= 0 ||
        cfg->max_ctx <= 0 || cfg->max_draft < 0 || cfg->max_draft > 4096 ||
        cfg->max_slots > 65536 ||
        cfg->max_ctx > INT32_MAX - cfg->max_draft - cfg->block_size)
        return NULL;
    cbe_engine *e = calloc(1, sizeof(*e));
    if (!e)
        return NULL;
    e->cfg = *cfg;
    size_t ns = (size_t)cfg->max_slots;
    e->kv = pkv_create(cfg->n_blocks, cfg->block_size);
    e->seqs = calloc(ns, sizeof(*e->seqs));
    e->slot_free = malloc(ns * sizeof(*e->slot_free));
    e->running = malloc(ns * sizeof(*e->running));
    e->order = malloc(ns * sizeof(*e->order));
    e->entries = malloc((size_t)cfg->max_batch_tokens * sizeof(*e->entries));
    e->spans = malloc(ns * sizeof(*e->spans));
    e->scratch = malloc((size_t)(cfg->max_draft + 1) * sizeof(*e->scratch));
    /* Copy ops per batch: the moves queued by the last completion (at most
     * max_draft per span) plus at most one copy-on-write per span. With the
     * lists sized for that up front, building and completing never allocate. */
    int32_t ops_cap = cfg->max_slots * (cfg->max_draft + 1);
    e->copies.ops = malloc((size_t)ops_cap * sizeof(pkv_copy));
    e->pending.ops = malloc((size_t)ops_cap * sizeof(pkv_copy));
    e->copies.cap = e->pending.cap = ops_cap;
    if (!e->kv || !e->seqs || !e->slot_free || !e->running || !e->order ||
        !e->entries || !e->spans || !e->scratch || !e->copies.ops || !e->pending.ops) {
        cbe_destroy(e);
        return NULL;
    }
    /* Largest KV footprint: max_ctx tokens plus a full draft tree. */
    int32_t max_blocks = (cfg->max_ctx + cfg->max_draft + cfg->block_size - 1) / cfg->block_size;
    for (int32_t i = cfg->max_slots - 1; i >= 0; i--) {
        if (pkv_seq_init(&e->seqs[i], max_blocks) != PKV_OK) {
            cbe_destroy(e);
            return NULL;
        }
        e->slot_free[e->n_slot_free++] = i;
    }
    return e;
}

static void free_req(cbe_req *r)
{
    if (!r)
        return;
    free(r->tokens);
    free(r->draft_tok);
    free(r->draft_par);
    free(r);
}

void cbe_destroy(cbe_engine *e)
{
    if (!e)
        return;
    if (e->seqs) {
        for (int32_t i = 0; i < e->cfg.max_slots; i++) {
            if (e->kv && e->seqs[i].table)
                pkv_seq_release(e->kv, &e->seqs[i]);
            pkv_seq_free(&e->seqs[i]);
        }
    }
    for (int32_t i = 0; i < e->n_reqs; i++)
        free_req(e->reqs[i]);
    free(e->reqs);
    free(e->seqs);
    free(e->slot_free);
    free(e->waiting);
    free(e->running);
    free(e->order);
    free(e->entries);
    free(e->spans);
    free(e->scratch);
    pkv_copy_list_free(&e->copies);
    pkv_copy_list_free(&e->pending);
    pkv_destroy(e->kv);
    free(e);
}

/* ---- requests ------------------------------------------------------------ */

int32_t cbe_submit(cbe_engine *e, const int32_t *prompt, int32_t n_prompt, int32_t max_new)
{
    if (!prompt || n_prompt <= 0 || max_new <= 0 || n_prompt > e->cfg.max_ctx ||
        max_new > e->cfg.max_ctx - n_prompt)
        return CBE_ERR_ARG;
    if (e->n_reqs == INT32_MAX)
        return CBE_ERR_ALLOC;
    if (e->n_reqs == e->cap_reqs) {
        int32_t cap = e->cap_reqs ? (e->cap_reqs > INT32_MAX / 2 ? INT32_MAX : e->cap_reqs * 2) : 64;
        cbe_req **v = realloc(e->reqs, (size_t)cap * sizeof(*v));
        if (!v)
            return CBE_ERR_ALLOC;
        e->reqs = v;
        e->cap_reqs = cap;
    }
    cbe_req *r = calloc(1, sizeof(*r));
    if (!r)
        return CBE_ERR_ALLOC;
    r->tokens = malloc((size_t)(n_prompt + max_new) * sizeof(*r->tokens));
    if (e->cfg.max_draft > 0) {
        r->draft_tok = malloc((size_t)e->cfg.max_draft * sizeof(*r->draft_tok));
        r->draft_par = malloc((size_t)e->cfg.max_draft * sizeof(*r->draft_par));
    }
    if (!r->tokens || (e->cfg.max_draft > 0 && (!r->draft_tok || !r->draft_par))) {
        free_req(r);
        return CBE_ERR_ALLOC;
    }
    memcpy(r->tokens, prompt, (size_t)n_prompt * sizeof(*prompt));
    r->n_tokens = r->n_prompt = n_prompt;
    r->max_new = max_new;
    r->slot = -1;
    r->state = CBE_WAITING;
    if (waiting_reserve(e, e->n_live + 1) != CBE_OK) {
        free_req(r);
        return CBE_ERR_ALLOC;
    }
    int32_t id = e->n_reqs;
    waiting_insert(e, id, 0);
    e->reqs[e->n_reqs++] = r;
    e->n_live++;
    return id;
}

int cbe_cancel(cbe_engine *e, int32_t id)
{
    cbe_req *r = get_req(e, id);
    if (!r)
        return CBE_ERR_ARG;
    if (r->state != CBE_WAITING && r->state != CBE_RUNNING)
        return CBE_ERR_STATE;
    if (e->in_flight && r->in_batch) {
        r->cancel_pending = 1;
        return CBE_OK;
    }
    finish(e, id, CBE_CANCELLED);
    return CBE_OK;
}

int cbe_set_draft(cbe_engine *e, int32_t id, const int32_t *tokens,
                  const int32_t *parents, int32_t n)
{
    cbe_req *r = get_req(e, id);
    if (!r || n < 0 || (n > 0 && (!tokens || !parents)))
        return CBE_ERR_ARG;
    if (r->state != CBE_WAITING && r->state != CBE_RUNNING)
        return CBE_ERR_STATE;
    if (n > e->cfg.max_draft)
        n = e->cfg.max_draft;
    for (int32_t i = 0; i < n; i++)
        if (parents[i] < -1 || parents[i] >= i)
            return CBE_ERR_ARG;
    if (n > 0) {
        memcpy(r->draft_tok, tokens, (size_t)n * sizeof(*tokens));
        memcpy(r->draft_par, parents, (size_t)n * sizeof(*parents));
    }
    r->n_draft = n;
    return CBE_OK;
}

/* ---- batch building ------------------------------------------------------ */

/* Most recently admitted running request other than id with no span in this
 * batch yet, or -1. Running is in admission order, so scan from the tail. */
static int32_t pick_victim(const cbe_engine *e, int32_t id)
{
    for (int32_t i = e->n_running - 1; i >= 0; i--) {
        int32_t v = e->running[i];
        if (v != id && !e->reqs[v]->in_batch)
            return v;
    }
    return -1;
}

enum { PLACED = 0, DROPPED = 1 }; /* DROPPED: request preempted or failed */

/* Reserve KV rows for tokens[0..n) at the end of r's sequence, preempting
 * younger requests while the pool is short. */
static int reserve_rows(cbe_engine *e, int32_t id, const int32_t *tokens, int32_t n,
                        int32_t *n_dec_left)
{
    cbe_req *r = e->reqs[id];
    for (;;) {
        int rc = pkv_seq_append(e->kv, &e->seqs[r->slot], tokens, n, &e->copies);
        if (rc == PKV_OK)
            return PLACED;
        if (rc == PKV_ERR_ALLOC)
            return CBE_ERR_ALLOC;
        int32_t v = rc == PKV_ERR_NOMEM ? pick_victim(e, id) : -1;
        if (v >= 0) {
            if (is_decoding(e->reqs[v]))
                (*n_dec_left)--;
            preempt(e, v);
            continue;
        }
        if (rc == PKV_ERR_NOMEM && e->n_running > 1)
            preempt(e, id); /* older requests hold the pool; retry later */
        else
            finish(e, id, CBE_FAILED); /* does not fit even alone */
        return DROPPED;
    }
}

static void add_span(cbe_engine *e, int32_t id, cbe_span_kind kind, int32_t n,
                     int32_t n_draft)
{
    cbe_req *r = e->reqs[id];
    cbe_span *sp = &e->spans[e->n_spans++];
    sp->req = id;
    sp->kind = kind;
    sp->first = e->n_entries;
    sp->n = n;
    sp->pos0 = r->n_kv;
    sp->n_draft = n_draft;
    r->in_batch = 1;
}

/* Span for rows already reserved at positions n_kv .. n_kv+n-1: a prompt
 * chunk or the single pending token, as a linear run of entries. */
static void emit_linear(cbe_engine *e, int32_t id, int32_t n)
{
    cbe_req *r = e->reqs[id];
    int decode = is_decoding(r);
    add_span(e, id, decode ? CBE_SPAN_DECODE : CBE_SPAN_PREFILL, n, 0);
    const pkv_seq *s = &e->seqs[r->slot];
    for (int32_t i = 0; i < n; i++) {
        int32_t p = r->n_kv + i;
        cbe_entry *en = &e->entries[e->n_entries++];
        en->token = r->tokens[p];
        en->pos = p;
        en->kv_row = pkv_seq_row(e->kv, s, p);
        en->parent = i ? e->n_entries - 2 : -1;
        en->span = e->n_spans - 1;
        en->logits = p == r->n_tokens - 1;
    }
    if (decode)
        e->stats.decode_steps++;
    else
        e->stats.prefill_tokens += n;
}

static int place_linear(cbe_engine *e, int32_t id, int32_t n, int32_t *n_dec_left)
{
    cbe_req *r = e->reqs[id];
    int rc = reserve_rows(e, id, r->tokens + r->n_kv, n, n_dec_left);
    if (rc == PLACED)
        emit_linear(e, id, n);
    return rc;
}

/* Pending token plus nd draft nodes. Node i's K/V goes to scratch position
 * n_kv + 1 + i; its logical position is n_kv + depth(i). */
static int place_verify(cbe_engine *e, int32_t id, int32_t nd, int32_t *n_dec_left)
{
    cbe_req *r = e->reqs[id];
    int32_t *buf = e->scratch; /* pending token + nd draft tokens */
    buf[0] = r->tokens[r->n_kv];
    memcpy(buf + 1, r->draft_tok, (size_t)nd * sizeof(*buf));
    int rc = reserve_rows(e, id, buf, nd + 1, n_dec_left);
    if (rc != PLACED)
        return rc;
    add_span(e, id, CBE_SPAN_VERIFY, nd + 1, nd);
    const pkv_seq *s = &e->seqs[r->slot];
    int32_t root = e->n_entries;
    for (int32_t i = 0; i <= nd; i++) {
        cbe_entry *en = &e->entries[e->n_entries++];
        int32_t par = i ? r->draft_par[i - 1] : -1;
        en->token = i ? r->draft_tok[i - 1] : r->tokens[r->n_kv];
        en->kv_row = pkv_seq_row(e->kv, s, r->n_kv + i);
        en->span = e->n_spans - 1;
        en->logits = 1;
        if (i == 0) {
            en->parent = -1;
            en->pos = r->n_kv;
        } else {
            en->parent = par < 0 ? root : root + 1 + par;
            en->pos = e->entries[en->parent].pos + 1;
        }
    }
    e->stats.decode_steps++;
    e->stats.draft_nodes += nd;
    return PLACED;
}

static int admit(cbe_engine *e, int32_t *budget, int32_t n_dec_left)
{
    while (e->n_waiting > 0 && e->n_slot_free > 0 && *budget > n_dec_left) {
        int32_t id = e->waiting[0];
        cbe_req *r = e->reqs[id];
        int32_t slot = e->slot_free[e->n_slot_free - 1];
        pkv_seq *s = &e->seqs[slot];
        int32_t m = pkv_seq_match(e->kv, s, r->tokens, r->n_tokens);
        if (m >= r->n_tokens) { /* keep one token to produce logits */
            m = r->n_tokens - 1;
            pkv_seq_truncate(e->kv, s, m);
        }
        int32_t chunk = r->n_tokens - m;
        if (chunk > e->cfg.prefill_chunk)
            chunk = e->cfg.prefill_chunk;
        if (chunk > *budget - n_dec_left)
            chunk = *budget - n_dec_left;
        int32_t ops_before = e->copies.n;
        int rc = pkv_seq_append(e->kv, s, r->tokens + m, chunk, &e->copies);
        /* Leave each running sequence a block to grow into, so admission
         * does not immediately force a preemption. */
        if (rc == PKV_OK && e->n_running > 0 && pkv_n_available(e->kv) < e->n_running)
            rc = PKV_ERR_NOMEM;
        if (rc != PKV_OK) {
            pkv_seq_release(e->kv, s);
            e->copies.n = ops_before;
            if (rc == PKV_ERR_ALLOC)
                return CBE_ERR_ALLOC;
            if (e->n_running == 0) { /* the empty pool cannot hold one chunk */
                finish(e, id, CBE_FAILED);
                continue;
            }
            break;
        }
        /* Rows are reserved: take the slot and emit the chunk. */
        memmove(e->waiting, e->waiting + 1, (size_t)(--e->n_waiting) * sizeof(*e->waiting));
        e->n_slot_free--;
        r->slot = slot;
        r->n_kv = m;
        r->state = CBE_RUNNING;
        e->running[e->n_running++] = id;
        e->stats.admissions++;
        e->stats.cached_prompt_tokens += m;
        emit_linear(e, id, chunk);
        *budget -= chunk;
    }
    return CBE_OK;
}

int cbe_build(cbe_engine *e, cbe_batch *out)
{
    if (!out)
        return CBE_ERR_ARG;
    if (e->in_flight)
        return CBE_ERR_STATE;
    /* Ops queued by the last cbe_complete() run first. */
    pkv_copy_list t = e->copies;
    e->copies = e->pending;
    e->pending = t;
    e->pending.n = 0;
    e->n_entries = e->n_spans = 0;

    int32_t budget = e->cfg.max_batch_tokens;
    int32_t n_dec_left = 0;
    for (int32_t i = 0; i < e->n_running; i++)
        n_dec_left += is_decoding(e->reqs[e->running[i]]);

    /* Running sequences, oldest first. Victims are always younger than the
     * sequence being placed, so they have no span yet. */
    int32_t n_order = e->n_running;
    memcpy(e->order, e->running, (size_t)n_order * sizeof(*e->order));
    for (int32_t i = 0; i < n_order; i++) {
        int32_t id = e->order[i];
        cbe_req *r = e->reqs[id];
        if (r->state != CBE_RUNNING)
            continue; /* preempted for an older sequence */
        int rc;
        if (is_decoding(r)) {
            n_dec_left--;
            int32_t nd = r->n_draft;
            if (nd > budget - n_dec_left - 1)
                nd = budget - n_dec_left - 1;
            rc = nd > 0 ? place_verify(e, id, nd, &n_dec_left)
                        : place_linear(e, id, 1, &n_dec_left);
        } else {
            int32_t chunk = r->n_tokens - r->n_kv;
            if (chunk > e->cfg.prefill_chunk)
                chunk = e->cfg.prefill_chunk;
            if (chunk > budget - n_dec_left)
                chunk = budget - n_dec_left;
            if (chunk <= 0)
                continue;
            rc = place_linear(e, id, chunk, &n_dec_left);
        }
        if (rc < 0)
            return rc;
        if (rc == PLACED)
            budget -= e->spans[e->n_spans - 1].n;
    }

    int rc = admit(e, &budget, n_dec_left);
    if (rc < 0)
        return rc;

    /* Drafts are good for one build only. */
    for (int32_t i = 0; i < e->n_running; i++)
        e->reqs[e->running[i]]->n_draft = 0;

    out->copies = e->copies.ops;
    out->n_copies = e->copies.n;
    out->entries = e->entries;
    out->n_entries = e->n_entries;
    out->spans = e->spans;
    out->n_spans = e->n_spans;
    e->in_flight = e->n_spans > 0;
    e->stats.batches += e->n_spans > 0;
    e->stats.entries += e->n_entries;
    return CBE_OK;
}

/* ---- completion ---------------------------------------------------------- */

/* The accept path must run root -> node through the span's draft tree, as
 * laid out in the batch entries (not the request's draft arrays, which the
 * caller may already have refilled for the next batch). */
static int valid_path(const cbe_engine *e, const cbe_span *sp, const cbe_result *res)
{
    if (res->n_accept < 0 || res->n_accept > sp->n_draft || (res->n_accept && !res->accept))
        return 0;
    int32_t prev = sp->first; /* the pending token's entry */
    for (int32_t d = 0; d < res->n_accept; d++) {
        int32_t a = res->accept[d];
        if (a < 0 || a >= sp->n_draft || e->entries[sp->first + 1 + a].parent != prev)
            return 0;
        prev = sp->first + 1 + a;
    }
    return 1;
}

/* Append a generated token; returns 1 when the request is done. */
static int push_token(cbe_engine *e, cbe_req *r, int32_t tok)
{
    r->tokens[r->n_tokens++] = tok;
    return tok == e->cfg.eos_token || r->n_tokens - r->n_prompt >= r->max_new;
}

int cbe_complete(cbe_engine *e, const cbe_result *results, int32_t n_results)
{
    if (!e->in_flight)
        return CBE_ERR_STATE;
    if (n_results != e->n_spans || (n_results > 0 && !results))
        return CBE_ERR_ARG;

    /* Validate everything first so a bad result changes nothing. */
    for (int32_t i = 0; i < e->n_spans; i++) {
        const cbe_span *sp = &e->spans[i];
        const cbe_req *r = e->reqs[sp->req];
        if (r->cancel_pending || !e->entries[sp->first + sp->n - 1].logits)
            continue;
        if (results[i].next_token < 0)
            return CBE_ERR_RESULT;
        if (sp->kind == CBE_SPAN_VERIFY ? !valid_path(e, sp, &results[i])
                                        : results[i].n_accept != 0)
            return CBE_ERR_RESULT;
    }

    for (int32_t i = 0; i < e->n_spans; i++) {
        const cbe_span *sp = &e->spans[i];
        int32_t id = sp->req;
        cbe_req *r = e->reqs[id];
        r->in_batch = 0;
        if (r->cancel_pending) {
            finish(e, id, CBE_CANCELLED);
            continue;
        }
        pkv_seq *s = &e->seqs[r->slot];
        int done = 0;
        if (sp->kind == CBE_SPAN_VERIFY) {
            const cbe_result *res = &results[i];
            int32_t k = res->n_accept;
            /* Compact the accepted path into positions n_kv+1 .. n_kv+k.
             * accept[d] >= d, so sources never precede their destination
             * and no source is overwritten before it is read. */
            for (int32_t d = 0; d < k; d++) {
                int32_t src = r->n_kv + 1 + res->accept[d];
                int32_t dst = r->n_kv + 1 + d;
                if (src != dst && pkv_seq_move(e->kv, s, src, dst, &e->pending) != PKV_OK)
                    return CBE_ERR_ALLOC;
            }
            pkv_seq_truncate(e->kv, s, r->n_kv + 1 + k);
            r->n_kv += 1 + k;
            e->stats.draft_accepted += k;
            for (int32_t d = 0; d < k && !done; d++)
                done = push_token(e, r, e->entries[sp->first + 1 + res->accept[d]].token);
            if (!done)
                done = push_token(e, r, res->next_token);
        } else {
            r->n_kv += sp->n;
            if (e->entries[sp->first + sp->n - 1].logits)
                done = push_token(e, r, results[i].next_token);
        }
        if (done) {
            finish(e, id, CBE_FINISHED);
        } else if (pkv_seq_commit(e->kv, s) != PKV_OK) {
            return CBE_ERR_STATE;
        }
    }
    e->in_flight = 0;
    return CBE_OK;
}

/* ---- queries ------------------------------------------------------------- */

cbe_state cbe_req_state(const cbe_engine *e, int32_t id)
{
    const cbe_req *r = get_req(e, id);
    return r ? r->state : CBE_FAILED;
}

const int32_t *cbe_req_tokens(const cbe_engine *e, int32_t id, int32_t *n_tokens)
{
    const cbe_req *r = get_req(e, id);
    if (n_tokens)
        *n_tokens = r ? r->n_tokens : 0;
    return r ? r->tokens : NULL;
}

int32_t cbe_req_n_prompt(const cbe_engine *e, int32_t id)
{
    const cbe_req *r = get_req(e, id);
    return r ? r->n_prompt : 0;
}

int32_t cbe_req_n_kv(const cbe_engine *e, int32_t id)
{
    const cbe_req *r = get_req(e, id);
    return r && r->slot >= 0 ? r->n_kv : 0;
}

int32_t cbe_kv_row(const cbe_engine *e, int32_t id, int32_t pos)
{
    const cbe_req *r = get_req(e, id);
    if (!r || r->slot < 0 || pos < 0 || pos >= e->seqs[r->slot].len)
        return -1;
    return pkv_seq_row(e->kv, &e->seqs[r->slot], pos);
}

const pkv_seq *cbe_req_kv_seq(const cbe_engine *e, int32_t id)
{
    const cbe_req *r = get_req(e, id);
    return r && r->slot >= 0 ? &e->seqs[r->slot] : NULL;
}

int cbe_release(cbe_engine *e, int32_t id)
{
    cbe_req *r = get_req(e, id);
    if (!r)
        return CBE_ERR_ARG;
    if (r->state == CBE_WAITING || r->state == CBE_RUNNING)
        return CBE_ERR_STATE;
    free_req(r);
    e->reqs[id] = NULL;
    return CBE_OK;
}

int32_t cbe_n_waiting(const cbe_engine *e) { return e->n_waiting; }
int32_t cbe_n_running(const cbe_engine *e) { return e->n_running; }
const cbe_stats *cbe_get_stats(const cbe_engine *e) { return &e->stats; }
const pkv_cache *cbe_cache(const cbe_engine *e) { return e->kv; }

int cbe_check(const cbe_engine *e, const char **why)
{
    const pkv_seq **seqs = malloc((size_t)e->cfg.max_slots * sizeof(*seqs));
    if (!seqs)
        return PKV_ERR_ALLOC;
    int32_t n = 0;
    for (int32_t i = 0; i < e->n_running; i++)
        seqs[n++] = &e->seqs[e->reqs[e->running[i]]->slot];
    int rc = PKV_OK;
    for (int32_t i = 0; i < e->n_slot_free; i++) {
        if (e->seqs[e->slot_free[i]].n_table != 0) {
            if (why)
                *why = "a free slot still holds blocks";
            rc = PKV_ERR_CORRUPT;
        }
    }
    if (rc == PKV_OK)
        rc = pkv_check(e->kv, seqs, n, why);
    free(seqs);
    return rc;
}
