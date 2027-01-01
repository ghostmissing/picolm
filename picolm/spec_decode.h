#ifndef PICOLM_SPEC_DECODE_H
#define PICOLM_SPEC_DECODE_H
/* Speculative decoding: batched verification of drafted tokens.
 *
 * The generation loop stays "sample -> emit -> advance". spec_advance()
 * replaces the single-token forward call: it feeds the committed token
 * together with up to k drafted continuation tokens through the model as ONE
 * batch, keeps the logits of every row, and hands them out one by one while
 * the sampler keeps picking the drafted tokens. The first time the sampler
 * picks something else, the remaining rows are dropped and the next call
 * starts a new batch at that position. Rejected rows leave nothing behind:
 * grammar and sampler state only ever see committed tokens, and their KV
 * rows sit beyond the committed position, so the next batch overwrites them
 * before anything attends to them.
 *
 * On the GPU (spec_set_gpu) a batch runs as one device prefill that keeps
 * every row's logits; the device KV rows of rejected drafts are overwritten
 * the same way.
 *
 * Any sampler settings work, greedy or not. Both drafters propose
 * deterministically (the n-gram match, the draft model's top token), so the
 * proposal q is a point mass on the drafted token x. With that q, the
 * standard rejection rule (accept x with probability min(1, p(x)/q(x)), else
 * sample from the normalized residual max(0, p - q)) becomes: sample y from
 * the target's p as usual and keep x only if y == x; y is the committed
 * token either way. That is exactly what the generation loop does with the
 * row spec_advance() returns, and p is the full sampler transform
 * (temperature, top-k/top-p/min-p, penalties on the committed history), so
 * the committed text has the target's distribution and, with the same seed,
 * is the text plain decoding samples (up to batched rounding, as for
 * greedy). The sampler draws one random number per committed token, as in
 * plain decoding. With recurrent (SSM)
 * state a batch also advances that state over rejected rows: the state is
 * snapshotted before each batch (on the device when it lives there) and,
 * after a rejection, restored; the committed tokens since the snapshot then
 * run again in front of the next batch, in the same forward.
 *
 * Drafters plug in through spec_drafter_t; the verify loop knows nothing
 * about where drafts come from. */
#include <stdio.h>
#include "model.h"

typedef struct spec_drafter {
    const char *name;
    /* Propose up to max_draft tokens that continue hist[0..n_hist).
     * hist is the committed sequence (prompt + generated), including the
     * token about to be verified as the last entry. Returns the number of
     * tokens written to out (0 = no proposal; plain decode is used). A
     * drafter with its own state (e.g. a draft model's KV cache) must sync
     * itself to hist here: hist may have changed since the previous call
     * only by appending tokens, or by being replaced entirely (n_hist
     * smaller than before or a different prefix). */
    int  (*draft)(struct spec_drafter *d, const int *hist, int n_hist,
                  int *out, int max_draft);
    void (*destroy)(struct spec_drafter *d);
    /* Optional: forget everything derived from earlier histories. Called
     * by spec_set_history(), whose history may replace the old one while
     * keeping its first tokens and growing longer (a server's next request). */
    void (*reset)(struct spec_drafter *d);
    void *ctx;
} spec_drafter_t;

/* Prompt/history n-gram lookup drafter: finds the most recent earlier
 * occurrence of the last n committed tokens (n from n_max down to n_min) and
 * proposes what followed it. NULL on OOM. */
spec_drafter_t *spec_drafter_ngram_create(int n_min, int n_max);

/* Draft-model drafter: starts this executable as a worker process on the
 * draft GGUF (spec_draft_model.c says why a process) with a ctx_len-token
 * context and the given CPU thread count, and drafts greedily with it, stopping early when the top token's
 * probability is below p_min. The draft model must share the target's
 * tokenizer. NULL with a reason in why on failure. */
spec_drafter_t *spec_drafter_model_create(const char *draft_path, int ctx_len, int threads, int target_vocab,
                                          float p_min, char *why, size_t why_len);

/* Run this process as the draft worker on socket fd (--spec-draft-worker FD).
 * Returns the process exit code. */
int spec_draft_worker_main(model_t *m, const char *fds);

typedef struct spec_engine spec_engine_t;

/* Check whether batched verification can run on this model and sampler.
 * Returns 1 if supported, 0 with a reason in why otherwise. Every
 * temperature is supported (greedy and sampled). */
int spec_supported(const model_t *m, float temperature, char *why, size_t why_len);

/* Takes ownership of the drafter. max_draft is clamped to [1, SPEC_MAX_DRAFT].
 * NULL on OOM. */
#define SPEC_MAX_DRAFT 31
spec_engine_t *spec_create(model_t *m, spec_drafter_t *d, int max_draft);

/* Seed the committed history (the prompt). */
void spec_set_history(spec_engine_t *e, const int *tokens, int n);

/* Commit token at position pos and return the logits for position pos + 1
 * (what model_forward(m, token, pos) returns). max_pos is the last position
 * the caller will ever forward (exclusive bound for drafted rows). Returns
 * NULL on a forward failure. */
float *spec_advance(spec_engine_t *e, int token, int pos, int max_pos);

/* Run n tokens at positions start..start+n-1 as one batch and write the
 * logits of EVERY row to logits_out[n][vocab]. This is the single entry
 * point a backend needs for batched verification. Returns 0 on success. */
int spec_forward_rows(model_t *m, const int *tokens, int n, int start, float *logits_out);

/* Debug: verify drafts with one single-token forward per row instead of one
 * batch. Same accept/rollback logic with decode numerics, so the output must
 * be byte-identical to plain decoding; no speedup. */
void spec_set_seq_verify(spec_engine_t *e, int on);

/* Decode and verify through the device pipeline (model_forward_gpu and
 * model_forward_prefill_gpu_rows), for runs whose generation loop decodes on
 * the GPU. Off by default (CPU path). */
void spec_set_gpu(spec_engine_t *e, int on);

/* Bring the model's recurrent state in line with the committed history (it
 * can be ahead after a partly rejected batch). Call before saving or reusing
 * the state outside spec_advance; a no-op for attention-only models.
 * Returns 0 on success. */
int spec_sync_state(spec_engine_t *e);

void spec_print_stats(const spec_engine_t *e, FILE *f);
void spec_free(spec_engine_t *e);

#endif
