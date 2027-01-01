/* mtp_drafter.h: standalone MTP ("nextn") draft head and exact speculative
 * verification (experimental, not linked into picolm).
 *
 * An MTP head predicts token t+2 from the target's last hidden state h_t and
 * the embedding of token t+1 (DeepSeek-V3 / Qwen3-Next style):
 *
 *   x      = eh_proj . [ enorm(embed(tok_{t+1})) ; hnorm(h_t) ]
 *   x     += attn(attn_norm(x))           one decoder layer with its own
 *   x     += ffn(ffn_norm(x))             KV cache (positions of the target)
 *   logits = output . head_norm(x)        lm head shared with the target
 *
 * x (before head_norm) is returned as the hidden state for the next MTP step,
 * so k drafts chain: tok_{t+2} feeds back with x to draft tok_{t+3}, ...
 *
 * The layer supports what the Qwen3-Next / Qwen3.5 / Qwen3.6 MTP layer uses:
 * GQA attention with optional per-head Q/K RMSNorm, partial NeoX RoPE, an
 * optional sigmoid output gate (attn_q produces [q ; gate] per head), and a
 * dense SwiGLU FFN or a softmax top-k MoE with an optional sigmoid-gated
 * shared expert. It does NOT implement the Qwen4 ("qwen4exp") additions:
 * hyper-connection streams (hc_*, nextn.hc_head_*), the QSA sparse-attention
 * indexer and compressed keys. mtp_gguf_inspect() lists those tensors as
 * unsupported rather than guessing at their semantics.
 *
 * Weights are F32, row-major [out][in] (the memory order of a GGUF tensor
 * with ne0 = in). MoE expert tensors are [n_expert][out][in].
 *
 * Verification (mtp_verify_*) is independent of the drafter: given the draft
 * tokens, the draft distributions q they were sampled from and the target
 * distributions p (one more row than drafts), it returns the committed
 * tokens. The stochastic rule is the standard one (accept x_i with
 * probability min(1, p_i(x_i) / q_i(x_i)), else sample from
 * norm(max(0, p_i - q_i)) and stop; all accepted: sample a bonus token from
 * p_n), so the committed tokens have exactly the target's distribution for
 * any q. p and q must be the final sampling distributions (temperature,
 * truncation and penalties already applied).
 */
#ifndef PICOLM_MTP_DRAFTER_H
#define PICOLM_MTP_DRAFTER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int n_embd;          /* width of the target hidden state and of x */
    int n_vocab;
    int n_head, n_head_kv, head_dim;
    int rope_dim;        /* rotated dims per head (NeoX pairs i, i + rope_dim/2); 0 = no RoPE */
    float rope_base;
    float eps;           /* RMSNorm epsilon */
    int qk_norm;         /* 1: attn_q_norm / attn_k_norm [head_dim] */
    int attn_gate;       /* 1: attn_q gives [q(head_dim) ; gate(head_dim)] per head, out *= sigmoid(gate) */
    int n_ff;            /* dense FFN width (n_expert == 0) */
    int n_expert, n_expert_used, n_ff_exp;
    int norm_topk;       /* 1: renormalise the top-k router weights to sum 1 */
    int n_ff_shexp;      /* shared expert width, 0 = none */
    int n_ctx;           /* KV cache positions */
} mtp_config;

typedef struct {
    const float *tok_embd;       /* [n_vocab][n_embd] (the target's) */
    const float *output;         /* [n_vocab][n_embd] lm head (the target's) */
    const float *head_norm;      /* [n_embd] shared_head_norm, or the target's output_norm */
    const float *enorm, *hnorm;  /* [n_embd] */
    const float *eh_proj;        /* [n_embd][2 * n_embd] */
    const float *attn_norm;      /* [n_embd] */
    const float *wq;             /* [n_head * head_dim * (attn_gate ? 2 : 1)][n_embd] */
    const float *wk, *wv;        /* [n_head_kv * head_dim][n_embd] */
    const float *wo;             /* [n_embd][n_head * head_dim] */
    const float *q_norm, *k_norm;/* [head_dim] when qk_norm */
    const float *ffn_norm;       /* [n_embd] */
    const float *ffn_gate, *ffn_up;   /* dense: [n_ff][n_embd]; MoE: [n_expert][n_ff_exp][n_embd] */
    const float *ffn_down;       /* dense: [n_embd][n_ff]; MoE: [n_expert][n_embd][n_ff_exp] */
    const float *router;         /* [n_expert][n_embd] */
    const float *shexp_gate, *shexp_up;  /* [n_ff_shexp][n_embd] */
    const float *shexp_down;     /* [n_embd][n_ff_shexp] */
    const float *shexp_inp;      /* [n_embd] scalar gate: sigmoid(shexp_inp . h), NULL = 1 */
} mtp_weights;

typedef struct mtp_drafter mtp_drafter;

/* NULL on a bad config or OOM. The weights are borrowed, not copied. */
mtp_drafter *mtp_create(const mtp_config *cfg, const mtp_weights *w);
void mtp_free(mtp_drafter *d);

/* One MTP step at position pos (0 <= pos < n_ctx): combines h_prev (the
 * target's final hidden state at pos, or the previous MTP step's h_out) with
 * token tok (the token at pos + 1), writes KV row pos and attends over rows
 * [0, pos]. logits: [n_vocab] or NULL; h_out: [n_embd] or NULL. Rows above
 * pos are dropped (a rewind is just a call at a smaller pos). 0 on success. */
int mtp_forward(mtp_drafter *d, const float *h_prev, int tok, int pos, float *logits, float *h_out);

/* Number of valid KV rows (one past the last pos written). */
int mtp_n_past(const mtp_drafter *d);

/* Draft k tokens: step i runs mtp_forward(h_i, tok_i, pos + i) with h_0 =
 * h_prev, tok_0 = tok, then picks tok_{i+1} (greedy for temp <= 0, else a
 * sample from softmax(logits / temp)) and chains h_{i+1} = h_out. draft[i] =
 * tok_{i+1}; q (optional, [k][n_vocab]) receives the distribution each draft
 * was drawn from (one-hot for greedy). Returns k, or -1 on error. */
struct mtp_rng;
int mtp_draft(mtp_drafter *d, const float *h_prev, int tok, int pos, int k, float temp,
              struct mtp_rng *rng, int *draft, float *q);

/* ---- verification ---- */

typedef struct mtp_rng { uint64_t s; } mtp_rng;
double mtp_rng_uniform(mtp_rng *r);     /* [0, 1), 53 bits, splitmix64 */

/* probs = softmax(logits / temp); temp <= 0: one-hot on the first argmax. */
void mtp_softmax(const float *logits, int n, float temp, float *probs);
int mtp_argmax(const float *x, int n);
/* Inverse-CDF sample; never returns an index with zero probability. */
int mtp_sample(const float *probs, int n, mtp_rng *r);

/* Greedy: target_logits [(n_draft + 1)][n_vocab] are the target's logits at
 * the n_draft + 1 verified positions. Accepts drafts while they equal the
 * target argmax; out receives the accepted drafts plus the target's token at
 * the first mismatch (or the bonus token). Returns the count (1..n_draft+1). */
int mtp_verify_greedy(const int *draft, int n_draft, const float *target_logits, int n_vocab, int *out);

/* Stochastic: q [n_draft][V] draft distributions, p [(n_draft + 1)][V] target
 * distributions. scratch: V floats. Returns the committed count (1..n_draft+1);
 * out[0..count-1] are the committed tokens. *n_accepted (optional) = count - 1. */
int mtp_verify_stochastic(const int *draft, int n_draft, const float *q, const float *p, int V,
                          mtp_rng *r, int *out, float *scratch, int *n_accepted);

/* ---- GGUF ---- */

/* Load the MTP layer of a GGUF (F32, F16, BF16 or Q8_0 tensors, dequantised
 * to F32): layer = <arch>.block_count - <arch>.nextn_predict_layers unless
 * layer >= 0. Shared tensors (token_embd, output, output_norm) come from the
 * same file unless the nextn.* copies exist. n_ctx sets the cache size.
 * Returns a drafter owning its weights, or NULL with a reason in why. */
mtp_drafter *mtp_load_gguf(const char *path, int layer, int n_ctx, char *why, size_t why_len);

/* Print the MTP layer's tensors of a GGUF (no weights read): each tensor
 * of blk.<layer> and nextn.*, with shape and type, marked "ok" when
 * mtp_load_gguf maps it, "UNSUPPORTED" otherwise, plus the tensors the
 * loader needs but did not find. Returns the number of unsupported plus
 * missing tensors (0 = loadable), or -1 if the file cannot be read. */
int mtp_gguf_inspect(const char *path, int layer, void *out_file /* FILE * */);

#ifdef __cplusplus
}
#endif
#endif
