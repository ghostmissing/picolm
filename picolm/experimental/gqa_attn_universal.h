/* gqa_attn_universal.h: standalone Volta (sm_70) tensor-core GQA attention
 * for prompt (prefill) and decode steps.
 *
 * Covers every G = n_heads / n_kv_heads from 1 to 16, head_dim 64, 128, 256
 * and 512, F16 or Q8_0 KV cache, causal or full attention, sliding window,
 * logit softcapping and an arbitrary logit scale.
 *
 * The engine uses the Q8_0 decode kernel (n_tokens * G <= 16, Q8_0 K and V) for
 * Volta decode attention (attn_decode_use_q8uni, backend_gpu_host_misc.cu); the
 * rest is not called by the engine yet. Build and check it with
 * `make test-gqa-universal` on a CUDA box.
 *
 * Layouts (same as the engine's KV cache):
 *   q, out   [n_tokens][n_heads][head_dim] f32, query i is at position start_pos + i.
 *   K row    of KV head h at position p: k + p * k_pos_stride + h * k_head_stride (bytes),
 *   V row    likewise with v / v_pos_stride / v_head_stride.
 *   A row is head_dim halves (kv_type 0) or head_dim / 32 Q8_0 blocks of
 *   34 bytes (kv_type 1: f16 scale, 32 x int8). Positions 0 .. start_pos +
 *   n_tokens - 1 must be filled.
 *
 * Query head h reads KV head h / G. Masking, for query position qp and key
 * position kp: causal keeps kp <= qp; n_swa > 0 also keeps only
 * kp > qp - n_swa (the window holds n_swa keys, the query's own included).
 * Logit = scale * dot(q, k); softcap > 0 maps it to softcap * tanh(logit / softcap).
 * A query that sees no key gets a zero row.
 */
#ifndef GQA_ATTN_UNIVERSAL_H
#define GQA_ATTN_UNIVERSAL_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const float *q;           /* device, [n_tokens][n_heads][head_dim] */
    float *out;               /* device, same shape; must not alias q */
    const void *k, *v;        /* device, KV cache base of this layer */
    size_t k_pos_stride, v_pos_stride;     /* bytes between positions */
    size_t k_head_stride, v_head_stride;   /* bytes between KV heads */
    int start_pos, n_tokens;
    int n_heads, n_kv_heads, head_dim;
    int kv_type;              /* 0 = F16, 1 = Q8_0 */
    int causal;               /* 0 = every query sees all start_pos + n_tokens keys */
    int n_swa;                /* sliding window in keys, 0 = off (needs causal) */
    float scale;              /* logit scale, <= 0 means 1 / sqrt(head_dim) */
    float softcap;            /* <= 0 means off */
    int n_split;              /* key-range splits per block, 0 = automatic */
    void *workspace;          /* device scratch for split partials, may be NULL */
    size_t workspace_bytes;
} gqa_uni_params;

/* Return codes. */
#define GQA_UNI_OK            0
#define GQA_UNI_EUNSUPPORTED (-1)   /* shape or type not covered */
#define GQA_UNI_EWORKSPACE   (-2)   /* workspace too small for the chosen plan */
#define GQA_UNI_ECUDA        (-3)   /* a CUDA call failed */

/* Workspace bytes gqa_uni_launch needs for these parameters (n_split == 0
 * plans automatically for the current device). 0 when none is needed. */
size_t gqa_uni_workspace_bytes(const gqa_uni_params *p);

/* Queue the attention on the stream (NULL = default stream). Asynchronous. */
int gqa_uni_launch(const gqa_uni_params *p, void *stream);

/* Which kernel variant and split count gqa_uni_launch picks: *decode is 1
 * for the few-row variant, *n_split the key-range splits per block. */
int gqa_uni_plan(const gqa_uni_params *p, int *decode, int *n_split);

#ifdef __cplusplus
}
#endif

#endif
