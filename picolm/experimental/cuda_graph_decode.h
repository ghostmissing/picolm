/* cuda_graph_decode.h: standalone CUDA-graph decode engine (experimental).
 *
 * Not used by the CLI or the server. Build and check it with
 * `make test-cuda-graph-decode` on a CUDA box.
 *
 * The problem: one decode token is a few hundred small kernel launches whose
 * arguments are the same every token except the position: RoPE reads the
 * cos/sin row of `pos`, the KV store writes row `pos`, attention reads
 * `pos + 1` keys. Capturing the token once and replaying it needs those
 * values to change without a new capture. This file offers two ways:
 *
 * 1. Device-side position (CGD_POS_DEVICE). Position-dependent kernels read
 *    `*d_pos` (an int in device memory owned by the graph object) instead of
 *    taking pos by value, and size their work from it at run time (attention
 *    uses a fixed split count, each split takes its share of pos + 1 keys).
 *    The captured graph ends with a one-thread kernel that does `*d_pos += 1`,
 *    so consecutive replays need nothing but cudaGraphLaunch; a jump (rewind
 *    for speculative decoding, a new prompt) goes through
 *    cgd_graph_launch_at(), which rewrites the argument of a one-thread
 *    "set position" kernel node at the head of the graph with
 *    cudaGraphExecKernelNodeSetParams (that only affects later launches, so it
 *    is safe while earlier replays are still queued).
 *
 * 2. Kernel-node parameter patching (CGD_POS_PATCH). Kernels keep taking pos
 *    by value (or a pointer pre-offset by pos, like the engine's
 *    cos_tbl + pos * half_dim). While recording, the caller marks each such
 *    launch with cgd_mark_pos_arg(); before every replay the graph object
 *    rewrites that argument in the executable graph, one
 *    cudaGraphExecKernelNodeSetParams per marked node. No kernel changes, but
 *    one host call per marked node per token, and the grid is frozen at
 *    capture time, so work sized from pos must be sized for the largest pos.
 *
 * Both replay exactly the kernels an eager run launches, in the same order on
 * one stream, so a replay is bit-identical to the eager run.
 *
 * Recording: the caller provides a function that enqueues one token on the
 * given stream. It must not synchronise, allocate, or copy to pageable host
 * memory (those break a stream capture); cgd_graph_capture() then fails and
 * the caller keeps running eagerly.
 */
#ifndef PICOLM_CUDA_GRAPH_DECODE_H
#define PICOLM_CUDA_GRAPH_DECODE_H

#include <cuda_runtime.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CGD_POS_DEVICE 0
#define CGD_POS_PATCH  1

typedef struct cgd_graph cgd_graph;

/* Enqueue one decode token on `stream`. `d_pos` is the graph's device-side
 * position (valid in both modes; CGD_POS_PATCH recorders normally ignore it).
 * `host_pos` is the position at record time: CGD_POS_PATCH recorders pass it
 * by value and mark the launch with cgd_mark_pos_arg(). Return 0 on error. */
typedef int (*cgd_record_fn)(cgd_graph *g, cudaStream_t stream, const int *d_pos, int host_pos, void *user);

/* Create a graph object for `stream` (must not be the legacy default stream).
 * Nothing is captured yet. Returns NULL on failure. */
cgd_graph *cgd_graph_create(cudaStream_t stream, int pos_mode, cgd_record_fn fn, void *user);
void cgd_graph_destroy(cgd_graph *g);

/* Device pointer to the position the kernels read (CGD_POS_DEVICE), one int. */
int *cgd_graph_dpos(cgd_graph *g);

/* Capture one token with the recorder (at position `pos`) and instantiate it.
 * Returns 1 on success, 0 if the capture or instantiation failed (the
 * recorder's work did not run; run the token eagerly). Capturing again
 * replaces the previous executable. */
int cgd_graph_capture(cgd_graph *g, int pos);

/* Replay the captured token at the position that follows the previous
 * replay (or the captured position for the first replay). Returns 1 if
 * launched. */
int cgd_graph_launch(cgd_graph *g);

/* Replay at an explicit position (rewind / jump). Returns 1 if launched. */
int cgd_graph_launch_at(cgd_graph *g, int pos);

/* Run the recorder eagerly at `pos` (no graph), keeping the graph's position
 * bookkeeping in step: the next cgd_graph_launch() continues at pos + 1.
 * Returns the recorder's result. */
int cgd_graph_run_eager(cgd_graph *g, int pos);

/* CGD_POS_PATCH, during recording only: the kernel launched `back` launches
 * before the last one on the capturing stream (0 = the last one), which takes
 * `n_args` arguments, takes argument `arg_index` from the position:
 *   CGD_ARG_INT: int argument = pos * mul + add
 *   CGD_ARG_PTR: pointer argument = base + (pos * mul + add) bytes
 * `base` is ignored for CGD_ARG_INT. The launchers below document n_args and
 * the argument indices of their kernels. At most CGD_MAX_PATCH marks per
 * graph, n_args <= CGD_MAX_ARGS. Returns 1 on success, 0 if not capturing,
 * the node is not a kernel, or out of slots. */
#define CGD_ARG_INT 0
#define CGD_ARG_PTR 1
#define CGD_MAX_PATCH 1024
#define CGD_MAX_ARGS 16
int cgd_mark_pos_arg(cgd_graph *g, int back, int n_args, int arg_index, int kind,
                     const void *base, long long mul, long long add);

/* Capture again at `pos`, folding the new graph into the existing executable
 * with cudaGraphExecUpdate when the topology allows (what re-capturing every
 * token costs; the old approach). The result is valid for one replay at
 * `pos` through cgd_graph_launch(); patches are not applied to it. Returns 1
 * on success. */
int cgd_graph_recapture(cgd_graph *g, int pos);

/* 1 while cgd_graph_capture() runs the recorder (for recorders that want to
 * skip marking in eager runs). */
int cgd_graph_capturing(const cgd_graph *g);

/* Statistics: nodes in the captured graph; kernel-node updates per replay
 * (distinct nodes with marked arguments, CGD_POS_PATCH). */
int cgd_graph_nodes(const cgd_graph *g);
int cgd_graph_patch_count(const cgd_graph *g);

/* ---- Position-aware decode kernels ------------------------------------------
 * Every launcher takes both `pos` (by value) and `d_pos` (device pointer):
 * d_pos != NULL wins. The kernels compute the same values either way, so the
 * two forms are interchangeable bit for bit. */

/* Set *d_pos = pos (one thread). */
int cgd_set_pos_launch(cudaStream_t s, int *d_pos, int pos);
/* *d_pos += 1 (one thread). */
int cgd_advance_pos_launch(cudaStream_t s, int *d_pos);

/* NEOX RoPE (pairs d, d + half) on q [n_heads][head_dim] and k
 * [n_kv_heads][head_dim] in place at position pos, then store k and v
 * ([n_kv_heads][head_dim] f32) as F16 into row pos of the caches
 * (k_cache/v_cache: [max_pos][n_kv_heads * head_dim] halves).
 * cos_tbl/sin_tbl: [max_pos][head_dim / 2]. head_dim even, <= 512. */
int cgd_rope_store_launch(cudaStream_t s, float *q, float *k, const float *v,
                          void *k_cache, void *v_cache,
                          const float *cos_tbl, const float *sin_tbl,
                          int n_heads, int n_kv_heads, int head_dim, int max_pos,
                          int pos, const int *d_pos);

/* Same, by-value form whose position-dependent arguments are all plain
 * values / pre-offset pointers (the engine's style), for CGD_POS_PATCH:
 * cos_row/sin_row point at row pos of the tables, k_row/v_row at row pos of
 * the caches. Argument indices for cgd_mark_pos_arg(): see CGD_ROPE_ARG_*. */
int cgd_rope_store_rows_launch(cudaStream_t s, float *q, float *k, const float *v,
                               void *k_row, void *v_row,
                               const float *cos_row, const float *sin_row,
                               int n_heads, int n_kv_heads, int head_dim);
#define CGD_ROPE_NARGS    10
#define CGD_ROPE_ARG_KROW 3
#define CGD_ROPE_ARG_VROW 4
#define CGD_ROPE_ARG_COS  5
#define CGD_ROPE_ARG_SIN  6

/* Decode attention over keys 0..pos (pos + 1 keys) of F16 caches laid out as
 * above, query heads [n_heads][head_dim] f32 -> out [n_heads][head_dim] f32.
 * G = n_heads / n_kv_heads query heads share a KV head. The key range is cut
 * into n_split equal parts (fixed at launch, so a graph stays valid as pos
 * grows); part s of n keys is [s * c, min(n, (s + 1) * c)), c = ceil(n / n_split).
 * partial: device scratch of cgd_attn_partial_floats() floats.
 * head_dim % 32 == 0, head_dim <= 256, 1 <= n_split <= 256.
 * With d_pos == NULL the split kernel takes n_keys = pos + 1 by value as
 * argument CGD_ATTN_ARG_NKEYS of CGD_ATTN_NARGS. The split kernel is the
 * first of the two launches (mark it with back = 1); the combine kernel does
 * not depend on the position. */
size_t cgd_attn_partial_floats(int n_heads, int head_dim, int n_split);
int cgd_attn_decode_launch(cudaStream_t s, float *out, const float *q,
                           const void *k_cache, const void *v_cache, float *partial,
                           int n_heads, int n_kv_heads, int head_dim, int n_split,
                           float scale, int pos, const int *d_pos);
#define CGD_ATTN_NARGS     11
#define CGD_ATTN_ARG_NKEYS 9

#ifdef __cplusplus
}
#endif
#endif /* PICOLM_CUDA_GRAPH_DECODE_H */
