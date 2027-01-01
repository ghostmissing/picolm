#ifndef PICOLM_VOLTA_FUSED_OPS_H
#define PICOLM_VOLTA_FUSED_OPS_H
/* Fused per-layer elementwise / row ops for the fp16 tensor-core path
 * (experimental, standalone; not used by the CLI or server yet).
 *
 * Each launcher does in one kernel what the engine does today with two to
 * five launches and an f32 round trip through global memory:
 *
 *   vfo_rmsnorm_f16_launch      rmsnorm -> fp16 rows + power-of-two row scale
 *                               (picolm_gpu_rmsnorm_batched_kernel +
 *                                picolm_f32_to_f16_rows)
 *   vfo_add_rmsnorm_launch      x += r, then the same (residual add +
 *                               rmsnorm [+ fp16 cast])
 *   vfo_swiglu_f16_launch       h = silu(gate) * up -> fp16 rows + row scale
 *                               (picolm_silu_mul + picolm_f32_to_f16_rows)
 *   vfo_qk_norm_rope_kv_launch  per-head Q/K rmsnorm, RoPE (NEOX or pairwise,
 *                               partial rotary) and the K/V cache store (F16
 *                               or Q8_0) for S tokens (picolm_gpu_rmsnorm_qk_kernel
 *                               + picolm_gpu_rope_batched_kernel x2 +
 *                               kv pack / quant store x2)
 *
 * Every launcher performs the same float operations in the same order as the
 * separate kernels it replaces (the reductions use the same tree / warp
 * order, the fp16 stores the same rounding), so with the engine's build flags
 * (--fmad=false) the outputs are bit-identical to them;
 * tests/test_volta_fused_ops.cu checks that, and checks all of them against a
 * double CPU reference. One exception: the Q8_0 block scale. The engine's
 * picolm_gpu_kv_quant_store_kernel, built by nvcc 12.4 for sm_70, stores the
 * scale's low byte as the half's value truncated to an integer (0 for
 * d < 1) rather than the low byte of its bits, so its scales keep only the
 * top two mantissa bits; the fused store writes the correct bytes (details
 * in volta_fused_ops.cu). The q bytes are identical.
 *
 * The fp16 row contract is that of picolm_f32_to_f16_rows /
 * vfg_f32_to_f16_launch: dst [S][dim] packed; a row whose max |y| exceeds
 * 16384 (and is finite) is stored divided by a power of two (exact), the
 * factor goes to xscale[s]; otherwise xscale[s] = 1.
 *
 * All launchers return 1 if the kernel was launched, 0 if the shape or an
 * argument is not supported (nothing is launched then).
 */
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Reduction order of the row sum of squares. */
enum {
    VFO_RED_TREE = 0,  /* min(dim, 256) threads, shared-memory tree: as
                        * picolm_gpu_rmsnorm_batched_kernel (prefill, S >= 1);
                        * dim >= 256 or a power of two */
    VFO_RED_WARP = 1   /* min(round_up(dim, 32), 1024) threads, warp shuffles:
                        * as picolm_gpu_rmsnorm_kernel /
                        * picolm_gpu_add_rmsnorm_kernel (decode) */
};

/* y = x * (1 / sqrtf(mean(x^2) + eps)) * w, row s at x + s * x_stride
 * (x_stride <= 0: dim). Writes y to out (f32, rows out_stride apart, <= 0:
 * dim; may be NULL; may alias x) and/or to out16 [S][dim] with xscale[S]
 * (both NULL or both set). At least one of out / out16. */
int vfo_rmsnorm_f16_launch(cudaStream_t stream, float *out, __half *out16, float *xscale,
                           const float *x, const float *w, int S, int dim, int x_stride,
                           int out_stride, float eps, int red_mode);

/* x += r (in place; r rows also x_stride apart), then as vfo_rmsnorm_f16_launch
 * on the new x. out must not alias x; it may alias r. */
int vfo_add_rmsnorm_launch(cudaStream_t stream, float *out, __half *out16, float *xscale,
                           float *x, const float *r, const float *w, int S, int dim,
                           int x_stride, int out_stride, float eps, int red_mode);

/* h = (g / (1 + expf(-g))) * u for rows gate + s * g_stride, up + s * u_stride
 * (strides <= 0: I; a fused [S][2I] gate|up buffer is gate, up = gate + I,
 * strides 2I). h goes to h_out (f32, rows h_stride apart, <= 0: I; may be NULL;
 * may be gate itself) and to h16 [S][I] + xscale[S] (required).
 * For S <= 16 and I > 1024 rows are split over blocks that meet through a
 * static per-row device counter: do not run two such calls concurrently on
 * different streams. */
int vfo_swiglu_f16_launch(cudaStream_t stream, float *h_out, __half *h16, float *xscale,
                          const float *gate, const float *up, int S, int I,
                          int g_stride, int u_stride, int h_stride);

/* KV cache storage formats (the engine's kv_type numbering). */
enum { VFO_KV_F16 = 0, VFO_KV_Q8_0 = 1 };

typedef struct {
    /* Activations for S tokens at positions pos0 .. pos0 + S - 1, where pos0
     * is *d_start_pos if d_start_pos is set (read on the device, for graph
     * replay), else start_pos. */
    float *q;            /* [S] rows q_stride floats apart: n_heads * head_dim, rotated in place */
    float *k;            /* [S] rows k_stride apart: n_kv_heads * head_dim (written back only if write_k) */
    const float *v;      /* [S] rows v_stride apart (NULL: no V store) */
    int q_stride, k_stride, v_stride;      /* <= 0: packed */
    const float *wq, *wk; /* per-head rmsnorm weights [head_dim]; both NULL: no Q/K norm */
    float eps;
    int S, n_heads, n_kv_heads, head_dim;  /* head_dim: power of two, 32 .. 256 */
    /* RoPE: rope_type 1 NEOX (pairs d, d + half_dim), 0 pairwise (2i, 2i + 1),
     * -1 none. Tables [pos][half_dim]; half_dim <= head_dim / 2 (partial rotary:
     * the rest of the head passes through). */
    const float *cos_tbl, *sin_tbl;
    int half_dim, rope_type;
    int start_pos;
    const int *d_start_pos;
    int write_k;         /* also write the rotated K back to k */
    /* Cache rows: row for position p at cache + p * row_bytes, the layout of
     * one layer of the engine's device KV cache (F16: kv_dim * 2 bytes per
     * row; Q8_0: kv_dim / 32 * 34). */
    void *k_cache, *v_cache;
    size_t k_row_bytes, v_row_bytes;
    int k_type, v_type;  /* VFO_KV_F16 / VFO_KV_Q8_0 */
} vfo_qkv_args;

int vfo_qk_norm_rope_kv_launch(cudaStream_t stream, const vfo_qkv_args *a);

#ifdef __cplusplus
}
#endif
#endif /* PICOLM_VOLTA_FUSED_OPS_H */
