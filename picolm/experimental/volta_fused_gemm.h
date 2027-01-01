#ifndef PICOLM_VOLTA_FUSED_GEMM_H
#define PICOLM_VOLTA_FUSED_GEMM_H
/* Volta (sm_70) fused dequant + fp16 tensor-core GEMM for Q8_0 / Q4_K / Q6_K
 * weights (experimental, standalone; not used by the CLI or server yet).
 *
 *   y[s * ys + o] = xscale[s] * sum_i W[o][i] * X[s][i]
 *
 * W is the quantized weight matrix as stored in GGUF: O rows of row_bytes
 * bytes, each row I values. X is fp16 [S][I] (packed, 16-byte aligned rows),
 * xscale the per-row power-of-two factor vfg_f32_to_f16_launch() produced.
 *
 * Unlike the dequantise-then-GEMM path, the weights are never written to
 * global memory as fp16: every CTA loads the quantized bytes of its 256 x 32
 * weight tile, decodes them in registers and stores fp16 into shared memory,
 * where the same mma.m8n8k4 loop as picolm_h16_gemm_volta_t consumes them.
 * The decoded fp16 weights are bit-identical to quant.c's dequantize_row
 * rounded to fp16 (and to picolm_dequant_f16), and the accumulation order is
 * that of picolm_h16_gemm_volta_t, so y equals the dequantise + h16 GEMM
 * result bit for bit.
 *
 * Constraints (the launchers return 0 when they are not met):
 *   qtype 8 (Q8_0): I % 32 == 0; W 2-byte aligned, row_bytes == I / 32 * 34.
 *   qtype 12 (Q4_K): I % 256 == 0; W 16-byte aligned, row_bytes == I / 256 * 144.
 *   qtype 14 (Q6_K): I % 256 == 0; W 2-byte aligned, row_bytes == I / 256 * 210.
 *   X 16-byte aligned; any S >= 1, O >= 1; ys >= O (<= 0: O).
 */
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 1 if qtype (GGUF type id) has a fused kernel: 8 (Q8_0), 12 (Q4_K), 14 (Q6_K). */
int vfg_supported(int qtype);

/* Fused GEMM launch on `stream`. Returns 1 if launched, 0 if the shape,
 * type or alignment is not supported. */
int vfg_gemm_launch(cudaStream_t stream, float *y, const void *W, int qtype, int row_bytes,
                    const __half *X, const float *xscale, int S, int I, int O, int ys);

/* X [S][I] fp16 from f32 rows x_stride floats apart (<= 0: I). A row whose
 * max |x| exceeds 16384 is divided by a power of two (exact), stored in
 * xscale[s]; otherwise xscale[s] = 1. Same contract as picolm_f32_to_f16_rows. */
int vfg_f32_to_f16_launch(cudaStream_t stream, __half *dst, float *xscale, const float *x,
                          int S, int I, int x_stride);

#ifdef __cplusplus
}
#endif
#endif /* PICOLM_VOLTA_FUSED_GEMM_H */
