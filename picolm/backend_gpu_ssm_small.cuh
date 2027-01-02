#ifndef BACKEND_GPU_SSM_SMALL_CUH
#define BACKEND_GPU_SSM_SMALL_CUH
/* ---------------------------------------------------------------------------
 * Gated delta rule (Qwen3.5/3.6 SSM layers) for batches of a few tokens, such as
 * a speculative verify batch.
 *
 * The chunked prefill kernels (backend_gpu_ssm_chunk2.cuh) pad every call to a
 * 64-token chunk: at n <= 8 one layer costs ~0.27 ms, about 8x a decode step's
 * recurrence. This kernel runs the decode recurrence
 * (picolm_ssm_recurrence_dec_kernel in backend_gpu_host_ssm.cu) over tokens
 * 0..n_tokens-1 in order, keeping each thread's slice of its state row in registers
 * across the tokens, so the state is read and written once per call.
 *
 * Inputs are those of the chunked path: conv holds the L2-normalised Q (with
 * q_scale), the L2-normalised K and the head-permuted V, one row per token at
 * conv_stride; gate_log and beta come from picolm_ssm_gate_beta_batch_kernel at
 * ab_stride; out receives [t][head][row] at out_stride. state is
 * [n_v_heads][row][col] and is updated in place. For the same inputs every state
 * element and output is computed with the same float operations in the same order
 * as a decode step, and a call over n tokens equals n calls over one token.
 *
 * Block (32, 4), grid (n_v_heads, 1, S_v / 32): a warp owns 8 rows, 4 lanes a row.
 * ------------------------------------------------------------------------- */

#define SSM_SMALL_MAX_TOKENS 8

static inline __device__ float ssm_small_shfl_xor4(float v, int mask) {
#if defined(__HIP__)
    return __shfl_xor(v, mask, 4);
#else
    return __shfl_xor_sync(0xffffffffu, v, mask, 4);
#endif
}

template <int S_v>
__global__ void __launch_bounds__(128)
ssm_recurrence_small_kernel(float *__restrict__ state, const float *__restrict__ conv,
                            const float *__restrict__ gate_log, const float *__restrict__ beta,
                            float *__restrict__ out, int n_tokens, int conv_stride,
                            int ab_stride, int out_stride, int qk_dim, int n_v_heads, int repeat)
{
    constexpr int GROUP = 4;
    constexpr int d4 = S_v / GROUP;
    __shared__ float qn[S_v], kn[S_v];

    const int head = blockIdx.x;
    if (head >= n_v_heads) return;
    const int tid = threadIdx.y * 32 + threadIdx.x;
    const int kh = head / repeat;
    const int sub = threadIdx.x % GROUP;
    const int row = (blockIdx.z * blockDim.y + threadIdx.y) * (32 / GROUP) + threadIdx.x / GROUP;

    float *st = state + (size_t)head * S_v * S_v + (size_t)row * S_v;
    float s[d4];
#pragma unroll
    for (int vv = 0; vv < d4; vv++) s[vv] = st[vv * GROUP + sub];

    for (int t = 0; t < n_tokens; t++) {
        const float *ct = conv + (size_t)t * conv_stride;
        for (int d = tid; d < S_v; d += 128) {
            qn[d] = ct[(size_t)kh * S_v + d];
            kn[d] = ct[(size_t)qk_dim + (size_t)kh * S_v + d];
        }
        __syncthreads();

        const float gate = gate_log[(size_t)t * ab_stride + head];
        const float ge = (gate < -50.0f) ? 0.0f : expf(gate);
        const float bh = beta[(size_t)t * ab_stride + head];
        const float v0 = ct[(size_t)2 * qk_dim + (size_t)head * S_v + row];

        float s_acc = 0.0f;
#pragma unroll
        for (int vv = 0; vv < d4; vv++) {
            const int c = vv * GROUP + sub;
            const float r = s[vv] * ge;
            s[vv] = r;
            s_acc = fmaf(r, kn[c], s_acc);
        }
        const float t1 = s_acc + ssm_small_shfl_xor4(s_acc, 1);
        const float sk_row = t1 + ssm_small_shfl_xor4(t1, 2);

        const float dv = (v0 - sk_row) * bh;

        float o_acc = 0.0f;
#pragma unroll
        for (int vv = 0; vv < d4; vv++) {
            const int c = vv * GROUP + sub;
            const float r = fmaf(kn[c], dv, s[vv]);
            s[vv] = r;
            o_acc = fmaf(r, qn[c], o_acc);
        }
        const float u1 = o_acc + ssm_small_shfl_xor4(o_acc, 1);
        const float out_row = u1 + ssm_small_shfl_xor4(u1, 2);

        if (sub == 0) out[(size_t)t * out_stride + (size_t)head * S_v + row] = out_row;
        __syncthreads();                  /* qn/kn are rewritten for the next token */
    }

#pragma unroll
    for (int vv = 0; vv < d4; vv++) st[vv * GROUP + sub] = s[vv];
}

#endif /* BACKEND_GPU_SSM_SMALL_CUH */
