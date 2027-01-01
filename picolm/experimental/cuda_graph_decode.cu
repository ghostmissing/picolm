/* cuda_graph_decode.cu: standalone CUDA-graph decode engine (experimental).
 * See cuda_graph_decode.h for the design; `make test-cuda-graph-decode`
 * checks and times it on a synthetic multi-layer decode loop. */
#include "experimental/cuda_graph_decode.h"
#include <cuda_fp16.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ---- Graph object ---------------------------------------------------------- */

typedef struct {
    cudaGraphNode_t node;
    int idx, kind, nargs;
    const char *base;
    long long mul, add;
    void *args[CGD_MAX_ARGS];
    union { int i; void *p; } val;
    cudaKernelNodeParams kp;
    int owner;           /* index of the first patch on the same node (holds args/kp) */
    int last;            /* last patch on its node: issues the update */
} cgd_patch;

struct cgd_graph {
    cudaStream_t stream;
    int mode;
    cgd_record_fn fn;
    void *user;
    int *d_pos;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    int capturing;
    int next_pos;        /* position of the next replay */
    int dev_pos_known;   /* *d_pos == next_pos once queued work has run */
    int nodes;
    int updated;         /* exec came from cgd_graph_recapture: one replay only */
    int stale;           /* that replay happened: recapture before the next one */
    cgd_patch *patches;  /* CGD_MAX_PATCH slots */
    int n_patch;
    int n_upd;           /* distinct patched nodes = node updates per replay */
    cgd_patch setp;      /* the "set position" head node (CGD_POS_DEVICE) */
    int have_setp;
    int set_val;         /* the set node's current argument, -1 = no-op */
};

__global__ void cgd_set_pos_kernel(int *d_pos, int pos) {
    if (pos >= 0) *d_pos = pos;
}
#define CGD_SET_NARGS 2

__global__ void cgd_advance_pos_kernel(int *d_pos) {
    *d_pos += 1;
}

extern "C" int cgd_set_pos_launch(cudaStream_t s, int *d_pos, int pos) {
    cgd_set_pos_kernel<<<1, 1, 0, s>>>(d_pos, pos);
    return cudaPeekAtLastError() == cudaSuccess;
}

extern "C" int cgd_advance_pos_launch(cudaStream_t s, int *d_pos) {
    cgd_advance_pos_kernel<<<1, 1, 0, s>>>(d_pos);
    return cudaPeekAtLastError() == cudaSuccess;
}

extern "C" cgd_graph *cgd_graph_create(cudaStream_t stream, int pos_mode, cgd_record_fn fn, void *user) {
    if (!stream || !fn || (pos_mode != CGD_POS_DEVICE && pos_mode != CGD_POS_PATCH)) return NULL;
    cgd_graph *g = (cgd_graph *)calloc(1, sizeof(*g));
    if (!g) return NULL;
    g->patches = (cgd_patch *)calloc(CGD_MAX_PATCH, sizeof(cgd_patch));
    if (!g->patches || cudaMalloc(&g->d_pos, sizeof(int)) != cudaSuccess) {
        free(g->patches); free(g);
        (void)cudaGetLastError();
        return NULL;
    }
    if (cudaMemsetAsync(g->d_pos, 0, sizeof(int), stream) != cudaSuccess) {
        cudaFree(g->d_pos); free(g->patches); free(g);
        (void)cudaGetLastError();
        return NULL;
    }
    g->stream = stream; g->mode = pos_mode; g->fn = fn; g->user = user;
    g->set_val = -1;
    return g;
}

static void drop_exec(cgd_graph *g) {
    if (g->exec) cudaGraphExecDestroy(g->exec);
    if (g->graph) cudaGraphDestroy(g->graph);
    g->exec = NULL; g->graph = NULL; g->nodes = 0; g->updated = 0; g->stale = 0;
    g->n_patch = 0; g->n_upd = 0; g->have_setp = 0;
}

extern "C" void cgd_graph_destroy(cgd_graph *g) {
    if (!g) return;
    drop_exec(g);
    cudaFree(g->d_pos);
    free(g->patches);
    free(g);
}

extern "C" int *cgd_graph_dpos(cgd_graph *g) { return g ? g->d_pos : NULL; }
extern "C" int cgd_graph_capturing(const cgd_graph *g) { return g && g->capturing; }
extern "C" int cgd_graph_nodes(const cgd_graph *g) { return g ? g->nodes : 0; }
extern "C" int cgd_graph_patch_count(const cgd_graph *g) { return g ? g->n_upd : 0; }

/* The kernel node `back` launches before the capture's current tail. */
static int capture_tail(cgd_graph *g, int back, cudaGraphNode_t *out) {
    cudaStreamCaptureStatus st;
    unsigned long long id;
    cudaGraph_t cg;
    const cudaGraphNode_t *deps = NULL;
    size_t nd = 0;
#if CUDART_VERSION >= 12000
    if (cudaStreamGetCaptureInfo(g->stream, &st, &id, &cg, &deps, &nd) != cudaSuccess) return 0;
#else
    if (cudaStreamGetCaptureInfo_v2(g->stream, &st, &id, &cg, &deps, &nd) != cudaSuccess) return 0;
#endif
    if (st != cudaStreamCaptureStatusActive || nd != 1) return 0;
    cudaGraphNode_t n = deps[0];
    for (int i = 0; i < back; i++) {
        cudaGraphNode_t d[2];
        size_t k = 2;
        if (cudaGraphNodeGetDependencies(n, d, &k) != cudaSuccess || k != 1) return 0;
        n = d[0];
    }
    cudaGraphNodeType t;
    if (cudaGraphNodeGetType(n, &t) != cudaSuccess || t != cudaGraphNodeTypeKernel) return 0;
    *out = n;
    return 1;
}

static int mark(cgd_graph *g, cgd_patch *p, int back, int n_args, int arg_index, int kind,
                const void *base, long long mul, long long add) {
    if (!g->capturing || n_args < 1 || n_args > CGD_MAX_ARGS || arg_index < 0 || arg_index >= n_args) return 0;
    if (kind != CGD_ARG_INT && kind != CGD_ARG_PTR) return 0;
    memset(p, 0, sizeof(*p));
    if (!capture_tail(g, back, &p->node)) return 0;
    p->idx = arg_index; p->kind = kind; p->nargs = n_args;
    p->base = (const char *)base; p->mul = mul; p->add = add;
    return 1;
}

extern "C" int cgd_mark_pos_arg(cgd_graph *g, int back, int n_args, int arg_index, int kind,
                                const void *base, long long mul, long long add) {
    if (!g || g->n_patch >= CGD_MAX_PATCH) return 0;
    if (!mark(g, &g->patches[g->n_patch], back, n_args, arg_index, kind, base, mul, add)) return 0;
    g->n_patch++;
    return 1;
}

/* After the capture: snapshot each marked node's argument pointers. They
 * point into the graph's own copy of the arguments, which lives as long as
 * g->graph. */
static int patch_prepare(cgd_patch *p) {
    if (cudaGraphKernelNodeGetParams(p->node, &p->kp) != cudaSuccess || !p->kp.kernelParams) return 0;
    for (int i = 0; i < p->nargs; i++) p->args[i] = p->kp.kernelParams[i];
    p->kp.kernelParams = p->args;
    p->kp.extra = NULL;
    return 1;
}

/* Set p's argument for `pos` in its owner's argument array (several patches
 * may target one node: the rope kernel has four); the last patch of a node
 * pushes the whole array with one cudaGraphExecKernelNodeSetParams. */
static int patch_apply(cgd_graph *g, cgd_patch *p, cgd_patch *owner, int pos) {
    const long long v = (long long)pos * p->mul + p->add;
    if (p->kind == CGD_ARG_INT) p->val.i = (int)v;
    else p->val.p = (void *)(p->base + v);
    owner->args[p->idx] = &p->val;
    if (!p->last) return 1;
    return cudaGraphExecKernelNodeSetParams(g->exec, owner->node, &owner->kp) == cudaSuccess;
}

/* Group patches by node (marks of one node are consecutive or not: any order). */
static int patch_group(cgd_graph *g) {
    g->n_upd = 0;
    for (int i = 0; i < g->n_patch; i++) {
        cgd_patch *p = &g->patches[i];
        p->owner = i;
        for (int j = 0; j < i; j++)
            if (g->patches[j].node == p->node) {
                if (g->patches[j].nargs != p->nargs) return 0;
                p->owner = g->patches[j].owner;
                break;
            }
        p->last = 1;
        for (int j = i + 1; j < g->n_patch; j++)
            if (g->patches[j].node == p->node) { p->last = 0; break; }
        g->n_upd += p->last;
    }
    return 1;
}

/* Record one token: [set position] body [advance] in CGD_POS_DEVICE mode. */
static int record(cgd_graph *g, int pos) {
    if (g->mode == CGD_POS_DEVICE) {
        if (!cgd_set_pos_launch(g->stream, g->d_pos, pos)) return 0;
        if (g->capturing) {
            if (!mark(g, &g->setp, 0, CGD_SET_NARGS, 1, CGD_ARG_INT, NULL, 1, 0)) return 0;
            g->have_setp = 1;
        }
    }
    if (!g->fn(g, g->stream, g->d_pos, pos, g->user)) return 0;
    if (g->mode == CGD_POS_DEVICE && !cgd_advance_pos_launch(g->stream, g->d_pos)) return 0;
    return 1;
}

static int capture(cgd_graph *g, int pos, cudaGraph_t *out) {
    *out = NULL;
    if (cudaStreamBeginCapture(g->stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    g->capturing = 1;
    g->n_patch = 0; g->have_setp = 0;
    int ok = record(g, pos);
    g->capturing = 0;
    cudaGraph_t graph = NULL;
    cudaError_t e = cudaStreamEndCapture(g->stream, &graph);
    if (!ok || e != cudaSuccess || !graph) {
        (void)cudaGetLastError();
        if (graph) cudaGraphDestroy(graph);
        g->n_patch = 0; g->have_setp = 0;
        return 0;
    }
    *out = graph;
    return 1;
}

static int finish(cgd_graph *g, cudaGraph_t graph, int pos) {
    size_t n = 0;
    cudaGraphGetNodes(graph, NULL, &n);
    g->nodes = (int)n;
    if (!patch_group(g)) return 0;
    for (int i = 0; i < g->n_patch; i++)
        if (g->patches[i].owner == i && !patch_prepare(&g->patches[i])) return 0;
    if (g->have_setp) {
        g->setp.owner = 0; g->setp.last = 1;
        if (!patch_prepare(&g->setp)) return 0;
    }
    g->set_val = pos;           /* the captured set node writes pos */
    g->next_pos = pos;
    g->dev_pos_known = 0;
    return 1;
}

extern "C" int cgd_graph_capture(cgd_graph *g, int pos) {
    if (!g || pos < 0) return 0;
    cudaGraph_t graph;
    /* capture() overwrites the patch list: the old executable goes either way. */
    const int ok = capture(g, pos, &graph);
    if (g->exec) cudaGraphExecDestroy(g->exec);
    if (g->graph) cudaGraphDestroy(g->graph);
    g->exec = NULL; g->graph = NULL; g->updated = 0; g->stale = 0;
    if (!ok) { drop_exec(g); return 0; }
    g->graph = graph;
#if CUDART_VERSION >= 12000
    cudaError_t e = cudaGraphInstantiate(&g->exec, graph, 0);
#else
    cudaError_t e = cudaGraphInstantiate(&g->exec, graph, NULL, NULL, 0);
#endif
    if (e != cudaSuccess || !finish(g, graph, pos)) {
        (void)cudaGetLastError();
        drop_exec(g);
        return 0;
    }
    return 1;
}

extern "C" int cgd_graph_recapture(cgd_graph *g, int pos) {
    if (!g || pos < 0) return 0;
    if (!g->exec) return cgd_graph_capture(g, pos) ? (g->updated = 1, 1) : 0;
    cudaGraph_t graph;
    if (!capture(g, pos, &graph)) { drop_exec(g); return 0; }
#if CUDART_VERSION >= 12000
    cudaGraphExecUpdateResultInfo info;
    cudaError_t e = cudaGraphExecUpdate(g->exec, graph, &info);
#else
    cudaGraphNode_t err_node; cudaGraphExecUpdateResult res;
    cudaError_t e = cudaGraphExecUpdate(g->exec, graph, &err_node, &res);
#endif
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        cudaGraphExecDestroy(g->exec);
        g->exec = NULL;
#if CUDART_VERSION >= 12000
        e = cudaGraphInstantiate(&g->exec, graph, 0);
#else
        e = cudaGraphInstantiate(&g->exec, graph, NULL, NULL, 0);
#endif
    }
    if (g->graph) cudaGraphDestroy(g->graph);
    g->graph = graph;
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        drop_exec(g);
        return 0;
    }
    size_t n = 0;
    cudaGraphGetNodes(graph, NULL, &n);
    g->nodes = (int)n;
    g->updated = 1; g->stale = 0;
    g->n_patch = 0; g->have_setp = 0;   /* node handles belong to the new graph only */
    g->next_pos = pos;
    return 1;
}

extern "C" int cgd_graph_launch(cgd_graph *g) {
    if (!g || !g->exec || g->stale) return 0;
    if (g->updated) {
        /* Captured at exactly this position: launch as is, once. */
        const int ok = cudaGraphLaunch(g->exec, g->stream) == cudaSuccess;
        g->updated = 0; g->stale = 1;
        g->next_pos++;
        g->dev_pos_known = 1;
        return ok;
    }
    const int pos = g->next_pos;
    if (g->have_setp) {
        const int want = g->dev_pos_known ? -1 : pos;
        /* Leave an armed set node alone if it already writes the right value. */
        if (g->set_val != want && !(g->dev_pos_known && g->set_val == pos)) {
            if (!patch_apply(g, &g->setp, &g->setp, want)) return 0;
            g->set_val = want;
        }
    }
    for (int i = 0; i < g->n_patch; i++)
        if (!patch_apply(g, &g->patches[i], &g->patches[g->patches[i].owner], pos)) return 0;
    if (cudaGraphLaunch(g->exec, g->stream) != cudaSuccess) return 0;
    g->next_pos = pos + 1;
    g->dev_pos_known = 1;
    return 1;
}

extern "C" int cgd_graph_launch_at(cgd_graph *g, int pos) {
    if (!g || pos < 0) return 0;
    g->next_pos = pos;
    g->dev_pos_known = 0;
    return cgd_graph_launch(g);
}

extern "C" int cgd_graph_run_eager(cgd_graph *g, int pos) {
    if (!g || pos < 0) return 0;
    int ok = record(g, pos);
    g->next_pos = pos + 1;
    g->dev_pos_known = (g->mode == CGD_POS_DEVICE) && ok;
    return ok;
}

/* ---- RoPE + KV store --------------------------------------------------------- */

__device__ __forceinline__ void
rope_store_body(float *q, float *k, const float *v, __half *k_row, __half *v_row,
                const float *cos_row, const float *sin_row,
                int n_heads, int n_kv_heads, int head_dim) {
    const int half = head_dim / 2;
    const int nq = n_heads * half, nk = n_kv_heads * half, nv = n_kv_heads * head_dim;
    const int total = nq + nk + nv;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        if (i < nq + nk) {
            const int is_k = i >= nq;
            const int j = is_k ? i - nq : i;
            const int h = j / half, d = j % half;
            float *x = (is_k ? k : q) + (size_t)h * head_dim;
            const float x1 = x[d], x2 = x[d + half];
            const float c = cos_row[d], s = sin_row[d];
            const float o1 = x1 * c - x2 * s, o2 = x1 * s + x2 * c;
            x[d] = o1; x[d + half] = o2;
            if (is_k) {
                k_row[(size_t)h * head_dim + d] = __float2half_rn(o1);
                k_row[(size_t)h * head_dim + d + half] = __float2half_rn(o2);
            }
        } else {
            const int j = i - nq - nk;
            v_row[j] = __float2half_rn(v[j]);
        }
    }
}

/* By-value form: arguments 3..6 are the position-dependent row pointers. */
__global__ void cgd_rope_store_rows_kernel(float *q, float *k, const float *v,
                                           __half *k_row, __half *v_row,
                                           const float *cos_row, const float *sin_row,
                                           int n_heads, int n_kv_heads, int head_dim) {
    rope_store_body(q, k, v, k_row, v_row, cos_row, sin_row, n_heads, n_kv_heads, head_dim);
}

__global__ void cgd_rope_store_kernel(float *q, float *k, const float *v,
                                      __half *k_cache, __half *v_cache,
                                      const float *cos_tbl, const float *sin_tbl,
                                      int n_heads, int n_kv_heads, int head_dim, int max_pos,
                                      int pos, const int *d_pos) {
    if (d_pos) pos = *d_pos;
    if (pos < 0 || pos >= max_pos) return;   /* out of the cache: write nothing */
    const size_t row = (size_t)n_kv_heads * head_dim;
    const int half = head_dim / 2;
    rope_store_body(q, k, v, k_cache + (size_t)pos * row, v_cache + (size_t)pos * row,
                    cos_tbl + (size_t)pos * half, sin_tbl + (size_t)pos * half,
                    n_heads, n_kv_heads, head_dim);
}

static int rope_grid(int n_heads, int n_kv_heads, int head_dim) {
    const int total = (n_heads + n_kv_heads) * (head_dim / 2) + n_kv_heads * head_dim;
    int b = (total + 255) / 256;
    return b < 1 ? 1 : (b > 1024 ? 1024 : b);
}

extern "C" int cgd_rope_store_launch(cudaStream_t s, float *q, float *k, const float *v,
                                     void *k_cache, void *v_cache,
                                     const float *cos_tbl, const float *sin_tbl,
                                     int n_heads, int n_kv_heads, int head_dim, int max_pos,
                                     int pos, const int *d_pos) {
    if (head_dim < 2 || (head_dim & 1) || head_dim > 512 || n_heads < 1 || n_kv_heads < 1) return 0;
    cgd_rope_store_kernel<<<rope_grid(n_heads, n_kv_heads, head_dim), 256, 0, s>>>(
        q, k, v, (__half *)k_cache, (__half *)v_cache, cos_tbl, sin_tbl,
        n_heads, n_kv_heads, head_dim, max_pos, pos, d_pos);
    return cudaPeekAtLastError() == cudaSuccess;
}

extern "C" int cgd_rope_store_rows_launch(cudaStream_t s, float *q, float *k, const float *v,
                                          void *k_row, void *v_row,
                                          const float *cos_row, const float *sin_row,
                                          int n_heads, int n_kv_heads, int head_dim) {
    if (head_dim < 2 || (head_dim & 1) || head_dim > 512 || n_heads < 1 || n_kv_heads < 1) return 0;
    cgd_rope_store_rows_kernel<<<rope_grid(n_heads, n_kv_heads, head_dim), 256, 0, s>>>(
        q, k, v, (__half *)k_row, (__half *)v_row, cos_row, sin_row, n_heads, n_kv_heads, head_dim);
    return cudaPeekAtLastError() == cudaSuccess;
}

/* ---- Decode attention with a fixed split count ---------------------------- */

#define CGD_ATTN_WARPS 4

extern "C" size_t cgd_attn_partial_floats(int n_heads, int head_dim, int n_split) {
    return (size_t)n_heads * n_split * (head_dim + 2);
}

/* Block (h, s): query head h over its part s of the n_keys keys. Each warp
 * takes keys k0 + w, k0 + w + 4, ... with an online softmax; the four warps
 * are merged in shared memory in a fixed order. Partial record per (h, s):
 * [m, l, acc[head_dim]] (m = -inf, l = 0, acc = 0 for an empty part). */
template <int DPL>
__global__ void __launch_bounds__(32 * CGD_ATTN_WARPS)
cgd_attn_split_kernel(float *partial, const float *q, const __half *kc, const __half *vc,
                      int n_heads, int n_kv_heads, int head_dim, int n_split, float scale,
                      int n_keys, const int *d_pos) {
    if (d_pos) n_keys = *d_pos + 1;
    const int h = blockIdx.x, s = blockIdx.y;
    const int kh = h / (n_heads / n_kv_heads);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int c = (n_keys + n_split - 1) / n_split;
    const int k0 = s * c;
    const int k1 = min(n_keys, k0 + c);
    const size_t row = (size_t)n_kv_heads * head_dim;

    float qr[DPL], acc[DPL];
    for (int j = 0; j < DPL; j++) { qr[j] = q[(size_t)h * head_dim + lane + 32 * j]; acc[j] = 0.0f; }
    float m = -INFINITY, l = 0.0f;
    for (int key = k0 + warp; key < k1; key += CGD_ATTN_WARPS) {
        const __half *kr = kc + (size_t)key * row + (size_t)kh * head_dim;
        const __half *vr = vc + (size_t)key * row + (size_t)kh * head_dim;
        float dot = 0.0f;
        for (int j = 0; j < DPL; j++) dot += qr[j] * __half2float(kr[lane + 32 * j]);
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, o);
        const float logit = dot * scale;
        const float mn = fmaxf(m, logit);
        const float corr = expf(m - mn);      /* m = -inf: 0 */
        const float p = expf(logit - mn);
        l = l * corr + p;
        for (int j = 0; j < DPL; j++) acc[j] = acc[j] * corr + p * __half2float(vr[lane + 32 * j]);
        m = mn;
    }

    __shared__ float sm_m[CGD_ATTN_WARPS], sm_l[CGD_ATTN_WARPS];
    __shared__ float sm_acc[CGD_ATTN_WARPS][32 * DPL];
    if (lane == 0) { sm_m[warp] = m; sm_l[warp] = l; }
    for (int j = 0; j < DPL; j++) sm_acc[warp][lane + 32 * j] = acc[j];
    __syncthreads();

    float M = -INFINITY;
    for (int w = 0; w < CGD_ATTN_WARPS; w++) M = fmaxf(M, sm_m[w]);
    float *rec = partial + ((size_t)h * n_split + s) * (head_dim + 2);
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float o = 0.0f;
        for (int w = 0; w < CGD_ATTN_WARPS; w++)
            if (sm_m[w] != -INFINITY) o += expf(sm_m[w] - M) * sm_acc[w][d];
        rec[2 + d] = o;
    }
    if (threadIdx.x == 0) {
        float L = 0.0f;
        for (int w = 0; w < CGD_ATTN_WARPS; w++)
            if (sm_m[w] != -INFINITY) L += expf(sm_m[w] - M) * sm_l[w];
        rec[0] = M;
        rec[1] = L;
    }
}

/* One block per head, head_dim threads: merge the n_split partial records in
 * order. A head with no keys at all (cannot happen for n_keys >= 1) gets 0. */
__global__ void cgd_attn_combine_kernel(float *out, const float *partial, int head_dim, int n_split) {
    const int h = blockIdx.x, d = threadIdx.x;
    const float *base = partial + (size_t)h * n_split * (head_dim + 2);
    float M = -INFINITY;
    for (int s = 0; s < n_split; s++) M = fmaxf(M, base[(size_t)s * (head_dim + 2)]);
    float L = 0.0f, o = 0.0f;
    for (int s = 0; s < n_split; s++) {
        const float *rec = base + (size_t)s * (head_dim + 2);
        if (rec[0] == -INFINITY) continue;
        const float w = expf(rec[0] - M);
        L += w * rec[1];
        o += w * rec[2 + d];
    }
    out[(size_t)h * head_dim + d] = L > 0.0f ? o / L : 0.0f;
}

extern "C" int cgd_attn_decode_launch(cudaStream_t s, float *out, const float *q,
                                      const void *k_cache, const void *v_cache, float *partial,
                                      int n_heads, int n_kv_heads, int head_dim, int n_split,
                                      float scale, int pos, const int *d_pos) {
    if (head_dim < 32 || head_dim % 32 || head_dim > 256 || n_split < 1 || n_split > 256) return 0;
    if (n_heads < 1 || n_kv_heads < 1 || n_heads % n_kv_heads) return 0;
    const dim3 grid(n_heads, n_split);
    const __half *kc = (const __half *)k_cache, *vc = (const __half *)v_cache;
    const int n_keys = pos + 1;
    switch (head_dim / 32) {
    case 1: cgd_attn_split_kernel<1><<<grid, 32 * CGD_ATTN_WARPS, 0, s>>>(partial, q, kc, vc, n_heads, n_kv_heads, head_dim, n_split, scale, n_keys, d_pos); break;
    case 2: cgd_attn_split_kernel<2><<<grid, 32 * CGD_ATTN_WARPS, 0, s>>>(partial, q, kc, vc, n_heads, n_kv_heads, head_dim, n_split, scale, n_keys, d_pos); break;
    case 4: cgd_attn_split_kernel<4><<<grid, 32 * CGD_ATTN_WARPS, 0, s>>>(partial, q, kc, vc, n_heads, n_kv_heads, head_dim, n_split, scale, n_keys, d_pos); break;
    case 8: cgd_attn_split_kernel<8><<<grid, 32 * CGD_ATTN_WARPS, 0, s>>>(partial, q, kc, vc, n_heads, n_kv_heads, head_dim, n_split, scale, n_keys, d_pos); break;
    default: return 0;   /* head_dim 96, 160, ...: not instantiated */
    }
    cgd_attn_combine_kernel<<<n_heads, head_dim, 0, s>>>(out, partial, head_dim, n_split);
    return cudaPeekAtLastError() == cudaSuccess;
}
