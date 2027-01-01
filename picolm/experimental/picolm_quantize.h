/* picolm_quantize.h - standalone GGUF -> GGUF quantizer (experimental).
 *
 * Three parts, one header:
 *   picolm_quantize.c  GGUF reader/writer, per-row quantization with optional
 *                      importance weights, the CLI, and the calibration
 *                      collector that records matmul inputs of picolm's own
 *                      CPU forward pass.
 *   imatrix.c          importance matrix in llama.cpp's formats (GGUF and the
 *                      legacy .dat binary), read and write.
 *   vram_planner.c     mixed-precision plan that fits a VRAM budget,
 *                      KV cache included, for dense and MoE shapes.
 *
 * Nothing here is linked into the picolm binary. Quantization itself reuses
 * the quantizers in quant.c; see pq_type_can_quantize() for the list.
 */
#ifndef PQ_QUANTIZE_TOOL_H
#define PQ_QUANTIZE_TOOL_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

/* ---- GGUF value types (gguf spec) ---- */
enum {
    PQ_GGUF_U8 = 0, PQ_GGUF_I8 = 1, PQ_GGUF_U16 = 2, PQ_GGUF_I16 = 3,
    PQ_GGUF_U32 = 4, PQ_GGUF_I32 = 5, PQ_GGUF_F32 = 6, PQ_GGUF_BOOL = 7,
    PQ_GGUF_STR = 8, PQ_GGUF_ARR = 9, PQ_GGUF_U64 = 10, PQ_GGUF_I64 = 11,
    PQ_GGUF_F64 = 12
};

#define PQ_MAX_DIMS 4

typedef struct {
    char     *name;
    int       n_dims;
    int64_t   ne[PQ_MAX_DIMS];   /* ne[0] = row length (innermost) */
    uint32_t  type;              /* gguf_type_t value */
    uint64_t  offset;            /* relative to the tensor data section */
    uint64_t  nbytes;
} pq_tensor_t;

typedef struct {
    char     *key;
    uint32_t  vtype;
    size_t    rec_off;   /* whole record (key len, key, type, value) in the file */
    size_t    rec_len;
    size_t    val_off;   /* value bytes (after the type field) */
} pq_kv_t;

typedef struct {
    uint8_t     *map;
    size_t       size;
    uint32_t     version;
    int64_t      n_kv;
    int64_t      n_tensors;
    pq_kv_t     *kv;
    pq_tensor_t *t;
    size_t       alignment;
    size_t       data_off;   /* start of the tensor data section */
} pq_gguf_t;

int  pq_gguf_open(pq_gguf_t *g, const char *path);       /* 0 ok */
void pq_gguf_close(pq_gguf_t *g);
int  pq_gguf_find_tensor(const pq_gguf_t *g, const char *name);   /* -1 if absent */
int  pq_gguf_find_kv(const pq_gguf_t *g, const char *key);        /* -1 if absent */
/* Any integer / bool KV as uint64. 0 ok, -1 absent or not an integer. */
int  pq_gguf_kv_uint(const pq_gguf_t *g, const char *key, uint64_t *out);
int  pq_gguf_kv_str(const pq_gguf_t *g, const char *key, char *buf, size_t n);
/* String array element count and element access (for imatrix.datasets). */
int64_t pq_gguf_kv_arr_len(const pq_gguf_t *g, const char *key);
const uint8_t *pq_gguf_tensor_data(const pq_gguf_t *g, int i);
int64_t pq_tensor_nrows(const pq_tensor_t *t);
int64_t pq_tensor_nelem(const pq_tensor_t *t);

/* ---- growable byte buffer + KV record encoders (writer side) ---- */
typedef struct { uint8_t *p; size_t n, cap; int64_t count; } pq_buf_t;
void pq_buf_free(pq_buf_t *b);
void pq_buf_raw(pq_buf_t *b, const void *p, size_t n);   /* does not bump count */
void pq_kv_put_u32(pq_buf_t *b, const char *key, uint32_t v);
void pq_kv_put_f32(pq_buf_t *b, const char *key, float v);
void pq_kv_put_str(pq_buf_t *b, const char *key, const char *v);
void pq_kv_put_str_arr(pq_buf_t *b, const char *key, const char *const *v, int n);

/* ---- streaming writer ----
 * pq_writer_begin() writes header, KV blob and tensor infos; tensor data is
 * then appended in the order the infos were given, each padded to alignment. */
typedef struct {
    FILE    *f;
    size_t   alignment;
    int64_t  n_tensors;
    int64_t  cur;         /* tensor being written */
    uint64_t cur_written;
    uint64_t *nbytes;
    int      err;
} pq_writer_t;

int pq_writer_begin(pq_writer_t *w, const char *path, const pq_buf_t *kv,
                    const pq_tensor_t *infos, int64_t n, size_t alignment);
int pq_writer_data(pq_writer_t *w, const void *p, size_t n);
int pq_writer_end(pq_writer_t *w);   /* 0 ok; checks sizes, closes the file */

/* ---- quantization ---- */
int    pq_type_can_quantize(uint32_t type);   /* output types we can produce */
int    pq_type_can_read(uint32_t type);       /* source types we can dequantize row-wise */
int    pq_type_from_name(const char *s);      /* -1 unknown */
const char *pq_type_name(uint32_t type);
size_t pq_row_size(uint32_t type, int64_t n); /* 0 if n is not a multiple of the block */
double pq_type_bpw(uint32_t type);            /* bits per weight */

/* Quantize one row of n floats. imp (length n, may be NULL) are per-column
 * importance weights: with them, each 32-value block is re-quantized from a
 * few clipped inputs and its scale refit by weighted least squares, keeping
 * whichever candidate has the smallest sum(imp * err^2). Without them the
 * stock quant.c quantizer output is returned unchanged. Returns bytes written. */
size_t pq_quantize_row(uint32_t type, const float *x, void *dst, int64_t n, const float *imp);

/* sum(w[j] * (x[j] - deq[j])^2) for a quantized row (w NULL = 1). */
double pq_row_weighted_err(uint32_t type, const float *x, const void *q, int64_t n, const float *w);

/* ---- importance matrix (imatrix.c) ---- */
typedef struct {
    char   *name;     /* weight tensor name, e.g. blk.0.attn_q.weight */
    int64_t nval;     /* row length * nmat */
    int     nmat;     /* 1, or the expert count of a 3-D tensor */
    double *sums;     /* [nval]  sum of x^2 per input column */
    double *counts;   /* [nmat]  rows accumulated per matrix */
} pq_imat_entry_t;

typedef struct {
    pq_imat_entry_t *e;
    int     n, cap;
    int     chunk_count;
    int     chunk_size;
    char  **datasets;
    int     n_datasets;
} pq_imatrix_t;

void pq_imatrix_init(pq_imatrix_t *im);
void pq_imatrix_free(pq_imatrix_t *im);
pq_imat_entry_t *pq_imatrix_get(pq_imatrix_t *im, const char *name, int64_t ncols, int nmat, int create);
/* Add nrows rows of x (each ncols long) to matrix `mat` of entry `name`. */
int  pq_imatrix_add(pq_imatrix_t *im, const char *name, int mat, int nmat,
                    const float *x, int64_t ncols, int64_t nrows);
/* Fill out[ncols] with the mean squared activation of matrix `mat` of tensor
 * `name` (sums / counts). Returns 0 on success, -1 if absent or mismatched. */
int  pq_imatrix_importance(const pq_imatrix_t *im, const char *name, int mat,
                           int64_t ncols, float *out);
/* Load either format (GGUF is detected by magic). 0 ok. */
int  pq_imatrix_load(pq_imatrix_t *im, const char *path);
/* Save GGUF (llama.cpp's current default) unless the path ends in ".dat". */
int  pq_imatrix_save(const pq_imatrix_t *im, const char *path);
int  pq_imatrix_save_gguf(const pq_imatrix_t *im, const char *path);
int  pq_imatrix_save_legacy(const pq_imatrix_t *im, const char *path);

/* ---- VRAM planner (vram_planner.c) ---- */
typedef struct {
    const char *name;
    int         n_dims;
    int64_t     ne[PQ_MAX_DIMS];
    uint32_t    src_type;
    float       sensitivity;   /* filled by the planner (>0); may be preset */
    uint32_t    type;          /* output: chosen type */
} pq_plan_tensor_t;

typedef struct {
    int     n_layer;
    int     n_ctx;
    int     n_head_kv;        /* per layer (uniform) */
    int     head_dim_k;
    int     head_dim_v;
    int     n_kv_layers;      /* layers that hold a KV cache (SSM-hybrids: fewer); 0 = n_layer */
    double  kv_bytes_per_elem;   /* 2 = f16, 1.0625 = q8_0 */
    double  target_bytes;     /* VRAM budget */
    double  reserve_bytes;    /* compute buffers / runtime overhead */
    int     experts_on_host;  /* 1: routed expert tensors do not count against VRAM */
    const uint32_t *ladder;   /* candidate types, lowest bpw first */
    int     n_ladder;
} pq_plan_cfg_t;

typedef struct {
    double weights_bytes;     /* counted against VRAM */
    double host_bytes;        /* experts kept on host (experts_on_host) */
    double kv_bytes;
    double total_bytes;       /* weights + kv + reserve */
    double min_total_bytes;   /* with every tensor at its lowest type */
    int    feasible;
    int    n_upgraded;
} pq_plan_result_t;

int  pq_plan_is_quantizable(const char *name, int n_dims, const int64_t *ne);
int  pq_plan_is_expert(const char *name);
/* Type a tensor keeps when it is not quantized (F32/BF16 with odd rows -> F16). */
uint32_t pq_plan_keep_type(const char *name, int n_dims, const int64_t *ne, uint32_t src);
/* importance matrix may be NULL. Returns 0 if a plan within budget exists
 * (result->feasible = 1), 1 if even the lowest plan exceeds it (tensors
 * are then left at the lowest types), -1 on bad input. */
int  pq_plan_run(pq_plan_tensor_t *t, int n, const pq_plan_cfg_t *cfg,
                 const pq_imatrix_t *im, pq_plan_result_t *res);
double pq_plan_kv_bytes(const pq_plan_cfg_t *cfg);
int  pq_plan_write(const char *path, const pq_plan_tensor_t *t, int n, const pq_plan_result_t *r);

/* ---- calibration collector (picolm_quantize.c, needs the model objects) ---- */
int  pq_collect_imatrix(const char *model_path, const char *text_path,
                        int n_ctx, int max_chunks, int n_threads, pq_imatrix_t *out);

/* ---- top-level quantize ---- */
typedef struct {
    const char *in_path;
    const char *out_path;
    uint32_t    default_type;
    int         output_type;      /* -1 = default rule */
    int         embd_type;        /* -1 = default rule */
    const char *overrides[64];    /* "substring=type" */
    int         n_overrides;
    const char *plan_path;        /* per-tensor plan file (name=type lines) */
    const pq_imatrix_t *imatrix;
    int         n_threads;
    int         verbose;
    /* planner */
    double      target_vram_gb;   /* > 0: plan within this budget */
    int         plan_ctx;
    double      reserve_gb;
    double      kv_bytes_per_elem;
    int         experts_on_host;
    const char *plan_out;         /* write the plan here */
    int         plan_only;
} pq_opts_t;

int pq_quantize_file(const pq_opts_t *o);

#endif
