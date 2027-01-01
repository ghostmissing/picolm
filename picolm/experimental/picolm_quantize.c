/* picolm_quantize.c - standalone GGUF -> GGUF quantizer (experimental).
 *
 *   picolm-quantize [options] in.gguf out.gguf [type]
 *   picolm-quantize collect -m model.gguf -f calib.txt -o imatrix.gguf
 *   picolm-quantize imatrix-info imatrix.gguf [--convert out.{gguf,dat}]
 *   picolm-quantize plan in.gguf --target-vram-gb N --ctx C [--imatrix f]
 *
 * Streaming: tensors are read from the mmap'd input one chunk of rows at a
 * time, dequantized to F32 with quant.c's dequantize_row(), quantized with
 * quant.c's quantizers and appended to the output, so memory use is a few MB
 * regardless of model size.
 *
 * Output types are the ones quant.c has a quantizer for: F32, F16, BF16,
 * Q8_0, Q4_0, IQ4_NL. quant.c only dequantizes the K-quants and the grid
 * IQ types (Q4_K, Q5_K, Q6_K, IQ3_S, IQ2_XS, ...), so they are accepted as
 * input but not produced here.
 *
 * Calibration (collect): the model is run through picolm's own CPU forward
 * pass, one token at a time. The binary is linked with -Wl,--wrap=matmul, so
 * every matmul() call from the model code passes through __wrap_matmul(),
 * which maps the weight pointer back to its GGUF tensor and accumulates
 * sum(x^2) of the input vector per column before calling the real matmul.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "picolm_quantize.h"
#include "../quant.h"
#include "../model.h"
#include "../tensor.h"
#include "../tokenizer.h"
#include "../qwen_tokenize.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#ifdef _OPENMP
#include <omp.h>
#endif

const char *gguf_type_name(uint32_t type);   /* model_gguf.c */

/* picolm.c provides this for the model code; picolm.o is not linked here. */
double get_time_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

/* =================================================================== GGUF reader */

typedef struct { const uint8_t *p, *end; int bad; } rd_t;

static int rd_need(rd_t *r, size_t n) {
    if (r->bad || (size_t)(r->end - r->p) < n) { r->bad = 1; return 0; }
    return 1;
}
static uint32_t rd_u32(rd_t *r) { uint32_t v = 0; if (rd_need(r, 4)) { memcpy(&v, r->p, 4); r->p += 4; } return v; }
static uint64_t rd_u64(rd_t *r) { uint64_t v = 0; if (rd_need(r, 8)) { memcpy(&v, r->p, 8); r->p += 8; } return v; }

static size_t scalar_size(uint32_t t) {
    switch (t) {
    case PQ_GGUF_U8: case PQ_GGUF_I8: case PQ_GGUF_BOOL: return 1;
    case PQ_GGUF_U16: case PQ_GGUF_I16: return 2;
    case PQ_GGUF_U32: case PQ_GGUF_I32: case PQ_GGUF_F32: return 4;
    case PQ_GGUF_U64: case PQ_GGUF_I64: case PQ_GGUF_F64: return 8;
    default: return 0;
    }
}

static void rd_skip_value(rd_t *r, uint32_t t, int depth) {
    if (depth > 4) { r->bad = 1; return; }
    if (t == PQ_GGUF_STR) {
        uint64_t n = rd_u64(r);
        if (rd_need(r, n)) r->p += n;
    } else if (t == PQ_GGUF_ARR) {
        uint32_t et = rd_u32(r);
        uint64_t n = rd_u64(r);
        size_t es = scalar_size(et);
        if (es) {
            if (n > (uint64_t)(r->end - r->p) / es) { r->bad = 1; return; }
            r->p += n * es;
        } else {
            for (uint64_t i = 0; i < n && !r->bad; i++) rd_skip_value(r, et, depth + 1);
        }
    } else {
        size_t s = scalar_size(t);
        if (!s) { r->bad = 1; return; }
        if (rd_need(r, s)) r->p += s;
    }
}

static char *rd_str(rd_t *r) {
    uint64_t n = rd_u64(r);
    if (!rd_need(r, n) || n > 65536) { r->bad = 1; return NULL; }
    char *s = malloc(n + 1);
    if (!s) { r->bad = 1; return NULL; }
    memcpy(s, r->p, n);
    s[n] = 0;
    r->p += n;
    return s;
}

int64_t pq_tensor_nrows(const pq_tensor_t *t) {
    int64_t r = 1;
    for (int d = 1; d < t->n_dims; d++) r *= t->ne[d];
    return r;
}

int64_t pq_tensor_nelem(const pq_tensor_t *t) { return t->ne[0] * pq_tensor_nrows(t); }

void pq_gguf_close(pq_gguf_t *g) {
    if (g->kv) for (int64_t i = 0; i < g->n_kv; i++) free(g->kv[i].key);
    if (g->t) for (int64_t i = 0; i < g->n_tensors; i++) free(g->t[i].name);
    free(g->kv);
    free(g->t);
    if (g->map && g->map != MAP_FAILED) munmap(g->map, g->size);
    memset(g, 0, sizeof(*g));
}

static size_t src_nbytes(uint32_t type, const int64_t *ne, int n_dims) {
    int64_t rows = 1;
    for (int d = 1; d < n_dims; d++) rows *= ne[d];
    size_t rs = gguf_type_row_size((gguf_type_t)type, (int)ne[0]);
    return rs * (size_t)rows;
}

int pq_gguf_open(pq_gguf_t *g, const char *path) {
    memset(g, 0, sizeof(*g));
    int fd = open(path, O_RDONLY);
    if (fd < 0) { fprintf(stderr, "%s: %s\n", path, strerror(errno)); return -1; }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 24) { close(fd); fprintf(stderr, "%s: too small\n", path); return -1; }
    g->size = (size_t)st.st_size;
    g->map = mmap(NULL, g->size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (g->map == MAP_FAILED) { g->map = NULL; return -1; }
    rd_t r = { g->map, g->map + g->size, 0 };
    if (memcmp(r.p, "GGUF", 4) != 0) { fprintf(stderr, "%s: not a GGUF file\n", path); goto fail; }
    r.p += 4;
    g->version = rd_u32(&r);
    if (g->version < 2 || g->version > 3) { fprintf(stderr, "%s: GGUF v%u unsupported\n", path, g->version); goto fail; }
    g->n_tensors = (int64_t)rd_u64(&r);
    g->n_kv = (int64_t)rd_u64(&r);
    if (g->n_kv < 0 || g->n_kv > 1000000 || g->n_tensors < 0 || g->n_tensors > 10000000) goto fail;
    g->kv = calloc((size_t)(g->n_kv ? g->n_kv : 1), sizeof(pq_kv_t));
    g->t = calloc((size_t)(g->n_tensors ? g->n_tensors : 1), sizeof(pq_tensor_t));
    if (!g->kv || !g->t) goto fail;
    g->alignment = 32;
    for (int64_t i = 0; i < g->n_kv; i++) {
        pq_kv_t *k = &g->kv[i];
        k->rec_off = (size_t)(r.p - g->map);
        k->key = rd_str(&r);
        k->vtype = rd_u32(&r);
        k->val_off = (size_t)(r.p - g->map);
        rd_skip_value(&r, k->vtype, 0);
        if (r.bad || !k->key) goto fail;
        k->rec_len = (size_t)(r.p - g->map) - k->rec_off;
        if (strcmp(k->key, "general.alignment") == 0 && k->vtype == PQ_GGUF_U32) {
            uint32_t a; memcpy(&a, g->map + k->val_off, 4);
            if (a && !(a & (a - 1))) g->alignment = a;
        }
    }
    for (int64_t i = 0; i < g->n_tensors; i++) {
        pq_tensor_t *t = &g->t[i];
        t->name = rd_str(&r);
        t->n_dims = (int)rd_u32(&r);
        if (r.bad || !t->name || t->n_dims < 1 || t->n_dims > PQ_MAX_DIMS) goto fail;
        for (int d = 0; d < PQ_MAX_DIMS; d++) t->ne[d] = 1;
        for (int d = 0; d < t->n_dims; d++) t->ne[d] = (int64_t)rd_u64(&r);
        t->type = rd_u32(&r);
        t->offset = rd_u64(&r);
        if (r.bad) goto fail;
        /* 208 is another id for Q8_0_R8 in the wild; picolm's loader maps it too */
        t->nbytes = src_nbytes(t->type == 208 ? (uint32_t)GGUF_TYPE_Q8_0_R8 : t->type, t->ne, t->n_dims);
    }
    size_t hdr = (size_t)(r.p - g->map);
    g->data_off = (hdr + g->alignment - 1) / g->alignment * g->alignment;
    /* A type whose size we cannot compute is still copied through: its size
     * is the distance to the next tensor (or the end of the file). */
    for (int64_t i = 0; i < g->n_tensors; i++) {
        pq_tensor_t *t = &g->t[i];
        if (t->nbytes) continue;
        uint64_t next = g->size - g->data_off;
        for (int64_t j = 0; j < g->n_tensors; j++)
            if (g->t[j].offset > t->offset && g->t[j].offset < next) next = g->t[j].offset;
        t->nbytes = next - t->offset;
        fprintf(stderr, "%s: %s has type %u of unknown size; assuming %llu bytes (copied unchanged)\n",
                path, t->name, t->type, (unsigned long long)t->nbytes);
    }
    for (int64_t i = 0; i < g->n_tensors; i++) {
        const pq_tensor_t *t = &g->t[i];
        if (t->nbytes == 0 || g->data_off + t->offset + t->nbytes > g->size) {
            fprintf(stderr, "%s: tensor %s (type %u) has unknown size or lies past the end\n",
                    path, t->name, t->type);
            goto fail;
        }
    }
    return 0;
fail:
    if (r.bad) fprintf(stderr, "%s: truncated or malformed header\n", path);
    pq_gguf_close(g);
    return -1;
}

int pq_gguf_find_tensor(const pq_gguf_t *g, const char *name) {
    for (int64_t i = 0; i < g->n_tensors; i++) if (strcmp(g->t[i].name, name) == 0) return (int)i;
    return -1;
}

int pq_gguf_find_kv(const pq_gguf_t *g, const char *key) {
    for (int64_t i = 0; i < g->n_kv; i++) if (strcmp(g->kv[i].key, key) == 0) return (int)i;
    return -1;
}

static int read_uint(const uint8_t *p, uint32_t t, uint64_t *out) {
    switch (t) {
    case PQ_GGUF_U8: case PQ_GGUF_BOOL: *out = p[0]; return 0;
    case PQ_GGUF_I8: *out = (uint64_t)(int64_t)(int8_t)p[0]; return 0;
    case PQ_GGUF_U16: { uint16_t v; memcpy(&v, p, 2); *out = v; return 0; }
    case PQ_GGUF_I16: { int16_t v; memcpy(&v, p, 2); *out = (uint64_t)(int64_t)v; return 0; }
    case PQ_GGUF_U32: { uint32_t v; memcpy(&v, p, 4); *out = v; return 0; }
    case PQ_GGUF_I32: { int32_t v; memcpy(&v, p, 4); *out = (uint64_t)(int64_t)v; return 0; }
    case PQ_GGUF_U64: case PQ_GGUF_I64: memcpy(out, p, 8); return 0;
    default: return -1;
    }
}

int pq_gguf_kv_uint(const pq_gguf_t *g, const char *key, uint64_t *out) {
    int k = pq_gguf_find_kv(g, key);
    if (k < 0) return -1;
    const uint8_t *p = g->map + g->kv[k].val_off;
    if (g->kv[k].vtype == PQ_GGUF_ARR) {
        /* per-layer arrays (e.g. head_count_kv): report the maximum */
        uint32_t et; uint64_t n;
        memcpy(&et, p, 4); memcpy(&n, p + 4, 8);
        size_t es = scalar_size(et);
        if (!es || n == 0) return -1;
        uint64_t best = 0;
        for (uint64_t i = 0; i < n; i++) {
            uint64_t v;
            if (read_uint(p + 12 + i * es, et, &v) != 0) return -1;
            if (v > best) best = v;
        }
        *out = best;
        return 0;
    }
    return read_uint(p, g->kv[k].vtype, out);
}

int pq_gguf_kv_str(const pq_gguf_t *g, const char *key, char *buf, size_t n) {
    int k = pq_gguf_find_kv(g, key);
    if (k < 0 || g->kv[k].vtype != PQ_GGUF_STR || n == 0) return -1;
    const uint8_t *p = g->map + g->kv[k].val_off;
    uint64_t len; memcpy(&len, p, 8);
    size_t c = len < n - 1 ? (size_t)len : n - 1;
    memcpy(buf, p + 8, c);
    buf[c] = 0;
    return 0;
}

int64_t pq_gguf_kv_arr_len(const pq_gguf_t *g, const char *key) {
    int k = pq_gguf_find_kv(g, key);
    if (k < 0 || g->kv[k].vtype != PQ_GGUF_ARR) return -1;
    uint64_t n; memcpy(&n, g->map + g->kv[k].val_off + 4, 8);
    return (int64_t)n;
}

const uint8_t *pq_gguf_tensor_data(const pq_gguf_t *g, int i) {
    return g->map + g->data_off + g->t[i].offset;
}

/* =================================================================== GGUF writer */

void pq_buf_free(pq_buf_t *b) { free(b->p); memset(b, 0, sizeof(*b)); }

void pq_buf_raw(pq_buf_t *b, const void *p, size_t n) {
    if (b->n + n > b->cap) {
        size_t cap = b->cap ? b->cap : 4096;
        while (cap < b->n + n) cap *= 2;
        uint8_t *q = realloc(b->p, cap);
        if (!q) { fprintf(stderr, "out of memory\n"); exit(1); }
        b->p = q;
        b->cap = cap;
    }
    memcpy(b->p + b->n, p, n);
    b->n += n;
}

static void buf_str(pq_buf_t *b, const char *s) {
    uint64_t n = strlen(s);
    pq_buf_raw(b, &n, 8);
    pq_buf_raw(b, s, n);
}
static void buf_u32(pq_buf_t *b, uint32_t v) { pq_buf_raw(b, &v, 4); }

void pq_kv_put_u32(pq_buf_t *b, const char *key, uint32_t v) {
    buf_str(b, key); buf_u32(b, PQ_GGUF_U32); buf_u32(b, v); b->count++;
}
void pq_kv_put_f32(pq_buf_t *b, const char *key, float v) {
    buf_str(b, key); buf_u32(b, PQ_GGUF_F32); pq_buf_raw(b, &v, 4); b->count++;
}
void pq_kv_put_str(pq_buf_t *b, const char *key, const char *v) {
    buf_str(b, key); buf_u32(b, PQ_GGUF_STR); buf_str(b, v); b->count++;
}
void pq_kv_put_str_arr(pq_buf_t *b, const char *key, const char *const *v, int n) {
    buf_str(b, key); buf_u32(b, PQ_GGUF_ARR); buf_u32(b, PQ_GGUF_STR);
    uint64_t c = (uint64_t)(n > 0 ? n : 0);
    pq_buf_raw(b, &c, 8);
    for (int i = 0; i < n; i++) buf_str(b, v[i]);
    b->count++;
}

static int write_pad(FILE *f, uint64_t pos, size_t align) {
    static const uint8_t z[64] = {0};
    uint64_t pad = (align - pos % align) % align;
    while (pad) {
        size_t c = pad > sizeof(z) ? sizeof(z) : (size_t)pad;
        if (fwrite(z, 1, c, f) != c) return -1;
        pad -= c;
    }
    return 0;
}

int pq_writer_begin(pq_writer_t *w, const char *path, const pq_buf_t *kv,
                    const pq_tensor_t *infos, int64_t n, size_t alignment) {
    memset(w, 0, sizeof(*w));
    w->alignment = alignment ? alignment : 32;
    w->n_tensors = n;
    w->nbytes = calloc((size_t)(n ? n : 1), sizeof(uint64_t));
    w->f = fopen(path, "wb");
    if (!w->f || !w->nbytes) { if (w->f) fclose(w->f); free(w->nbytes); perror(path); return -1; }
    pq_buf_t h = {0};
    pq_buf_raw(&h, "GGUF", 4);
    buf_u32(&h, 3);
    uint64_t nt = (uint64_t)n, nk = (uint64_t)kv->count;
    pq_buf_raw(&h, &nt, 8);
    pq_buf_raw(&h, &nk, 8);
    pq_buf_raw(&h, kv->p, kv->n);
    uint64_t off = 0;
    for (int64_t i = 0; i < n; i++) {
        const pq_tensor_t *t = &infos[i];
        buf_str(&h, t->name);
        buf_u32(&h, (uint32_t)t->n_dims);
        for (int d = 0; d < t->n_dims; d++) { uint64_t e = (uint64_t)t->ne[d]; pq_buf_raw(&h, &e, 8); }
        buf_u32(&h, t->type);
        pq_buf_raw(&h, &off, 8);
        w->nbytes[i] = t->nbytes;
        off += (t->nbytes + w->alignment - 1) / w->alignment * w->alignment;
    }
    int rc = fwrite(h.p, 1, h.n, w->f) == h.n ? 0 : -1;
    if (rc == 0) rc = write_pad(w->f, h.n, w->alignment);
    pq_buf_free(&h);
    if (rc) { w->err = 1; fclose(w->f); w->f = NULL; }
    return rc;
}

int pq_writer_data(pq_writer_t *w, const void *p, size_t n) {
    if (w->err || !w->f) return -1;
    while (n) {
        if (w->cur >= w->n_tensors) { w->err = 1; return -1; }
        uint64_t room = w->nbytes[w->cur] - w->cur_written;
        size_t c = n < room ? n : (size_t)room;
        if (c && fwrite(p, 1, c, w->f) != c) { w->err = 1; return -1; }
        w->cur_written += c;
        p = (const uint8_t *)p + c;
        n -= c;
        if (w->cur_written == w->nbytes[w->cur]) {
            if (write_pad(w->f, w->cur_written, w->alignment) != 0) { w->err = 1; return -1; }
            w->cur++;
            w->cur_written = 0;
        }
    }
    return 0;
}

int pq_writer_end(pq_writer_t *w) {
    int rc = w->err ? -1 : 0;
    /* zero-sized tensors at the end need no data */
    while (!rc && w->cur < w->n_tensors && w->nbytes[w->cur] == 0) w->cur++;
    if (w->cur != w->n_tensors) { fprintf(stderr, "writer: %lld of %lld tensors written\n",
                                          (long long)w->cur, (long long)w->n_tensors); rc = -1; }
    if (w->f && fclose(w->f) != 0) rc = -1;
    free(w->nbytes);
    memset(w, 0, sizeof(*w));
    return rc;
}

/* =================================================================== types */

int pq_type_can_quantize(uint32_t t) {
    switch (t) {
    case GGUF_TYPE_F32: case GGUF_TYPE_F16: case GGUF_TYPE_BF16:
    case GGUF_TYPE_Q8_0: case GGUF_TYPE_Q4_0: case GGUF_TYPE_IQ4_NL:
        return 1;
    default:
        return 0;
    }
}

/* Plain row-major types dequantize_row() decodes row by row. The row
 * interleaved repacks (_R4/_R8, Q4_0_4_4...) are copied through instead. */
int pq_type_can_read(uint32_t t) {
    switch (t) {
    case GGUF_TYPE_F32: case GGUF_TYPE_F16: case GGUF_TYPE_BF16:
    case GGUF_TYPE_Q4_0: case GGUF_TYPE_Q4_1: case GGUF_TYPE_Q5_0: case GGUF_TYPE_Q5_1:
    case GGUF_TYPE_Q8_0: case GGUF_TYPE_Q6_0:
    case GGUF_TYPE_Q2_K: case GGUF_TYPE_Q3_K: case GGUF_TYPE_Q4_K: case GGUF_TYPE_Q5_K:
    case GGUF_TYPE_Q6_K:
    case GGUF_TYPE_IQ4_NL: case GGUF_TYPE_IQ4_XS: case GGUF_TYPE_MXFP4:
    case GGUF_TYPE_IQ2_XXS: case GGUF_TYPE_IQ2_XS: case GGUF_TYPE_IQ2_S:
    case GGUF_TYPE_IQ3_XXS: case GGUF_TYPE_IQ3_S: case GGUF_TYPE_IQ1_S: case GGUF_TYPE_IQ1_M:
    case GGUF_TYPE_IQ2_K: case GGUF_TYPE_IQ3_K: case GGUF_TYPE_IQ4_K: case GGUF_TYPE_IQ6_K:
        return 1;
    default:
        return 0;
    }
}

const char *pq_type_name(uint32_t t) {
    switch (t) {
    case GGUF_TYPE_F32: return "f32";
    case GGUF_TYPE_F16: return "f16";
    case GGUF_TYPE_BF16: return "bf16";
    case GGUF_TYPE_Q8_0: return "q8_0";
    case GGUF_TYPE_Q4_0: return "q4_0";
    case GGUF_TYPE_IQ4_NL: return "iq4_nl";
    default: return gguf_type_name(t);
    }
}

int pq_type_from_name(const char *s) {
    char l[32];
    size_t i;
    for (i = 0; s[i] && i + 1 < sizeof(l); i++) l[i] = (char)tolower((unsigned char)s[i]);
    l[i] = 0;
    static const struct { const char *n; int t; } tab[] = {
        {"f32", GGUF_TYPE_F32}, {"f16", GGUF_TYPE_F16}, {"bf16", GGUF_TYPE_BF16},
        {"q8_0", GGUF_TYPE_Q8_0}, {"q4_0", GGUF_TYPE_Q4_0}, {"iq4_nl", GGUF_TYPE_IQ4_NL},
        /* known but not producible: reported as such */
        {"q4_k", GGUF_TYPE_Q4_K}, {"q5_k", GGUF_TYPE_Q5_K}, {"q6_k", GGUF_TYPE_Q6_K},
        {"q3_k", GGUF_TYPE_Q3_K}, {"q2_k", GGUF_TYPE_Q2_K}, {"iq3_s", GGUF_TYPE_IQ3_S},
        {"iq2_xs", GGUF_TYPE_IQ2_XS}, {"iq4_xs", GGUF_TYPE_IQ4_XS}, {"iq3_xxs", GGUF_TYPE_IQ3_XXS},
        {"iq2_xxs", GGUF_TYPE_IQ2_XXS}, {"q5_0", GGUF_TYPE_Q5_0}, {"q4_1", GGUF_TYPE_Q4_1},
        {NULL, 0}
    };
    for (int k = 0; tab[k].n; k++) if (strcmp(l, tab[k].n) == 0) return tab[k].t;
    return -1;
}

size_t pq_row_size(uint32_t t, int64_t n) {
    switch (t) {
    case GGUF_TYPE_F32: return (size_t)n * 4;
    case GGUF_TYPE_F16: case GGUF_TYPE_BF16: return (size_t)n * 2;
    case GGUF_TYPE_Q8_0: return n % 32 ? 0 : (size_t)(n / 32) * sizeof(block_q8_0);
    case GGUF_TYPE_Q4_0: return n % 32 ? 0 : (size_t)(n / 32) * sizeof(block_q4_0);
    case GGUF_TYPE_IQ4_NL: return n % 32 ? 0 : (size_t)(n / 32) * sizeof(block_iq4_nl);
    default: {
        int bs = gguf_type_block_size((gguf_type_t)t);
        if (bs <= 0 || n % bs) return 0;
        return gguf_type_row_size((gguf_type_t)t, (int)n);
    }
    }
}

double pq_type_bpw(uint32_t t) {
    int bs = gguf_type_block_size((gguf_type_t)t), qs = gguf_type_quant_size((gguf_type_t)t);
    if (t == GGUF_TYPE_BF16) return 16;
    if (bs <= 0 || qs <= 0) return 16;
    return 8.0 * qs / bs;
}

/* =================================================================== row quantization */

static uint16_t f32_to_bf16(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40);  /* NaN stays NaN */
    u += 0x7fffu + ((u >> 16) & 1);   /* round to nearest even */
    return (uint16_t)(u >> 16);
}

typedef void (*qfn_t)(const float *, void *, int);

static int block_fns(uint32_t t, qfn_t *q, size_t *bb) {
    switch (t) {
    case GGUF_TYPE_Q8_0:   *q = quantize_row_q8_0;   *bb = sizeof(block_q8_0);   return 1;
    case GGUF_TYPE_Q4_0:   *q = quantize_row_q4_0;   *bb = sizeof(block_q4_0);   return 1;
    case GGUF_TYPE_IQ4_NL: *q = quantize_row_iq4_nl; *bb = sizeof(block_iq4_nl); return 1;
    default: return 0;
    }
}

/* Weighted error of one 32-value block. All three block types start with
 * their fp16 scale, so the scale is at byte 0. */
static double block_err(uint32_t t, const float *x, const void *blk, const float *w) {
    float y[32];
    dequantize_row(blk, y, 32, (gguf_type_t)t);
    double e = 0;
    for (int j = 0; j < 32; j++) { double d = (double)x[j] - y[j]; e += (double)w[j] * d * d; }
    return e;
}

#define PQ_NCAND 16

/* Refine one block against weights w. Candidates: the stock block and the
 * stock quantizer applied to x clipped at c*amax for c in (0.6, 1]; every
 * candidate's scale is then refit by weighted least squares on its fixed
 * codes. The candidate with the smallest weighted error is kept, so the
 * result is never worse than the stock block under w (up to fp16 rounding
 * of the refit scale, which is re-checked). */
static void refine_block(uint32_t t, qfn_t q, size_t bb, const float *x, uint8_t *dst, const float *w) {
    uint8_t cand[64], best[64];
    float xc[32], y[32];
    memcpy(best, dst, bb);
    double best_e = block_err(t, x, best, w);
    float amax = 0;
    for (int j = 0; j < 32; j++) { float a = fabsf(x[j]); if (a > amax) amax = a; }
    if (amax == 0) return;
    for (int k = 0; k < PQ_NCAND; k++) {
        float c = 1.0f - 0.025f * (float)k, lim = c * amax;
        for (int j = 0; j < 32; j++) xc[j] = x[j] > lim ? lim : (x[j] < -lim ? -lim : x[j]);
        q(xc, cand, 32);
        uint16_t dh; memcpy(&dh, cand, 2);
        float d0 = fp16_to_fp32(dh);
        if (d0 == 0 || !isfinite(d0)) continue;
        dequantize_row(cand, y, 32, (gguf_type_t)t);
        double num = 0, den = 0;
        for (int j = 0; j < 32; j++) {
            double qv = (double)y[j] / d0;
            num += (double)w[j] * qv * x[j];
            den += (double)w[j] * qv * qv;
        }
        if (den > 0) {
            float d1 = (float)(num / den);
            if (isfinite(d1) && d1 != 0) { uint16_t h = fp32_to_fp16(d1); memcpy(cand, &h, 2); }
        }
        double e = block_err(t, x, cand, w);
        if (e < best_e) { best_e = e; memcpy(best, cand, bb); }
    }
    memcpy(dst, best, bb);
}

size_t pq_quantize_row(uint32_t t, const float *x, void *dst, int64_t n, const float *imp) {
    fp16_table_init();   /* idempotent; dequantize_row() reads block scales through it */
    size_t rs = pq_row_size(t, n);
    if (!rs || !pq_type_can_quantize(t)) return 0;
    if (t == GGUF_TYPE_F32) { memcpy(dst, x, (size_t)n * 4); return rs; }
    if (t == GGUF_TYPE_F16) {
        uint16_t *o = dst;
        for (int64_t j = 0; j < n; j++) o[j] = fp32_to_fp16(x[j]);
        return rs;
    }
    if (t == GGUF_TYPE_BF16) {
        uint16_t *o = dst;
        for (int64_t j = 0; j < n; j++) o[j] = f32_to_bf16(x[j]);
        return rs;
    }
    qfn_t q; size_t bb;
    if (!block_fns(t, &q, &bb)) return 0;
    q(x, dst, (int)n);
    if (!imp) return rs;
    float w[32];
    for (int64_t b = 0; b < n / 32; b++) {
        const float *xb = x + b * 32, *ib = imp + b * 32;
        double mean = 0;
        for (int j = 0; j < 32; j++) mean += ib[j];
        mean /= 32;
        if (!(mean > 0) || !isfinite(mean)) continue;
        /* a small floor keeps zero-importance columns from being ignored outright */
        for (int j = 0; j < 32; j++) w[j] = ib[j] + (float)(1e-3 * mean);
        refine_block(t, q, bb, xb, (uint8_t *)dst + b * bb, w);
    }
    return rs;
}

double pq_row_weighted_err(uint32_t t, const float *x, const void *qd, int64_t n, const float *w) {
    fp16_table_init();
    float *y = malloc((size_t)n * sizeof(float));
    if (!y) return -1;
    dequantize_row(qd, y, (int)n, (gguf_type_t)t);
    double e = 0;
    for (int64_t j = 0; j < n; j++) { double d = (double)x[j] - y[j]; e += (w ? w[j] : 1.0) * d * d; }
    free(y);
    return e;
}

/* =================================================================== type policy */

typedef struct { char *name; uint32_t type; } plan_line_t;

static int load_plan(const char *path, plan_line_t **out, int *n_out) {
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); return -1; }
    char line[1024];
    plan_line_t *v = NULL;
    int n = 0, cap = 0, rc = 0;
    while (fgets(line, sizeof(line), f)) {
        char *s = line;
        while (isspace((unsigned char)*s)) s++;
        if (*s == '#' || !*s) continue;
        char *eq = strchr(s, '=');
        if (!eq) continue;
        *eq = 0;
        char *ty = eq + 1;
        ty[strcspn(ty, " \t\r\n")] = 0;
        int t = pq_type_from_name(ty);
        if (t < 0) { fprintf(stderr, "plan: unknown type '%s'\n", ty); rc = -1; break; }
        if (n == cap) { cap = cap ? cap * 2 : 256; v = realloc(v, (size_t)cap * sizeof(*v)); if (!v) { rc = -1; break; } }
        v[n].name = strdup(s);
        v[n].type = (uint32_t)t;
        n++;
    }
    fclose(f);
    *out = v;
    *n_out = n;
    return rc;
}

/* Keep-type rule shared with the planner: see vram_planner.c */
static uint32_t fixed_type(const pq_tensor_t *t) {
    return pq_plan_keep_type(t->name, t->n_dims, t->ne, t->type);
}

static uint32_t choose_type(const pq_opts_t *o, const pq_tensor_t *t,
                            const plan_line_t *plan, int n_plan, const char **why) {
    *why = "";
    if (!pq_plan_is_quantizable(t->name, t->n_dims, t->ne)) { *why = "kept"; return fixed_type(t); }
    for (int i = 0; i < n_plan; i++)
        if (strcmp(plan[i].name, t->name) == 0) { *why = "plan"; return plan[i].type; }
    uint32_t ty = o->default_type;
    int is_out = strcmp(t->name, "output.weight") == 0;
    int is_emb = strcmp(t->name, "token_embd.weight") == 0;
    if (is_out) {
        if (o->output_type >= 0) ty = (uint32_t)o->output_type;
        else if (ty == GGUF_TYPE_Q4_0 || ty == GGUF_TYPE_IQ4_NL) { ty = GGUF_TYPE_Q8_0; *why = "output head"; }
    }
    if (is_emb && o->embd_type >= 0) ty = (uint32_t)o->embd_type;
    for (int i = 0; i < o->n_overrides; i++) {
        const char *eq = strrchr(o->overrides[i], '=');
        if (!eq) continue;
        size_t L = (size_t)(eq - o->overrides[i]);
        char pat[256];
        if (L >= sizeof(pat)) continue;
        memcpy(pat, o->overrides[i], L); pat[L] = 0;
        if (strstr(t->name, pat)) { int v = pq_type_from_name(eq + 1); if (v >= 0) { ty = (uint32_t)v; *why = "override"; } }
    }
    return ty;
}

/* =================================================================== planner glue */

static uint64_t kv_arch_uint(const pq_gguf_t *g, const char *arch, const char *suffix, uint64_t dflt) {
    char key[256];
    snprintf(key, sizeof(key), "%s.%s", arch, suffix);
    uint64_t v;
    return pq_gguf_kv_uint(g, key, &v) == 0 ? v : dflt;
}

static int run_planner(const pq_opts_t *o, const pq_gguf_t *g, plan_line_t **plan, int *n_plan) {
    char arch[64] = "llama";
    pq_gguf_kv_str(g, "general.architecture", arch, sizeof(arch));
    pq_plan_cfg_t c = {0};
    c.n_layer = (int)kv_arch_uint(g, arch, "block_count", 0);
    uint64_t n_embd = kv_arch_uint(g, arch, "embedding_length", 0);
    uint64_t n_head = kv_arch_uint(g, arch, "attention.head_count", 1);
    c.n_head_kv = (int)kv_arch_uint(g, arch, "attention.head_count_kv", n_head);
    uint64_t hd = n_head ? n_embd / n_head : 0;
    c.head_dim_k = (int)kv_arch_uint(g, arch, "attention.key_length", hd);
    c.head_dim_v = (int)kv_arch_uint(g, arch, "attention.value_length", hd);
    uint64_t fai = kv_arch_uint(g, arch, "full_attention_interval", 0);
    c.n_kv_layers = fai > 1 ? (int)(c.n_layer / fai) : c.n_layer;
    c.n_ctx = o->plan_ctx > 0 ? o->plan_ctx : 4096;
    c.kv_bytes_per_elem = o->kv_bytes_per_elem > 0 ? o->kv_bytes_per_elem : 2.0;
    const double G = 1024.0 * 1024.0 * 1024.0;
    c.target_bytes = o->target_vram_gb * G;
    c.reserve_bytes = (o->reserve_gb >= 0 ? o->reserve_gb : 1.0) * G;
    c.experts_on_host = o->experts_on_host;
    static const uint32_t lad[] = { GGUF_TYPE_IQ4_NL, GGUF_TYPE_Q8_0, GGUF_TYPE_F16 };
    c.ladder = lad;
    c.n_ladder = 3;

    int n = (int)g->n_tensors;
    pq_plan_tensor_t *pt = calloc((size_t)n, sizeof(*pt));
    if (!pt) return -1;
    for (int i = 0; i < n; i++) {
        pt[i].name = g->t[i].name;
        pt[i].n_dims = g->t[i].n_dims;
        memcpy(pt[i].ne, g->t[i].ne, sizeof(pt[i].ne));
        pt[i].src_type = g->t[i].type;
    }
    pq_plan_result_t r;
    int rc = pq_plan_run(pt, n, &c, o->imatrix, &r);
    fprintf(stderr, "plan: %s, %d layers (%d with KV), ctx %d: weights %.2f GiB + KV %.2f GiB + reserve %.2f GiB"
                    " = %.2f GiB of %.2f GiB%s (floor %.2f GiB, %d upgrades)\n",
            arch, c.n_layer, c.n_kv_layers, c.n_ctx, r.weights_bytes / G, r.kv_bytes / G,
            c.reserve_bytes / G, r.total_bytes / G, c.target_bytes / G,
            r.feasible ? "" : " -- DOES NOT FIT", r.min_total_bytes / G, r.n_upgraded);
    if (r.host_bytes > 0) fprintf(stderr, "plan: routed experts on host: %.2f GiB\n", r.host_bytes / G);
    if (o->plan_out && pq_plan_write(o->plan_out, pt, n, &r) != 0) fprintf(stderr, "plan: cannot write %s\n", o->plan_out);
    *plan = calloc((size_t)n, sizeof(plan_line_t));
    if (!*plan) { free(pt); return -1; }
    for (int i = 0; i < n; i++) { (*plan)[i].name = strdup(pt[i].name); (*plan)[i].type = pt[i].type; }
    *n_plan = n;
    free(pt);
    return rc;
}

/* =================================================================== quantize a file */

static int llama_ftype_of(uint32_t t) {
    switch (t) {
    case GGUF_TYPE_F32: return 0;
    case GGUF_TYPE_F16: return 1;
    case GGUF_TYPE_Q4_0: return 2;
    case GGUF_TYPE_Q8_0: return 7;
    case GGUF_TYPE_IQ4_NL: return 25;
    case GGUF_TYPE_BF16: return 32;
    default: return 1024;   /* "guessed" */
    }
}

int pq_quantize_file(const pq_opts_t *o) {
    fp16_table_init();   /* before the parallel loop */
    pq_gguf_t g;
    if (pq_gguf_open(&g, o->in_path) != 0) return 1;
    int ret = 1;
    plan_line_t *plan = NULL;
    int n_plan = 0;
    pq_tensor_t *out = NULL;
    uint8_t *mode = NULL;   /* 0 copy, 1 requantize */
    float *fbuf = NULL, *imp = NULL;
    uint8_t *qbuf = NULL;
    pq_buf_t kv = {0};

    if (o->plan_path && load_plan(o->plan_path, &plan, &n_plan) != 0) goto done;
    if (o->target_vram_gb > 0) {
        if (plan) { fprintf(stderr, "--plan and --target-vram-gb are exclusive\n"); goto done; }
        int prc = run_planner(o, &g, &plan, &n_plan);
        if (prc < 0) goto done;
        if (prc == 1) { fprintf(stderr, "error: no plan fits the budget\n"); ret = 2; goto done; }
        if (o->plan_only) { ret = 0; goto done; }
    }

    int64_t n = g.n_tensors;
    out = calloc((size_t)(n ? n : 1), sizeof(*out));
    mode = calloc((size_t)(n ? n : 1), 1);
    if (!out || !mode) goto done;
    size_t max_row = 0;
    int n_imat_used = 0, n_imat_missing = 0;
    for (int64_t i = 0; i < n; i++) {
        const pq_tensor_t *t = &g.t[i];
        const char *why;
        uint32_t ty = choose_type(o, t, plan, n_plan, &why);
        out[i] = *t;
        if (!pq_type_can_quantize(ty)) {
            if (ty != t->type)
                fprintf(stderr, "warning: %s: no %s quantizer in quant.c, keeping %s\n",
                        t->name, pq_type_name(ty), pq_type_name(t->type));
            ty = t->type;
        } else if (!pq_row_size(ty, t->ne[0])) {
            uint32_t f = fixed_type(t);
            fprintf(stderr, "warning: %s: row of %lld does not fit %s blocks, using %s\n",
                    t->name, (long long)t->ne[0], pq_type_name(ty), pq_type_name(f));
            ty = f;
        }
        if (ty != t->type && !pq_type_can_read(t->type)) {
            fprintf(stderr, "warning: %s: cannot dequantize %s row by row, copying\n", t->name, pq_type_name(t->type));
            ty = t->type;
        }
        int requant = ty != t->type;   /* same type: copy, never requantize a quantized source */
        out[i].type = ty;
        mode[i] = (uint8_t)requant;
        out[i].nbytes = requant ? pq_row_size(ty, t->ne[0]) * (uint64_t)pq_tensor_nrows(t) : t->nbytes;
        if ((size_t)t->ne[0] > max_row) max_row = (size_t)t->ne[0];
        if (requant && o->imatrix && pq_plan_is_quantizable(t->name, t->n_dims, t->ne) &&
            (ty == GGUF_TYPE_Q8_0 || ty == GGUF_TYPE_Q4_0 || ty == GGUF_TYPE_IQ4_NL)) {
            int nmat = t->n_dims >= 3 ? (int)t->ne[2] : 1;
            float *tmp = malloc((size_t)t->ne[0] * sizeof(float));
            if (tmp && pq_imatrix_importance(o->imatrix, t->name, nmat - 1, t->ne[0], tmp) == 0) n_imat_used++;
            else n_imat_missing++;
            free(tmp);
        }
        if (o->verbose)
            fprintf(stderr, "  %-48s %-7s -> %-7s %s\n", t->name, pq_type_name(t->type), pq_type_name(ty), why);
    }
    if (o->imatrix)
        fprintf(stderr, "imatrix: %d tensors weighted, %d quantized without an entry\n", n_imat_used, n_imat_missing);

    /* metadata: copy every KV except the two we rewrite */
    uint32_t main_type = o->default_type;
    for (int64_t i = 0; i < g.n_kv; i++) {
        const char *k = g.kv[i].key;
        if (!strcmp(k, "general.file_type") || !strcmp(k, "general.quantization_version") ||
            !strncmp(k, "quantize.imatrix.", 17))
            continue;
        pq_buf_raw(&kv, g.map + g.kv[i].rec_off, g.kv[i].rec_len);
        kv.count++;
    }
    pq_kv_put_u32(&kv, "general.quantization_version", 2);
    pq_kv_put_u32(&kv, "general.file_type", (uint32_t)llama_ftype_of(main_type));
    if (o->imatrix) {
        pq_kv_put_u32(&kv, "quantize.imatrix.entries_count", (uint32_t)o->imatrix->n);
        pq_kv_put_u32(&kv, "quantize.imatrix.chunks_count", (uint32_t)o->imatrix->chunk_count);
    }

    pq_writer_t w;
    if (pq_writer_begin(&w, o->out_path, &kv, out, n, g.alignment) != 0) goto done;

    const int64_t CHUNK_ELEMS = 1 << 22;
    fbuf = malloc((size_t)CHUNK_ELEMS * sizeof(float) + max_row * sizeof(float));
    qbuf = malloc((size_t)CHUNK_ELEMS * sizeof(float) + max_row * sizeof(float));
    imp = malloc(max_row * sizeof(float) + 4);
    if (!fbuf || !qbuf || !imp) { pq_writer_end(&w); goto done; }
    double t0 = get_time_ms();
    uint64_t in_total = 0, out_total = 0;
    for (int64_t i = 0; i < n; i++) {
        const pq_tensor_t *t = &g.t[i];
        const uint8_t *src = pq_gguf_tensor_data(&g, (int)i);
        in_total += t->nbytes;
        out_total += out[i].nbytes;
        if (!mode[i]) { pq_writer_data(&w, src, t->nbytes); continue; }
        int64_t ncol = t->ne[0], nrows = pq_tensor_nrows(t);
        int64_t rows_per_mat = t->n_dims >= 3 ? t->ne[1] : nrows;
        size_t srs = gguf_type_row_size((gguf_type_t)t->type, (int)ncol);
        size_t drs = pq_row_size(out[i].type, ncol);
        int use_imp = o->imatrix && pq_plan_is_quantizable(t->name, t->n_dims, t->ne) &&
                      (out[i].type == GGUF_TYPE_Q8_0 || out[i].type == GGUF_TYPE_Q4_0 || out[i].type == GGUF_TYPE_IQ4_NL);
        int64_t chunk = CHUNK_ELEMS / ncol;
        if (chunk < 1) chunk = 1;
        int cur_mat = -1, have_imp = 0;
        for (int64_t r0 = 0; r0 < nrows;) {
            int mat = (int)(r0 / rows_per_mat);
            int64_t rc = chunk;
            int64_t mat_end = (int64_t)(mat + 1) * rows_per_mat;
            if (r0 + rc > mat_end) rc = mat_end - r0;
            if (use_imp && mat != cur_mat) {
                have_imp = pq_imatrix_importance(o->imatrix, t->name, mat, ncol, imp) == 0;
                cur_mat = mat;
            }
            const float *ip = have_imp ? imp : NULL;
            #pragma omp parallel for schedule(dynamic, 4) num_threads(o->n_threads > 0 ? o->n_threads : 1)
            for (int64_t r = 0; r < rc; r++) {
                float *xr = fbuf + r * ncol;
                dequantize_row(src + (size_t)(r0 + r) * srs, xr, (int)ncol, (gguf_type_t)t->type);
                pq_quantize_row(out[i].type, xr, qbuf + (size_t)r * drs, ncol, ip);
            }
            if (pq_writer_data(&w, qbuf, (size_t)rc * drs) != 0) break;
            r0 += rc;
        }
        if (o->verbose) fprintf(stderr, "[%lld/%lld] %s -> %s\n", (long long)i + 1, (long long)n, t->name, pq_type_name(out[i].type));
    }
    if (pq_writer_end(&w) != 0) { fprintf(stderr, "error writing %s\n", o->out_path); goto done; }
    fprintf(stderr, "wrote %s: %.2f MiB -> %.2f MiB in %.1f s\n", o->out_path,
            in_total / 1048576.0, out_total / 1048576.0, (get_time_ms() - t0) / 1000.0);
    ret = 0;
done:
    for (int i = 0; i < n_plan; i++) free(plan[i].name);
    free(plan);
    free(out);
    free(mode);
    free(fbuf);
    free(qbuf);
    free(imp);
    pq_buf_free(&kv);
    pq_gguf_close(&g);
    return ret;
}

/* =================================================================== calibration collector */

void __real_matmul(float *out, const float *x, const void *W, int n, int d, gguf_type_t qtype);

typedef struct { const uint8_t *lo, *hi; int idx; } addr_range_t;

static struct {
    int              on;
    const pq_gguf_t *g;
    addr_range_t    *ranges;
    int              n_ranges;
    pq_imatrix_t    *im;
    pthread_mutex_t  mu;
    long             hits, misses, shape_skips;
} g_col = { .mu = PTHREAD_MUTEX_INITIALIZER };

static int cmp_range(const void *a, const void *b) {
    const addr_range_t *x = a, *y = b;
    return x->lo < y->lo ? -1 : x->lo > y->lo;
}

static const addr_range_t *find_range(const void *p) {
    int lo = 0, hi = g_col.n_ranges - 1;
    const uint8_t *q = p;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        if (q < g_col.ranges[mid].lo) hi = mid - 1;
        else if (q >= g_col.ranges[mid].hi) lo = mid + 1;
        else return &g_col.ranges[mid];
    }
    return NULL;
}

void __wrap_matmul(float *out, const float *x, const void *W, int n, int d, gguf_type_t qtype);
void __wrap_matmul(float *out, const float *x, const void *W, int n, int d, gguf_type_t qtype) {
    if (g_col.on && x && W) {
        const addr_range_t *r = find_range(W);
        pthread_mutex_lock(&g_col.mu);
        if (!r) g_col.misses++;
        else {
            const pq_tensor_t *t = &g_col.g->t[r->idx];
            if (t->ne[0] != n) g_col.shape_skips++;
            else {
                int nmat = 1, mat = 0;
                if (t->n_dims >= 3) {
                    nmat = (int)t->ne[2];
                    size_t per = (size_t)(t->nbytes / (uint64_t)nmat);
                    mat = per ? (int)((size_t)((const uint8_t *)W - r->lo) / per) : 0;
                }
                if (pq_imatrix_add(g_col.im, t->name, mat, nmat, x, n, 1) == 0) g_col.hits++;
            }
        }
        pthread_mutex_unlock(&g_col.mu);
    }
    __real_matmul(out, x, W, n, d, qtype);
}

/* The CPU decode path hands routed experts a Q8-quantized input (no float
 * matmul to observe). Their gate/up input is the router's input, so the
 * router statistics stand in for every expert of ffn_gate_exps/ffn_up_exps.
 * ffn_down_exps (input = the expert's own hidden state) stays uncovered. */
static void fill_expert_inputs(const pq_gguf_t *g, pq_imatrix_t *im) {
    int n0 = im->n;
    for (int i = 0; i < n0; i++) {
        const char *nm = im->e[i].name;
        const char *p = strstr(nm, "ffn_gate_inp.weight");
        if (!p || strstr(nm, "shexp")) continue;
        static const char *const sfx[] = { "ffn_gate_exps.weight", "ffn_up_exps.weight" };
        for (int s = 0; s < 2; s++) {
            char name[512];
            snprintf(name, sizeof(name), "%.*s%s", (int)(p - nm), nm, sfx[s]);
            int ti = pq_gguf_find_tensor(g, name);
            if (ti < 0 || g->t[ti].n_dims < 3 || pq_imatrix_get(im, name, 0, 0, 0)) continue;
            int64_t ncol = g->t[ti].ne[0];
            int nmat = (int)g->t[ti].ne[2];
            pq_imat_entry_t *src = &im->e[i];
            if (src->nval != ncol) continue;
            pq_imat_entry_t *e = pq_imatrix_get(im, name, ncol, nmat, 1);
            src = &im->e[i];   /* the array may have moved */
            if (!e) continue;
            for (int m = 0; m < nmat; m++) {
                memcpy(e->sums + (int64_t)m * ncol, src->sums, (size_t)ncol * sizeof(double));
                e->counts[m] = src->counts[0];
            }
        }
    }
}

static char *read_text(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return NULL; }
    fseek(f, 0, SEEK_END);
    long L = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (L < 0) { fclose(f); return NULL; }
    char *s = malloc((size_t)L + 1);
    if (!s || fread(s, 1, (size_t)L, f) != (size_t)L) { free(s); fclose(f); return NULL; }
    s[L] = 0;
    fclose(f);
    *len = (size_t)L;
    return s;
}

int pq_collect_imatrix(const char *model_path, const char *text_path,
                       int n_ctx, int max_chunks, int n_threads, pq_imatrix_t *out) {
    pq_gguf_t g;
    if (pq_gguf_open(&g, model_path) != 0) return -1;
    size_t tlen = 0;
    char *text = read_text(text_path, &tlen);
    if (!text) { pq_gguf_close(&g); return -1; }
    if (n_threads <= 0) n_threads = 1;
    if (n_ctx <= 1) n_ctx = 512;

    model_t *m = calloc(1, sizeof(model_t));
    int rc = -1;
    int *toks = NULL;
    tokenizer_t tk;
    qwen_enc_t qe;
    int use_qwen = 0, have_tok = 0;
    memset(&tk, 0, sizeof(tk));
    memset(&qe, 0, sizeof(qe));
    if (!m) goto out;
    model_set_ngl(0);
    if (model_load(m, model_path, n_ctx, KV_CACHE_F16, KV_CACHE_F16, 0, 0, n_threads) != 0) {
        fprintf(stderr, "collect: model_load failed\n");
        free(m); m = NULL;
        goto out;
    }
    tensor_set_threads(n_threads);
    tensor_threadpool_init(n_threads);
#ifdef _OPENMP
    omp_set_num_threads(n_threads);
#endif
    use_qwen = qwen_tokenize_should_use(m);
    if (use_qwen) {
        if (qwen_tokenize_init(&qe, m) != 0) goto out;
    } else {
        tokenizer_load(&tk, m);
    }
    have_tok = 1;
    int cap = (int)(tlen + 16);
    toks = malloc((size_t)cap * sizeof(int));
    if (!toks) goto out;
    int nt = use_qwen ? qwen_tokenize_encode(&qe, text, toks, cap)
                      : tokenizer_encode(&tk, text, toks, cap, 0);
    int bos = use_qwen ? qe.bos_id : (int)tk.bos_id;
    int n_chunks = nt / n_ctx;
    if (max_chunks > 0 && n_chunks > max_chunks) n_chunks = max_chunks;
    if (n_chunks < 1) {
        fprintf(stderr, "collect: %d tokens, need at least --ctx %d\n", nt, n_ctx);
        goto out;
    }

    /* weight address -> tensor */
    g_col.ranges = calloc((size_t)g.n_tensors, sizeof(addr_range_t));
    if (!g_col.ranges) goto out;
    const uint8_t *base = (const uint8_t *)m->mmap_addr + g.data_off;
    g_col.n_ranges = 0;
    for (int64_t i = 0; i < g.n_tensors; i++) {
        if (g.t[i].n_dims < 2) continue;
        addr_range_t *r = &g_col.ranges[g_col.n_ranges++];
        r->lo = base + g.t[i].offset;
        r->hi = r->lo + g.t[i].nbytes;
        r->idx = (int)i;
    }
    qsort(g_col.ranges, (size_t)g_col.n_ranges, sizeof(addr_range_t), cmp_range);
    g_col.g = &g;
    g_col.im = out;
    g_col.hits = g_col.misses = g_col.shape_skips = 0;

    fprintf(stderr, "collect: %d tokens, %d chunks of %d\n", nt, n_chunks, n_ctx);
    double t0 = get_time_ms();
    for (int c = 0; c < n_chunks; c++) {
        int *ct = toks + (size_t)c * n_ctx;
        if (bos >= 0 && m->tok_add_bos) ct[0] = bos;
        model_recurrent_state_reset(m);
        if (m->state.kv_block) memset(m->state.kv_block, 0, m->state.kv_size);
        g_col.on = 1;
        for (int p = 0; p < n_ctx; p++) {
            if (!model_forward(m, ct[p], p)) { g_col.on = 0; fprintf(stderr, "collect: forward failed\n"); goto out; }
        }
        g_col.on = 0;
        out->chunk_count++;
        fprintf(stderr, "collect: chunk %d/%d, %.1f s\n", c + 1, n_chunks, (get_time_ms() - t0) / 1000.0);
    }
    out->chunk_size = n_ctx;
    fill_expert_inputs(&g, out);
    {
        const char *slash = strrchr(text_path, '/');
        const char *bn = slash ? slash + 1 : text_path;   /* no directories in the file */
        char **d = realloc(out->datasets, (size_t)(out->n_datasets + 1) * sizeof(char *));
        if (d) { out->datasets = d; out->datasets[out->n_datasets++] = strdup(bn); }
    }
    fprintf(stderr, "collect: %d tensors, %ld matmul inputs recorded, %ld unmatched weight pointers, %ld shape mismatches\n",
            out->n, g_col.hits, g_col.misses, g_col.shape_skips);
    rc = out->n > 0 ? 0 : -1;
out:
    g_col.on = 0;
    free(g_col.ranges);
    g_col.ranges = NULL;
    g_col.n_ranges = 0;
    free(toks);
    if (have_tok) { if (use_qwen) qwen_tokenize_free(&qe); else tokenizer_free(&tk); }
    if (m) { model_free(m); free(m); }
    free(text);
    pq_gguf_close(&g);
    return rc;
}

/* =================================================================== CLI */
#ifndef PQ_NO_MAIN

static void usage(void) {
    fprintf(stderr,
"picolm-quantize - GGUF to GGUF quantizer\n"
"\n"
"  picolm-quantize [options] in.gguf out.gguf [type]\n"
"    type                 default tensor type (q8_0, q4_0, iq4_nl, f16, bf16, f32; default q8_0)\n"
"    --imatrix FILE       importance matrix (llama.cpp GGUF or legacy .dat)\n"
"    --output-type T      type of output.weight (default: q8_0 when type is 4-bit)\n"
"    --token-embedding-type T\n"
"    --tensor-type S=T    tensors whose name contains S get type T (repeatable)\n"
"    --plan FILE          per-tensor types from a plan file (name=type lines)\n"
"    --target-vram-gb N   plan types so weights + KV cache + reserve fit N GiB\n"
"    --ctx C              context length for the KV cache in the plan (default 4096)\n"
"    --kv-type f16|q8_0   KV cache type assumed by the plan (default f16)\n"
"    --reserve-gb R       compute/runtime reserve in the plan (default 1.0)\n"
"    --experts-on-host    routed experts do not count against VRAM\n"
"    --plan-out FILE      write the plan\n"
"    --plan-only          plan, do not quantize (out.gguf may be omitted)\n"
"    -j N                 threads (default: all cores)\n"
"    -v                   per-tensor log\n"
"\n"
"  picolm-quantize collect -m model.gguf -f calib.txt -o imatrix.gguf [--ctx 512] [--chunks N] [-j N]\n"
"    runs picolm's CPU forward pass over calib.txt and records sum(x^2) of every\n"
"    matmul input; output is GGUF, or the legacy format if the name ends in .dat\n"
"\n"
"  picolm-quantize imatrix-info FILE [--convert OUT]\n"
"\n"
"Produces: f32 f16 bf16 q8_0 q4_0 iq4_nl (importance weighting: q8_0 q4_0 iq4_nl).\n"
"Reads any non-interleaved type quant.c can dequantize (f16, bf16, q4_k, q6_k, iq3_s, ...).\n");
}

static int default_threads(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (int)n : 1;
}

static int cmd_collect(int argc, char **argv) {
    const char *model = NULL, *text = NULL, *outp = "imatrix.gguf";
    int ctx = 512, chunks = 0, threads = default_threads();
    for (int i = 0; i < argc; i++) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "-f") && i + 1 < argc) text = argv[++i];
        else if (!strcmp(argv[i], "-o") && i + 1 < argc) outp = argv[++i];
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--chunks") && i + 1 < argc) chunks = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-j") && i + 1 < argc) threads = atoi(argv[++i]);
        else { usage(); return 1; }
    }
    if (!model || !text) { usage(); return 1; }
    pq_imatrix_t im;
    pq_imatrix_init(&im);
    int rc = pq_collect_imatrix(model, text, ctx, chunks, threads, &im);
    if (rc == 0) rc = pq_imatrix_save(&im, outp);
    if (rc == 0) fprintf(stderr, "wrote %s (%d entries)\n", outp, im.n);
    pq_imatrix_free(&im);
    return rc ? 1 : 0;
}

static int cmd_info(int argc, char **argv) {
    if (argc < 1) { usage(); return 1; }
    pq_imatrix_t im;
    pq_imatrix_init(&im);
    if (pq_imatrix_load(&im, argv[0]) != 0) { fprintf(stderr, "cannot read %s\n", argv[0]); return 1; }
    printf("%d entries, %d chunks of %d\n", im.n, im.chunk_count, im.chunk_size);
    for (int i = 0; i < im.n_datasets; i++) printf("dataset: %s\n", im.datasets[i]);
    for (int i = 0; i < im.n; i++) {
        const pq_imat_entry_t *e = &im.e[i];
        double s = 0, mx = 0;
        for (int64_t j = 0; j < e->nval; j++) { s += e->sums[j]; if (e->sums[j] > mx) mx = e->sums[j]; }
        printf("%-48s ncols %-6lld nmat %-4d count %-8.0f mean %.4g max %.4g\n", e->name,
               (long long)(e->nval / e->nmat), e->nmat, e->counts[0],
               e->counts[0] > 0 ? s / e->nval / e->counts[0] : 0, e->counts[0] > 0 ? mx / e->counts[0] : 0);
    }
    int rc = 0;
    if (argc >= 3 && !strcmp(argv[1], "--convert")) {
        rc = pq_imatrix_save(&im, argv[2]);
        if (!rc) printf("wrote %s\n", argv[2]);
    }
    pq_imatrix_free(&im);
    return rc ? 1 : 0;
}

int main(int argc, char **argv) {
    if (argc < 2) { usage(); return 1; }
    if (!strcmp(argv[1], "collect")) return cmd_collect(argc - 2, argv + 2);
    if (!strcmp(argv[1], "imatrix-info")) return cmd_info(argc - 2, argv + 2);

    pq_opts_t o;
    memset(&o, 0, sizeof(o));
    o.default_type = GGUF_TYPE_Q8_0;
    o.output_type = o.embd_type = -1;
    o.n_threads = default_threads();
    o.reserve_gb = -1;
    const char *imat_path = NULL;
    const char *pos[3];
    int npos = 0;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        int more = i + 1 < argc;
        if (!strcmp(a, "--imatrix") && more) imat_path = argv[++i];
        else if (!strcmp(a, "--output-type") && more) { o.output_type = pq_type_from_name(argv[++i]); if (o.output_type < 0) { fprintf(stderr, "bad type\n"); return 1; } }
        else if (!strcmp(a, "--token-embedding-type") && more) { o.embd_type = pq_type_from_name(argv[++i]); if (o.embd_type < 0) { fprintf(stderr, "bad type\n"); return 1; } }
        else if (!strcmp(a, "--tensor-type") && more) { if (o.n_overrides < 64) o.overrides[o.n_overrides++] = argv[++i]; else i++; }
        else if (!strcmp(a, "--plan") && more) o.plan_path = argv[++i];
        else if (!strcmp(a, "--target-vram-gb") && more) o.target_vram_gb = atof(argv[++i]);
        else if (!strcmp(a, "--ctx") && more) o.plan_ctx = atoi(argv[++i]);
        else if (!strcmp(a, "--reserve-gb") && more) o.reserve_gb = atof(argv[++i]);
        else if (!strcmp(a, "--kv-type") && more) {
            const char *k = argv[++i];
            if (!strcmp(k, "f16")) o.kv_bytes_per_elem = 2.0;
            else if (!strcmp(k, "q8_0")) o.kv_bytes_per_elem = 34.0 / 32.0;
            else { fprintf(stderr, "--kv-type: f16 or q8_0\n"); return 1; }
        }
        else if (!strcmp(a, "--experts-on-host")) o.experts_on_host = 1;
        else if (!strcmp(a, "--plan-out") && more) o.plan_out = argv[++i];
        else if (!strcmp(a, "--plan-only")) o.plan_only = 1;
        else if (!strcmp(a, "-j") && more) o.n_threads = atoi(argv[++i]);
        else if (!strcmp(a, "-v")) o.verbose = 1;
        else if (!strcmp(a, "-h") || !strcmp(a, "--help")) { usage(); return 0; }
        else if (a[0] == '-') { fprintf(stderr, "unknown option %s\n", a); usage(); return 1; }
        else if (npos < 3) pos[npos++] = a;
        else { usage(); return 1; }
    }
    if (npos < 1 || (npos < 2 && !o.plan_only)) { usage(); return 1; }
    o.in_path = pos[0];
    o.out_path = npos >= 2 ? pos[1] : NULL;
    if (npos >= 3) {
        int t = pq_type_from_name(pos[2]);
        if (t < 0) { fprintf(stderr, "unknown type %s\n", pos[2]); return 1; }
        if (!pq_type_can_quantize((uint32_t)t)) {
            fprintf(stderr, "%s: quant.c has no quantizer for this type (only a dequantizer). "
                            "Supported: f32 f16 bf16 q8_0 q4_0 iq4_nl\n", pos[2]);
            return 1;
        }
        o.default_type = (uint32_t)t;
    }
    if (o.plan_only && o.target_vram_gb <= 0) { fprintf(stderr, "--plan-only needs --target-vram-gb\n"); return 1; }
    pq_imatrix_t im;
    pq_imatrix_init(&im);
    if (imat_path) {
        if (pq_imatrix_load(&im, imat_path) != 0) { fprintf(stderr, "cannot read imatrix %s\n", imat_path); return 1; }
        fprintf(stderr, "imatrix: %d entries, %d chunks\n", im.n, im.chunk_count);
        o.imatrix = &im;
    }
    int rc = pq_quantize_file(&o);
    pq_imatrix_free(&im);
    return rc;
}
#endif
