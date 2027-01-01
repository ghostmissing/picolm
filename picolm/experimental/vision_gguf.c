/*
 * picolm-vision: mmproj GGUF loader, image preprocessing and the public C API.
 *
 * The GGUF reader here is deliberately self-contained (mmap + bounds-checked
 * walk) instead of reusing model_gguf.c / quant.c: those pull in the whole
 * text-model engine and every SIMD kernel, while an mmproj file needs four
 * weight types (F32, F16, BF16, Q8_0).
 */
#define _GNU_SOURCE
#define PICOLM_VISION_INTERNAL
#include "vision.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* ---------------------------------------------------------------- helpers */

static void set_err(char *err, size_t n, const char *fmt, ...) {
    if (!err || !n) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, n, fmt, ap);
    va_end(ap);
}

double vision_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

float vg_fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t man = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else { /* subnormal */
            exp = 127 - 15 + 1;
            while (!(man & 0x400u)) { man <<= 1; exp--; }
            man &= 0x3ffu;
            bits = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (man << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

/* round to nearest even, saturating to +-65504 (no inf from large weights) */
uint16_t vg_f32_to_fp16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t ax = x & 0x7fffffffu;
    if (ax > 0x7f800000u) return (uint16_t)(sign | 0x7e00u); /* NaN */
    if (ax >= 0x477ff000u) return (uint16_t)(sign | 0x7bffu);  /* >= 65520 rounds to inf: saturate */
    if (ax < 0x38800000u) { /* zero / subnormal half: let the FPU round (RNE) */
        float fx;
        memcpy(&fx, &ax, 4);
        fx += 0.5f;
        uint32_t rb;
        memcpy(&rb, &fx, 4);
        return (uint16_t)(sign | (rb - 0x3f000000u));
    }
    uint32_t r = ax + 0xc8000fffu + ((ax >> 13) & 1u); /* rebias (-112 << 23) + RNE */
    return (uint16_t)(sign | (r >> 13));
}

static float bf16_to_f32(uint16_t b) {
    uint32_t bits = (uint32_t)b << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static size_t type_row_bytes(int type, int64_t n) {
    switch (type) {
    case VG_F32: return (size_t)n * 4;
    case VG_F16:
    case VG_BF16: return (size_t)n * 2;
    case VG_Q8_0: return (size_t)(n / 32) * 34;
    default: return 0;
    }
}

static const char *type_name(int type) {
    switch (type) {
    case VG_F32: return "F32";
    case VG_F16: return "F16";
    case VG_BF16: return "BF16";
    case VG_Q8_0: return "Q8_0";
    default: return "unsupported";
    }
}

void vg_row_to_f32(const vg_mat *w, int64_t row, float *dst) {
    const int64_t n = w->cols;
    const uint8_t *base = (const uint8_t *)w->data + type_row_bytes(w->type, n) * (size_t)row;
    switch (w->type) {
    case VG_F32:
        memcpy(dst, base, (size_t)n * 4);
        break;
    case VG_F16: {
        const uint16_t *p = (const uint16_t *)base;
        for (int64_t i = 0; i < n; i++) dst[i] = vg_fp16_to_f32(p[i]);
        break;
    }
    case VG_BF16: {
        const uint16_t *p = (const uint16_t *)base;
        for (int64_t i = 0; i < n; i++) dst[i] = bf16_to_f32(p[i]);
        break;
    }
    case VG_Q8_0:
        for (int64_t b = 0; b < n / 32; b++) {
            const uint8_t *blk = base + b * 34;
            uint16_t dh;
            memcpy(&dh, blk, 2);
            const float d = vg_fp16_to_f32(dh);
            const int8_t *q = (const int8_t *)(blk + 2);
            for (int j = 0; j < 32; j++) dst[b * 32 + j] = d * (float)q[j];
        }
        break;
    default:
        memset(dst, 0, (size_t)n * 4);
    }
}

void vg_mat_to_f32(const vg_mat *w, float *dst) {
    for (int64_t r = 0; r < w->rows; r++) vg_row_to_f32(w, r, dst + r * w->cols);
}

/* ------------------------------------------------------------ GGUF reader */

enum {
    GT_U8 = 0, GT_I8, GT_U16, GT_I16, GT_U32, GT_I32, GT_F32, GT_BOOL,
    GT_STR, GT_ARR, GT_U64, GT_I64, GT_F64
};

typedef struct {
    const uint8_t *p, *end;
    int bad;
} rd_t;

static int rd_need(rd_t *r, size_t n) {
    if (r->bad || (size_t)(r->end - r->p) < n) { r->bad = 1; return 0; }
    return 1;
}
static uint32_t rd_u32(rd_t *r) { uint32_t v = 0; if (rd_need(r, 4)) { memcpy(&v, r->p, 4); r->p += 4; } return v; }
static uint64_t rd_u64(rd_t *r) { uint64_t v = 0; if (rd_need(r, 8)) { memcpy(&v, r->p, 8); r->p += 8; } return v; }
static const char *rd_str(rd_t *r, size_t *len) {
    uint64_t n = rd_u64(r);
    if (!rd_need(r, (size_t)n) || n > (1u << 20)) { r->bad = 1; *len = 0; return ""; }
    const char *s = (const char *)r->p;
    r->p += n;
    *len = (size_t)n;
    return s;
}

static size_t gt_size(uint32_t t) {
    switch (t) {
    case GT_U8: case GT_I8: case GT_BOOL: return 1;
    case GT_U16: case GT_I16: return 2;
    case GT_U32: case GT_I32: case GT_F32: return 4;
    case GT_U64: case GT_I64: case GT_F64: return 8;
    default: return 0;
    }
}

static void rd_skip_value(rd_t *r, uint32_t t, int depth) {
    if (depth > 2) { r->bad = 1; return; }
    if (t == GT_STR) { size_t l; (void)rd_str(r, &l); return; }
    if (t == GT_ARR) {
        uint32_t et = rd_u32(r);
        uint64_t n = rd_u64(r);
        if (r->bad) return;
        size_t es = gt_size(et);
        if (es) {
            if (n > (uint64_t)(r->end - r->p) / es) { r->bad = 1; return; }
            r->p += es * n;
        } else {
            for (uint64_t i = 0; i < n && !r->bad; i++) rd_skip_value(r, et, depth + 1);
        }
        return;
    }
    size_t s = gt_size(t);
    if (!s) { r->bad = 1; return; }
    if (rd_need(r, s)) r->p += s;
}

typedef struct {
    const char *key;
    size_t key_len;
    uint32_t type;
    const uint8_t *val; /* start of value (after the type field) */
} gkv;

typedef struct {
    gkv *kv;
    int n_kv;
} gmeta;

static const gkv *meta_find(const gmeta *g, const char *key) {
    size_t l = strlen(key);
    for (int i = 0; i < g->n_kv; i++)
        if (g->kv[i].key_len == l && memcmp(g->kv[i].key, key, l) == 0) return &g->kv[i];
    return NULL;
}

static int meta_num(const gmeta *g, const char *key, double *out) {
    const gkv *k = meta_find(g, key);
    if (!k) return 0;
    const uint8_t *v = k->val;
    switch (k->type) {
    case GT_U8: *out = v[0]; return 1;
    case GT_I8: *out = (int8_t)v[0]; return 1;
    case GT_BOOL: *out = v[0] != 0; return 1;
    case GT_U16: { uint16_t x; memcpy(&x, v, 2); *out = x; return 1; }
    case GT_I16: { int16_t x; memcpy(&x, v, 2); *out = x; return 1; }
    case GT_U32: { uint32_t x; memcpy(&x, v, 4); *out = x; return 1; }
    case GT_I32: { int32_t x; memcpy(&x, v, 4); *out = x; return 1; }
    case GT_F32: { float x; memcpy(&x, v, 4); *out = x; return 1; }
    case GT_U64: { uint64_t x; memcpy(&x, v, 8); *out = (double)x; return 1; }
    case GT_I64: { int64_t x; memcpy(&x, v, 8); *out = (double)x; return 1; }
    case GT_F64: { double x; memcpy(&x, v, 8); *out = x; return 1; }
    default: return 0;
    }
}

static int meta_str(const gmeta *g, const char *key, char *out, size_t n) {
    const gkv *k = meta_find(g, key);
    if (!k || k->type != GT_STR) return 0;
    uint64_t l;
    memcpy(&l, k->val, 8);
    size_t c = (size_t)l < n - 1 ? (size_t)l : n - 1;
    memcpy(out, k->val + 8, c);
    out[c] = 0;
    return 1;
}

/* numeric array element i as double; returns count via *n when out == NULL */
static int meta_arr(const gmeta *g, const char *key, double *out, int max, int *n) {
    const gkv *k = meta_find(g, key);
    if (!k || k->type != GT_ARR) return 0;
    uint32_t et;
    uint64_t cnt;
    memcpy(&et, k->val, 4);
    memcpy(&cnt, k->val + 4, 8);
    size_t es = gt_size(et);
    if (!es) return 0;
    const uint8_t *p = k->val + 12;
    int c = cnt < (uint64_t)max ? (int)cnt : max;
    for (int i = 0; i < c; i++, p += es) {
        switch (et) {
        case GT_U8: case GT_BOOL: out[i] = p[0]; break;
        case GT_I8: out[i] = (int8_t)p[0]; break;
        case GT_U16: { uint16_t x; memcpy(&x, p, 2); out[i] = x; break; }
        case GT_I16: { int16_t x; memcpy(&x, p, 2); out[i] = x; break; }
        case GT_U32: { uint32_t x; memcpy(&x, p, 4); out[i] = x; break; }
        case GT_I32: { int32_t x; memcpy(&x, p, 4); out[i] = x; break; }
        case GT_F32: { float x; memcpy(&x, p, 4); out[i] = x; break; }
        case GT_U64: { uint64_t x; memcpy(&x, p, 8); out[i] = (double)x; break; }
        case GT_I64: { int64_t x; memcpy(&x, p, 8); out[i] = (double)x; break; }
        case GT_F64: memcpy(&out[i], p, 8); break;
        default: out[i] = 0;
        }
    }
    *n = (int)(cnt > 0x7fffffff ? 0x7fffffff : cnt);
    return 1;
}

static const vg_tensor *find_tensor(const vision_model *m, const char *name) {
    size_t l = strlen(name);
    for (int i = 0; i < m->n_tensors; i++)
        if (m->tensors[i].name_len == l && memcmp(m->tensors[i].name, name, l) == 0) return &m->tensors[i];
    return NULL;
}

/* Bind a tensor as a matrix [ne1][ne0] (1-D tensors become one row) and check
 * its shape. want1 = 0 means a 1-D tensor of want0 elements. */
static int bind(const vision_model *m, vg_mat *out, const char *name, int64_t want0, int64_t want1,
                int optional, char *err, size_t n) {
    const vg_tensor *t = find_tensor(m, name);
    memset(out, 0, sizeof(*out));
    if (!t) {
        if (optional) return 0;
        set_err(err, n, "missing tensor %s", name);
        return -1;
    }
    int64_t ne1 = t->n_dims > 1 ? t->ne[1] : 1;
    int extra = 0;
    for (int d = 2; d < t->n_dims; d++) extra |= t->ne[d] != 1;
    if (t->ne[0] != want0 || ne1 != (want1 ? want1 : 1) || extra) {
        set_err(err, n, "tensor %s has shape [%lld,%lld], expected [%lld,%lld]", name,
                (long long)t->ne[0], (long long)ne1, (long long)want0, (long long)(want1 ? want1 : 1));
        return -1;
    }
    if (t->type != VG_F32 && t->type != VG_F16 && t->type != VG_BF16 && t->type != VG_Q8_0) {
        set_err(err, n, "tensor %s has unsupported type %d (supported: F32, F16, BF16, Q8_0)", name, t->type);
        return -1;
    }
    out->rows = ne1;
    out->cols = t->ne[0];
    out->type = t->type;
    out->data = t->data;
    return 1;
}

void vision_model_free(vision_model *m) {
    if (!m) return;
    free(m->patch_w);
    free(m->layers);
    free(m->tensors);
    if (m->map && m->map != MAP_FAILED) munmap(m->map, m->map_len);
    memset(m, 0, sizeof(*m));
}

int vision_model_load(vision_model *m, const char *path, char *err, size_t en) {
    memset(m, 0, sizeof(*m));
    gmeta g = {0};
    int fd = open(path, O_RDONLY);
    if (fd < 0) { set_err(err, en, "cannot open %s: %s", path, strerror(errno)); return -1; }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 24) {
        set_err(err, en, "%s: not a GGUF file", path);
        close(fd);
        return -1;
    }
    m->map_len = (size_t)st.st_size;
    m->map = mmap(NULL, m->map_len, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m->map == MAP_FAILED) { m->map = NULL; set_err(err, en, "mmap failed: %s", strerror(errno)); return -1; }

    rd_t r = { (const uint8_t *)m->map, (const uint8_t *)m->map + m->map_len, 0 };
    if (memcmp(r.p, "GGUF", 4) != 0) { set_err(err, en, "%s: bad GGUF magic", path); goto fail; }
    r.p += 4;
    uint32_t version = rd_u32(&r);
    if (version < 2 || version > 3) { set_err(err, en, "unsupported GGUF version %u", version); goto fail; }
    uint64_t n_t = rd_u64(&r), n_kv = rd_u64(&r);
    if (n_t > 100000 || n_kv > 100000) { set_err(err, en, "implausible GGUF counts"); goto fail; }

    g.kv = calloc(n_kv ? n_kv : 1, sizeof(gkv));
    if (!g.kv) { set_err(err, en, "out of memory"); goto fail; }
    for (uint64_t i = 0; i < n_kv && !r.bad; i++) {
        gkv *k = &g.kv[g.n_kv++];
        k->key = rd_str(&r, &k->key_len);
        k->type = rd_u32(&r);
        k->val = r.p;
        rd_skip_value(&r, k->type, 0);
    }
    if (r.bad) { set_err(err, en, "truncated GGUF metadata"); goto fail; }

    m->tensors = calloc(n_t ? n_t : 1, sizeof(vg_tensor));
    if (!m->tensors) { set_err(err, en, "out of memory"); goto fail; }
    uint64_t *offs = calloc(n_t ? n_t : 1, sizeof(uint64_t));
    if (!offs) { set_err(err, en, "out of memory"); goto fail; }
    for (uint64_t i = 0; i < n_t && !r.bad; i++) {
        vg_tensor *t = &m->tensors[m->n_tensors++];
        t->name = rd_str(&r, &t->name_len);
        t->n_dims = (int)rd_u32(&r);
        if (t->n_dims < 1 || t->n_dims > 4) { r.bad = 1; break; }
        for (int d = 0; d < 4; d++) t->ne[d] = 1;
        for (int d = 0; d < t->n_dims; d++) {
            uint64_t v = rd_u64(&r);
            if (v == 0 || v > (1ull << 32)) r.bad = 1;
            t->ne[d] = (int64_t)v;
        }
        t->type = (int)rd_u32(&r);
        offs[i] = rd_u64(&r);
    }
    if (r.bad) { free(offs); set_err(err, en, "truncated or invalid GGUF tensor table"); goto fail; }

    double alignment = 32;
    meta_num(&g, "general.alignment", &alignment);
    size_t al = (size_t)alignment;
    if (al == 0 || (al & (al - 1))) al = 32;
    size_t hdr = (size_t)(r.p - (const uint8_t *)m->map);
    size_t data_start = (hdr + al - 1) / al * al;
    for (int i = 0; i < m->n_tensors; i++) {
        vg_tensor *t = &m->tensors[i];
        int64_t n_el = t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3];
        size_t bytes = type_row_bytes(t->type, t->ne[0]);
        if (t->type == VG_Q8_0 && t->ne[0] % 32) bytes = 0;
        /* unknown types are kept with data = NULL; bind() rejects them if used */
        if (bytes) bytes *= (size_t)(n_el / t->ne[0]);
        if (bytes && (offs[i] > m->map_len || data_start + offs[i] + bytes > m->map_len)) {
            free(offs);
            set_err(err, en, "tensor %.*s extends past end of file", (int)t->name_len, t->name);
            goto fail;
        }
        t->data = bytes ? (const uint8_t *)m->map + data_start + offs[i] : NULL;
    }
    free(offs);

    /* ---------------------------------------------------- hyperparameters */
    char s[128] = "";
    if (meta_str(&g, "general.architecture", s, sizeof(s)) && strcmp(s, "clip") != 0) {
        set_err(err, en, "general.architecture is '%s', expected 'clip' (an mmproj file)", s);
        goto fail;
    }
    double hv = 0;
    if (meta_num(&g, "clip.has_vision_encoder", &hv) && hv == 0) {
        set_err(err, en, "file has no vision encoder");
        goto fail;
    }
    if (!meta_str(&g, "clip.vision.projector_type", m->proj_name, sizeof(m->proj_name)) &&
        !meta_str(&g, "clip.projector_type", m->proj_name, sizeof(m->proj_name))) {
        set_err(err, en, "no clip.projector_type in file");
        goto fail;
    }
    if (strcmp(m->proj_name, "qwen3vl_merger") == 0) {
        m->proj = VISION_PROJ_QWEN3VL;
    } else {
        set_err(err, en, "projector type '%s' is not supported (supported: qwen3vl_merger)", m->proj_name);
        goto fail;
    }

    struct { const char *key; int *dst; } req[] = {
        { "clip.vision.embedding_length", &m->n_embd },
        { "clip.vision.feed_forward_length", &m->n_ff },
        { "clip.vision.block_count", &m->n_layer },
        { "clip.vision.attention.head_count", &m->n_head },
        { "clip.vision.patch_size", &m->patch },
        { "clip.vision.image_size", &m->image_size },
        { "clip.vision.projection_dim", &m->proj_dim },
    };
    for (size_t i = 0; i < sizeof(req) / sizeof(req[0]); i++) {
        double v;
        if (!meta_num(&g, req[i].key, &v) || v < 1 || v > 1e6) {
            set_err(err, en, "missing or invalid %s", req[i].key);
            goto fail;
        }
        *req[i].dst = (int)v;
    }
    double v = 2;
    meta_num(&g, "clip.vision.spatial_merge_size", &v);
    m->merge = (int)v;
    if (m->merge != 2) { set_err(err, en, "spatial_merge_size %d not supported (only 2)", m->merge); goto fail; }
    v = 1e-6;
    meta_num(&g, "clip.vision.attention.layer_norm_epsilon", &v);
    m->eps = (float)v;
    if (m->n_embd % m->n_head) { set_err(err, en, "embedding_length not divisible by head_count"); goto fail; }
    m->d_head = m->n_embd / m->n_head;
    if (m->d_head % 4) { set_err(err, en, "head dim %d must be a multiple of 4 for 2D RoPE", m->d_head); goto fail; }
    double hk = 0;
    if (meta_num(&g, "clip.vision.attention.head_count_kv", &hk) && (int)hk != m->n_head) {
        set_err(err, en, "grouped-query vision attention is not supported");
        goto fail;
    }
    double ug = 0, us = 0;
    meta_num(&g, "clip.use_gelu", &ug);
    meta_num(&g, "clip.use_silu", &us);
    if (!ug || us) { set_err(err, en, "only GELU vision MLPs are supported (clip.use_gelu)"); goto fail; }
    {
        double arr[3];
        int cnt = 0;
        for (int c = 0; c < 3; c++) { m->mean[c] = 0.5f; m->std[c] = 0.5f; }
        if (meta_arr(&g, "clip.vision.image_mean", arr, 3, &cnt) && cnt == 3)
            for (int c = 0; c < 3; c++) m->mean[c] = (float)arr[c];
        if (meta_arr(&g, "clip.vision.image_std", arr, 3, &cnt) && cnt == 3)
            for (int c = 0; c < 3; c++) m->std[c] = (float)arr[c];
        for (int c = 0; c < 3; c++)
            if (!(m->std[c] > 0)) { set_err(err, en, "invalid image_std"); goto fail; }
    }
    {
        int cnt = 0;
        double ds[256];
        if (meta_arr(&g, "clip.vision.is_deepstack_layers", ds, 256, &cnt)) {
            for (int i = 0; i < cnt && i < 256; i++)
                if (ds[i] != 0) { set_err(err, en, "deepstack layers are not supported yet"); goto fail; }
        }
    }
    {
        const int area = m->patch * m->patch * m->merge * m->merge;
        /* llama.cpp's Qwen-VL limits: 8..4096 tokens, optional model keys, then the
         * default cap of 46x46 merged tokens (callers may override both). */
        m->min_pixels = 8 * area;
        m->max_pixels = 4096 * area;
        double px;
        if (meta_num(&g, "clip.vision.image_min_pixels", &px) && px >= 1 && px < 2e9) m->min_pixels = (int)px;
        if (meta_num(&g, "clip.vision.image_max_pixels", &px) && px >= 1 && px < 2e9) m->max_pixels = (int)px;
        if (m->max_pixels > 46 * 46 * area) m->max_pixels = 46 * 46 * area;
        if (m->min_pixels > m->max_pixels) m->min_pixels = m->max_pixels;
    }

    /* ------------------------------------------------------------ tensors */
    const int E = m->n_embd, F = m->n_ff, P = m->patch;
    {
        const vg_tensor *p0 = find_tensor(m, "v.patch_embd.weight");
        const vg_tensor *p1 = find_tensor(m, "v.patch_embd.weight.1");
        if (!p0) { set_err(err, en, "missing tensor v.patch_embd.weight"); goto fail; }
        const vg_tensor *ps[2] = { p0, p1 };
        const int64_t K = 3LL * P * P;
        m->patch_w = calloc((size_t)(K * E), sizeof(float));
        float *tmp = malloc((size_t)P * sizeof(float));
        if (!m->patch_w || !tmp) { free(tmp); set_err(err, en, "out of memory"); goto fail; }
        for (int k = 0; k < 2; k++) {
            const vg_tensor *t = ps[k];
            if (!t) continue;
            if (t->n_dims != 4 || t->ne[0] != P || t->ne[1] != P || t->ne[2] != 3 || t->ne[3] != E ||
                (t->type != VG_F32 && t->type != VG_F16 && t->type != VG_BF16)) {
                free(tmp);
                set_err(err, en, "patch embedding has unexpected shape or type");
                goto fail;
            }
            vg_mat row = { K * E / P, P, t->type, t->data };
            for (int64_t rr = 0; rr < row.rows; rr++) {
                vg_row_to_f32(&row, rr, tmp);
                for (int j = 0; j < P; j++) m->patch_w[rr * P + j] += tmp[j];
            }
        }
        free(tmp);
    }
    if (bind(m, &m->patch_b, "v.patch_embd.bias", E, 0, 0, err, en) < 0) goto fail;
    {
        const vg_tensor *t = find_tensor(m, "v.position_embd.weight");
        if (!t || t->n_dims != 2 || t->ne[0] != E) { set_err(err, en, "missing or bad v.position_embd.weight"); goto fail; }
        int side = (int)floor(sqrt((double)t->ne[1]) + 0.5);
        if ((int64_t)side * side != t->ne[1]) { set_err(err, en, "position embedding count is not a square"); goto fail; }
        m->n_pos_side = side;
        if (bind(m, &m->pos_embd, "v.position_embd.weight", E, t->ne[1], 0, err, en) < 0) goto fail;
    }
    m->layers = calloc((size_t)m->n_layer, sizeof(vision_layer));
    if (!m->layers) { set_err(err, en, "out of memory"); goto fail; }
    for (int il = 0; il < m->n_layer; il++) {
        vision_layer *L = &m->layers[il];
        char nm[96];
#define BIND(field, suffix, a, b)                                              \
        snprintf(nm, sizeof(nm), "v.blk.%d.%s", il, suffix);                  \
        if (bind(m, &L->field, nm, a, b, 0, err, en) < 0) goto fail;
        BIND(ln1_w, "ln1.weight", E, 0)
        BIND(ln1_b, "ln1.bias", E, 0)
        BIND(ln2_w, "ln2.weight", E, 0)
        BIND(ln2_b, "ln2.bias", E, 0)
        BIND(qkv_w, "attn_qkv.weight", E, 3 * E)
        BIND(qkv_b, "attn_qkv.bias", 3 * E, 0)
        BIND(o_w, "attn_out.weight", E, E)
        BIND(o_b, "attn_out.bias", E, 0)
        BIND(up_w, "ffn_up.weight", E, F)
        BIND(up_b, "ffn_up.bias", F, 0)
        BIND(down_w, "ffn_down.weight", F, E)
        BIND(down_b, "ffn_down.bias", E, 0)
#undef BIND
        snprintf(nm, sizeof(nm), "v.blk.%d.ffn_gate.weight", il);
        if (find_tensor(m, nm)) { set_err(err, en, "gated vision MLP (%s) is not supported", nm); goto fail; }
    }
    if (find_tensor(m, "v.pre_ln.weight")) { set_err(err, en, "pre-layernorm is not supported for qwen3vl_merger"); goto fail; }
    if (bind(m, &m->post_w, "v.post_ln.weight", E, 0, 0, err, en) < 0) goto fail;
    if (bind(m, &m->post_b, "v.post_ln.bias", E, 0, 0, err, en) < 0) goto fail;
    {
        const vg_tensor *t = find_tensor(m, "mm.0.weight");
        if (!t || t->n_dims != 2) { set_err(err, en, "missing mm.0.weight"); goto fail; }
        const int64_t H = t->ne[1];
        if (bind(m, &m->mm0_w, "mm.0.weight", 4LL * E, H, 0, err, en) < 0) goto fail;
        if (bind(m, &m->mm0_b, "mm.0.bias", H, 0, 0, err, en) < 0) goto fail;
        if (bind(m, &m->mm2_w, "mm.2.weight", H, m->proj_dim, 0, err, en) < 0) goto fail;
        if (bind(m, &m->mm2_b, "mm.2.bias", m->proj_dim, 0, 0, err, en) < 0) goto fail;
    }
    free(g.kv);
    return 0;

fail:
    free(g.kv);
    vision_model_free(m);
    return -1;
}

/* ---------------------------------------------------------- preprocessing */
/*
 * The reference is llama.cpp's mtmd qwen3vl path (which follows the HF
 * Qwen2-VL/Qwen3-VL image processor): "smart resize" of the whole image to a
 * multiple of patch*merge with Python-style round-half-even, a plain stretch
 * (no letterbox) with Pillow's fixed-point separable bicubic (a = -0.5), then
 * (x/255 - mean) / std.
 */

void vision_target_size(const vision_model *m, int width, int height, int *tw, int *th) {
    const int f = m->patch * m->merge;
    const float ff = (float)f;
#define ROUND_BY(x) ((int)nearbyintf((float)(x) / ff) * f)
#define CEIL_BY(x) ((int)ceilf((float)(x) / ff) * f)
#define FLOOR_BY(x) ((int)floorf((float)(x) / ff) * f)
    int w_bar = ROUND_BY(width), h_bar = ROUND_BY(height);
    if (w_bar < f) w_bar = f;
    if (h_bar < f) h_bar = f;
    if ((long long)h_bar * w_bar > m->max_pixels) {
        const float beta = sqrtf((float)height * (float)width / (float)m->max_pixels);
        h_bar = FLOOR_BY((float)height / beta);
        w_bar = FLOOR_BY((float)width / beta);
        if (h_bar < f) h_bar = f;
        if (w_bar < f) w_bar = f;
    } else if ((long long)h_bar * w_bar < m->min_pixels) {
        const float beta = sqrtf((float)m->min_pixels / ((float)height * (float)width));
        h_bar = CEIL_BY((float)height * beta);
        w_bar = CEIL_BY((float)width * beta);
    }
#undef ROUND_BY
#undef CEIL_BY
#undef FLOOR_BY
    /* a very thin image can exceed max_pixels after the short edge is raised: cut the long edge */
    if ((long long)w_bar * h_bar > m->max_pixels) {
        int *lng = w_bar > h_bar ? &w_bar : &h_bar;
        const int shrt = w_bar > h_bar ? h_bar : w_bar;
        const int v = m->max_pixels / shrt / f * f;
        *lng = v > f ? v : f;
    }
    *tw = w_bar;
    *th = h_bar;
}

#define RS_PREC 22 /* Pillow: 32 - 8 - 2 fractional bits */

static double bicubic_w(double x) {
    const double a = -0.5;
    if (x < 0.0) x = -x;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}

/* Pillow ImagingResample coefficients for one axis; returns ksize or 0 on OOM. */
static int rs_coeffs(int in, int out, int **bounds, int32_t **weights) {
    double scale = (double)in / (double)out, fs = scale < 1.0 ? 1.0 : scale;
    const double support = 2.0 * fs;
    const int ks = (int)ceil(support) * 2 + 1;
    int *b = malloc((size_t)out * 2 * sizeof(int));
    int32_t *k = malloc((size_t)out * ks * sizeof(int32_t));
    double *pw = malloc((size_t)ks * sizeof(double));
    if (!b || !k || !pw) { free(b); free(k); free(pw); return 0; }
    for (int xx = 0; xx < out; xx++) {
        const double center = (xx + 0.5) * scale, ss = 1.0 / fs;
        int xmin = (int)(center - support + 0.5), xmax = (int)(center + support + 0.5);
        if (xmin < 0) xmin = 0;
        if (xmax > in) xmax = in;
        xmax -= xmin;
        double ww = 0.0;
        for (int x = 0; x < xmax; x++) { pw[x] = bicubic_w((x + xmin - center + 0.5) * ss); ww += pw[x]; }
        for (int x = 0; x < ks; x++) {
            const double w = x < xmax ? (ww != 0.0 ? pw[x] / ww : pw[x]) : 0.0;
            const double r = w * (double)(1 << RS_PREC) + (w < 0 ? -0.5 : 0.5);
            k[(size_t)xx * ks + x] = (int32_t)r;
        }
        b[xx * 2] = xmin;
        b[xx * 2 + 1] = xmax;
    }
    free(pw);
    *bounds = b;
    *weights = k;
    return ks;
}

static uint8_t clip8(int32_t v) { return v < 0 ? 0 : v > 255 ? 255 : (uint8_t)v; }

/* rgb (sw x sh) -> dst (tw x th): horizontal pass, then vertical, like Pillow. */
static int resize_bicubic_u8(const uint8_t *src, int sw, int sh, uint8_t *dst, int tw, int th) {
    const uint8_t *cur = src;
    uint8_t *tmp = NULL;
    if (tw != sw) {
        int *b; int32_t *k;
        const int ks = rs_coeffs(sw, tw, &b, &k);
        uint8_t *o = th != sh ? (tmp = malloc((size_t)tw * sh * 3)) : dst;
        if (!ks || !o) { if (ks) { free(b); free(k); } free(tmp); return -1; }
        for (int y = 0; y < sh; y++) {
            const uint8_t *row = src + (size_t)y * sw * 3;
            for (int xx = 0; xx < tw; xx++) {
                const int xmin = b[xx * 2], cnt = b[xx * 2 + 1];
                const int32_t *kk = k + (size_t)xx * ks;
                int32_t s0 = 1 << (RS_PREC - 1), s1 = s0, s2 = s0;
                for (int x = 0; x < cnt; x++) {
                    const uint8_t *p = row + (size_t)(xmin + x) * 3;
                    s0 += p[0] * kk[x]; s1 += p[1] * kk[x]; s2 += p[2] * kk[x];
                }
                uint8_t *d = o + ((size_t)y * tw + xx) * 3;
                d[0] = clip8(s0 >> RS_PREC); d[1] = clip8(s1 >> RS_PREC); d[2] = clip8(s2 >> RS_PREC);
            }
        }
        free(b); free(k);
        cur = o;
        sw = tw;
    }
    if (th != sh) {
        int *b; int32_t *k;
        const int ks = rs_coeffs(sh, th, &b, &k);
        int32_t *acc = malloc((size_t)sw * 3 * sizeof(int32_t));
        if (!ks || !acc) { if (ks) { free(b); free(k); } free(acc); free(tmp); return -1; }
        const size_t re = (size_t)sw * 3;
        for (int yy = 0; yy < th; yy++) {
            const int ymin = b[yy * 2], cnt = b[yy * 2 + 1];
            const int32_t *kk = k + (size_t)yy * ks;
            for (size_t i = 0; i < re; i++) acc[i] = 1 << (RS_PREC - 1);
            for (int y = 0; y < cnt; y++) {
                const uint8_t *row = cur + (size_t)(ymin + y) * re;
                for (size_t i = 0; i < re; i++) acc[i] += row[i] * kk[y];
            }
            for (size_t i = 0; i < re; i++) dst[(size_t)yy * re + i] = clip8(acc[i] >> RS_PREC);
        }
        free(b); free(k); free(acc);
    } else if (cur == src) {
        memcpy(dst, src, (size_t)sw * sh * 3);
    }
    free(tmp);
    return 0;
}

float *vision_preprocess(const vision_model *m, const uint8_t *rgb, int w, int h, int tw, int th) {
    uint8_t *img = malloc((size_t)tw * th * 3);
    float *out = malloc((size_t)tw * th * 3 * sizeof(float));
    if (!img || !out || resize_bicubic_u8(rgb, w, h, img, tw, th) != 0) { free(img); free(out); return NULL; }
    const size_t plane = (size_t)tw * th;
    for (size_t i = 0; i < plane; i++)
        for (int c = 0; c < 3; c++)
            out[c * plane + i] = ((float)img[i * 3 + c] / 255.0f - m->mean[c]) / m->std[c];
    free(img);
    return out;
}

void vision_token_patch(const vision_model *m, int gw, int t, int *px, int *py) {
    const int M = m->merge, blk = t / (M * M), in = t % (M * M);
    const int bw = gw / M;
    *py = (blk / bw) * M + in / M;
    *px = (blk % bw) * M + in % M;
}

/* Learned grid resized with bilinear, align_corners=True (HF Qwen3-VL
 * fast_pos_embed_interpolate; ggml BILINEAR | ALIGN_CORNERS). */
float *vision_pos_embd(const vision_model *m, int gw, int gh) {
    const int E = m->n_embd, S = m->n_pos_side;
    float *src = malloc((size_t)S * S * E * sizeof(float));
    float *grid = malloc((size_t)gw * gh * E * sizeof(float));
    float *out = malloc((size_t)gw * gh * E * sizeof(float));
    if (!src || !grid || !out) { free(src); free(grid); free(out); return NULL; }
    vg_mat_to_f32(&m->pos_embd, src);
    if (gw == S && gh == S) {
        memcpy(grid, src, (size_t)S * S * E * sizeof(float));
    } else {
        const float sf0 = gw > 1 && S > 1 ? (float)(gw - 1) / (float)(S - 1) : (float)gw / (float)S;
        const float sf1 = gh > 1 && S > 1 ? (float)(gh - 1) / (float)(S - 1) : (float)gh / (float)S;
        for (int i1 = 0; i1 < gh; i1++) {
            const float y = (float)i1 / sf1;
            int y0 = (int)floorf(y), y1 = y0 + 1;
            y0 = y0 < 0 ? 0 : y0 > S - 1 ? S - 1 : y0;
            y1 = y1 < 0 ? 0 : y1 > S - 1 ? S - 1 : y1;
            float dy = y - (float)y0;
            dy = dy < 0.0f ? 0.0f : dy > 1.0f ? 1.0f : dy;
            for (int i0 = 0; i0 < gw; i0++) {
                const float x = (float)i0 / sf0;
                int x0 = (int)floorf(x), x1 = x0 + 1;
                x0 = x0 < 0 ? 0 : x0 > S - 1 ? S - 1 : x0;
                x1 = x1 < 0 ? 0 : x1 > S - 1 ? S - 1 : x1;
                float dx = x - (float)x0;
                dx = dx < 0.0f ? 0.0f : dx > 1.0f ? 1.0f : dx;
                const float *a = src + ((size_t)y0 * S + x0) * E, *b = src + ((size_t)y0 * S + x1) * E;
                const float *c = src + ((size_t)y1 * S + x0) * E, *d = src + ((size_t)y1 * S + x1) * E;
                float *o = grid + ((size_t)i1 * gw + i0) * E;
                for (int e = 0; e < E; e++)
                    o[e] = a[e] * (1 - dx) * (1 - dy) + b[e] * dx * (1 - dy) + c[e] * (1 - dx) * dy + d[e] * dx * dy;
            }
        }
    }
    for (int t = 0; t < gw * gh; t++) {
        int px, py;
        vision_token_patch(m, gw, t, &px, &py);
        memcpy(out + (size_t)t * E, grid + ((size_t)py * gw + px) * E, (size_t)E * sizeof(float));
    }
    free(src);
    free(grid);
    return out;
}

/* ------------------------------------------------------------ public API */

struct picolm_vision {
    vision_model m;
    picolm_vision_params p;
    vision_gpu *gpu;
    char err[512];
};

#ifndef PICOLM_VISION_CUDA
vision_gpu *vision_gpu_init(const vision_model *m, char *err, size_t en) {
    (void)m;
    set_err(err, en, "this build has no CUDA support (build with VISION_CUDA=1)");
    return NULL;
}
int vision_gpu_encode(vision_gpu *g, const vision_model *m, const float *chw, int W, int H,
                      const float *pos, float *out, char *err, size_t en) {
    (void)g; (void)m; (void)chw; (void)W; (void)H; (void)pos; (void)out;
    set_err(err, en, "no CUDA support");
    return -1;
}
size_t vision_gpu_bytes(const vision_gpu *g) { (void)g; return 0; }
void vision_gpu_free(vision_gpu *g) { (void)g; }
int picolm_vision_gpu_available(void) { return 0; }
#else
int picolm_vision_gpu_available(void) { return 1; }
#endif

picolm_vision_params picolm_vision_default_params(void) {
    picolm_vision_params p;
    memset(&p, 0, sizeof(p));
    return p;
}

picolm_vision *picolm_vision_load(const char *path, const picolm_vision_params *params, char *err, size_t en) {
    picolm_vision *v = calloc(1, sizeof(*v));
    if (!v) { set_err(err, en, "out of memory"); return NULL; }
    v->p = params ? *params : picolm_vision_default_params();
    double t0 = vision_now_ms();
    if (vision_model_load(&v->m, path, err, en) != 0) { free(v); return NULL; }
    const int area = v->m.patch * v->m.patch * v->m.merge * v->m.merge;
    if (v->p.min_tokens > 0) v->m.min_pixels = v->p.min_tokens * area;
    if (v->p.max_tokens > 0) v->m.max_pixels = v->p.max_tokens * area;
    if (v->m.max_pixels < v->m.min_pixels) v->m.max_pixels = v->m.min_pixels;
    if (v->p.use_gpu) {
        v->gpu = vision_gpu_init(&v->m, err, en);
        if (!v->gpu) { vision_model_free(&v->m); free(v); return NULL; }
    }
    if (v->p.verbose)
        fprintf(stderr, "picolm-vision: %s: %d layers, embd %d, ff %d, heads %d, patch %d, proj %d, "
                "weights %s, loaded in %.0f ms%s\n", v->m.proj_name, v->m.n_layer, v->m.n_embd, v->m.n_ff,
                v->m.n_head, v->m.patch, v->m.proj_dim, type_name(v->m.layers[0].qkv_w.type),
                vision_now_ms() - t0, v->gpu ? " (GPU)" : " (CPU)");
    return v;
}

int picolm_vision_encode_rgb(picolm_vision *v, const uint8_t *rgb, int w, int h, picolm_vision_embd *out) {
    memset(out, 0, sizeof(*out));
    if (!v || !rgb || w < 1 || h < 1 || w > 16384 || h > 16384) {
        if (v) set_err(v->err, sizeof(v->err), "invalid image");
        return -1;
    }
    const vision_model *m = &v->m;
    double t0 = vision_now_ms();
    int tw, th;
    vision_target_size(m, w, h, &tw, &th);
    const int gw = tw / m->patch, gh = th / m->patch;
    float *chw = vision_preprocess(m, rgb, w, h, tw, th);
    float *pos = vision_pos_embd(m, gw, gh);
    const int n_tok = gw * gh / (m->merge * m->merge);
    float *emb = malloc((size_t)n_tok * m->proj_dim * sizeof(float));
    if (!chw || !pos || !emb) {
        free(chw); free(pos); free(emb);
        set_err(v->err, sizeof(v->err), "out of memory");
        return -1;
    }
    double t1 = vision_now_ms();
    int rc = v->gpu ? vision_gpu_encode(v->gpu, m, chw, tw, th, pos, emb, v->err, sizeof(v->err))
                    : vision_cpu_encode(m, chw, tw, th, pos, emb, v->p.n_threads);
    double t2 = vision_now_ms();
    free(chw);
    free(pos);
    if (rc != 0) {
        free(emb);
        if (!v->gpu) set_err(v->err, sizeof(v->err), "CPU encode failed (out of memory)");
        return -1;
    }
    out->data = emb;
    out->n_tokens = n_tok;
    out->n_embd = m->proj_dim;
    out->grid_w = gw / m->merge;
    out->grid_h = gh / m->merge;
    out->img_w = tw;
    out->img_h = th;
    out->ms_preprocess = t1 - t0;
    out->ms_encode = t2 - t1;
    return 0;
}

void picolm_vision_embd_free(picolm_vision_embd *e) {
    if (!e) return;
    free(e->data);
    e->data = NULL;
}

void picolm_vision_free(picolm_vision *v) {
    if (!v) return;
    vision_gpu_free(v->gpu);
    vision_model_free(&v->m);
    free(v);
}

const char *picolm_vision_error(const picolm_vision *v) { return v ? v->err : "null handle"; }
const char *picolm_vision_projector(const picolm_vision *v) { return v->m.proj_name; }
int picolm_vision_n_embd(const picolm_vision *v) { return v->m.proj_dim; }
int picolm_vision_uses_gpu(const picolm_vision *v) { return v->gpu != NULL; }
size_t picolm_vision_gpu_bytes(const picolm_vision *v) { return vision_gpu_bytes(v->gpu); }

/* ------------------------------------------------------------------- PPM */

static int ppm_int(FILE *f, int *out) {
    int c;
    do {
        c = fgetc(f);
        if (c == '#') while (c != '\n' && c != EOF) c = fgetc(f);
    } while (c == ' ' || c == '\t' || c == '\n' || c == '\r');
    if (c < '0' || c > '9') return -1;
    long v = 0;
    while (c >= '0' && c <= '9') {
        v = v * 10 + (c - '0');
        if (v > 1000000) return -1;
        c = fgetc(f);
    }
    *out = (int)v; /* c is the single whitespace after the number */
    return 0;
}

uint8_t *picolm_vision_read_ppm(const char *path, int *w, int *h) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    char mg[2];
    int W, H, maxv;
    if (fread(mg, 1, 2, f) != 2 || mg[0] != 'P' || (mg[1] != '6' && mg[1] != '5') ||
        ppm_int(f, &W) || ppm_int(f, &H) || ppm_int(f, &maxv) || W < 1 || H < 1 ||
        W > 16384 || H > 16384 || maxv != 255) {
        fclose(f);
        return NULL;
    }
    const int ch = mg[1] == '6' ? 3 : 1;
    uint8_t *rgb = malloc((size_t)W * H * 3);
    if (!rgb) { fclose(f); return NULL; }
    if (fread(rgb, 1, (size_t)W * H * ch, f) != (size_t)W * H * ch) { free(rgb); fclose(f); return NULL; }
    fclose(f);
    if (ch == 1)
        for (size_t i = (size_t)W * H; i-- > 0;) rgb[i * 3] = rgb[i * 3 + 1] = rgb[i * 3 + 2] = rgb[i];
    *w = W;
    *h = H;
    return rgb;
}
