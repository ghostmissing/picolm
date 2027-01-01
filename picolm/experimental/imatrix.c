/* imatrix.c - importance matrix storage in llama.cpp's file formats.
 *
 * Two on-disk layouts exist and both are read and written here:
 *
 * 1. GGUF (what llama-imatrix writes by default today):
 *      KV  general.type        = "imatrix"
 *      KV  imatrix.datasets    = [string]   calibration file names
 *      KV  imatrix.chunk_count = u32
 *      KV  imatrix.chunk_size  = u32        tokens per chunk
 *      for every weight tensor W (sorted by name):
 *        "<W>.in_sum2"  F32 [ncols, nmat]   sum of x^2 per input column
 *        "<W>.counts"   F32 [1, nmat]       rows accumulated per matrix
 *    nmat is 1 for a 2-D weight and the expert count for a 3-D expert tensor.
 *    Importance of column j of matrix m = in_sum2[m][j] / counts[m].
 *
 * 2. Legacy binary (".dat"), little endian:
 *      i32 n_entries
 *      n_entries x { i32 len; char name[len]; i32 ncall; i32 nval;
 *                    f32 values[nval] }     values = mean(x^2) * ncall
 *      optional: i32 chunk_count; i32 len; char dataset[len]
 *    Importance = values / ncall. Per-expert counts are not stored.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "picolm_quantize.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

void pq_imatrix_init(pq_imatrix_t *im) { memset(im, 0, sizeof(*im)); }

void pq_imatrix_free(pq_imatrix_t *im) {
    for (int i = 0; i < im->n; i++) {
        free(im->e[i].name);
        free(im->e[i].sums);
        free(im->e[i].counts);
    }
    free(im->e);
    for (int i = 0; i < im->n_datasets; i++) free(im->datasets[i]);
    free(im->datasets);
    memset(im, 0, sizeof(*im));
}

static pq_imat_entry_t *find_entry(const pq_imatrix_t *im, const char *name) {
    for (int i = 0; i < im->n; i++)
        if (strcmp(im->e[i].name, name) == 0) return &im->e[i];
    return NULL;
}

static pq_imat_entry_t *new_entry(pq_imatrix_t *im, const char *name, int64_t nval, int nmat) {
    if (nval <= 0 || nmat <= 0) return NULL;
    if (im->n == im->cap) {
        int cap = im->cap ? im->cap * 2 : 64;
        pq_imat_entry_t *e = realloc(im->e, (size_t)cap * sizeof(*e));
        if (!e) return NULL;
        im->e = e;
        im->cap = cap;
    }
    pq_imat_entry_t *e = &im->e[im->n];
    memset(e, 0, sizeof(*e));
    e->name = strdup(name);
    e->nval = nval;
    e->nmat = nmat;
    e->sums = calloc((size_t)nval, sizeof(double));
    e->counts = calloc((size_t)nmat, sizeof(double));
    if (!e->name || !e->sums || !e->counts) {
        free(e->name); free(e->sums); free(e->counts);
        return NULL;
    }
    im->n++;
    return e;
}

pq_imat_entry_t *pq_imatrix_get(pq_imatrix_t *im, const char *name, int64_t ncols, int nmat, int create) {
    pq_imat_entry_t *e = find_entry(im, name);
    if (e || !create) return e;
    return new_entry(im, name, ncols * nmat, nmat);
}

int pq_imatrix_add(pq_imatrix_t *im, const char *name, int mat, int nmat,
                   const float *x, int64_t ncols, int64_t nrows) {
    pq_imat_entry_t *e = pq_imatrix_get(im, name, ncols, nmat, 1);
    if (!e || e->nmat != nmat || e->nval != ncols * nmat || mat < 0 || mat >= nmat) return -1;
    double *s = e->sums + (int64_t)mat * ncols;
    for (int64_t r = 0; r < nrows; r++) {
        const float *row = x + r * ncols;
        for (int64_t j = 0; j < ncols; j++) s[j] += (double)row[j] * row[j];
    }
    e->counts[mat] += (double)nrows;
    return 0;
}

int pq_imatrix_importance(const pq_imatrix_t *im, const char *name, int mat,
                          int64_t ncols, float *out) {
    const pq_imat_entry_t *e = find_entry(im, name);
    if (!e || ncols <= 0 || mat < 0) return -1;
    if ((int64_t)(mat + 1) * ncols > e->nval) {
        /* a 2-D entry applied to every expert is not meaningful: refuse */
        return -1;
    }
    double c = e->counts[e->nmat == 1 ? 0 : (mat < e->nmat ? mat : 0)];
    const double *s = e->sums + (int64_t)mat * ncols;
    if (c <= 0) {
        for (int64_t j = 0; j < ncols; j++) out[j] = 1.0f;
        return 0;
    }
    for (int64_t j = 0; j < ncols; j++) {
        double v = s[j] / c;
        out[j] = (float)(isfinite(v) && v > 0 ? v : 0.0);
    }
    return 0;
}

/* ---------------------------------------------------------------- load */

static int add_dataset(pq_imatrix_t *im, const char *s, size_t len) {
    char **d = realloc(im->datasets, (size_t)(im->n_datasets + 1) * sizeof(char *));
    if (!d) return -1;
    im->datasets = d;
    char *c = malloc(len + 1);
    if (!c) return -1;
    memcpy(c, s, len);
    c[len] = 0;
    im->datasets[im->n_datasets++] = c;
    return 0;
}

static int load_legacy(pq_imatrix_t *im, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    int rc = -1;
    int32_t n_entries;
    char *name = NULL;
    float *vals = NULL;
    if (fread(&n_entries, 4, 1, f) != 1 || n_entries < 0) goto out;
    for (int32_t i = 0; i < n_entries; i++) {
        int32_t len, ncall, nval;
        if (fread(&len, 4, 1, f) != 1 || len <= 0 || len > 4096) goto out;
        name = malloc((size_t)len + 1);
        if (!name || fread(name, 1, (size_t)len, f) != (size_t)len) goto out;
        name[len] = 0;
        if (fread(&ncall, 4, 1, f) != 1 || fread(&nval, 4, 1, f) != 1 || nval <= 0) goto out;
        vals = malloc((size_t)nval * sizeof(float));
        if (!vals || fread(vals, sizeof(float), (size_t)nval, f) != (size_t)nval) goto out;
        pq_imat_entry_t *e = find_entry(im, name);
        if (!e) e = new_entry(im, name, nval, 1);
        if (!e || e->nval != nval) goto out;
        for (int32_t j = 0; j < nval; j++) e->sums[j] += vals[j];
        e->counts[0] += ncall > 0 ? ncall : 1;
        free(name); name = NULL;
        free(vals); vals = NULL;
    }
    /* optional trailer */
    int32_t chunks, dlen;
    if (fread(&chunks, 4, 1, f) == 1) {
        im->chunk_count += chunks;
        if (fread(&dlen, 4, 1, f) == 1 && dlen > 0 && dlen < 65536) {
            char *d = malloc((size_t)dlen);
            if (d && fread(d, 1, (size_t)dlen, f) == (size_t)dlen) add_dataset(im, d, (size_t)dlen);
            free(d);
        }
    }
    rc = 0;
out:
    free(name);
    free(vals);
    fclose(f);
    return rc;
}

static int ends_with(const char *s, const char *suf) {
    size_t a = strlen(s), b = strlen(suf);
    return a >= b && memcmp(s + a - b, suf, b) == 0;
}

static int load_gguf(pq_imatrix_t *im, const char *path) {
    pq_gguf_t g;
    if (pq_gguf_open(&g, path) != 0) return -1;
    int rc = -1;
    char type[64] = "";
    if (pq_gguf_kv_str(&g, "general.type", type, sizeof(type)) == 0 && strcmp(type, "imatrix") != 0) {
        fprintf(stderr, "imatrix: %s has general.type=%s, not imatrix\n", path, type);
        goto out;
    }
    uint64_t v;
    if (pq_gguf_kv_uint(&g, "imatrix.chunk_count", &v) == 0) im->chunk_count += (int)v;
    if (pq_gguf_kv_uint(&g, "imatrix.chunk_size", &v) == 0) im->chunk_size = (int)v;
    {
        int k = pq_gguf_find_kv(&g, "imatrix.datasets");
        if (k >= 0 && g.kv[k].vtype == PQ_GGUF_ARR) {
            const uint8_t *p = g.map + g.kv[k].val_off;
            uint32_t et; uint64_t n;
            memcpy(&et, p, 4); memcpy(&n, p + 4, 8); p += 12;
            for (uint64_t i = 0; et == PQ_GGUF_STR && i < n; i++) {
                uint64_t len; memcpy(&len, p, 8); p += 8;
                add_dataset(im, (const char *)p, (size_t)len);
                p += len;
            }
        }
    }
    for (int64_t i = 0; i < g.n_tensors; i++) {
        const pq_tensor_t *t = &g.t[i];
        if (!ends_with(t->name, ".in_sum2")) continue;
        if (t->type != 0 /* F32 */) goto out;
        size_t bl = strlen(t->name) - strlen(".in_sum2");
        char base[512], cname[560];
        if (bl >= sizeof(base)) goto out;
        memcpy(base, t->name, bl);
        base[bl] = 0;
        snprintf(cname, sizeof(cname), "%s.counts", base);
        int ci = pq_gguf_find_tensor(&g, cname);
        if (ci < 0 || g.t[ci].type != 0) {
            fprintf(stderr, "imatrix: %s has no matching .counts\n", base);
            goto out;
        }
        int64_t nval = pq_tensor_nelem(t);
        int64_t nmat = pq_tensor_nelem(&g.t[ci]);
        if (nmat <= 0 || nval % nmat) goto out;
        pq_imat_entry_t *e = find_entry(im, base);
        if (!e) e = new_entry(im, base, nval, (int)nmat);
        if (!e || e->nval != nval || e->nmat != nmat) goto out;
        const float *s = (const float *)pq_gguf_tensor_data(&g, (int)i);
        const float *c = (const float *)pq_gguf_tensor_data(&g, ci);
        for (int64_t j = 0; j < nval; j++) e->sums[j] += s[j];
        for (int64_t j = 0; j < nmat; j++) e->counts[j] += c[j];
    }
    rc = 0;
out:
    pq_gguf_close(&g);
    return rc;
}

int pq_imatrix_load(pq_imatrix_t *im, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return -1; }
    char magic[4] = {0};
    size_t got = fread(magic, 1, 4, f);
    fclose(f);
    if (got == 4 && memcmp(magic, "GGUF", 4) == 0) return load_gguf(im, path);
    return load_legacy(im, path);
}

/* ---------------------------------------------------------------- save */

static int cmp_entry_name(const void *a, const void *b) {
    const pq_imat_entry_t *const *x = a, *const *y = b;
    return strcmp((*x)->name, (*y)->name);
}

static const pq_imat_entry_t **sorted_entries(const pq_imatrix_t *im) {
    const pq_imat_entry_t **v = malloc((size_t)(im->n ? im->n : 1) * sizeof(*v));
    if (!v) return NULL;
    for (int i = 0; i < im->n; i++) v[i] = &im->e[i];
    qsort(v, (size_t)im->n, sizeof(*v), cmp_entry_name);
    return v;
}

int pq_imatrix_save_gguf(const pq_imatrix_t *im, const char *path) {
    const pq_imat_entry_t **v = sorted_entries(im);
    if (!v) return -1;
    pq_buf_t kv = {0};
    pq_kv_put_str(&kv, "general.type", "imatrix");
    pq_kv_put_str_arr(&kv, "imatrix.datasets", (const char *const *)im->datasets, im->n_datasets);
    pq_kv_put_u32(&kv, "imatrix.chunk_count", (uint32_t)im->chunk_count);
    pq_kv_put_u32(&kv, "imatrix.chunk_size", (uint32_t)im->chunk_size);

    int64_t nt = (int64_t)im->n * 2;
    pq_tensor_t *inf = calloc((size_t)(nt ? nt : 1), sizeof(*inf));
    char **names = calloc((size_t)(nt ? nt : 1), sizeof(char *));
    int rc = -1;
    if (!inf || !names) goto out;
    for (int i = 0; i < im->n; i++) {
        const pq_imat_entry_t *e = v[i];
        size_t L = strlen(e->name) + 16;
        names[2 * i] = malloc(L);
        names[2 * i + 1] = malloc(L);
        if (!names[2 * i] || !names[2 * i + 1]) goto out;
        snprintf(names[2 * i], L, "%s.in_sum2", e->name);
        snprintf(names[2 * i + 1], L, "%s.counts", e->name);
        pq_tensor_t *a = &inf[2 * i], *b = &inf[2 * i + 1];
        a->name = names[2 * i];
        a->n_dims = 2; a->ne[0] = e->nval / e->nmat; a->ne[1] = e->nmat; a->type = 0;
        a->nbytes = (uint64_t)e->nval * 4;
        b->name = names[2 * i + 1];
        b->n_dims = 2; b->ne[0] = 1; b->ne[1] = e->nmat; b->type = 0;
        b->nbytes = (uint64_t)e->nmat * 4;
    }
    pq_writer_t w;
    if (pq_writer_begin(&w, path, &kv, inf, nt, 32) != 0) goto out;
    for (int i = 0; i < im->n; i++) {
        const pq_imat_entry_t *e = v[i];
        for (int64_t j = 0; j < e->nval; j++) {
            float f = (float)e->sums[j];
            pq_writer_data(&w, &f, 4);
        }
        for (int j = 0; j < e->nmat; j++) {
            float f = (float)e->counts[j];
            pq_writer_data(&w, &f, 4);
        }
    }
    rc = pq_writer_end(&w);
out:
    if (names) for (int64_t i = 0; i < nt; i++) free(names[i]);
    free(names);
    free(inf);
    free(v);
    pq_buf_free(&kv);
    return rc;
}

int pq_imatrix_save_legacy(const pq_imatrix_t *im, const char *path) {
    const pq_imat_entry_t **v = sorted_entries(im);
    if (!v) return -1;
    FILE *f = fopen(path, "wb");
    if (!f) { free(v); return -1; }
    int32_t n = im->n;
    fwrite(&n, 4, 1, f);
    int32_t chunk = im->chunk_size > 0 ? im->chunk_size : 512;
    for (int i = 0; i < im->n; i++) {
        const pq_imat_entry_t *e = v[i];
        int32_t len = (int32_t)strlen(e->name);
        fwrite(&len, 4, 1, f);
        fwrite(e->name, 1, (size_t)len, f);
        double cmax = 0;
        for (int j = 0; j < e->nmat; j++) if (e->counts[j] > cmax) cmax = e->counts[j];
        int32_t ncall = (int32_t)((cmax + chunk - 1) / chunk);
        if (ncall < 1) ncall = 1;
        fwrite(&ncall, 4, 1, f);
        int32_t nval = (int32_t)e->nval;
        fwrite(&nval, 4, 1, f);
        int64_t per = e->nval / e->nmat;
        for (int64_t j = 0; j < e->nval; j++) {
            double c = e->counts[j / per], s = e->sums[j];
            if (c <= 0) { s = 1; c = 1; }
            float val = (float)(s / c * ncall);
            fwrite(&val, 4, 1, f);
        }
    }
    int32_t cc = im->chunk_count;
    fwrite(&cc, 4, 1, f);
    const char *ds = im->n_datasets ? im->datasets[im->n_datasets - 1] : "";
    int32_t dl = (int32_t)strlen(ds);
    fwrite(&dl, 4, 1, f);
    fwrite(ds, 1, (size_t)dl, f);
    int err = ferror(f);
    if (fclose(f) != 0) err = 1;
    free(v);
    return err ? -1 : 0;
}

int pq_imatrix_save(const pq_imatrix_t *im, const char *path) {
    return ends_with(path, ".dat") ? pq_imatrix_save_legacy(im, path) : pq_imatrix_save_gguf(im, path);
}
