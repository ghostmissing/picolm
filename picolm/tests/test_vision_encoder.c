/*
 * Unit tests for experimental/vision_*: builds tiny synthetic qwen3vl_merger
 * mmproj GGUF files in a temp dir and checks the loader, image I/O,
 * preprocessing maths, the CPU encoder against a naive double-precision
 * reference, quantised weight paths, error handling and (CUDA builds with a
 * device) GPU FP16 vs CPU F32 agreement (max_rel_err <= 2e-3).
 */
#define _GNU_SOURCE
#define PICOLM_VISION_INTERNAL
#include "../experimental/vision.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_fail = 0, g_pass = 0;
#define CHECK(cond, ...)                                                   \
    do {                                                                   \
        if (cond) g_pass++;                                                \
        else {                                                             \
            g_fail++;                                                      \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);           \
            fprintf(stderr, __VA_ARGS__);                                  \
            fputc('\n', stderr);                                           \
        }                                                                  \
    } while (0)

/* ------------------------------------------------------------ synthetic model */

enum { SE = 64, SF = 128, SL = 2, SH = 4, SP = 4, SPOS = 8, SPD = 48, SHM = 4 * SE };

static uint64_t rng = 0x9e3779b97f4a7c15ull;
static float frand(void) { /* uniform [-1, 1) */
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return (float)((rng >> 11) * (1.0 / 9007199254740992.0)) * 2.0f - 1.0f;
}

typedef struct {
    char name[64];
    int n_dims;
    int64_t ne[4];
    int type;
    float *v; /* float master values (already rounded to the stored type) */
    uint8_t *bytes;
    size_t nbytes;
} stensor;

typedef struct {
    stensor t[128];
    int n;
} smodel;

static uint16_t bf16_of(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
static float f_of_bf16(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static void add_tensor(smodel *s, const char *name, int n_dims, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
                       int type, float scale, float offset) {
    stensor *t = &s->t[s->n++];
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->n_dims = n_dims;
    t->ne[0] = ne0; t->ne[1] = ne1; t->ne[2] = ne2; t->ne[3] = ne3;
    t->type = type;
    const size_t n = (size_t)(ne0 * ne1 * ne2 * ne3);
    t->v = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) t->v[i] = offset + scale * frand();
    if (type == VG_F32) {
        t->nbytes = n * 4;
        t->bytes = malloc(t->nbytes);
        memcpy(t->bytes, t->v, t->nbytes);
    } else if (type == VG_F16 || type == VG_BF16) {
        t->nbytes = n * 2;
        t->bytes = malloc(t->nbytes);
        uint16_t *h = (uint16_t *)t->bytes;
        for (size_t i = 0; i < n; i++) {
            h[i] = type == VG_F16 ? vg_f32_to_fp16(t->v[i]) : bf16_of(t->v[i]);
            t->v[i] = type == VG_F16 ? vg_fp16_to_f32(h[i]) : f_of_bf16(h[i]);
        }
    } else { /* Q8_0, ne0 % 32 == 0 */
        const size_t nb = n / 32;
        t->nbytes = nb * 34;
        t->bytes = malloc(t->nbytes);
        for (size_t b = 0; b < nb; b++) {
            float amax = 0;
            for (int j = 0; j < 32; j++) amax = fmaxf(amax, fabsf(t->v[b * 32 + j]));
            const float d = amax / 127.0f;
            const uint16_t dh = vg_f32_to_fp16(d);
            const float dd = vg_fp16_to_f32(dh);
            uint8_t *blk = t->bytes + b * 34;
            memcpy(blk, &dh, 2);
            for (int j = 0; j < 32; j++) {
                const int q = d > 0 ? (int)roundf(t->v[b * 32 + j] / d) : 0;
                const int8_t qc = (int8_t)(q > 127 ? 127 : q < -127 ? -127 : q);
                blk[2 + j] = (uint8_t)qc;
                t->v[b * 32 + j] = dd * qc;
            }
        }
    }
}

static const stensor *get(const smodel *s, const char *name) {
    for (int i = 0; i < s->n; i++)
        if (!strcmp(s->t[i].name, name)) return &s->t[i];
    return NULL;
}

static void free_model(smodel *s) {
    for (int i = 0; i < s->n; i++) { free(s->t[i].v); free(s->t[i].bytes); }
    s->n = 0;
}

/* wtype: type of the 2D weight matrices */
static void build_model(smodel *s, int wtype) {
    rng = 0x9e3779b97f4a7c15ull;
    s->n = 0;
    const float ws = 1.0f / sqrtf((float)SE);
    add_tensor(s, "v.patch_embd.weight", 4, SP, SP, 3, SE, VG_F16, 0.15f, 0);
    add_tensor(s, "v.patch_embd.weight.1", 4, SP, SP, 3, SE, VG_F16, 0.15f, 0);
    add_tensor(s, "v.patch_embd.bias", 1, SE, 1, 1, 1, VG_F32, 0.1f, 0);
    add_tensor(s, "v.position_embd.weight", 2, SE, SPOS * SPOS, 1, 1, VG_F32, 0.5f, 0);
    for (int il = 0; il < SL; il++) {
        char nm[64];
#define T1(suf, n, sc, off) snprintf(nm, sizeof nm, "v.blk.%d.%s", il, suf); add_tensor(s, nm, 1, n, 1, 1, 1, VG_F32, sc, off);
#define T2(suf, a, b, sc) snprintf(nm, sizeof nm, "v.blk.%d.%s", il, suf); add_tensor(s, nm, 2, a, b, 1, 1, wtype, sc, 0);
        T1("ln1.weight", SE, 0.2f, 1.0f)
        T1("ln1.bias", SE, 0.1f, 0)
        T1("ln2.weight", SE, 0.2f, 1.0f)
        T1("ln2.bias", SE, 0.1f, 0)
        T2("attn_qkv.weight", SE, 3 * SE, 2.0f * ws)
        T1("attn_qkv.bias", 3 * SE, 0.1f, 0)
        T2("attn_out.weight", SE, SE, ws)
        T1("attn_out.bias", SE, 0.1f, 0)
        T2("ffn_up.weight", SE, SF, ws)
        T1("ffn_up.bias", SF, 0.1f, 0)
        T2("ffn_down.weight", SF, SE, 1.0f / sqrtf((float)SF))
        T1("ffn_down.bias", SE, 0.1f, 0)
#undef T1
#undef T2
    }
    add_tensor(s, "v.post_ln.weight", 1, SE, 1, 1, 1, VG_F32, 0.2f, 1.0f);
    add_tensor(s, "v.post_ln.bias", 1, SE, 1, 1, 1, VG_F32, 0.1f, 0);
    add_tensor(s, "mm.0.weight", 2, 4 * SE, SHM, 1, 1, wtype, 1.0f / sqrtf(4.0f * SE), 0);
    add_tensor(s, "mm.0.bias", 1, SHM, 1, 1, 1, VG_F32, 0.1f, 0);
    add_tensor(s, "mm.2.weight", 2, SHM, SPD, 1, 1, wtype, 1.0f / sqrtf((float)SHM), 0);
    add_tensor(s, "mm.2.bias", 1, SPD, 1, 1, 1, VG_F32, 0.1f, 0);
}

/* GGUF writer */
static void w_u32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void w_u64(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void w_str(FILE *f, const char *s) { w_u64(f, strlen(s)); fwrite(s, 1, strlen(s), f); }
static void kv_str(FILE *f, const char *k, const char *v) { w_str(f, k); w_u32(f, 8); w_str(f, v); }
static void kv_u32(FILE *f, const char *k, uint32_t v) { w_str(f, k); w_u32(f, 4); w_u32(f, v); }
static void kv_f32(FILE *f, const char *k, float v) { w_str(f, k); w_u32(f, 6); fwrite(&v, 4, 1, f); }
static void kv_bool(FILE *f, const char *k, int v) { uint8_t b = (uint8_t)v; w_str(f, k); w_u32(f, 7); fwrite(&b, 1, 1, f); }
static void kv_f32a(FILE *f, const char *k, const float *v, int n) {
    w_str(f, k); w_u32(f, 9); w_u32(f, 6); w_u64(f, (uint64_t)n); fwrite(v, 4, (size_t)n, f);
}
static void kv_boola(FILE *f, const char *k, const uint8_t *v, int n) {
    w_str(f, k); w_u32(f, 9); w_u32(f, 7); w_u64(f, (uint64_t)n); fwrite(v, 1, (size_t)n, f);
}

typedef struct {
    const char *projector;
    int deepstack;   /* write a non-zero deepstack flag */
    int skip_tensor; /* index of a tensor to leave out, -1 none */
} wopts;

static int write_gguf(const char *path, const smodel *s, wopts o) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    const int n_t = s->n - (o.skip_tensor >= 0);
    const float mean[3] = { 0.48f, 0.46f, 0.41f }, stdv[3] = { 0.27f, 0.26f, 0.28f };
    const uint8_t ds[SL] = { 0, (uint8_t)(o.deepstack != 0) };
    fwrite("GGUF", 1, 4, f);
    w_u32(f, 3);
    w_u64(f, (uint64_t)n_t);
    w_u64(f, 16);
    kv_str(f, "general.architecture", "clip");
    kv_bool(f, "clip.has_vision_encoder", 1);
    kv_str(f, "clip.projector_type", o.projector);
    kv_u32(f, "clip.vision.embedding_length", SE);
    kv_u32(f, "clip.vision.feed_forward_length", SF);
    kv_u32(f, "clip.vision.block_count", SL);
    kv_u32(f, "clip.vision.attention.head_count", SH);
    kv_u32(f, "clip.vision.patch_size", SP);
    kv_u32(f, "clip.vision.image_size", SP * SPOS);
    kv_u32(f, "clip.vision.projection_dim", SPD);
    kv_u32(f, "clip.vision.spatial_merge_size", 2);
    kv_f32(f, "clip.vision.attention.layer_norm_epsilon", 1e-6f);
    kv_bool(f, "clip.use_gelu", 1);
    kv_f32a(f, "clip.vision.image_mean", mean, 3);
    kv_f32a(f, "clip.vision.image_std", stdv, 3);
    kv_boola(f, "clip.vision.is_deepstack_layers", ds, SL);
    uint64_t off = 0;
    for (int i = 0; i < s->n; i++) {
        if (i == o.skip_tensor) continue;
        const stensor *t = &s->t[i];
        w_str(f, t->name);
        w_u32(f, (uint32_t)t->n_dims);
        for (int d = 0; d < t->n_dims; d++) w_u64(f, (uint64_t)t->ne[d]);
        w_u32(f, (uint32_t)t->type);
        w_u64(f, off);
        off += (t->nbytes + 31) / 32 * 32;
    }
    long pos = ftell(f);
    static const uint8_t zeros[32] = { 0 };
    fwrite(zeros, 1, (size_t)((32 - pos % 32) % 32), f);
    for (int i = 0; i < s->n; i++) {
        if (i == o.skip_tensor) continue;
        const stensor *t = &s->t[i];
        fwrite(t->bytes, 1, t->nbytes, f);
        fwrite(zeros, 1, (t->nbytes + 31) / 32 * 32 - t->nbytes, f);
    }
    return fclose(f);
}

/* -------------------------------------------------- naive double reference */

static double gelu_d(double x) { return 0.5 * x * (1.0 + tanh(0.7978845608028654 * x * (1.0 + 0.044715 * x * x))); }

static void ln_d(const double *x, int n, const float *w, const float *b, double *y) {
    double mu = 0, var = 0;
    for (int i = 0; i < n; i++) mu += x[i];
    mu /= n;
    for (int i = 0; i < n; i++) var += (x[i] - mu) * (x[i] - mu);
    var /= n;
    const double sc = 1.0 / sqrt(var + 1e-6);
    for (int i = 0; i < n; i++) y[i] = (x[i] - mu) * sc * w[i] + b[i];
}

/* y[o] = sum_i W[o][i] x[i] + b[o]; W stored [out][in] (ne0 = in) */
static void lin_d(const stensor *W, const stensor *B, const double *x, double *y) {
    const int in = (int)W->ne[0], out = (int)W->ne[1];
    for (int o = 0; o < out; o++) {
        double s = B->v[o];
        for (int i = 0; i < in; i++) s += (double)W->v[(size_t)o * in + i] * x[i];
        y[o] = s;
    }
}

/* Reference on a preprocessed image whose patch grid equals the learned grid
 * (no position interpolation): straightforward token order (row-major patches)
 * with the 2x2 merge applied at the end, which also checks the merge-order
 * bookkeeping of the real encoders. */
static double *reference_encode(const smodel *s, const float *chw, int W, int H) {
    const int gw = W / SP, gh = H / SP, n = gw * gh, D = SE / SH;
    double *x = calloc((size_t)n * SE, sizeof(double));
    const stensor *pw0 = get(s, "v.patch_embd.weight"), *pw1 = get(s, "v.patch_embd.weight.1");
    const stensor *pb = get(s, "v.patch_embd.bias"), *pe = get(s, "v.position_embd.weight");
    for (int py = 0; py < gh; py++)
        for (int px = 0; px < gw; px++) {
            double *xt = x + ((size_t)py * gw + px) * SE;
            for (int e = 0; e < SE; e++) {
                double acc = pb->v[e];
                for (int c = 0; c < 3; c++)
                    for (int ky = 0; ky < SP; ky++)
                        for (int kx = 0; kx < SP; kx++) {
                            const size_t wi = (((size_t)e * 3 + c) * SP + ky) * SP + kx;
                            acc += ((double)pw0->v[wi] + pw1->v[wi]) *
                                   chw[((size_t)c * H + py * SP + ky) * W + px * SP + kx];
                        }
                xt[e] = acc + pe->v[((size_t)py * SPOS + px) * SE + e];
            }
        }
    double *h = malloc((size_t)n * 4 * SE * sizeof(double)), *qkv = malloc((size_t)n * 3 * SE * sizeof(double));
    double *att = malloc((size_t)n * SE * sizeof(double)), *tmp = malloc((size_t)4 * SE * sizeof(double));
    double *sc = malloc((size_t)n * sizeof(double));
    char nm[64];
    for (int il = 0; il < SL; il++) {
#define G(suf) (snprintf(nm, sizeof nm, "v.blk.%d.%s", il, suf), get(s, nm))
        for (int t = 0; t < n; t++) {
            ln_d(x + (size_t)t * SE, SE, G("ln1.weight")->v, G("ln1.bias")->v, tmp);
            lin_d(G("attn_qkv.weight"), G("attn_qkv.bias"), tmp, qkv + (size_t)t * 3 * SE);
            /* 2D RoPE: pairs (j, j+D/2); j < D/4 rotate by row, else by column; theta = pos * 10000^(-2k/(D/2)) */
            const int py = t / gw, px = t % gw;
            for (int part = 0; part < 2; part++)
                for (int hh = 0; hh < SH; hh++) {
                    double *v = qkv + (size_t)t * 3 * SE + part * SE + hh * D;
                    for (int j = 0; j < D / 2; j++) {
                        const int k = j < D / 4 ? j : j - D / 4;
                        const double th = (j < D / 4 ? py : px) * pow(10000.0, -2.0 * k / (D / 2));
                        const double a = v[j], b = v[j + D / 2];
                        v[j] = a * cos(th) - b * sin(th);
                        v[j + D / 2] = a * sin(th) + b * cos(th);
                    }
                }
        }
        for (int hh = 0; hh < SH; hh++)
            for (int t = 0; t < n; t++) {
                const double *q = qkv + (size_t)t * 3 * SE + hh * D;
                double mx = -1e300, sum = 0;
                for (int u = 0; u < n; u++) {
                    const double *k = qkv + (size_t)u * 3 * SE + SE + hh * D;
                    double d = 0;
                    for (int j = 0; j < D; j++) d += q[j] * k[j];
                    sc[u] = d / sqrt((double)D);
                    if (sc[u] > mx) mx = sc[u];
                }
                for (int u = 0; u < n; u++) { sc[u] = exp(sc[u] - mx); sum += sc[u]; }
                for (int j = 0; j < D; j++) {
                    double a = 0;
                    for (int u = 0; u < n; u++) a += sc[u] * qkv[(size_t)u * 3 * SE + 2 * SE + hh * D + j];
                    att[(size_t)t * SE + hh * D + j] = a / sum;
                }
            }
        for (int t = 0; t < n; t++) {
            lin_d(G("attn_out.weight"), G("attn_out.bias"), att + (size_t)t * SE, tmp);
            for (int e = 0; e < SE; e++) x[(size_t)t * SE + e] += tmp[e];
            double hn[SE], up[SF], dn[SE];
            ln_d(x + (size_t)t * SE, SE, G("ln2.weight")->v, G("ln2.bias")->v, hn);
            lin_d(G("ffn_up.weight"), G("ffn_up.bias"), hn, up);
            for (int i = 0; i < SF; i++) up[i] = gelu_d(up[i]);
            lin_d(G("ffn_down.weight"), G("ffn_down.bias"), up, dn);
            for (int e = 0; e < SE; e++) x[(size_t)t * SE + e] += dn[e];
        }
#undef G
    }
    const int nt = n / 4;
    double *out = malloc((size_t)nt * SPD * sizeof(double));
    double mid[SHM];
    for (int by = 0; by < gh / 2; by++)
        for (int bx = 0; bx < gw / 2; bx++) {
            const int blk = by * (gw / 2) + bx;
            for (int in = 0; in < 4; in++) {
                const int t = (by * 2 + in / 2) * gw + bx * 2 + in % 2;
                ln_d(x + (size_t)t * SE, SE, get(s, "v.post_ln.weight")->v, get(s, "v.post_ln.bias")->v,
                     h + (size_t)blk * 4 * SE + in * SE);
            }
            lin_d(get(s, "mm.0.weight"), get(s, "mm.0.bias"), h + (size_t)blk * 4 * SE, mid);
            for (int i = 0; i < SHM; i++) mid[i] = gelu_d(mid[i]);
            lin_d(get(s, "mm.2.weight"), get(s, "mm.2.bias"), mid, out + (size_t)blk * SPD);
        }
    free(x); free(h); free(qkv); free(att); free(tmp); free(sc);
    return out;
}

/* ------------------------------------------------------------------ helpers */

static uint8_t *test_image(int w, int h, unsigned seed) {
    uint8_t *p = malloc((size_t)w * h * 3);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            for (int c = 0; c < 3; c++)
                p[((size_t)y * w + x) * 3 + c] = (uint8_t)((x * (37 + c * 11) + y * (23 + c * 7) + seed * 61 +
                                                            ((x ^ y) & 8) * 9) & 255);
    return p;
}

static void cmp(const float *a, const float *b, size_t n, double *cos_out, double *rel_out) {
    double dot = 0, na = 0, nb = 0, md = 0, mb = 0;
    for (size_t i = 0; i < n; i++) {
        dot += (double)a[i] * b[i];
        na += (double)a[i] * a[i];
        nb += (double)b[i] * b[i];
        md = fmax(md, fabs((double)a[i] - b[i]));
        mb = fmax(mb, fabs((double)b[i]));
    }
    *cos_out = dot / sqrt(na * nb + 1e-300);
    *rel_out = md / (mb + 1e-30);
}

static int all_finite(const float *v, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (!isfinite(v[i])) return 0;
    return 1;
}

/* -------------------------------------------------------------------- tests */

static char dir[256];

static void test_fp16(void) {
    const float vals[] = { 0.0f, 1.0f, -2.5f, 65504.0f, 6.1035156e-05f, 5.9604645e-08f, 3.0e-06f, 0.33325195f };
    for (size_t i = 0; i < sizeof(vals) / sizeof(vals[0]); i++)
        CHECK(vg_fp16_to_f32(vg_f32_to_fp16(vals[i])) == vals[i] || (vals[i] == 3.0e-06f &&
              fabsf(vg_fp16_to_f32(vg_f32_to_fp16(vals[i])) - vals[i]) < 6e-8f), "fp16 roundtrip %g", vals[i]);
    CHECK(vg_f32_to_fp16(1e6f) == 0x7c00 || vg_f32_to_fp16(1e6f) == 0x7bff, "fp16 overflow handling");
    CHECK(vg_f32_to_fp16(1.0f + 1.0f / 2048.0f) == 0x3c00, "fp16 round-to-even down");
    CHECK(vg_f32_to_fp16(1.0f + 3.0f / 2048.0f) == 0x3c02, "fp16 round-to-even up");
}

static void test_ppm(void) {
    char p6[300], p5[300], bad[300];
    snprintf(p6, sizeof p6, "%s/a.ppm", dir);
    snprintf(p5, sizeof p5, "%s/b.pgm", dir);
    snprintf(bad, sizeof bad, "%s/c.ppm", dir);
    const uint8_t px[2 * 3 * 3] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18 };
    FILE *f = fopen(p6, "wb");
    fprintf(f, "P6\n# comment\n3 2\n255\n");
    fwrite(px, 1, sizeof px, f);
    fclose(f);
    f = fopen(p5, "wb");
    fprintf(f, "P5 2 1 255\n");
    fputc(40, f);
    fputc(200, f);
    fclose(f);
    f = fopen(bad, "wb");
    fprintf(f, "P6\n3 2\n255\n");
    fwrite(px, 1, 5, f);
    fclose(f);
    int w = 0, h = 0;
    uint8_t *img = picolm_vision_read_ppm(p6, &w, &h);
    CHECK(img && w == 3 && h == 2 && !memcmp(img, px, sizeof px), "P6 read");
    free(img);
    img = picolm_vision_read_ppm(p5, &w, &h);
    CHECK(img && w == 2 && h == 1 && img[0] == 40 && img[2] == 40 && img[3] == 200 && img[5] == 200, "P5 read");
    free(img);
    CHECK(picolm_vision_read_ppm(bad, &w, &h) == NULL, "truncated PPM rejected");
    CHECK(picolm_vision_read_ppm("/nonexistent/x.ppm", &w, &h) == NULL, "missing PPM rejected");
}

static void test_target_size(void) {
    vision_model m;
    memset(&m, 0, sizeof m);
    m.patch = 16;
    m.merge = 2;
    m.min_pixels = 8 * 1024;
    m.max_pixels = 4096 * 1024;
    int tw, th;
    vision_target_size(&m, 500, 375, &tw, &th);
    CHECK(tw == 512 && th == 384, "500x375 -> %dx%d (want 512x384)", tw, th);
    vision_target_size(&m, 768, 768, &tw, &th);
    CHECK(tw == 768 && th == 768, "768x768 -> %dx%d", tw, th);
    vision_target_size(&m, 10, 10, &tw, &th); /* below min: scaled up to >= 8 tokens */
    CHECK(tw % 32 == 0 && th % 32 == 0 && tw * th >= 8 * 1024, "10x10 -> %dx%d", tw, th);
    vision_target_size(&m, 4000, 3000, &tw, &th); /* above max */
    CHECK(tw % 32 == 0 && th % 32 == 0 && tw * th <= 4096 * 1024 && tw > th, "4000x3000 -> %dx%d", tw, th);
    vision_target_size(&m, 3000, 20, &tw, &th);
    CHECK(tw % 32 == 0 && th >= 32, "3000x20 -> %dx%d", tw, th);
    vision_target_size(&m, 80, 112, &tw, &th); /* 2.5 and 3.5 patches: Python round-half-even */
    CHECK(tw == 64 && th == 128, "80x112 -> %dx%d (want 64x128)", tw, th);
    m.max_pixels = 16 * 1024; /* thin image: short edge raised, long edge cut to fit */
    vision_target_size(&m, 4000, 10, &tw, &th);
    CHECK(th == 32 && tw == 512 && tw * th <= m.max_pixels, "4000x10 max 16 tok -> %dx%d (want 512x32)", tw, th);
}

static void test_resize(void) {
    vision_model m;
    memset(&m, 0, sizeof m);
    for (int c = 0; c < 3; c++) { m.mean[c] = 0.0f; m.std[c] = 1.0f / 255.0f; } /* output = raw 0..255 */
    const int W = 64, H = 48;
    uint8_t *img = malloc((size_t)W * H * 3);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            uint8_t *q = img + ((size_t)y * W + x) * 3;
            q[0] = 77; q[1] = (uint8_t)(2 * x); q[2] = (uint8_t)(3 * y);
        }
    float *o = vision_preprocess(&m, img, W, H, W, H);
    int ok = 1;
    for (int y = 0; y < H && ok; y++)
        for (int x = 0; x < W && ok; x++) ok = fabsf(o[(size_t)W * H + y * W + x] - 2 * x) < 1e-3f && fabsf(o[(size_t)2 * W * H + y * W + x] - 3 * y) < 1e-3f;
    CHECK(ok, "same-size preprocess is a copy");
    free(o);
    /* bicubic (Keys a=-0.5) keeps constants and reproduces linear ramps away from the borders */
    const int tw = 32, th = 96;
    o = vision_preprocess(&m, img, W, H, tw, th);
    double dc = 0, dx = 0, dy = 0;
    const size_t pl = (size_t)tw * th;
    for (int y = 0; y < th; y++)
        for (int x = 0; x < tw; x++) {
            dc = fmax(dc, fabs(o[(size_t)y * tw + x] - 77.0));
            if (x >= 2 && x < tw - 2) dx = fmax(dx, fabs(o[pl + (size_t)y * tw + x] - 2.0 * ((x + 0.5) * 2.0 - 0.5)));
            if (y >= 4 && y < th - 4) dy = fmax(dy, fabs(o[2 * pl + (size_t)y * tw + x] - 3.0 * ((y + 0.5) * 0.5 - 0.5)));
        }
    CHECK(dc < 0.5 && dx <= 1.0 && dy <= 1.0, "bicubic resize 64x48->32x96: const dev %g, x-ramp dev %g, y-ramp dev %g", dc, dx, dy);
    free(o);
    free(img);
}

static int load_raw(vision_model *m, const char *path) {
    char err[512] = "";
    int rc = vision_model_load(m, path, err, sizeof err);
    if (rc) fprintf(stderr, "  load error: %s\n", err);
    return rc;
}

static void test_pos_embd(const char *path) {
    vision_model m;
    if (load_raw(&m, path)) { CHECK(0, "load for pos test"); return; }
    /* identity grid: merge-order copy of the learned table */
    float *p = vision_pos_embd(&m, SPOS, SPOS);
    float *tab = malloc((size_t)SPOS * SPOS * SE * sizeof(float));
    vg_mat_to_f32(&m.pos_embd, tab);
    int ok = 1;
    for (int t = 0; t < SPOS * SPOS && ok; t++) {
        int px, py;
        vision_token_patch(&m, SPOS, t, &px, &py);
        ok = !memcmp(p + (size_t)t * SE, tab + ((size_t)py * SPOS + px) * SE, SE * sizeof(float));
    }
    CHECK(ok, "pos embd identity grid is a merge-order copy");
    free(p);
    /* resized grids keep a constant field constant (filter weights sum to 1) */
    float *save = malloc((size_t)SPOS * SPOS * SE * sizeof(float));
    memcpy(save, tab, (size_t)SPOS * SPOS * SE * sizeof(float));
    for (int i = 0; i < SPOS * SPOS; i++)
        for (int e = 0; e < SE; e++) tab[(size_t)i * SE + e] = 0.25f * e - 3.0f;
    vg_mat cm = { SPOS * SPOS, SE, VG_F32, tab };
    vg_mat orig = m.pos_embd;
    m.pos_embd = cm;
    const int sizes[][2] = { { 4, 6 }, { 12, 10 }, { 2, 16 } };
    for (int k = 0; k < 3; k++) {
        p = vision_pos_embd(&m, sizes[k][0], sizes[k][1]);
        double md = 0;
        for (int t = 0; t < sizes[k][0] * sizes[k][1]; t++)
            for (int e = 0; e < SE; e++) md = fmax(md, fabs(p[(size_t)t * SE + e] - (0.25 * e - 3.0)));
        CHECK(md < 1e-4, "pos resize %dx%d keeps constants (max dev %g)", sizes[k][0], sizes[k][1], md);
        free(p);
    }
    /* align_corners: a linear field is reproduced exactly, corners map to corners */
    for (int i = 0; i < SPOS * SPOS; i++)
        for (int e = 0; e < SE; e++) tab[(size_t)i * SE + e] = (float)(i % SPOS) + 10.0f * (float)(i / SPOS) + e;
    for (int k = 0; k < 3; k++) {
        const int gw = sizes[k][0], gh = sizes[k][1];
        p = vision_pos_embd(&m, gw, gh);
        double md = 0;
        for (int t = 0; t < gw * gh; t++) {
            int px, py;
            vision_token_patch(&m, gw, t, &px, &py);
            const double want = px * (SPOS - 1.0) / (gw - 1) + 10.0 * py * (SPOS - 1.0) / (gh - 1);
            for (int e = 0; e < SE; e++) md = fmax(md, fabs(p[(size_t)t * SE + e] - (want + e)));
        }
        CHECK(md < 1e-3, "pos resize %dx%d align_corners linear field (max dev %g)", gw, gh, md);
        free(p);
    }
    m.pos_embd = orig;
    free(tab);
    free(save);
    vision_model_free(&m);
}

static void test_reference(const char *path, const smodel *s) {
    vision_model m;
    if (load_raw(&m, path)) { CHECK(0, "load for reference test"); return; }
    const int W = SP * SPOS, H = SP * SPOS;
    uint8_t *img = test_image(W, H, 1);
    int tw, th;
    vision_target_size(&m, W, H, &tw, &th);
    CHECK(tw == W && th == H, "no resize for %dx%d", W, H);
    float *chw = vision_preprocess(&m, img, W, H, W, H);
    /* normalisation: (x/255 - mean)/std */
    CHECK(fabsf(chw[0] - (img[0] / 255.0f - 0.48f) / 0.27f) < 1e-5f, "normalisation channel 0");
    CHECK(fabsf(chw[(size_t)2 * W * H + 5] - (img[5 * 3 + 2] / 255.0f - 0.41f) / 0.28f) < 1e-5f,
          "normalisation channel 2 planar");
    float *pos = vision_pos_embd(&m, SPOS, SPOS);
    const int nt = SPOS * SPOS / 4;
    float *out = malloc((size_t)nt * SPD * sizeof(float));
    CHECK(vision_cpu_encode(&m, chw, W, H, pos, out, 0) == 0, "cpu encode");
    double *ref = reference_encode(s, chw, W, H);
    float *reff = malloc((size_t)nt * SPD * sizeof(float));
    for (int i = 0; i < nt * SPD; i++) reff[i] = (float)ref[i];
    double c, rel;
    cmp(out, reff, (size_t)nt * SPD, &c, &rel);
    printf("  cpu vs naive double reference: cosine %.9f, max_rel_err %.3g\n", c, rel);
    CHECK(rel < 1e-4 && c > 0.9999999, "cpu encoder matches naive reference (rel %g)", rel);
    free(ref); free(reff); free(out); free(pos); free(chw); free(img);
    vision_model_free(&m);
}

static void test_api(const char *f16path, const char *q8path, const char *bf16path) {
    picolm_vision_params p = picolm_vision_default_params();
    char err[512] = "";
    picolm_vision *v = picolm_vision_load(f16path, &p, err, sizeof err);
    CHECK(v != NULL, "api load: %s", err);
    if (!v) return;
    CHECK(!strcmp(picolm_vision_projector(v), "qwen3vl_merger"), "projector name");
    CHECK(picolm_vision_n_embd(v) == SPD, "n_embd");
    CHECK(!picolm_vision_uses_gpu(v) && picolm_vision_gpu_bytes(v) == 0, "cpu mode");
    /* 37x21 is resized (min 8 tokens -> >= 512 px at patch 4); grid != 8x8 so positions are interpolated */
    const int w = 37, h = 21;
    uint8_t *img = test_image(w, h, 2);
    picolm_vision_embd e;
    CHECK(picolm_vision_encode_rgb(v, img, w, h, &e) == 0, "api encode: %s", picolm_vision_error(v));
    CHECK(e.img_w % 8 == 0 && e.img_h % 8 == 0 && e.n_tokens == e.grid_w * e.grid_h &&
          e.grid_w * 8 == e.img_w && e.n_embd == SPD, "embd shape %dx%d grid %dx%d", e.img_w, e.img_h, e.grid_w,
          e.grid_h);
    CHECK(all_finite(e.data, (size_t)e.n_tokens * e.n_embd), "embd finite");
    picolm_vision_embd e2;
    CHECK(picolm_vision_encode_rgb(v, img, w, h, &e2) == 0 &&
          !memcmp(e.data, e2.data, (size_t)e.n_tokens * e.n_embd * sizeof(float)), "deterministic");
    picolm_vision_embd_free(&e2);
    CHECK(picolm_vision_encode_rgb(v, img, 0, h, &e2) == -1 && e2.data == NULL, "invalid size rejected");
    /* quantised variants stay close to the F16 model */
    const char *paths[2] = { q8path, bf16path };
    const char *names[2] = { "Q8_0", "BF16" };
    for (int k = 0; k < 2; k++) {
        picolm_vision *vq = picolm_vision_load(paths[k], &p, err, sizeof err);
        CHECK(vq != NULL, "%s load: %s", names[k], err);
        if (!vq) continue;
        picolm_vision_embd eq;
        if (picolm_vision_encode_rgb(vq, img, w, h, &eq) == 0) {
            double c, rel;
            cmp(eq.data, e.data, (size_t)e.n_tokens * e.n_embd, &c, &rel);
            printf("  %s vs F16 weights: cosine %.6f\n", names[k], c);
            CHECK(c > 0.995, "%s close to F16 (cos %g)", names[k], c);
            picolm_vision_embd_free(&eq);
        } else CHECK(0, "%s encode", names[k]);
        picolm_vision_free(vq);
    }
    picolm_vision_embd_free(&e);
    free(img);
    picolm_vision_free(v);

    if (!picolm_vision_gpu_available()) {
        p.use_gpu = 1;
        v = picolm_vision_load(f16path, &p, err, sizeof err);
        CHECK(v == NULL && strstr(err, "CUDA"), "gpu request fails cleanly without CUDA: %s", err);
        picolm_vision_free(v);
    }
}

static void test_errors(smodel *s) {
    char path[300], err[512];
    picolm_vision_params p = picolm_vision_default_params();
    snprintf(path, sizeof path, "%s/bad.gguf", dir);
    wopts o = { "gemma3", 0, -1 };
    write_gguf(path, s, o);
    err[0] = 0;
    CHECK(!picolm_vision_load(path, &p, err, sizeof err) && strstr(err, "gemma3") &&
          strstr(err, "not supported"), "unsupported projector: %s", err);
    o.projector = "qwen3vl_merger";
    o.deepstack = 1;
    write_gguf(path, s, o);
    CHECK(!picolm_vision_load(path, &p, err, sizeof err) && strstr(err, "deepstack"), "deepstack rejected: %s", err);
    o.deepstack = 0;
    o.skip_tensor = 7; /* a block weight */
    write_gguf(path, s, o);
    CHECK(!picolm_vision_load(path, &p, err, sizeof err) && strstr(err, "missing tensor"), "missing tensor: %s", err);
    /* truncated file */
    o.skip_tensor = -1;
    write_gguf(path, s, o);
    FILE *f = fopen(path, "rb+");
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fclose(f);
    CHECK(truncate(path, len - 100) == 0, "truncate");
    CHECK(!picolm_vision_load(path, &p, err, sizeof err) && strstr(err, "past end"), "truncated data: %s", err);
    CHECK(truncate(path, 40) == 0, "truncate");
    CHECK(!picolm_vision_load(path, &p, err, sizeof err), "truncated header: %s", err);
    CHECK(!picolm_vision_load("/nonexistent/x.gguf", &p, err, sizeof err), "missing file");
    unlink(path);
}

static void test_gpu(const char *f16path, const char *q8path) {
    if (!picolm_vision_gpu_available()) {
        printf("  GPU tests skipped (CPU-only build)\n");
        return;
    }
    const char *paths[2] = { f16path, q8path };
    /* sizes: learned grid (no interpolation), non-square resized, larger multi-tile */
    const int sizes[][2] = { { 32, 32 }, { 37, 21 }, { 96, 64 }, { 200, 120 } };
    for (int k = 0; k < 2; k++) {
        picolm_vision_params pc = picolm_vision_default_params(), pg = pc;
        pg.use_gpu = 1;
        char err[512] = "";
        picolm_vision *vc = picolm_vision_load(paths[k], &pc, err, sizeof err);
        picolm_vision *vg = picolm_vision_load(paths[k], &pg, err, sizeof err);
        if (!vg) {
            printf("  GPU tests skipped: %s\n", err);
            picolm_vision_free(vc);
            return;
        }
        for (int i = 0; i < 4; i++) {
            const int w = sizes[i][0], h = sizes[i][1];
            uint8_t *img = test_image(w, h, 3 + i);
            picolm_vision_embd ec, eg;
            int okc = picolm_vision_encode_rgb(vc, img, w, h, &ec) == 0;
            int okg = picolm_vision_encode_rgb(vg, img, w, h, &eg) == 0;
            CHECK(okc && okg, "encode %dx%d: %s", w, h, okg ? "" : picolm_vision_error(vg));
            if (okc && okg) {
                double c, rel;
                cmp(eg.data, ec.data, (size_t)ec.n_tokens * ec.n_embd, &c, &rel);
                printf("  GPU vs CPU %s %dx%d (%d tokens): cosine %.7f, max_rel_err %.3g, %.2f vs %.2f ms\n",
                       k ? "Q8_0" : "F16", w, h, ec.n_tokens * 4, c, rel, eg.ms_encode, ec.ms_encode);
                CHECK(rel <= 2e-3, "GPU vs CPU max_rel_err %g > 2e-3", rel);
                CHECK(all_finite(eg.data, (size_t)eg.n_tokens * eg.n_embd), "GPU finite");
            }
            picolm_vision_embd_free(&ec);
            picolm_vision_embd_free(&eg);
            free(img);
        }
        CHECK(picolm_vision_gpu_bytes(vg) > 0, "gpu bytes reported");
        picolm_vision_free(vc);
        picolm_vision_free(vg);
    }
}

int main(void) {
    const char *tmp = getenv("TMPDIR");
    snprintf(dir, sizeof dir, "%s/picolm_vision_test_XXXXXX", tmp && *tmp ? tmp : "/tmp");
    if (!mkdtemp(dir)) { perror("mkdtemp"); return 1; }
    char f16[300], q8[300], bf16[300];
    snprintf(f16, sizeof f16, "%s/f16.gguf", dir);
    snprintf(q8, sizeof q8, "%s/q8.gguf", dir);
    snprintf(bf16, sizeof bf16, "%s/bf16.gguf", dir);
    smodel *s = calloc(1, sizeof(smodel)), *sq = calloc(1, sizeof(smodel)), *sb = calloc(1, sizeof(smodel));
    wopts o = { "qwen3vl_merger", 0, -1 };
    build_model(s, VG_F16);
    build_model(sq, VG_Q8_0);
    build_model(sb, VG_BF16);
    CHECK(write_gguf(f16, s, o) == 0 && write_gguf(q8, sq, o) == 0 && write_gguf(bf16, sb, o) == 0, "write gguf");

    printf("fp16 conversion\n");   test_fp16();
    printf("ppm\n");               test_ppm();
    printf("target size\n");       test_target_size();
    test_resize();
    printf("position embedding\n"); test_pos_embd(f16);
    printf("cpu reference (F16)\n"); test_reference(f16, s);
    printf("cpu reference (Q8_0)\n"); test_reference(q8, sq);
    printf("api\n");               test_api(f16, q8, bf16);
    printf("errors\n");            test_errors(s);
    printf("gpu\n");               test_gpu(f16, q8);

    unlink(f16); unlink(q8); unlink(bf16);
    char p[300];
    const char *junk[] = { "a.ppm", "b.pgm", "c.ppm" };
    for (int i = 0; i < 3; i++) { snprintf(p, sizeof p, "%s/%s", dir, junk[i]); unlink(p); }
    rmdir(dir);
    free_model(s); free_model(sq); free_model(sb);
    free(s); free(sq); free(sb);
    printf("%d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
