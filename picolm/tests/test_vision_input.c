/*
 * Unit tests for the image-input helpers linked into picolm:
 * experimental/vision_image.c (PPM/PNG/JPEG decode, base64) and
 * vision_input.c (marker expansion, token splicing). No model file needed:
 * the encoder and the model's image registry are stubbed below.
 *   make test-vision-input
 */
#include "../experimental/vision.h"
#include "../vision_input.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

/* 3x2 RGB PNG: red green blue / (10,20,30) (200,100,50) black */
static const unsigned char png_3x2[80] = {
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x02, 0x08, 0x02, 0x00, 0x00, 0x00, 0x12, 0x16, 0xf1,
    0x4d, 0x00, 0x00, 0x00, 0x17, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0xf8, 0xcf, 0xc0, 0xc0,
    0x00, 0xc1, 0x5c, 0x22, 0x72, 0x27, 0x52, 0x8c, 0x18, 0x18, 0x18, 0x00, 0x36, 0x1f, 0x04, 0x98,
    0x62, 0x82, 0x37, 0x69, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
};

/* 8x8 JPEG (q95), solid (200,40,40) */
static const unsigned char jpg_8x8[634] = {
    0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x00, 0x00, 0x01,
    0x00, 0x01, 0x00, 0x00, 0xff, 0xdb, 0x00, 0x43, 0x00, 0x02, 0x01, 0x01, 0x01, 0x01, 0x01, 0x02,
    0x01, 0x01, 0x01, 0x02, 0x02, 0x02, 0x02, 0x02, 0x04, 0x03, 0x02, 0x02, 0x02, 0x02, 0x05, 0x04,
    0x04, 0x03, 0x04, 0x06, 0x05, 0x06, 0x06, 0x06, 0x05, 0x06, 0x06, 0x06, 0x07, 0x09, 0x08, 0x06,
    0x07, 0x09, 0x07, 0x06, 0x06, 0x08, 0x0b, 0x08, 0x09, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x06, 0x08,
    0x0b, 0x0c, 0x0b, 0x0a, 0x0c, 0x09, 0x0a, 0x0a, 0x0a, 0xff, 0xdb, 0x00, 0x43, 0x01, 0x02, 0x02,
    0x02, 0x02, 0x02, 0x02, 0x05, 0x03, 0x03, 0x05, 0x0a, 0x07, 0x06, 0x07, 0x0a, 0x0a, 0x0a, 0x0a,
    0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a,
    0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a,
    0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0xff, 0xc0,
    0x00, 0x11, 0x08, 0x00, 0x08, 0x00, 0x08, 0x03, 0x01, 0x22, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11,
    0x01, 0xff, 0xc4, 0x00, 0x1f, 0x00, 0x00, 0x01, 0x05, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09,
    0x0a, 0x0b, 0xff, 0xc4, 0x00, 0xb5, 0x10, 0x00, 0x02, 0x01, 0x03, 0x03, 0x02, 0x04, 0x03, 0x05,
    0x05, 0x04, 0x04, 0x00, 0x00, 0x01, 0x7d, 0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21,
    0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23,
    0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17,
    0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a,
    0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a,
    0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a,
    0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99,
    0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7,
    0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5,
    0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1,
    0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa, 0xff, 0xc4, 0x00, 0x1f, 0x01, 0x00, 0x03,
    0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01,
    0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0xff, 0xc4, 0x00, 0xb5, 0x11, 0x00,
    0x02, 0x01, 0x02, 0x04, 0x04, 0x03, 0x04, 0x07, 0x05, 0x04, 0x04, 0x00, 0x01, 0x02, 0x77, 0x00,
    0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71, 0x13,
    0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0, 0x15,
    0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26, 0x27,
    0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88,
    0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6,
    0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4,
    0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe2,
    0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9,
    0xfa, 0xff, 0xda, 0x00, 0x0c, 0x03, 0x01, 0x00, 0x02, 0x11, 0x03, 0x11, 0x00, 0x3f, 0x00, 0xf9,
    0x7e, 0x8a, 0x28, 0xaf, 0xc4, 0xcf, 0xf5, 0x00, 0xff, 0xd9,
};

/* ---- stubs: fake encoder (grid = image size, value = image index) and a
 * registry that records what mm_splice_images() hands to the model ---- */
struct picolm_vision { int n_embd; };
static struct { int start, n, gw, gh; float v0; uint64_t tag; } reg[8];
static int n_reg = 0, n_encode = 0;
picolm_vision_params picolm_vision_default_params(void) { picolm_vision_params p = {0, 0, 0, 0, 0}; return p; }
int picolm_vision_gpu_available(void) { return 0; }
int picolm_vision_uses_gpu(const picolm_vision *v) { (void)v; return 0; }
int picolm_vision_n_embd(const picolm_vision *v) { return v->n_embd; }
const char *picolm_vision_error(const picolm_vision *v) { (void)v; return "stub"; }
int picolm_vision_encode_rgb(picolm_vision *v, const uint8_t *rgb, int w, int h, picolm_vision_embd *o) {
    memset(o, 0, sizeof(*o));
    n_encode++;
    o->n_tokens = w * h; o->n_embd = v->n_embd; o->grid_w = w; o->grid_h = h;
    o->data = (float *)malloc((size_t)w * h * v->n_embd * sizeof(float));
    for (int i = 0; i < w * h * v->n_embd; i++) o->data[i] = rgb[0];
    return 0;
}
void picolm_vision_embd_free(picolm_vision_embd *e) { free(e->data); e->data = NULL; }
void qwen4_images_clear(model_t *m) { (void)m; n_reg = 0; }
int qwen4_image_token(const model_t *m) { (void)m; return 999; }
int qwen4_image_add(model_t *m, int start, const float *embd, int n_embd, int gw, int gh,
                    uint64_t tag, char *err, size_t errlen) {
    (void)m; (void)n_embd; (void)err; (void)errlen;
    reg[n_reg].start = start; reg[n_reg].n = gw * gh; reg[n_reg].gw = gw; reg[n_reg].gh = gh;
    reg[n_reg].v0 = embd[0]; reg[n_reg].tag = tag;
    n_reg++;
    return 0;
}

static const unsigned char want_3x2[18] = {255,0,0, 0,255,0, 0,0,255, 10,20,30, 200,100,50, 0,0,0};

static void test_png(void) {
    int w = 0, h = 0; char err[256] = "";
    uint8_t *rgb = picolm_vision_decode_image(png_3x2, sizeof(png_3x2), &w, &h, err, sizeof(err));
    CHECK(rgb != NULL, "png decode: %s", err);
    if (!rgb) return;
    CHECK(w == 3 && h == 2, "png size %dx%d", w, h);
    CHECK(memcmp(rgb, want_3x2, 18) == 0, "png pixels differ");
    free(rgb);
}

static void test_jpeg(void) {
    int w = 0, h = 0; char err[256] = "";
    uint8_t *rgb = picolm_vision_decode_image(jpg_8x8, sizeof(jpg_8x8), &w, &h, err, sizeof(err));
    CHECK(rgb != NULL, "jpeg decode: %s", err);
    if (!rgb) return;
    CHECK(w == 8 && h == 8, "jpeg size %dx%d", w, h);
    int maxd = 0;
    for (int i = 0; i < 64; i++) {
        const int want[3] = {200, 40, 40};
        for (int c = 0; c < 3; c++) {
            int d = abs((int)rgb[i * 3 + c] - want[c]);
            if (d > maxd) maxd = d;
        }
    }
    CHECK(maxd <= 4, "jpeg max pixel error %d", maxd);
    free(rgb);
}

static void test_ppm(void) {
    const char p6[] = "P6\n# comment\n3 2\n255\n";
    unsigned char buf[64];
    memcpy(buf, p6, sizeof(p6) - 1);
    memcpy(buf + sizeof(p6) - 1, want_3x2, 18);
    int w = 0, h = 0; char err[256] = "";
    uint8_t *rgb = picolm_vision_decode_image(buf, sizeof(p6) - 1 + 18, &w, &h, err, sizeof(err));
    CHECK(rgb && w == 3 && h == 2 && memcmp(rgb, want_3x2, 18) == 0, "P6 decode: %s", err);
    free(rgb);
    /* truncated pixel data must fail, not read past the buffer */
    rgb = picolm_vision_decode_image(buf, sizeof(p6) - 1 + 17, &w, &h, err, sizeof(err));
    CHECK(rgb == NULL, "truncated P6 accepted");
    free(rgb);
    const char p5[] = "P5 2 1 255 ";
    unsigned char g[16];
    memcpy(g, p5, sizeof(p5) - 1); g[sizeof(p5) - 1] = 7; g[sizeof(p5)] = 250;
    rgb = picolm_vision_decode_image(g, sizeof(p5) + 1, &w, &h, err, sizeof(err));
    CHECK(rgb && w == 2 && h == 1 && rgb[0] == 7 && rgb[2] == 7 && rgb[3] == 250 && rgb[5] == 250,
          "P5 decode: %s", err);
    free(rgb);
}

static void test_garbage(void) {
    const unsigned char junk[] = "this is not an image at all";
    int w = 0, h = 0; char err[256] = "";
    uint8_t *rgb = picolm_vision_decode_image(junk, sizeof(junk), &w, &h, err, sizeof(err));
    CHECK(rgb == NULL && err[0], "garbage accepted");
    /* truncated PNG */
    rgb = picolm_vision_decode_image(png_3x2, 40, &w, &h, err, sizeof(err));
    CHECK(rgb == NULL, "truncated png accepted");
    free(rgb);
    rgb = picolm_vision_decode_image(NULL, 0, &w, &h, err, sizeof(err));
    CHECK(rgb == NULL, "empty buffer accepted");
}

static void test_base64(void) {
    size_t n = 0;
    uint8_t *d = picolm_base64_decode("aGVsbG8=", 8, &n);
    CHECK(d && n == 5 && memcmp(d, "hello", 5) == 0, "base64 hello");
    free(d);
    d = picolm_base64_decode("aGVs\nbG8gd29y bGQ", 17, &n);
    CHECK(d && n == 11 && memcmp(d, "hello world", 11) == 0, "base64 whitespace/no padding");
    free(d);
    d = picolm_base64_decode("-_8", 3, &n);  /* URL alphabet: fb ff */
    CHECK(d && n == 2 && d[0] == 0xfb && d[1] == 0xff, "base64 url alphabet");
    free(d);
    d = picolm_base64_decode("aGV$bG8", 7, &n);
    CHECK(d == NULL, "base64 bad char accepted");
    free(d);
    const char *b64 = "iVBORw0KGgoAAAANSUhEUgAAAAMAAAACCAIAAAASFvFNAAAAF0lEQVR4nGP4z8DAAMFcInInUowYGBgANh8EmGKCN2kAAAAASUVORK5CYII=";
    d = picolm_base64_decode(b64, strlen(b64), &n);
    CHECK(d && n == sizeof(png_3x2) && memcmp(d, png_3x2, n) == 0, "base64 png round trip");
    free(d);
}

static void test_markers(void) {
    const char *t = "a<__media__>b<__media__><__media__";
    size_t n = 0; int k = -1;
    char *o = mm_expand_markers(t, strlen(t), &n, &k);
    const char *want = "a<|vision_start|><|vision_end|>b<|vision_start|><|vision_end|><__media__";
    CHECK(o && k == 2 && n == strlen(want) && strcmp(o, want) == 0, "markers: got '%s' (%d)", o ? o : "", k);
    free(o);
    o = mm_expand_markers("", 0, &n, &k);
    CHECK(o && k == 0 && n == 0, "markers empty");
    free(o);
}

static void test_splice(void) {
    static model_t m;   /* large: keep it off the stack */
    m.config.is_qwen4 = 1; m.config.n_embd = 4;
    struct picolm_vision v = {4};
    enum { VS = 50, VE = 51 };
    /* bos, text, [vs ve], text, [vs ve], text */
    int init[] = {1, 10, VS, VE, 11, 12, VS, VE, 13};
    int cap = 9, n = 9;
    int *tok = (int *)malloc(sizeof(init));
    memcpy(tok, init, sizeof(init));
    uint8_t px_a[6] = {7}, px_b[12] = {8};
    mm_image_t imgs[2] = {{px_a, 2, 1}, {px_b, 2, 2}};   /* 2 and 4 tokens */
    char err[256] = "";
    mm_cache_t cache;
    memset(&cache, 0, sizeof(cache));
    n_encode = 0;
    int rc = mm_splice_images(&m, &v, &tok, &n, &cap, VS, VE, imgs, 2, &cache, 0, err, sizeof(err));
    const int want[] = {1, 10, VS, 999, 999, VE, 11, 12, VS, 999, 999, 999, 999, VE, 13};
    CHECK(rc == 6 && n == 15 && memcmp(tok, want, sizeof(want)) == 0, "splice tokens (rc %d n %d: %s)", rc, n, err);
    CHECK(n_reg == 2 && reg[0].start == 3 && reg[0].n == 2 && reg[0].v0 == 7.0f &&
          reg[1].start == 9 && reg[1].n == 4 && reg[1].gw == 2 && reg[1].gh == 2 && reg[1].v0 == 8.0f,
          "splice registry");
    CHECK(n_encode == 2 && cache.n == 2 && reg[0].tag == mm_image_hash(&imgs[0]) && reg[0].tag != reg[1].tag,
          "splice tags/cache");
    /* same images again: embeddings come from the cache, encoder not run */
    n = 9; memcpy(tok, init, sizeof(init));
    rc = mm_splice_images(&m, &v, &tok, &n, &cap, VS, VE, imgs, 2, &cache, 0, err, sizeof(err));
    CHECK(rc == 6 && n_encode == 2 && n_reg == 2 && reg[1].v0 == 8.0f && memcmp(tok, want, sizeof(want)) == 0,
          "splice cache hit (encodes %d)", n_encode);
    /* one pixel changed: that image is encoded again */
    px_b[5] = 1;
    n = 9; memcpy(tok, init, sizeof(init));
    rc = mm_splice_images(&m, &v, &tok, &n, &cap, VS, VE, imgs, 2, &cache, 0, err, sizeof(err));
    CHECK(rc == 6 && n_encode == 3, "splice cache miss (encodes %d)", n_encode);
    mm_cache_free(&cache);
    /* pair/image count mismatch fails before encoding, tokens untouched */
    n = 9; memcpy(tok, init, sizeof(init));
    rc = mm_splice_images(&m, &v, &tok, &n, &cap, VS, VE, imgs, 1, NULL, 0, err, sizeof(err));
    CHECK(rc == -1 && n == 9 && n_reg == 0, "splice count mismatch");
    /* projector width must match the model */
    v.n_embd = 5;
    rc = mm_splice_images(&m, &v, &tok, &n, &cap, VS, VE, imgs, 2, NULL, 0, err, sizeof(err));
    CHECK(rc == -1, "splice width mismatch accepted");
    free(tok);
}

int main(void) {
    test_png();
    test_jpeg();
    test_ppm();
    test_garbage();
    test_base64();
    test_markers();
    test_splice();
    printf("test_vision_input: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
