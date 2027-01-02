/* Image file / data-URL decoding for the vision encoder.
 *
 * PPM/PGM (P6/P5, maxval 255) is parsed here; PNG and JPEG go through the
 * vendored stb_image.h (v2.30, public domain / MIT, same file llama.cpp's
 * mtmd uses, so both tools see bit-identical pixels). Only the PNG and JPEG
 * decoders are compiled in, from memory only (no stdio), with a 16384-pixel
 * side limit. Alpha is dropped (stb's 3-channel load, as mtmd does). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vision.h"

#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_NO_STDIO
#define STBI_NO_HDR
#define STBI_NO_LINEAR
#define STBI_NO_THREAD_LOCALS
#define STBI_MAX_DIMENSIONS 16384
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#if defined(__GNUC__)
/* file-wide: unused static stb functions are reported at the end of the file */
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpedantic"
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wimplicit-fallthrough"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wtype-limits"
#pragma GCC diagnostic ignored "-Wshadow"
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#pragma GCC diagnostic ignored "-Wdouble-promotion"
#pragma GCC diagnostic ignored "-Wcast-qual"
#endif
#include "stb_image.h"
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

#define VI_MAX_FILE (256u << 20)   /* refuse image files above 256 MiB */
#define VI_MAX_SIDE 16384

static void vi_err(char *err, size_t en, const char *msg) {
    if (err && en) snprintf(err, en, "%s", msg);
}

/* PPM header integer: skips whitespace and # comments */
static int vi_ppm_int(const uint8_t *b, size_t n, size_t *p, int *out) {
    for (;;) {
        if (*p >= n) return -1;
        const uint8_t c = b[*p];
        if (c == '#') { while (*p < n && b[*p] != '\n') (*p)++; continue; }
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') { (*p)++; continue; }
        break;
    }
    if (b[*p] < '0' || b[*p] > '9') return -1;
    long v = 0;
    while (*p < n && b[*p] >= '0' && b[*p] <= '9') {
        v = v * 10 + (b[*p] - '0');
        if (v > 1000000) return -1;
        (*p)++;
    }
    *out = (int)v;
    return 0;
}

static uint8_t *vi_decode_ppm(const uint8_t *b, size_t n, int *w, int *h, char *err, size_t en) {
    size_t p = 2;
    int W, H, maxv;
    if (vi_ppm_int(b, n, &p, &W) || vi_ppm_int(b, n, &p, &H) || vi_ppm_int(b, n, &p, &maxv) ||
        W < 1 || H < 1 || W > VI_MAX_SIDE || H > VI_MAX_SIDE || maxv != 255 || p >= n) {
        vi_err(err, en, "bad PPM/PGM header (need P6/P5, maxval 255, side <= 16384)");
        return NULL;
    }
    p++; /* the single whitespace after maxval */
    const int ch = b[1] == '6' ? 3 : 1;
    const size_t need = (size_t)W * H * ch;
    if (n - p < need) { vi_err(err, en, "truncated PPM/PGM data"); return NULL; }
    uint8_t *rgb = (uint8_t *)malloc((size_t)W * H * 3);
    if (!rgb) { vi_err(err, en, "out of memory"); return NULL; }
    if (ch == 3) memcpy(rgb, b + p, need);
    else
        for (size_t i = 0; i < (size_t)W * H; i++) rgb[i * 3] = rgb[i * 3 + 1] = rgb[i * 3 + 2] = b[p + i];
    *w = W; *h = H;
    return rgb;
}

uint8_t *picolm_vision_decode_image(const uint8_t *buf, size_t len, int *w, int *h,
                                    char *err, size_t en) {
    if (!buf || len < 8) { vi_err(err, en, "image data too short"); return NULL; }
    if (buf[0] == 'P' && (buf[1] == '6' || buf[1] == '5'))
        return vi_decode_ppm(buf, len, w, h, err, en);
    const int is_png = memcmp(buf, "\x89PNG\r\n\x1a\n", 8) == 0;
    const int is_jpg = buf[0] == 0xFF && buf[1] == 0xD8 && buf[2] == 0xFF;
    if (!is_png && !is_jpg) { vi_err(err, en, "unsupported image format (PPM, PGM, PNG, JPEG)"); return NULL; }
    if (len > VI_MAX_FILE) { vi_err(err, en, "image data too large"); return NULL; }
    int W = 0, H = 0, comp = 0;
    uint8_t *px = stbi_load_from_memory(buf, (int)len, &W, &H, &comp, 3);
    if (!px) {
        const char *why = stbi_failure_reason();
        if (err && en) snprintf(err, en, "%s decode failed: %s", is_png ? "PNG" : "JPEG", why ? why : "?");
        return NULL;
    }
    /* stbi memory comes from malloc (default STBI_MALLOC): caller frees with free() */
    *w = W; *h = H;
    return px;
}

uint8_t *picolm_vision_load_image(const char *path, int *w, int *h, char *err, size_t en) {
    FILE *f = fopen(path, "rb");
    if (!f) { if (err && en) snprintf(err, en, "cannot open %s", path); return NULL; }
    uint8_t *buf = NULL;
    size_t n = 0, cap = 0;
    for (;;) {
        if (n == cap) {
            if (cap >= VI_MAX_FILE) { vi_err(err, en, "image file too large"); free(buf); fclose(f); return NULL; }
            cap = cap ? cap * 2 : (1u << 16);
            uint8_t *nb = (uint8_t *)realloc(buf, cap);
            if (!nb) { vi_err(err, en, "out of memory"); free(buf); fclose(f); return NULL; }
            buf = nb;
        }
        const size_t r = fread(buf + n, 1, cap - n, f);
        n += r;
        if (r == 0) break;
    }
    fclose(f);
    uint8_t *rgb = picolm_vision_decode_image(buf, n, w, h, err, en);
    free(buf);
    return rgb;
}

/* RFC 4648 base64 (standard alphabet; '-' and '_' accepted too). Whitespace is
 * skipped, '=' ends the data. Returns a malloc'd buffer or NULL on bad input. */
uint8_t *picolm_base64_decode(const char *s, size_t len, size_t *out_len) {
    uint8_t *out = (uint8_t *)malloc(len / 4 * 3 + 4);
    if (!out) return NULL;
    uint32_t acc = 0;
    int bits = 0;
    size_t o = 0;
    for (size_t i = 0; i < len; i++) {
        const unsigned char c = (unsigned char)s[i];
        int v;
        if (c >= 'A' && c <= 'Z') v = c - 'A';
        else if (c >= 'a' && c <= 'z') v = c - 'a' + 26;
        else if (c >= '0' && c <= '9') v = c - '0' + 52;
        else if (c == '+' || c == '-') v = 62;
        else if (c == '/' || c == '_') v = 63;
        else if (c == '=') break;
        else if (c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
        else { free(out); return NULL; }
        acc = (acc << 6) | (uint32_t)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out[o++] = (uint8_t)(acc >> bits);
        }
    }
    *out_len = o;
    return out;
}
