/*
 * picolm-vision: encode one image with an mmproj GGUF and print the embedding
 * shape, statistics and timing; optionally write the embeddings as raw F32
 * (token-major) or JSON.
 */
#define _GNU_SOURCE
#include "vision.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void usage(const char *argv0) {
    fprintf(stderr,
            "usage: %s -m <mmproj.gguf> (-i <image.ppm> | --synthetic WxH) [options]\n"
            "  -m, --mmproj FILE     mmproj GGUF (projector: qwen3vl_merger)\n"
            "  -i, --image FILE      binary PPM (P6) or PGM (P5), maxval 255\n"
            "      --synthetic WxH   use a deterministic test pattern instead of a file\n"
            "      --gpu             CUDA FP16 encoder (CUDA build only)\n"
            "      --compare-cpu     also run the CPU F32 encoder and print the difference\n"
            "  -t, --threads N       CPU threads (default: all)\n"
            "      --min-tokens N    dynamic resize: minimum output tokens (default 8)\n"
            "      --max-tokens N    dynamic resize: maximum output tokens (default 2116)\n"
            "      --repeat N        encode N times, report the last (timing warm-up)\n"
            "  -o, --out FILE        write embeddings as raw little-endian F32\n"
            "      --json FILE       write shape + embeddings as JSON\n",
            argv0);
}

static uint8_t *synthetic_image(int w, int h) {
    uint8_t *p = malloc((size_t)w * h * 3);
    if (!p) return NULL;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            uint8_t *q = p + ((size_t)y * w + x) * 3;
            q[0] = (uint8_t)(255 * x / (w > 1 ? w - 1 : 1));
            q[1] = (uint8_t)(255 * y / (h > 1 ? h - 1 : 1));
            q[2] = (uint8_t)(((x / 16 + y / 16) & 1) ? 200 : 40);
        }
    return p;
}

static void stats(const float *v, size_t n, const char *tag) {
    double s = 0, s2 = 0, mn = INFINITY, mx = -INFINITY;
    size_t bad = 0;
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(v[i])) { bad++; continue; }
        s += v[i];
        s2 += (double)v[i] * v[i];
        if (v[i] < mn) mn = v[i];
        if (v[i] > mx) mx = v[i];
    }
    const double mean = s / (double)n;
    printf("%s: mean %.6f std %.6f min %.6f max %.6f l2 %.4f non-finite %zu\n", tag, mean,
           sqrt(fmax(s2 / (double)n - mean * mean, 0.0)), mn, mx, sqrt(s2), bad);
}

int main(int argc, char **argv) {
    const char *mpath = NULL, *ipath = NULL, *opath = NULL, *jpath = NULL;
    int sw = 0, sh = 0, compare = 0, repeat = 1;
    picolm_vision_params p = picolm_vision_default_params();
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const int more = i + 1 < argc;
        if ((!strcmp(a, "-m") || !strcmp(a, "--mmproj")) && more) mpath = argv[++i];
        else if ((!strcmp(a, "-i") || !strcmp(a, "--image")) && more) ipath = argv[++i];
        else if (!strcmp(a, "--synthetic") && more) {
            if (sscanf(argv[++i], "%dx%d", &sw, &sh) != 2 || sw < 1 || sh < 1 || sw > 16384 || sh > 16384) {
                fprintf(stderr, "bad --synthetic size\n");
                return 2;
            }
        } else if (!strcmp(a, "--gpu")) p.use_gpu = 1;
        else if (!strcmp(a, "--compare-cpu")) compare = 1;
        else if ((!strcmp(a, "-t") || !strcmp(a, "--threads")) && more) p.n_threads = atoi(argv[++i]);
        else if (!strcmp(a, "--min-tokens") && more) p.min_tokens = atoi(argv[++i]);
        else if (!strcmp(a, "--max-tokens") && more) p.max_tokens = atoi(argv[++i]);
        else if (!strcmp(a, "--repeat") && more) repeat = atoi(argv[++i]);
        else if ((!strcmp(a, "-o") || !strcmp(a, "--out")) && more) opath = argv[++i];
        else if (!strcmp(a, "--json") && more) jpath = argv[++i];
        else if (!strcmp(a, "-h") || !strcmp(a, "--help")) { usage(argv[0]); return 0; }
        else { fprintf(stderr, "unknown or incomplete argument: %s\n", a); usage(argv[0]); return 2; }
    }
    if (!mpath || (!ipath && !sw)) { usage(argv[0]); return 2; }
    if (repeat < 1) repeat = 1;

    int w = sw, h = sh;
    uint8_t *rgb = ipath ? picolm_vision_read_ppm(ipath, &w, &h) : synthetic_image(sw, sh);
    if (!rgb) { fprintf(stderr, "cannot read image %s (need binary PPM/PGM, maxval 255)\n", ipath ? ipath : "(synthetic)"); return 1; }

    p.verbose = 1;
    char err[512] = "";
    picolm_vision *v = picolm_vision_load(mpath, &p, err, sizeof(err));
    if (!v) { fprintf(stderr, "load failed: %s\n", err); free(rgb); return 1; }

    picolm_vision_embd e = {0};
    for (int r = 0; r < repeat; r++) {
        picolm_vision_embd_free(&e);
        if (picolm_vision_encode_rgb(v, rgb, w, h, &e) != 0) {
            fprintf(stderr, "encode failed: %s\n", picolm_vision_error(v));
            picolm_vision_free(v);
            free(rgb);
            return 1;
        }
    }
    printf("projector: %s (%s)\n", picolm_vision_projector(v), picolm_vision_uses_gpu(v) ? "CUDA FP16" : "CPU F32");
    printf("image: %dx%d -> %dx%d, token grid %dx%d\n", w, h, e.img_w, e.img_h, e.grid_w, e.grid_h);
    printf("embeddings: %d tokens x %d\n", e.n_tokens, e.n_embd);
    stats(e.data, (size_t)e.n_tokens * e.n_embd, "stats");
    printf("first values:");
    for (int i = 0; i < 8 && i < e.n_embd; i++) printf(" %.5f", e.data[i]);
    printf("\n");
    printf("time: preprocess %.1f ms, encode %.1f ms\n", e.ms_preprocess, e.ms_encode);
    if (picolm_vision_uses_gpu(v)) printf("gpu memory: %.1f MiB\n", (double)picolm_vision_gpu_bytes(v) / 1048576.0);

    int rc = 0;
    if (compare) {
        picolm_vision_params pc = p;
        pc.use_gpu = 0;
        pc.verbose = 0;
        picolm_vision *vc = picolm_vision_load(mpath, &pc, err, sizeof(err));
        picolm_vision_embd c = {0};
        if (!vc || picolm_vision_encode_rgb(vc, rgb, w, h, &c) != 0) {
            fprintf(stderr, "CPU reference failed: %s\n", vc ? picolm_vision_error(vc) : err);
            rc = 1;
        } else {
            double dot = 0, na = 0, nb = 0, maxd = 0, maxc = 0;
            const size_t n = (size_t)c.n_tokens * c.n_embd;
            for (size_t i = 0; i < n; i++) {
                dot += (double)e.data[i] * c.data[i];
                na += (double)e.data[i] * e.data[i];
                nb += (double)c.data[i] * c.data[i];
                maxd = fmax(maxd, fabs((double)e.data[i] - c.data[i]));
                maxc = fmax(maxc, fabs((double)c.data[i]));
            }
            printf("cpu reference: encode %.1f ms; cosine %.6f, max_abs_err %.3g, max_rel_err %.3g\n",
                   c.ms_encode, dot / sqrt(na * nb + 1e-300), maxd, maxd / (maxc + 1e-30));
        }
        picolm_vision_embd_free(&c);
        picolm_vision_free(vc);
    }
    if (opath) {
        FILE *f = fopen(opath, "wb");
        if (!f || fwrite(e.data, sizeof(float), (size_t)e.n_tokens * e.n_embd, f) != (size_t)e.n_tokens * e.n_embd) {
            fprintf(stderr, "cannot write %s\n", opath);
            rc = 1;
        }
        if (f) fclose(f);
    }
    if (jpath) {
        FILE *f = fopen(jpath, "w");
        if (!f) {
            fprintf(stderr, "cannot write %s\n", jpath);
            rc = 1;
        } else {
            fprintf(f, "{\"projector\":\"%s\",\"n_tokens\":%d,\"n_embd\":%d,\"grid\":[%d,%d],\"image\":[%d,%d],"
                    "\"ms_encode\":%.3f,\"embedding\":[", picolm_vision_projector(v), e.n_tokens, e.n_embd,
                    e.grid_w, e.grid_h, e.img_w, e.img_h, e.ms_encode);
            for (int t = 0; t < e.n_tokens; t++) {
                fputs(t ? ",[" : "[", f);
                for (int j = 0; j < e.n_embd; j++) fprintf(f, j ? ",%.7g" : "%.7g", e.data[(size_t)t * e.n_embd + j]);
                fputc(']', f);
            }
            fputs("]}\n", f);
            fclose(f);
        }
    }
    picolm_vision_embd_free(&e);
    picolm_vision_free(v);
    free(rgb);
    return rc;
}
