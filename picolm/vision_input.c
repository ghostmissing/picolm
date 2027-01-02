/* See vision_input.h. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vision_input.h"

char *mm_expand_markers(const char *text, size_t len, size_t *out_len, int *n_markers) {
    const size_t ml = strlen(MM_MARKER);
    const size_t rl = strlen(MM_VISION_START) + strlen(MM_VISION_END);
    int n = 0;
    for (size_t i = 0; i + ml <= len; i++)
        if (memcmp(text + i, MM_MARKER, ml) == 0) { n++; i += ml - 1; }
    char *out = (char *)malloc(len + (size_t)n * (rl > ml ? rl - ml : 0) + 1);
    if (!out) return NULL;
    size_t o = 0;
    for (size_t i = 0; i < len;) {
        if (i + ml <= len && memcmp(text + i, MM_MARKER, ml) == 0) {
            memcpy(out + o, MM_VISION_START, strlen(MM_VISION_START)); o += strlen(MM_VISION_START);
            memcpy(out + o, MM_VISION_END, strlen(MM_VISION_END));     o += strlen(MM_VISION_END);
            i += ml;
        } else {
            out[o++] = text[i++];
        }
    }
    out[o] = '\0';
    if (out_len) *out_len = o;
    if (n_markers) *n_markers = n;
    return out;
}

void mm_cache_free(mm_cache_t *c) {
    for (int i = 0; i < c->n; i++) picolm_vision_embd_free(&c->e[i]);
    c->n = 0;
}

uint64_t mm_image_hash(const mm_image_t *img) {
    uint64_t h = 1469598103934665603ull;
    const int dims[2] = {img->w, img->h};
    const uint8_t *d = (const uint8_t *)dims;
    for (size_t i = 0; i < sizeof(dims); i++) { h ^= d[i]; h *= 1099511628211ull; }
    const size_t n = (size_t)img->w * (size_t)img->h * 3;
    for (size_t i = 0; i < n; i++) { h ^= img->rgb[i]; h *= 1099511628211ull; }
    return h;
}

picolm_vision_params mm_default_params(void) {
    picolm_vision_params p = picolm_vision_default_params();
    const char *g = getenv("PICOLM_GPU");
    p.use_gpu = picolm_vision_gpu_available() && g && g[0] == '1';
    p.verbose = 0;
    return p;
}

int mm_splice_images(model_t *m, picolm_vision *v, int **tokens, int *n_tokens, int *cap,
                     int vs_id, int ve_id, const mm_image_t *imgs, int n_imgs,
                     mm_cache_t *cache, int verbose, char *err, size_t errlen) {
    qwen4_images_clear(m);
    if (n_imgs <= 0) { if (cache) mm_cache_free(cache); return 0; }
    if (!v) { snprintf(err, errlen, "image input needs --mmproj"); return -1; }
    if (!m->config.is_qwen4) { snprintf(err, errlen, "image input is only wired for qwen4exp models"); return -1; }
    if (n_imgs > MM_MAX_IMAGES) { snprintf(err, errlen, "at most %d images per prompt", MM_MAX_IMAGES); return -1; }
    if (picolm_vision_n_embd(v) != m->config.n_embd) {
        snprintf(err, errlen, "mmproj output width %d does not match the model (%d)",
                 picolm_vision_n_embd(v), m->config.n_embd);
        return -1;
    }
    /* locate the pairs first so a bad prompt fails before the encoder runs */
    int pair_at[MM_MAX_IMAGES];
    int np = 0;
    for (int i = 0; i + 1 < *n_tokens; i++) {
        if ((*tokens)[i] == vs_id && (*tokens)[i + 1] == ve_id) {
            if (np < MM_MAX_IMAGES) pair_at[np] = i;
            np++;
        }
    }
    if (np != n_imgs) {
        snprintf(err, errlen, "prompt has %d image slots but %d images were given", np, n_imgs);
        return -1;
    }
    picolm_vision_embd e[MM_MAX_IMAGES];
    uint64_t tag[MM_MAX_IMAGES];
    memset(e, 0, sizeof(e));
    int total = 0, rc = -1;
    for (int k = 0; k < n_imgs; k++) {
        tag[k] = mm_image_hash(&imgs[k]);
        int hit = -1;
        for (int c = 0; cache && c < cache->n && hit < 0; c++)
            if (cache->tag[c] == tag[k] && cache->e[c].data) hit = c;
        if (hit >= 0) {   /* same pixels as an image of the previous call */
            const picolm_vision_embd *src = &cache->e[hit];
            const size_t bytes = (size_t)src->n_tokens * src->n_embd * sizeof(float);
            e[k] = *src;
            e[k].data = (float *)malloc(bytes);
            if (!e[k].data) { snprintf(err, errlen, "out of memory"); goto out; }
            memcpy(e[k].data, src->data, bytes);
            e[k].ms_preprocess = e[k].ms_encode = 0;
            if (verbose)
                fprintf(stderr, "[vision] image %d: %dx%d, %d tokens (%dx%d), cached\n",
                        k + 1, imgs[k].w, imgs[k].h, e[k].n_tokens, e[k].grid_w, e[k].grid_h);
            total += e[k].n_tokens;
            continue;
        }
        if (picolm_vision_encode_rgb(v, imgs[k].rgb, imgs[k].w, imgs[k].h, &e[k]) != 0) {
            snprintf(err, errlen, "image %d: %s", k + 1, picolm_vision_error(v));
            goto out;
        }
        if (verbose)
            fprintf(stderr, "[vision] image %d: %dx%d -> %dx%d px, %d tokens (%dx%d), %.0f ms%s\n",
                    k + 1, imgs[k].w, imgs[k].h, e[k].img_w, e[k].img_h, e[k].n_tokens,
                    e[k].grid_w, e[k].grid_h, e[k].ms_preprocess + e[k].ms_encode,
                    picolm_vision_uses_gpu(v) ? " (GPU)" : "");
        total += e[k].n_tokens;
    }
    const int need = *n_tokens + total;
    if (need > *cap) {
        int *nt = (int *)realloc(*tokens, (size_t)need * sizeof(int));
        if (!nt) { snprintf(err, errlen, "out of memory"); goto out; }
        *tokens = nt;
        *cap = need;
    }
    /* splice back to front so earlier pair indices stay valid */
    const int ph = qwen4_image_token(m);
    int n = *n_tokens;
    for (int k = n_imgs - 1; k >= 0; k--) {
        const int at = pair_at[k] + 1;   /* insert before the end tag */
        memmove(*tokens + at + e[k].n_tokens, *tokens + at, (size_t)(n - at) * sizeof(int));
        for (int j = 0; j < e[k].n_tokens; j++) (*tokens)[at + j] = ph;
        n += e[k].n_tokens;
    }
    *n_tokens = n;
    /* register in slot order: image k now starts after k earlier images */
    int shift = 0;
    for (int k = 0; k < n_imgs; k++) {
        const int start = pair_at[k] + 1 + shift;
        if (qwen4_image_add(m, start, e[k].data, e[k].n_embd, e[k].grid_w, e[k].grid_h, tag[k],
                            err, errlen) != 0) {
            qwen4_images_clear(m);
            goto out;
        }
        shift += e[k].n_tokens;
    }
    rc = total;
    if (cache) {   /* keep this call's embeddings for the next one */
        mm_cache_free(cache);
        for (int k = 0; k < n_imgs; k++) { cache->tag[k] = tag[k]; cache->e[k] = e[k]; e[k].data = NULL; }
        cache->n = n_imgs;
    }
out:
    for (int k = 0; k < n_imgs; k++) picolm_vision_embd_free(&e[k]);
    return rc;
}
