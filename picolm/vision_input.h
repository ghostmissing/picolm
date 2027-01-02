/* Image input for chat prompts (Qwen4 + a qwen3vl_merger mmproj).
 *
 * Prompt text marks each image with MM_MARKER (llama.cpp mtmd's default
 * marker). mm_expand_markers() turns every marker into
 * "<|vision_start|><|vision_end|>"; after normal tokenization
 * mm_splice_images() encodes the images with the vision tower, inserts
 * qwen4_image_token() placeholders between each start/end pair and registers
 * the embeddings with the model (qwen4_image_add), so the ordinary prefill
 * evaluates them at the right slots. Token index == KV slot. */
#ifndef PICOLM_VISION_INPUT_H
#define PICOLM_VISION_INPUT_H

#include <stddef.h>
#include <stdint.h>
#include "model.h"
#include "experimental/vision.h"

#define MM_MARKER       "<__media__>"
#define MM_VISION_START "<|vision_start|>"
#define MM_VISION_END   "<|vision_end|>"
#define MM_MAX_IMAGES   Q4_MAX_IMAGES

typedef struct {
    uint8_t *rgb;   /* packed RGB8, malloc'd */
    int w, h;
} mm_image_t;

/* Embeddings of the last images encoded, keyed by content hash, so a chat
 * that resends the same image does not run the encoder again. Zero-init;
 * free with mm_cache_free. */
typedef struct {
    int n;
    uint64_t tag[MM_MAX_IMAGES];
    picolm_vision_embd e[MM_MAX_IMAGES];
} mm_cache_t;
void mm_cache_free(mm_cache_t *c);

/* 64-bit FNV-1a over size and pixels: the qwen4_image_add tag. */
uint64_t mm_image_hash(const mm_image_t *img);

/* malloc'd copy of text with every marker replaced by start+end tags;
 * *n_markers = markers found. NULL on OOM. */
char *mm_expand_markers(const char *text, size_t len, size_t *out_len, int *n_markers);

/* Encode n_imgs images and splice their placeholders into *tokens (realloc'd,
 * *cap updated). The k-th adjacent (vs_id, ve_id) pair receives image k; the
 * number of pairs must equal n_imgs. Calls qwen4_images_clear() first.
 * cache (may be NULL) supplies embeddings of images seen in the previous
 * call and afterwards holds this call's images.
 * Returns the number of image tokens inserted, or -1 with err set. */
int mm_splice_images(model_t *m, picolm_vision *v, int **tokens, int *n_tokens, int *cap,
                     int vs_id, int ve_id, const mm_image_t *imgs, int n_imgs,
                     mm_cache_t *cache, int verbose, char *err, size_t errlen);

/* Vision params shared by CLI and server: GPU encoder when the binary was
 * built with it and PICOLM_GPU=1 is set, else CPU. */
picolm_vision_params mm_default_params(void);

#endif
