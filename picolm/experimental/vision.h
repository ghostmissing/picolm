/*
 * picolm-vision: standalone mmproj (CLIP-style GGUF) vision encoder.
 *
 * Phase 1 module under experimental/: not linked into picolm. It reads an
 * mmproj GGUF file, turns an RGB image into the projected image embeddings a
 * multimodal text model consumes, and does so either with a CPU F32 reference
 * encoder or with a CUDA FP16 (tensor-core) encoder.
 *
 * Supported projector families:
 *   qwen3vl_merger   Qwen3-VL style ViT: Conv patch embed (two temporal kernels
 *                    summed for still images), learned position embedding
 *                    resized to the patch grid, 2D vision RoPE, LayerNorm,
 *                    GELU MLP, 2x2 spatial merge + 2-layer GELU projector.
 *                    Deepstack layers are NOT supported (rejected at load).
 * Anything else is rejected at load with a message naming the projector type.
 *
 * Weight types: F32, F16, BF16, Q8_0.
 */
#ifndef PICOLM_VISION_H
#define PICOLM_VISION_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct picolm_vision picolm_vision;

typedef struct {
    int use_gpu;     /* 1: CUDA FP16 encoder (needs a CUDA build), 0: CPU F32 */
    int n_threads;   /* CPU threads, 0 = OpenMP default */
    int min_tokens;  /* dynamic-resolution limits in output tokens, 0 = family default */
    int max_tokens;
    int verbose;     /* 1: print load / encode details to stderr */
} picolm_vision_params;

typedef struct {
    float *data;     /* n_tokens * n_embd floats, token-major; free with picolm_vision_embd_free */
    int n_tokens;
    int n_embd;
    int grid_w;      /* output token grid (after spatial merge) */
    int grid_h;
    int img_w;       /* image size after preprocessing (what the encoder saw) */
    int img_h;
    double ms_preprocess;
    double ms_encode;
} picolm_vision_embd;

picolm_vision_params picolm_vision_default_params(void);

/* Returns NULL on failure with a message in err (if err != NULL). */
picolm_vision *picolm_vision_load(const char *path, const picolm_vision_params *params,
                                  char *err, size_t err_len);

/* rgb: w*h*3 bytes, row-major, R G B. Returns 0 on success, -1 on failure
 * (message via picolm_vision_error). out->data is malloc'd. */
int picolm_vision_encode_rgb(picolm_vision *v, const uint8_t *rgb, int w, int h,
                             picolm_vision_embd *out);

void picolm_vision_embd_free(picolm_vision_embd *e);
void picolm_vision_free(picolm_vision *v);

const char *picolm_vision_error(const picolm_vision *v);
const char *picolm_vision_projector(const picolm_vision *v);
int picolm_vision_n_embd(const picolm_vision *v);      /* projected embedding width */
int picolm_vision_uses_gpu(const picolm_vision *v);
size_t picolm_vision_gpu_bytes(const picolm_vision *v); /* device memory held (0 on CPU) */
int picolm_vision_gpu_available(void);                  /* 1 if built with CUDA */

/* Binary PPM (P6, maxval 255) / PGM (P5, expanded to RGB). Returns malloc'd
 * RGB bytes or NULL. */
uint8_t *picolm_vision_read_ppm(const char *path, int *w, int *h);

/* vision_image.c: PPM/PGM, PNG and JPEG (stb_image) to packed RGB8, free()
 * the result. err gets a message on failure. */
uint8_t *picolm_vision_decode_image(const uint8_t *buf, size_t len, int *w, int *h,
                                    char *err, size_t err_len);
uint8_t *picolm_vision_load_image(const char *path, int *w, int *h, char *err, size_t err_len);
/* base64 (standard or URL alphabet) to bytes; NULL on invalid input */
uint8_t *picolm_base64_decode(const char *s, size_t len, size_t *out_len);

/* ------------------------------------------------------------------------- */
/* Internal interface shared by vision_gguf.c, vision_cpu.c and vision_gpu.cu. */
#ifdef PICOLM_VISION_INTERNAL

enum { VG_F32 = 0, VG_F16 = 1, VG_Q8_0 = 8, VG_BF16 = 30 };

typedef struct {
    const char *name;   /* points into the mapping, not NUL-terminated: use name_len */
    size_t name_len;
    int n_dims;
    int64_t ne[4];      /* ne[0] is the contiguous dimension */
    int type;
    const void *data;
} vg_tensor;

typedef struct {
    int64_t rows, cols; /* rows = ne[1], cols = ne[0] (input width for a linear layer) */
    int type;
    const void *data;
} vg_mat;

enum { VISION_PROJ_QWEN3VL = 1 };

typedef struct {
    vg_mat ln1_w, ln1_b, ln2_w, ln2_b;
    vg_mat qkv_w, qkv_b, o_w, o_b;
    vg_mat up_w, up_b, down_w, down_b;
} vision_layer;

typedef struct vision_model {
    int proj;
    char proj_name[64];
    int n_embd, n_ff, n_layer, n_head, d_head;
    int patch, image_size, merge, proj_dim;
    int n_pos_side;               /* learned position grid is n_pos_side^2 */
    float eps;
    float mean[3], std[3];
    int min_pixels, max_pixels;

    float *patch_w;               /* [n_embd][3*patch*patch], both temporal kernels summed */
    vg_mat patch_b, pos_embd;     /* pos_embd: [n_pos_side^2][n_embd] */
    vision_layer *layers;
    vg_mat post_w, post_b;
    vg_mat mm0_w, mm0_b, mm2_w, mm2_b;

    /* the mapping */
    void *map;
    size_t map_len;
    int n_tensors;
    vg_tensor *tensors;
} vision_model;

/* gguf + model (vision_gguf.c) */
int  vision_model_load(vision_model *m, const char *path, char *err, size_t err_len);
void vision_model_free(vision_model *m);
void vg_row_to_f32(const vg_mat *w, int64_t row, float *dst);   /* one row, cols floats */
void vg_mat_to_f32(const vg_mat *w, float *dst);                /* whole matrix */
float vg_fp16_to_f32(uint16_t h);
uint16_t vg_f32_to_fp16(float f);

/* preprocessing (vision_gguf.c) */
void vision_target_size(const vision_model *m, int w, int h, int *tw, int *th);
/* Stretch to tw x th (Pillow-style fixed-point bicubic, no padding, as the
 * HF Qwen-VL processor and llama.cpp mtmd do) and normalise into planar CHW
 * floats [3][th][tw]. Returns malloc'd buffer. */
float *vision_preprocess(const vision_model *m, const uint8_t *rgb, int w, int h, int tw, int th);
/* Learned position embedding resized to gw x gh (bilinear, align_corners),
 * returned in merge order [gw*gh][n_embd]. */
float *vision_pos_embd(const vision_model *m, int gw, int gh);
/* Token t -> patch (px, py) in merge order. */
void vision_token_patch(const vision_model *m, int gw, int t, int *px, int *py);

/* RoPE cos/sin for one patch, d/2 entries each (vision_cpu.c) */
void vision_rope_tables(int d, int py, int px, float *cs, float *sn);

/* encoders */
int vision_cpu_encode(const vision_model *m, const float *chw, int W, int H,
                      const float *pos, float *out, int n_threads);

typedef struct vision_gpu vision_gpu;
vision_gpu *vision_gpu_init(const vision_model *m, char *err, size_t err_len);
int  vision_gpu_encode(vision_gpu *g, const vision_model *m, const float *chw, int W, int H,
                       const float *pos, float *out, char *err, size_t err_len);
size_t vision_gpu_bytes(const vision_gpu *g);
void vision_gpu_free(vision_gpu *g);

double vision_now_ms(void);

#endif /* PICOLM_VISION_INTERNAL */

#ifdef __cplusplus
}
#endif

#endif /* PICOLM_VISION_H */
