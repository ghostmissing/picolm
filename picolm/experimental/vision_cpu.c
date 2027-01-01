/*
 * picolm-vision: CPU F32 reference encoder (qwen3vl_merger family).
 *
 * Plain F32 math, weights dequantised row block by row block on the fly, OpenMP
 * over output rows / attention queries. This is the oracle the CUDA path is
 * checked against; it favours clarity over speed.
 */
#define _GNU_SOURCE
#define PICOLM_VISION_INTERNAL
#include "vision.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define RB 16 /* output rows per weight block */
#define TB 4  /* tokens per inner block */

/* Y[n][rows] = X[n][cols] . W^T (+ bias). W any supported type. */
static int matmul(const float *X, int n, const vg_mat *W, const vg_mat *bias, float *Y) {
    const int64_t in = W->cols, outn = W->rows;
    float *bv = NULL;
    if (bias && bias->data) {
        bv = malloc((size_t)outn * sizeof(float));
        if (!bv) return -1;
        vg_row_to_f32(bias, 0, bv);
    }
    int fail = 0;
#pragma omp parallel
    {
        float *row = malloc((size_t)in * sizeof(float));
        float *wt = malloc((size_t)in * RB * sizeof(float)); /* [in][RB] */
        if (!row || !wt) {
#pragma omp atomic write
            fail = 1;
        } else {
#pragma omp for schedule(dynamic, 1)
            for (int64_t o0 = 0; o0 < outn; o0 += RB) {
                const int nr = (int)(outn - o0 < RB ? outn - o0 : RB);
                memset(wt, 0, (size_t)in * RB * sizeof(float));
                for (int r = 0; r < nr; r++) {
                    vg_row_to_f32(W, o0 + r, row);
                    for (int64_t i = 0; i < in; i++) wt[i * RB + r] = row[i];
                }
                int t = 0;
                for (; t + TB <= n; t += TB) {
                    float acc[TB][RB];
                    memset(acc, 0, sizeof(acc));
                    const float *x0 = X + (size_t)t * in;
                    for (int64_t i = 0; i < in; i++) {
                        const float *w = wt + i * RB;
                        for (int b = 0; b < TB; b++) {
                            const float xv = x0[(size_t)b * in + i];
                            for (int r = 0; r < RB; r++) acc[b][r] += w[r] * xv;
                        }
                    }
                    for (int b = 0; b < TB; b++)
                        for (int r = 0; r < nr; r++)
                            Y[(size_t)(t + b) * outn + o0 + r] = acc[b][r] + (bv ? bv[o0 + r] : 0.0f);
                }
                for (; t < n; t++) {
                    float acc[RB];
                    memset(acc, 0, sizeof(acc));
                    const float *x0 = X + (size_t)t * in;
                    for (int64_t i = 0; i < in; i++) {
                        const float *w = wt + i * RB;
                        for (int r = 0; r < RB; r++) acc[r] += w[r] * x0[i];
                    }
                    for (int r = 0; r < nr; r++) Y[(size_t)t * outn + o0 + r] = acc[r] + (bv ? bv[o0 + r] : 0.0f);
                }
            }
        }
        free(row);
        free(wt);
    }
    free(bv);
    return fail ? -1 : 0;
}

static void layernorm(const float *X, int n, int E, const vg_mat *w, const vg_mat *b, float eps, float *Y) {
    float *wv = malloc((size_t)E * sizeof(float)), *bv = malloc((size_t)E * sizeof(float));
    if (!wv || !bv) { free(wv); free(bv); return; }
    vg_row_to_f32(w, 0, wv);
    vg_row_to_f32(b, 0, bv);
#pragma omp parallel for
    for (int t = 0; t < n; t++) {
        const float *x = X + (size_t)t * E;
        float *y = Y + (size_t)t * E;
        double s = 0.0;
        for (int e = 0; e < E; e++) s += x[e];
        const float mean = (float)(s / E);
        double v = 0.0;
        for (int e = 0; e < E; e++) { const float d = x[e] - mean; v += (double)d * d; }
        const float sc = 1.0f / sqrtf((float)(v / E) + eps);
        for (int e = 0; e < E; e++) y[e] = (x[e] - mean) * sc * wv[e] + bv[e];
    }
    free(wv);
    free(bv);
}

static inline float gelu(float x) {
    const float c = 0.7978845608028654f; /* sqrt(2/pi) */
    return 0.5f * x * (1.0f + tanhf(c * x * (1.0f + 0.044715f * x * x)));
}

/* 2D vision RoPE (ggml GGML_ROPE_TYPE_VISION with sections d/4 x 4):
 * pairs (j, j + d/2); pairs j < d/4 rotate by the row position, the rest by
 * the column position, frequency index j mod d/4. */
void vision_rope_tables(int d, int py, int px, float *cs, float *sn) {
    const int half = d / 2, sect = d / 4;
    const float theta_scale = powf(10000.0f, -2.0f / (float)half);
    float th_y = (float)py, th_x = (float)px;
    for (int j = 0; j < half; j++) {
        if (j == sect) th_x = (float)px;
        const float th = j < sect ? th_y : th_x;
        cs[j] = cosf(th);
        sn[j] = sinf(th);
        th_y *= theta_scale;
        th_x *= theta_scale;
    }
}

int vision_cpu_encode(const vision_model *m, const float *chw, int W, int H, const float *pos, float *out,
                      int n_threads) {
#ifdef _OPENMP
    if (n_threads > 0) omp_set_num_threads(n_threads);
#else
    (void)n_threads;
#endif
    const int P = m->patch, E = m->n_embd, F = m->n_ff, NH = m->n_head, D = m->d_head;
    const int gw = W / P, gh = H / P, n = gw * gh, K = 3 * P * P;
    const int64_t Hm = m->mm0_w.rows;
    const size_t big = (size_t)n * (size_t)(F > 3 * E ? F : 3 * E);
    float *x = malloc((size_t)n * E * sizeof(float));
    float *h = malloc((size_t)n * (K > E ? K : E) * sizeof(float));
    float *buf = malloc(big * sizeof(float));
    float *att = malloc((size_t)n * E * sizeof(float));
    float *qh = malloc((size_t)n * E * sizeof(float)), *kh = malloc((size_t)n * E * sizeof(float));
    float *vh = malloc((size_t)n * E * sizeof(float));
    float *cs = malloc((size_t)n * (D / 2) * sizeof(float)), *sn = malloc((size_t)n * (D / 2) * sizeof(float));
    float *mm = malloc((size_t)(n / 4) * Hm * sizeof(float));
    int rc = -1;
    if (!x || !h || !buf || !att || !qh || !kh || !vh || !cs || !sn || !mm) goto done;

    /* patch embedding: im2col in merge order, then one matmul */
    for (int t = 0; t < n; t++) {
        int px, py;
        vision_token_patch(m, gw, t, &px, &py);
        vision_rope_tables(D, py, px, cs + (size_t)t * (D / 2), sn + (size_t)t * (D / 2));
        float *col = h + (size_t)t * K;
        for (int c = 0; c < 3; c++)
            for (int ky = 0; ky < P; ky++)
                for (int kx = 0; kx < P; kx++)
                    col[(c * P + ky) * P + kx] = chw[((size_t)c * H + (size_t)(py * P + ky)) * W + px * P + kx];
    }
    {
        vg_mat pw = { E, K, VG_F32, m->patch_w };
        if (matmul(h, n, &pw, &m->patch_b, x)) goto done;
        for (size_t i = 0; i < (size_t)n * E; i++) x[i] += pos[i];
    }

    const float scale = 1.0f / sqrtf((float)D);
    for (int il = 0; il < m->n_layer; il++) {
        const vision_layer *L = &m->layers[il];
        layernorm(x, n, E, &L->ln1_w, &L->ln1_b, m->eps, h);
        if (matmul(h, n, &L->qkv_w, &L->qkv_b, buf)) goto done;
        /* split + rope into head-major [NH][n][D] */
#pragma omp parallel for
        for (int t = 0; t < n; t++) {
            const float *c = cs + (size_t)t * (D / 2), *s = sn + (size_t)t * (D / 2);
            for (int hh = 0; hh < NH; hh++) {
                const float *q = buf + (size_t)t * 3 * E + (size_t)hh * D;
                const float *k = q + E, *v = q + 2 * E;
                float *qo = qh + ((size_t)hh * n + t) * D, *ko = kh + ((size_t)hh * n + t) * D;
                float *vo = vh + ((size_t)hh * n + t) * D;
                for (int j = 0; j < D / 2; j++) {
                    qo[j] = q[j] * c[j] - q[j + D / 2] * s[j];
                    qo[j + D / 2] = q[j] * s[j] + q[j + D / 2] * c[j];
                    ko[j] = k[j] * c[j] - k[j + D / 2] * s[j];
                    ko[j + D / 2] = k[j] * s[j] + k[j + D / 2] * c[j];
                }
                memcpy(vo, v, (size_t)D * sizeof(float));
            }
        }
        int fail = 0;
#pragma omp parallel
        {
            float *sc = malloc((size_t)n * sizeof(float));
            float *acc = malloc((size_t)D * sizeof(float));
            if (!sc || !acc) {
#pragma omp atomic write
                fail = 1;
            } else {
#pragma omp for collapse(2) schedule(dynamic, 16)
                for (int hh = 0; hh < NH; hh++) {
                    for (int t = 0; t < n; t++) {
                        const float *q = qh + ((size_t)hh * n + t) * D;
                        const float *kb = kh + (size_t)hh * n * D, *vb = vh + (size_t)hh * n * D;
                        float mx = -INFINITY;
                        for (int j = 0; j < n; j++) {
                            const float *k = kb + (size_t)j * D;
                            float d = 0.0f;
                            for (int e = 0; e < D; e++) d += q[e] * k[e];
                            sc[j] = d * scale;
                            if (sc[j] > mx) mx = sc[j];
                        }
                        double sum = 0.0;
                        memset(acc, 0, (size_t)D * sizeof(float));
                        for (int j = 0; j < n; j++) {
                            const float p = expf(sc[j] - mx);
                            sum += p;
                            const float *v = vb + (size_t)j * D;
                            for (int e = 0; e < D; e++) acc[e] += p * v[e];
                        }
                        float *o = att + (size_t)t * E + (size_t)hh * D;
                        const float inv = (float)(1.0 / sum);
                        for (int e = 0; e < D; e++) o[e] = acc[e] * inv;
                    }
                }
            }
            free(sc);
            free(acc);
        }
        if (fail) goto done;
        if (matmul(att, n, &L->o_w, &L->o_b, h)) goto done;
        for (size_t i = 0; i < (size_t)n * E; i++) x[i] += h[i];

        layernorm(x, n, E, &L->ln2_w, &L->ln2_b, m->eps, h);
        if (matmul(h, n, &L->up_w, &L->up_b, buf)) goto done;
#pragma omp parallel for
        for (size_t i = 0; i < (size_t)n * F; i++) buf[i] = gelu(buf[i]);
        if (matmul(buf, n, &L->down_w, &L->down_b, h)) goto done;
        for (size_t i = 0; i < (size_t)n * E; i++) x[i] += h[i];
    }
    layernorm(x, n, E, &m->post_w, &m->post_b, m->eps, h);
    /* 2x2 merge: 4 consecutive tokens (one merge block) form one 4E row */
    if (matmul(h, n / 4, &m->mm0_w, &m->mm0_b, mm)) goto done;
#pragma omp parallel for
    for (size_t i = 0; i < (size_t)(n / 4) * Hm; i++) mm[i] = gelu(mm[i]);
    if (matmul(mm, n / 4, &m->mm2_w, &m->mm2_b, out)) goto done;
    rc = 0;
done:
    free(x); free(h); free(buf); free(att); free(qh); free(kh); free(vh); free(cs); free(sn); free(mm);
    return rc;
}
