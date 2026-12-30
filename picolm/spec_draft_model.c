/* spec_draft_model.c -- draft-model drafter for speculative decoding.
 *
 * The draft model runs in a worker process: a second picolm started on the
 * draft GGUF with --spec-draft-worker. The GPU backend keeps one context
 * (scratch, KV cache, pipeline buffers) per device, so two models cannot
 * share a device inside one process; a second process gets its own device
 * context. Drafting and verification alternate, so the two never compete
 * for the GPU.
 *
 * Protocol: native int32 words over a socket pair (same machine, same binary).
 *   worker -> parent, once: SPEC_WORKER_MAGIC, vocab, max_seq_len, flags
 *   parent -> worker: op (1 = draft, 0 = quit), keep, n_new, max_draft,
 *                     p_min * 1e6, then n_new tokens
 *   worker -> parent: n_out, n_fwd, then n_out tokens (n_out < 0: error)
 * The worker keeps a KV cache for the tokens it has forwarded. "keep" is how
 * many of them are still valid (the common prefix with the new history); the
 * worker forwards the n_new tokens after them and drafts greedily from there.
 * Its own drafts it forwards too (n_fwd of them), so the parent mirrors the
 * worker's sequence as history + the first n_fwd drafts.
 *
 * A draft model with recurrent state (SSM) cannot rewind its KV rows alone:
 * the worker snapshots the state after the committed history and, when a
 * later call keeps fewer tokens than it forwarded, restores the snapshot and
 * re-forwards the tokens after it. */
#include "spec_decode.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define SPEC_WORKER_MAGIC 0x53504457

#if defined(_WIN32) || defined(PICOLM_DOS)

spec_drafter_t *spec_drafter_model_create(const char *draft_path, int ctx_len, int threads, int target_vocab,
                                          float p_min, char *why, size_t why_len) {
    (void)draft_path; (void)ctx_len; (void)threads; (void)target_vocab; (void)p_min;
    if (why && why_len) snprintf(why, why_len, "draft models need a POSIX build");
    return NULL;
}

int spec_draft_worker_main(model_t *m, const char *fds) {
    (void)m; (void)fds;
    fprintf(stderr, "spec draft worker: needs a POSIX build\n");
    return 1;
}

#else

#include <unistd.h>
#include <fcntl.h>
#include <errno.h>
#include <signal.h>
#include <sys/wait.h>
#include <sys/socket.h>
#ifdef PICOLM_GPU
#include "backend_gpu.h"
#endif

static int io_full(int fd, void *buf, size_t n, int wr) {
    char *p = (char *)buf;
    while (n) {
        /* MSG_NOSIGNAL: a worker that died shows up as an error, not SIGPIPE. */
        ssize_t r = wr ? send(fd, p, n, MSG_NOSIGNAL) : recv(fd, p, n, 0);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return -1;
        p += r;
        n -= (size_t)r;
    }
    return 0;
}

/* ---- parent side ---- */

typedef struct {
    pid_t pid;
    int   fd;                /* socket to the worker */
    int   dead;
    int   vocab, max_seq;    /* the draft model's */
    int   target_vocab;
    float p_min;
    int  *mirror;            /* the worker's forwarded sequence */
    int   n_mirror, cap_mirror;
    long  n_calls;
    double ms, ms_first;     /* time spent waiting for drafts; the first call (prompt) */
} dm_ctx_t;

static void dm_kill(dm_ctx_t *g) {
    if (g->pid > 0) {
        if (!g->dead) {
            int w[5] = {0, 0, 0, 0, 0};
            (void)io_full(g->fd, w, sizeof(w), 1);
        }
        close(g->fd);
        int st;
        if (waitpid(g->pid, &st, 0) < 0) { kill(g->pid, SIGKILL); waitpid(g->pid, &st, 0); }
        g->pid = 0;
    }
    g->dead = 1;
}

static int dm_mirror_reserve(dm_ctx_t *g, int n) {
    if (n <= g->cap_mirror) return 0;
    int nc = g->cap_mirror ? g->cap_mirror : 1024;
    while (nc < n) nc *= 2;
    int *nm = (int *)realloc(g->mirror, (size_t)nc * sizeof(int));
    if (!nm) return -1;
    g->mirror = nm;
    g->cap_mirror = nc;
    return 0;
}

#include <time.h>
static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static int dm_draft(spec_drafter_t *d, const int *hist, int n_hist, int *out, int max_draft) {
    dm_ctx_t *g = (dm_ctx_t *)d->ctx;
    if (g->dead || n_hist < 1) return 0;
    if (n_hist + max_draft > g->max_seq) max_draft = g->max_seq - n_hist;
    if (max_draft < 1) return 0;
    const double t0 = now_ms();
    /* Valid prefix; at least the last history token is sent, so the worker
     * always has fresh logits to draft from. */
    int keep = 0;
    const int lim = g->n_mirror < n_hist - 1 ? g->n_mirror : n_hist - 1;
    while (keep < lim && g->mirror[keep] == hist[keep]) keep++;
    const int n_new = n_hist - keep;
    int w[5] = {1, keep, n_new, max_draft, (int)lrintf(g->p_min * 1e6f)};
    int r[2];
    if (io_full(g->fd, w, sizeof(w), 1) || io_full(g->fd, (void *)(hist + keep), (size_t)n_new * sizeof(int), 1) ||
        io_full(g->fd, r, sizeof(r), 0) || r[0] < 0 || r[0] > max_draft || r[1] < 0 || r[1] > r[0] ||
        (r[0] && io_full(g->fd, out, (size_t)r[0] * sizeof(int), 0))) {
        fprintf(stderr, "spec[draft]: the draft worker stopped answering; plain decoding from here\n");
        dm_kill(g);
        return 0;
    }
    if (dm_mirror_reserve(g, n_hist + r[1])) { g->n_mirror = 0; return 0; }
    memcpy(g->mirror, hist, (size_t)n_hist * sizeof(int));
    memcpy(g->mirror + n_hist, out, (size_t)r[1] * sizeof(int));
    g->n_mirror = n_hist + r[1];
    /* A token the target's vocabulary does not have cannot be verified. */
    int n = 0;
    while (n < r[0] && out[n] >= 0 && out[n] < g->target_vocab) n++;
    const double dt = now_ms() - t0;
    if (!g->n_calls++) g->ms_first = dt;
    g->ms += dt;
    return n;
}

static void dm_destroy(spec_drafter_t *d) {
    dm_ctx_t *g = (dm_ctx_t *)d->ctx;
    if (g) {
        if (g->n_calls > 1)
            fprintf(stderr, "spec[draft]: %ld draft calls, %.1f ms each after the first (%.0f ms, with the prompt)\n",
                    g->n_calls, (g->ms - g->ms_first) / (double)(g->n_calls - 1), g->ms_first);
        dm_kill(g);
        free(g->mirror);
        free(g);
    }
    free(d);
}

spec_drafter_t *spec_drafter_model_create(const char *draft_path, int ctx_len, int threads, int target_vocab,
                                          float p_min, char *why, size_t why_len) {
    int sv[2];
    char self[4096];
    const ssize_t sl = readlink("/proc/self/exe", self, sizeof(self) - 1);
    if (sl <= 0) { snprintf(why, why_len, "cannot find this executable (/proc/self/exe)"); return NULL; }
    self[sl] = '\0';
    if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sv)) {
        snprintf(why, why_len, "socketpair: %s", strerror(errno));
        return NULL;
    }
    char fd_arg[16], ctx[16], thr[16];
    snprintf(fd_arg, sizeof(fd_arg), "%d", sv[1]);
    snprintf(ctx, sizeof(ctx), "%d", ctx_len);
    /* On the GPU the worker's CPU threads only wait; on the CPU it gets the
     * target's thread count (the two never run at the same time). */
    snprintf(thr, sizeof(thr), "%d", getenv("PICOLM_GPU") ? 1 : threads > 0 ? threads : 1);
    fflush(NULL);
    const pid_t pid = fork();
    if (pid < 0) {
        snprintf(why, why_len, "fork: %s", strerror(errno));
        close(sv[0]); close(sv[1]);
        return NULL;
    }
    if (pid == 0) {
        /* Only async-signal-safe calls until exec. */
        const int fl = fcntl(sv[1], F_GETFD);
        if (fl < 0 || fcntl(sv[1], F_SETFD, fl & ~FD_CLOEXEC) < 0) _exit(127);
        const int nul = open("/dev/null", O_RDWR);
        if (nul >= 0) { dup2(nul, 0); dup2(nul, 1); if (nul > 2) close(nul); }
        char *argv[] = {self, (char *)draft_path, "-ngl", "-1", "-c", ctx, "-j", thr,
                        "--spec-draft-worker", fd_arg, NULL};
        execv(self, argv);
        _exit(127);
    }
    close(sv[1]);
    spec_drafter_t *d = (spec_drafter_t *)calloc(1, sizeof(*d));
    dm_ctx_t *g = (dm_ctx_t *)calloc(1, sizeof(*g));
    if (!d || !g) {
        free(d); free(g);
        close(sv[0]);
        kill(pid, SIGKILL); waitpid(pid, NULL, 0);
        snprintf(why, why_len, "out of memory");
        return NULL;
    }
    g->pid = pid;
    g->fd = sv[0];
    g->target_vocab = target_vocab;
    g->p_min = p_min;
    int hello[4];
    if (io_full(g->fd, hello, sizeof(hello), 0) || hello[0] != SPEC_WORKER_MAGIC) {
        snprintf(why, why_len, "the draft model did not load (see its messages above)");
        dm_kill(g); free(g); free(d);
        return NULL;
    }
    g->vocab = hello[1];
    g->max_seq = hello[2];
    if (!(hello[3] & 1))
        fprintf(stderr, "spec[draft]: the draft model runs without a GPU KV cache; drafts will be slow\n");
    if (g->vocab != target_vocab)
        fprintf(stderr, "spec[draft]: vocab sizes differ (draft %d, target %d); the models must share a tokenizer\n",
                g->vocab, target_vocab);
    d->name = "draft";
    d->draft = dm_draft;
    d->destroy = dm_destroy;
    d->ctx = g;
    return d;
}

/* ---- worker side ---- */

static float *wk_forward_one(model_t *m, int token, int pos) {
#ifdef PICOLM_GPU
    if (m->gpu.kv_active) {
        float *l = model_forward_gpu(m, token, pos);
        if (l) return l;
    }
#endif
    return model_forward(m, token, pos);
}

/* Forward tokens[0..n) at positions start.. and return the last row's logits. */
static float *wk_forward(model_t *m, const int *tokens, int n, int start) {
    if (n <= 0) return NULL;
#ifdef PICOLM_GPU
    /* A device prefill has a fixed setup cost; the few tokens a draft call
     * usually brings (the bonus or corrected token and the last draft) are
     * cheaper as decode steps. */
    if (n > 8 && m->gpu.kv_active) {
        float *l = model_forward_prefill_gpu(m, tokens, n, start, NULL);
        if (l) return l;
    }
#endif
    float *l = NULL;
    for (int i = 0; i < n; i++)
        if (!(l = wk_forward_one(m, tokens[i], start + i))) return NULL;
    return l;
}

/* Greedy token and, when p_min > 0, its softmax probability. The sum stops
 * as soon as it shows p < p_min. */
static int argmax_p(const float *l, int n, float p_min, float *p) {
    int best = 0;
    for (int i = 1; i < n; i++) if (l[i] > l[best]) best = i;
    *p = 1.0f;
    if (p_min > 0.0f) {
        const float mx = l[best], lim = 1.0f / p_min;
        float s = 0.0f;
        for (int i = 0; i < n; i += 4096) {
            const int e = i + 4096 < n ? i + 4096 : n;
            for (int j = i; j < e; j++) s += expf(l[j] - mx);
            if (s > lim) break;
        }
        *p = 1.0f / s;
    }
    return best;
}

/* Snapshot of the draft model's recurrent state. A GPU-resident SSM state is
 * copied device to device on the compute stream (the host save/restore
 * would move it over PCIe twice per draft call); otherwise the host
 * model_recurrent_state_save/restore is used. */
typedef struct {
    uint8_t *host;
    size_t   host_size;
    void    *dev;
    int      dev_off;      /* 1 once the device copy is known not to apply */
} wk_snap_t;

#ifdef PICOLM_GPU
static int wk_snap_dev(model_t *m, wk_snap_t *sn, int save) {
    const model_config_t *c = &m->config;
    if (sn->dev_off || !m->gpu.kv_active || !c->has_ssm || c->is_qwen4) return -1;
    const int conv_dim = 2 * c->ssm_d_state * c->ssm_n_group + c->ssm_d_inner;
    const size_t ssz = (size_t)c->ssm_dt_rank * c->ssm_d_state * c->ssm_d_state * sizeof(float);
    const size_t csz = (size_t)(c->ssm_d_conv - 1) * (size_t)conv_dim * sizeof(float);
    if (!sn->dev) {
        size_t total = 0;
        for (int l = 0; l < c->n_layers; l++) {
            if (m->weights.layers[l].is_attn_layer) continue;
            if (!m->gpu.ssm_state_dev[l] || !m->gpu.ssm_conv_state_dev[l]) { sn->dev_off = 1; return -1; }
            total += ssz + csz;
        }
        if (!total || !(sn->dev = picolm_gpu_alloc_device(total, m->gpu.device))) { sn->dev_off = 1; return -1; }
    }
    uint8_t *buf = (uint8_t *)sn->dev;
    size_t off = 0;
    for (int l = 0; l < c->n_layers; l++) {
        if (m->weights.layers[l].is_attn_layer) continue;
        void *st = m->gpu.ssm_state_dev[l], *cv = m->gpu.ssm_conv_state_dev[l];
        int ok = save ? picolm_gpu_memcpy_async(buf + off, st, ssz, 0, m->gpu.device) &&
                        picolm_gpu_memcpy_async(buf + off + ssz, cv, csz, 0, m->gpu.device)
                      : picolm_gpu_memcpy_async(st, buf + off, ssz, 0, m->gpu.device) &&
                        picolm_gpu_memcpy_async(cv, buf + off + ssz, csz, 0, m->gpu.device);
        if (!ok) return -2;
        off += ssz + csz;
    }
    return 0;
}
#endif

static int wk_snap(model_t *m, wk_snap_t *sn, int save) {
#ifdef PICOLM_GPU
    int rc = wk_snap_dev(m, sn, save);
    if (rc == 0) return 0;
    if (rc < -1) return -1;
#endif
    size_t n = save ? model_recurrent_state_save(m, sn->host, sn->host_size)
                    : model_recurrent_state_restore(m, sn->host, sn->host_size);
    return n == sn->host_size ? 0 : -1;
}

int spec_draft_worker_main(model_t *m, const char *fds) {
    int fd = -1;
    if (sscanf(fds, "%d", &fd) != 1 || fd < 0) {
        fprintf(stderr, "spec draft worker: bad --spec-draft-worker '%s'\n", fds);
        return 1;
    }
    const int vocab = m->config.vocab_size, max_seq = m->config.max_seq_len;
    const int rec = model_has_recurrent_state(m);
    int flags = 0;
#ifdef PICOLM_GPU
    if (m->gpu.kv_active) flags |= 1;
#endif
    if (rec) flags |= 2;
    int hello[4] = {SPEC_WORKER_MAGIC, vocab, max_seq, flags};
    if (io_full(fd, hello, sizeof(hello), 1)) return 1;

    int *seq = (int *)malloc((size_t)max_seq * sizeof(int));   /* forwarded tokens */
    int n_seq = 0;
    /* Recurrent state after the first snap_pos tokens of seq. */
    wk_snap_t snap = {0};
    int snap_pos = -1;
    if (rec) {
        snap.host_size = model_recurrent_state_size(m);
        snap.host = (uint8_t *)malloc(snap.host_size ? snap.host_size : 1);
    }
    if (!seq || (rec && !snap.host)) return 1;
    int out[SPEC_MAX_DRAFT + 1];

    for (;;) {
        int w[5];
        if (io_full(fd, w, sizeof(w), 0) || w[0] != 1) break;
        int keep = w[1], n_new = w[2], k = w[3];
        const float p_min = (float)w[4] / 1e6f;
        int bad = keep < 0 || keep > n_seq || n_new < 1 || keep + n_new > max_seq ||
                  k < 1 || k > SPEC_MAX_DRAFT;
        if (bad) {
            int r[2] = {-1, 0};
            (void)io_full(fd, r, sizeof(r), 1);
            break;     /* the token words that follow cannot be skipped reliably */
        }
        if (io_full(fd, seq + keep, (size_t)n_new * sizeof(int), 0)) break;
        float *l = NULL;
        {
            int from = keep;
            if (rec && keep < n_seq) {
                /* The state ran past keep (rejected drafts): rewind it to the
                 * snapshot, then replay up to keep. */
                if (snap_pos < 0 || snap_pos > keep || wk_snap(m, &snap, 0)) {
                    model_recurrent_state_reset(m);
#ifdef PICOLM_GPU
                    if (m->gpu.kv_active) model_ssm_state_reset_gpu(m);
#endif
                    from = 0;
                } else {
                    from = snap_pos;
                }
            }
            const int n_hist = keep + n_new;
            l = wk_forward(m, seq + from, n_hist - from, from);
            if (rec && l) snap_pos = wk_snap(m, &snap, 1) ? -1 : n_hist;
            n_seq = n_hist;
        }
        int n_out = 0, n_fwd = 0;
        if (!l) n_out = -1;
        else {
            if (k > max_seq - n_seq) k = max_seq - n_seq;
            for (int i = 0; i < k; i++) {
                float p;
                const int t = argmax_p(l, vocab, p_min, &p);
                if (p < p_min) break;
                out[n_out++] = t;
                if (i + 1 == k) break;
                seq[n_seq] = t;
                if (!(l = wk_forward_one(m, t, n_seq))) break;
                n_seq++;
                n_fwd++;
            }
        }
        int r[2] = {n_out, n_fwd};
        if (io_full(fd, r, sizeof(r), 1) || (n_out > 0 && io_full(fd, out, (size_t)n_out * sizeof(int), 1)))
            break;
    }
    free(seq);
    free(snap.host);
#ifdef PICOLM_GPU
    if (snap.dev) picolm_gpu_free_device(snap.dev, m->gpu.device);
#endif
    return 0;
}

#endif
