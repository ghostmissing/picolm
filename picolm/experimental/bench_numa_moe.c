/* bench_numa_moe -- memory bandwidth and MoE expert-placement benchmark for the
 * experimental NUMA / L3-group pool (numa_pool.h). CPU only, standalone.
 *
 *   make test-numa-pool          (also builds ./bench_numa_moe)
 *   ./bench_numa_moe             measure on this machine (a few seconds)
 *   ./bench_numa_moe --plan --sysfs tests/fixtures/numa_sysfs/sparse_2node
 *                                print the worker layout and expert placement for
 *                                another topology without running anything
 *
 * Part 1, read bandwidth: every worker streams its own buffer, allocated on its
 * node and first-touched by itself. Run with 1, 2, 4, ... workers, spread over the
 * L3 groups first (rank 0 of every group, then rank 1, ...), so the curve shows
 * where the memory system saturates.
 *
 * Part 2, MoE decode step: E experts of M MiB, K routed per token (uniform random,
 * fixed seed). Each token is one pool run that reads the K routed experts once,
 * like a batch-1 GEMV over quantised weights (a 64-bit sum stands in for the dot
 * products). Two placements:
 *   flat   experts allocated and first-touched by the main thread (what a plain
 *          loader does); all workers pull (expert, slice) items from one counter.
 *   local  expert e is owned by one L3 group (round-robin), bound to that group's
 *          node and first-touched by its workers; a group reads only its own
 *          routed experts, split across its workers.
 * Every step's sums are checked against the known fill pattern, so a dispatch bug
 * fails loudly rather than inflating the numbers.
 *
 * Limits: on a single-node machine "local" can only show the L3 / work-split side;
 * the DRAM-locality side needs a multi-node host (2 sockets, or EPYC in NPS2/NPS4).
 * "local" has no work stealing, so uneven routing leaves groups idle; the per-step
 * imbalance (busiest group's bytes / mean) is reported next to it. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "numa_pool.h"

#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* Sum of 64-bit words, four accumulators so the loop is load-bound, not add-bound. */
static uint64_t sum_words(const uint64_t *p, size_t nwords) {
    uint64_t a = 0, b = 0, c = 0, d = 0;
    size_t i = 0;
    for (; i + 4 <= nwords; i += 4) { a += p[i]; b += p[i + 1]; c += p[i + 2]; d += p[i + 3]; }
    for (; i < nwords; i++) a += p[i];
    return a + b + c + d;
}

static const uint64_t ONES = 0x0101010101010101ull;
static unsigned char fill_byte(int e) { return (unsigned char)(e * 37 + 11); }

/* ------------------------------------------------------------ options */

typedef struct {
    int experts, topk, tpg, smt, pin, plan;
    double expert_mb, buf_mb, seconds;
    const char *sysfs;
} opts_t;

static void usage(void) {
    printf("usage: bench_numa_moe [options]\n"
           "  --experts N        experts (default 64)\n"
           "  --expert-mb M      MiB per expert (default 4)\n"
           "  --topk K           experts routed per token (default 8)\n"
           "  --buf-mb M         MiB per worker for the bandwidth sweep (default 64)\n"
           "  --seconds S        time per measurement (default 0.3)\n"
           "  --threads-per-group T   workers per L3 group (default: every core)\n"
           "  --smt              also use SMT siblings\n"
           "  --no-pin           do not pin workers\n"
           "  --sysfs DIR        read the topology from DIR instead of /sys/devices/system\n"
           "  --plan             print the layout and expert placement only\n");
}

static int parse_opts(int argc, char **argv, opts_t *o) {
    *o = (opts_t){ 64, 8, 0, 0, 1, 0, 4.0, 64.0, 0.3, NULL };
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *v = i + 1 < argc ? argv[i + 1] : NULL;
#define TAKE(name) (strcmp(a, name) == 0 && v && (i++, 1))
        if (TAKE("--experts")) o->experts = atoi(v);
        else if (TAKE("--expert-mb")) o->expert_mb = atof(v);
        else if (TAKE("--topk")) o->topk = atoi(v);
        else if (TAKE("--buf-mb")) o->buf_mb = atof(v);
        else if (TAKE("--seconds")) o->seconds = atof(v);
        else if (TAKE("--threads-per-group")) o->tpg = atoi(v);
        else if (TAKE("--sysfs")) o->sysfs = v;
        else if (strcmp(a, "--smt") == 0) o->smt = 1;
        else if (strcmp(a, "--no-pin") == 0) o->pin = 0;
        else if (strcmp(a, "--plan") == 0) o->plan = 1;
        else { usage(); return strcmp(a, "--help") == 0 || strcmp(a, "-h") == 0 ? 1 : 2; }
#undef TAKE
    }
    if (o->experts < 1 || o->topk < 1 || o->topk > o->experts || o->expert_mb <= 0 ||
        o->buf_mb <= 0 || o->seconds <= 0) {
        fprintf(stderr, "bench_numa_moe: bad option value\n");
        return 2;
    }
    return 0;
}

/* ------------------------------------------------------------ part 1: bandwidth */

typedef struct {
    uint64_t **buf;
    size_t words;
    const int *active;      /* active[worker] */
    double deadline;
    _Atomic uint64_t bytes;
    _Atomic uint64_t sink;
    double t_end[1024];
} bw_ctx_t;

static void bw_touch(const np_worker_t *w, void *arg) {
    bw_ctx_t *c = arg;
    memset(c->buf[w->index], 1, c->words * 8);  /* first touch from the owning worker */
}

static void bw_body(const np_worker_t *w, void *arg) {
    bw_ctx_t *c = arg;
    if (!c->active[w->index]) return;
    const size_t step = ((size_t)1 << 20) / 8;  /* check the clock once per MiB */
    uint64_t s = 0, bytes = 0;
    size_t off = 0;
    while (now_s() < c->deadline) {
        size_t n = c->words - off < step ? c->words - off : step;
        s += sum_words(c->buf[w->index] + off, n);
        bytes += n * 8;
        off += n;
        if (off == c->words) off = 0;
    }
    c->t_end[w->index] = now_s();
    atomic_fetch_add(&c->bytes, bytes);
    atomic_fetch_add(&c->sink, s);
}

static void part_bandwidth(np_pool_t *p, const np_topo_t *t, const opts_t *o) {
    int n = np_pool_size(p);
    bw_ctx_t *c = calloc(1, sizeof *c);
    int *order = calloc((size_t)n, sizeof *order), *active = calloc((size_t)n, sizeof *active);
    c->buf = calloc((size_t)n, sizeof *c->buf);
    c->words = (size_t)(o->buf_mb * 1048576.0) / 8;
    int bound = 0;
    for (int i = 0; i < n; i++) {
        int st;
        c->buf[i] = np_mem_alloc_node(t, c->words * 8, np_pool_worker(p, i)->node, 0, &st);
        if (!c->buf[i]) { fprintf(stderr, "bench: out of memory\n"); exit(1); }
        bound += st == NP_MEM_BOUND;
    }
    np_pool_run(p, bw_touch, c);

    /* Spread order: rank 0 of each group, then rank 1, ... */
    int k = 0;
    for (int r = 0; k < n; r++)
        for (int g = 0; g < np_pool_groups(p); g++) {
            int i = np_pool_group_first(p, g) + r;
            if (i < np_pool_group_first(p, g + 1)) order[k++] = i;
        }

    printf("\n[1] read bandwidth, %.0f MiB private buffer per worker (%d/%d node-bound), %.2f s each\n",
           o->buf_mb, bound, n, o->seconds);
    printf("    workers  groups   GB/s   GB/s/worker\n");
    double prev = 0;
    for (int m = 1;; m = m * 2 > n && m < n ? n : m * 2) {
        memset(active, 0, (size_t)n * sizeof *active);
        int groups_used = 0;
        for (int i = 0; i < m; i++) active[order[i]] = 1;
        for (int g = 0; g < np_pool_groups(p); g++) {
            int used = 0;
            for (int i = np_pool_group_first(p, g); i < np_pool_group_first(p, g + 1); i++) used |= active[i];
            groups_used += used;
        }
        c->active = active;
        atomic_store(&c->bytes, 0);
        double t0 = now_s();
        c->deadline = t0 + o->seconds;
        np_pool_run(p, bw_body, c);
        double t1 = 0;
        for (int i = 0; i < n; i++) if (active[i] && c->t_end[i] > t1) t1 = c->t_end[i];
        double gbs = (double)atomic_load(&c->bytes) / (t1 - t0) / 1e9;
        /* "saturated": doubling the workers gained less than 15% */
        printf("    %7d  %6d  %6.2f  %6.2f%s\n", m, groups_used, gbs, gbs / m,
               prev > 0 && gbs < prev * 1.15 ? "  (saturated)" : "");
        prev = gbs;
        if (m == n) break;
    }
    for (int i = 0; i < n; i++) np_mem_free(c->buf[i], c->words * 8);
    free(c->buf); free(order); free(active); free(c);
}

/* ------------------------------------------------------------ part 2: MoE step */

typedef struct {
    int E, K, nslices;
    size_t expert_words;
    uint64_t **w;                 /* expert weights */
    int *owner;                   /* expert -> pool group (local mode) */
    int *routed;                  /* K experts of the current token */
    uint64_t *out;                /* [K][nslices] partial sums */
    _Alignas(64) _Atomic int next;
    int mode;                     /* 0 flat, 1 local */
} moe_ctx_t;

static void slice_range(size_t words, int s, int ns, size_t *a, size_t *b) {
    *a = words * (size_t)s / (size_t)ns;
    *b = words * (size_t)(s + 1) / (size_t)ns;
}

static void moe_flat(const np_worker_t *w, void *arg) {
    moe_ctx_t *c = arg;
    (void)w;
    int items = c->K * c->nslices;
    for (;;) {
        int it = atomic_fetch_add_explicit(&c->next, 1, memory_order_relaxed);
        if (it >= items) break;
        int k = it / c->nslices, s = it % c->nslices;
        size_t a, b;
        slice_range(c->expert_words, s, c->nslices, &a, &b);
        c->out[it] = sum_words(c->w[c->routed[k]] + a, b - a);
    }
}

/* Local: the group's workers split each of the group's routed experts by rows. */
static void moe_local(const np_worker_t *w, void *arg) {
    moe_ctx_t *c = arg;
    for (int k = 0; k < c->K; k++) {
        if (c->owner[c->routed[k]] != w->group) continue;
        /* this group's experts are split into group_size slices; slice = rank */
        size_t a, b;
        slice_range(c->expert_words, w->rank, w->group_size, &a, &b);
        c->out[k * c->nslices + w->rank] = sum_words(c->w[c->routed[k]] + a, b - a);
    }
}

static void moe_touch_local(const np_worker_t *w, void *arg) {
    moe_ctx_t *c = arg;
    for (int e = 0; e < c->E; e++) {
        if (c->owner[e] != w->group) continue;
        size_t a, b;
        slice_range(c->expert_words, w->rank, w->group_size, &a, &b);
        memset(c->w[e] + a, fill_byte(e), (b - a) * 8);
    }
}

static unsigned rng = 12345;
static unsigned rnd(unsigned n) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng % n; }

static void route(moe_ctx_t *c) {
    for (int k = 0; k < c->K; k++) {
        int e, dup;
        do {
            e = (int)rnd((unsigned)c->E);
            dup = 0;
            for (int j = 0; j < k; j++) dup |= c->routed[j] == e;
        } while (dup);
        c->routed[k] = e;
    }
}

/* Unused slices stay zero (out is cleared before every token), so summing the
 * whole row works for both modes. */
static int verify(const moe_ctx_t *c) {
    for (int k = 0; k < c->K; k++) {
        int e = c->routed[k];
        uint64_t got = 0;
        for (int s = 0; s < c->nslices; s++) got += c->out[k * c->nslices + s];
        uint64_t want = (uint64_t)c->expert_words * (ONES * fill_byte(e));
        if (got != want) return 0;
    }
    return 1;
}

static void part_moe(np_pool_t *p, const np_topo_t *t, const opts_t *o) {
    int n = np_pool_size(p), G = np_pool_groups(p);
    moe_ctx_t c = { 0 };
    c.E = o->experts; c.K = o->topk;
    c.expert_words = (size_t)(o->expert_mb * 1048576.0) / 8;
    c.nslices = n;            /* flat: one slice per worker; local: group_size <= n slices */
    c.w = calloc((size_t)c.E, sizeof *c.w);
    c.owner = calloc((size_t)c.E, sizeof *c.owner);
    c.routed = calloc((size_t)c.K, sizeof *c.routed);
    c.out = calloc((size_t)c.K * (size_t)c.nslices, sizeof *c.out);
    for (int e = 0; e < c.E; e++) c.owner[e] = e % G;
    double total_mib = c.E * o->expert_mb;

    printf("\n[2] MoE decode step: %d experts x %.1f MiB (%.0f MiB), top-%d, %.1f MiB read per token\n",
           c.E, o->expert_mb, total_mib, c.K, c.K * o->expert_mb);
    printf("    mode    tokens/s   GB/s   imbalance  placement\n");

    for (int mode = 0; mode < 2; mode++) {
        int bound = 0;
        for (int e = 0; e < c.E; e++) {
            int st;
            /* flat: node -1 = no policy, pages land wherever the main thread runs */
            int node = mode ? np_pool_worker(p, np_pool_group_first(p, c.owner[e]))->node : -1;
            c.w[e] = np_mem_alloc_node(t, c.expert_words * 8, node, 0, &st);
            if (!c.w[e]) { fprintf(stderr, "bench: out of memory\n"); exit(1); }
            bound += st == NP_MEM_BOUND;
            if (!mode) memset(c.w[e], fill_byte(e), c.expert_words * 8);   /* main thread touches */
        }
        c.mode = mode;
        if (mode) np_pool_run(p, moe_touch_local, &c);

        /* warm-up token, then timed tokens */
        rng = 12345;
        long tokens = 0;
        double imb_sum = 0, t0 = 0;
        int ok = 1;
        for (long it = -1;; it++) {
            route(&c);
            memset(c.out, 0, (size_t)c.K * (size_t)c.nslices * sizeof *c.out);
            atomic_store(&c.next, 0);
            np_pool_run(p, mode ? moe_local : moe_flat, &c);
            ok &= verify(&c);
            if (it < 0) { t0 = now_s(); continue; }
            tokens++;
            if (mode) {
                int per[1024] = { 0 }, mx = 0;
                for (int k = 0; k < c.K; k++) per[c.owner[c.routed[k]]]++;
                for (int g = 0; g < G && g < 1024; g++) if (per[g] > mx) mx = per[g];
                imb_sum += mx / ((double)c.K / G);
            }
            if (now_s() - t0 >= o->seconds) break;
        }
        double dt = now_s() - t0;
        double gbs = tokens * c.K * (double)c.expert_words * 8 / dt / 1e9;
        char imb[32] = "-";
        if (mode) snprintf(imb, sizeof imb, "%.2f", imb_sum / tokens);
        printf("    %-6s  %8.1f  %6.2f  %9s  %s%s\n", mode ? "local" : "flat", tokens / dt, gbs, imb,
               mode ? (bound ? "node-bound, group first-touch" : "group first-touch (single node)")
                    : "main-thread first-touch",
               ok ? "" : "  CHECKSUM MISMATCH");
        if (!ok) { fprintf(stderr, "bench: wrong expert sums in %s mode\n", mode ? "local" : "flat"); exit(1); }
        for (int e = 0; e < c.E; e++) np_mem_free(c.w[e], c.expert_words * 8);
    }
    free(c.w); free(c.owner); free(c.routed); free(c.out);
}

/* ------------------------------------------------------------ plan */

static void print_plan(const np_pool_t *p, const opts_t *o) {
    int G = np_pool_groups(p);
    printf("\nworkers: %d in %d group(s)\n", np_pool_size(p), G);
    for (int g = 0; g < G; g++) {
        int a = np_pool_group_first(p, g), b = np_pool_group_first(p, g + 1);
        printf("  group %2d node %d: cpus", g, np_pool_worker(p, a)->node);
        for (int i = a; i < b; i++) printf(" %d", np_pool_worker(p, i)->cpu);
        printf("  | experts");
        for (int e = g; e < o->experts; e += G) printf(" %d", e);
        printf("\n");
    }
}

int main(int argc, char **argv) {
    opts_t o;
    int rc = parse_opts(argc, argv, &o);
    if (rc) return rc == 1 ? 0 : rc;
    np_topo_t *t = np_topo_discover(o.sysfs, o.sysfs ? 0 : NP_TOPO_RESPECT_AFFINITY);
    if (!t) { perror("bench_numa_moe: topology"); return 1; }
    np_topo_print(t, stdout);

    np_pool_opts_t po = NP_POOL_OPTS_DEFAULT;
    po.threads_per_group = o.tpg;
    po.use_smt = o.smt;
    po.pin = o.pin && !o.sysfs;          /* a foreign topology's CPUs are not ours */
    np_pool_t *p = np_pool_create(t, &po);
    if (!p) { perror("bench_numa_moe: pool"); np_topo_free(t); return 1; }
    print_plan(p, &o);
    if (o.plan || o.sysfs) {
        if (!o.plan) printf("\n(--sysfs given: plan only, nothing measured)\n");
        np_pool_destroy(p); np_topo_free(t);
        return 0;
    }
    printf("pinned %d/%d workers\n", np_pool_pinned(p), np_pool_size(p));
    part_bandwidth(p, t, &o);
    part_moe(p, t, &o);
    np_pool_destroy(p);
    np_topo_free(t);
    return 0;
}
