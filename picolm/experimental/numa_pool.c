/* numa_pool.c -- see numa_pool.h. Linux only; C11 + pthreads, no libnuma. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "numa_pool.h"

#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>
#include <unistd.h>
#include <linux/futex.h>
#include <sys/mman.h>
#include <sys/syscall.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define np_cpu_relax() _mm_pause()
#elif defined(__aarch64__)
#define np_cpu_relax() __asm__ __volatile__("yield" ::: "memory")
#else
#define np_cpu_relax() ((void)0)
#endif

/* ================================================================ sysfs reading */

/* Read a small sysfs file into buf (NUL-terminated). 0 on success, -1 if missing. */
static int read_file(const char *root, const char *rel, char *buf, size_t cap) {
    char path[512];
    int n = snprintf(path, sizeof path, "%s/%s", root, rel);
    if (n < 0 || (size_t)n >= sizeof path) return -1;
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    size_t got = fread(buf, 1, cap - 1, f);
    fclose(f);
    buf[got] = 0;
    return 0;
}

static void bit_set(unsigned char *b, int i) { b[i >> 3] |= (unsigned char)(1u << (i & 7)); }
static int bit_get(const unsigned char *b, int i) { return (b[i >> 3] >> (i & 7)) & 1; }

int np_parse_list(const char *s, unsigned char *bits, int nbits) {
    memset(bits, 0, (size_t)(nbits + 7) / 8);
    int count = 0;
    const char *p = s;
    while (*p == ' ' || *p == '\t') p++;
    if (*p == '\n' || *p == 0) return 0;              /* empty list: valid, no bits */
    for (;;) {
        char *end;
        errno = 0;
        long a = strtol(p, &end, 10);
        if (end == p || errno || a < 0) return -1;
        long b = a;
        p = end;
        if (*p == '-') {
            p++;
            b = strtol(p, &end, 10);
            if (end == p || errno || b < a) return -1;
            p = end;
        }
        for (long i = a; i <= b; i++) {
            if (i >= nbits) break;
            if (!bit_get(bits, (int)i)) { bit_set(bits, (int)i); count++; }
        }
        if (*p == ',') { p++; continue; }
        while (*p == ' ' || *p == '\t' || *p == '\n') p++;
        if (*p == 0) return count;
        return -1;
    }
}

/* Lowest id in a list file, or -1. */
static int list_first(const char *root, const char *rel) {
    char buf[4096];
    static const int nb = NP_MAX_CPUS;
    unsigned char bits[NP_MAX_CPUS / 8];
    if (read_file(root, rel, buf, sizeof buf) != 0) return -1;
    if (np_parse_list(buf, bits, nb) <= 0) return -1;
    for (int i = 0; i < nb; i++) if (bit_get(bits, i)) return i;
    return -1;
}

/* Fill `bits` with the numbered entries "prefixN" present in directory root/rel. */
static int scan_dir_numbered(const char *root, const char *rel, const char *prefix,
                             unsigned char *bits, int nbits) {
    char path[512];
    int n = snprintf(path, sizeof path, "%s/%s", root, rel);
    if (n < 0 || (size_t)n >= sizeof path) return -1;
    DIR *d = opendir(path);
    if (!d) return -1;
    memset(bits, 0, (size_t)(nbits + 7) / 8);
    size_t pl = strlen(prefix);
    int count = 0;
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        if (strncmp(e->d_name, prefix, pl) != 0) continue;
        const char *num = e->d_name + pl;
        if (*num < '0' || *num > '9') continue;
        char *end;
        long v = strtol(num, &end, 10);
        if (*end || v < 0 || v >= nbits) continue;
        if (!bit_get(bits, (int)v)) { bit_set(bits, (int)v); count++; }
    }
    closedir(d);
    return count;
}

/* ================================================================ topology */

typedef struct { int cpu, node, l3, core, nsib; } raw_cpu_t;

static int cmp_raw(const void *a, const void *b) {
    const raw_cpu_t *x = a, *y = b;
    if (x->node != y->node) return x->node < y->node ? -1 : 1;
    if (x->l3 != y->l3) return x->l3 < y->l3 ? -1 : 1;
    if (x->core != y->core) return x->core < y->core ? -1 : 1;
    return (x->cpu > y->cpu) - (x->cpu < y->cpu);
}

np_topo_t *np_topo_discover(const char *root, int flags) {
    if (!root) root = NP_DEFAULT_SYSFS;
    char buf[4096], rel[256];
    unsigned char online[NP_MAX_CPUS / 8];

    int n = -1;
    if (read_file(root, "cpu/online", buf, sizeof buf) == 0) n = np_parse_list(buf, online, NP_MAX_CPUS);
    if (n <= 0) n = scan_dir_numbered(root, "cpu", "cpu", online, NP_MAX_CPUS);
    if (n <= 0) { errno = ENOENT; return NULL; }

    if (flags & NP_TOPO_RESPECT_AFFINITY) {
        cpu_set_t aff;
        if (sched_getaffinity(0, sizeof aff, &aff) == 0)
            for (int c = 0; c < NP_MAX_CPUS && c < CPU_SETSIZE; c++)
                if (bit_get(online, c) && !CPU_ISSET(c, &aff)) online[c >> 3] &= (unsigned char)~(1u << (c & 7));
    }

    np_topo_t *t = calloc(1, sizeof *t);
    raw_cpu_t *raw = calloc(NP_MAX_CPUS, sizeof *raw);
    int *node_of = malloc(NP_MAX_CPUS * sizeof *node_of);
    if (!t || !raw || !node_of) { free(t); free(raw); free(node_of); errno = ENOMEM; return NULL; }
    snprintf(t->root, sizeof t->root, "%s", root);
    for (int c = 0; c < NP_MAX_CPUS; c++) node_of[c] = -1;

    /* Nodes: node/online, else whatever nodeN directories exist. */
    unsigned char nodes[NP_MAX_NODES / 8];
    int nn = -1;
    if (read_file(root, "node/online", buf, sizeof buf) == 0) nn = np_parse_list(buf, nodes, NP_MAX_NODES);
    if (nn <= 0) nn = scan_dir_numbered(root, "node", "node", nodes, NP_MAX_NODES);
    if (nn > 0) {
        for (int nd = 0; nd < NP_MAX_NODES; nd++) {
            if (!bit_get(nodes, nd)) continue;
            unsigned char cb[NP_MAX_CPUS / 8];
            snprintf(rel, sizeof rel, "node/node%d/cpulist", nd);
            if (read_file(root, rel, buf, sizeof buf) != 0 || np_parse_list(buf, cb, NP_MAX_CPUS) < 0) continue;
            t->have_nodes = 1;
            for (int c = 0; c < NP_MAX_CPUS; c++)
                if (bit_get(cb, c) && node_of[c] < 0) node_of[c] = nd;
        }
    }

    int nc = 0, all_l3 = 1;
    for (int c = 0; c < NP_MAX_CPUS; c++) {
        if (!bit_get(online, c)) continue;
        raw_cpu_t *r = &raw[nc++];
        r->cpu = c;
        r->node = node_of[c] >= 0 ? node_of[c] : 0;

        snprintf(rel, sizeof rel, "cpu/cpu%d/topology/thread_siblings_list", c);
        r->core = list_first(root, rel);
        r->nsib = 1;
        if (r->core < 0) r->core = c;
        else {
            unsigned char sb[NP_MAX_CPUS / 8];
            if (read_file(root, rel, buf, sizeof buf) == 0) {
                int k = np_parse_list(buf, sb, NP_MAX_CPUS);
                if (k > 0) r->nsib = k;
            }
        }

        r->l3 = -1;
        for (int k = 0; k < 16; k++) {
            snprintf(rel, sizeof rel, "cpu/cpu%d/cache/index%d/level", c, k);
            if (read_file(root, rel, buf, sizeof buf) != 0) continue;
            if (atoi(buf) != 3) continue;
            snprintf(rel, sizeof rel, "cpu/cpu%d/cache/index%d/shared_cpu_list", c, k);
            r->l3 = list_first(root, rel);
            break;
        }
        if (r->l3 < 0) all_l3 = 0;
    }
    free(node_of);
    if (nc == 0) { free(raw); free(t); errno = ENOENT; return NULL; }

    /* CPUs without L3 info get a per-node group (key below every real L3 leader). */
    for (int i = 0; i < nc; i++) if (raw[i].l3 < 0) raw[i].l3 = -1 - raw[i].node;
    qsort(raw, (size_t)nc, sizeof *raw, cmp_raw);

    t->ncpus = nc;
    t->have_l3 = all_l3;
    for (int i = 0; i < nc; i++) {
        const raw_cpu_t *r = &raw[i];
        np_cpu_t *c = &t->cpus[i];
        c->id = r->cpu; c->node = r->node; c->core = r->core;
        if (r->nsib > t->smt) t->smt = r->nsib;

        if (t->nnodes == 0 || t->nodes[t->nnodes - 1].id != r->node) {
            t->nodes[t->nnodes].id = r->node;
            t->nnodes++;
        }
        c->node_idx = t->nnodes - 1;
        t->nodes[c->node_idx].ncpus++;

        if (i == 0 || raw[i - 1].node != r->node || raw[i - 1].l3 != r->l3) {
            np_group_t *g = &t->groups[t->ngroups++];
            g->node = r->node; g->first = i;
            t->nodes[c->node_idx].ngroups++;
        }
        np_group_t *g = &t->groups[t->ngroups - 1];
        c->group = t->ngroups - 1;
        /* Sorted by core inside the group, so the first CPU seen of a core is its primary. */
        c->primary = (i == g->first || raw[i - 1].core != r->core || raw[i - 1].l3 != r->l3);
        if (c->primary) g->ncores++;
        g->ncpus++;
    }
    if (t->smt < 1) t->smt = 1;
    free(raw);
    return t;
}

void np_topo_free(np_topo_t *t) { free(t); }

void np_topo_print(const np_topo_t *t, FILE *f) {
    int cores = 0;
    for (int i = 0; i < t->ngroups; i++) cores += t->groups[i].ncores;
    fprintf(f, "topology (%s): %d CPUs, %d cores, %d node(s), %d L3 group(s), SMT %d%s%s\n",
            t->root, t->ncpus, cores,
            t->nnodes, t->ngroups, t->smt,
            t->have_nodes ? "" : " [no node info]", t->have_l3 ? "" : " [no L3 info: one group per node]");
    for (int g = 0; g < t->ngroups; g++) {
        const np_group_t *gr = &t->groups[g];
        fprintf(f, "  group %2d node %d: %2d cores %2d cpus:", g, gr->node, gr->ncores, gr->ncpus);
        for (int i = 0; i < gr->ncpus; i++) fprintf(f, " %d", t->cpus[gr->first + i].id);
        fputc('\n', f);
    }
}

/* ================================================================ wait primitives */

/* A generation counter that waiters watch for a change: spin first, then sleep on a
 * futex. `sleepers` lets the waker skip the wake syscall when nobody sleeps; the
 * seq_cst ordering of (waiter: sleepers++, load gen) against (waker: gen++, load
 * sleepers) guarantees at least one side sees the other. */
typedef struct {
    _Alignas(64) _Atomic uint32_t gen;
    _Atomic int sleepers;
} np_event_t;

static long futex_op(_Atomic uint32_t *addr, int op, uint32_t val) {
    return syscall(SYS_futex, (uint32_t *)addr, op, val, NULL, NULL, 0);
}

static void ev_wait(np_event_t *e, uint32_t old, int spin) {
    for (int i = 0; i < spin; i++) {
        if (atomic_load_explicit(&e->gen, memory_order_acquire) != old) return;
        np_cpu_relax();
    }
    for (;;) {
        atomic_fetch_add(&e->sleepers, 1);
        if (atomic_load(&e->gen) != old) { atomic_fetch_sub(&e->sleepers, 1); return; }
        futex_op(&e->gen, FUTEX_WAIT_PRIVATE, old);   /* EAGAIN / EINTR: recheck */
        atomic_fetch_sub(&e->sleepers, 1);
        if (atomic_load(&e->gen) != old) return;
    }
}

static void ev_bump(np_event_t *e) {
    atomic_fetch_add(&e->gen, 1);
    if (atomic_load(&e->sleepers) > 0) futex_op(&e->gen, FUTEX_WAKE_PRIVATE, INT_MAX);
}

typedef struct {
    np_event_t ev;
    _Alignas(64) _Atomic int count;
    int n;
} np_barrier_t;

static void bar_wait(np_barrier_t *b, int spin) {
    uint32_t g = atomic_load_explicit(&b->ev.gen, memory_order_acquire);
    if (atomic_fetch_add_explicit(&b->count, 1, memory_order_acq_rel) + 1 == b->n) {
        /* Every other member has already arrived, so nobody touches count until they
         * observe the new generation (acquire), which is ordered after this reset. */
        atomic_store_explicit(&b->count, 0, memory_order_relaxed);
        ev_bump(&b->ev);
    } else {
        ev_wait(&b->ev, g, spin);
    }
}

/* ================================================================ pool */

struct np_pool {
    const np_topo_t *topo;
    int n, ngroups, npinned, spin;
    np_worker_t *w;
    pthread_t *th;
    int *group_first;
    np_barrier_t *gbar;     /* one per pool group */
    np_barrier_t bar;       /* pool-wide */
    np_event_t start, done;
    _Alignas(64) _Atomic int remaining;
    _Atomic int stop;
    np_run_fn fn;           /* written by the submitter before start.gen is bumped */
    void *ctx;
    pthread_mutex_t submit;
};

static _Thread_local const np_worker_t *tls_worker;

/* The pool and its barriers carry 64-byte aligned members; malloc only promises 16. */
static void *zalloc_aligned(size_t size) {
    size = (size + 63) / 64 * 64;
    void *p = aligned_alloc(64, size);
    if (p) memset(p, 0, size);
    return p;
}

#define NP_DEFAULT_SPIN 20000

static void *worker_main(void *arg) {
    np_worker_t *w = arg;
    np_pool_t *p = w->pool;
    tls_worker = w;
    uint32_t seen = 0;
    for (;;) {
        ev_wait(&p->start, seen, p->spin);
        seen = atomic_load_explicit(&p->start.gen, memory_order_acquire);
        if (atomic_load_explicit(&p->stop, memory_order_acquire)) break;
        p->fn(w, p->ctx);
        if (atomic_fetch_sub_explicit(&p->remaining, 1, memory_order_acq_rel) == 1) ev_bump(&p->done);
    }
    return NULL;
}

np_pool_t *np_pool_create(const np_topo_t *t, const np_pool_opts_t *o) {
    np_pool_opts_t def = NP_POOL_OPTS_DEFAULT;
    if (!o) o = &def;
    if (!t || t->ncpus <= 0) { errno = EINVAL; return NULL; }

    /* Choose CPUs: walk groups in order, take eligible CPUs up to threads_per_group. */
    int *pick = malloc((size_t)t->ncpus * sizeof *pick);
    if (!pick) return NULL;
    int np = 0;
    for (int g = 0; g < t->ngroups; g++) {
        const np_group_t *gr = &t->groups[g];
        int taken = 0;
        for (int pass = 0; pass < 2; pass++) {     /* primaries first, SMT siblings second */
            if (pass == 1 && !o->use_smt) break;
            for (int i = 0; i < gr->ncpus; i++) {
                const np_cpu_t *c = &t->cpus[gr->first + i];
                if (c->primary != (pass == 0)) continue;
                if (o->threads_per_group > 0 && taken >= o->threads_per_group) break;
                if (o->max_threads > 0 && np >= o->max_threads) break;
                pick[np++] = gr->first + i;
                taken++;
            }
        }
    }
    if (np == 0) { free(pick); errno = EINVAL; return NULL; }

    np_pool_t *p = zalloc_aligned(sizeof *p);
    if (!p) { free(pick); return NULL; }
    p->topo = t;
    p->n = np;
    p->spin = o->spin >= 0 ? o->spin : NP_DEFAULT_SPIN;
    p->w = calloc((size_t)np, sizeof *p->w);
    p->th = calloc((size_t)np, sizeof *p->th);
    p->group_first = calloc((size_t)t->ngroups + 1, sizeof *p->group_first);
    p->gbar = zalloc_aligned((size_t)t->ngroups * sizeof *p->gbar);
    if (!p->w || !p->th || !p->group_first || !p->gbar || pthread_mutex_init(&p->submit, NULL) != 0) {
        free(p->w); free(p->th); free(p->group_first); free(p->gbar); free(p); free(pick);
        return NULL;
    }

    /* Dense pool groups: consecutive picks from the same topology group. */
    for (int i = 0; i < np; i++) {
        const np_cpu_t *c = &t->cpus[pick[i]];
        if (i == 0 || p->w[i - 1].topo_group != c->group) p->group_first[p->ngroups++] = i;
        np_worker_t *w = &p->w[i];
        w->index = i; w->nworkers = np; w->group = p->ngroups - 1;
        w->topo_group = c->group; w->node = c->node; w->cpu = c->id; w->pool = p;
    }
    p->group_first[p->ngroups] = np;
    for (int i = 0; i < np; i++) {
        np_worker_t *w = &p->w[i];
        w->ngroups = p->ngroups;
        w->rank = i - p->group_first[w->group];
        w->group_size = p->group_first[w->group + 1] - p->group_first[w->group];
    }
    for (int g = 0; g < p->ngroups; g++) p->gbar[g].n = p->group_first[g + 1] - p->group_first[g];
    p->bar.n = np;
    free(pick);

    for (int i = 0; i < np; i++) {
        np_worker_t *w = &p->w[i];
        pthread_attr_t attr;
        int rc = -1;
        if (o->pin && w->cpu < CPU_SETSIZE && pthread_attr_init(&attr) == 0) {
            cpu_set_t s; CPU_ZERO(&s); CPU_SET(w->cpu, &s);
            if (pthread_attr_setaffinity_np(&attr, sizeof s, &s) == 0) {
                w->pinned = 1;
                rc = pthread_create(&p->th[i], &attr, worker_main, w);
                if (rc != 0) w->pinned = 0;    /* CPU not usable here: fall back to unpinned */
            }
            pthread_attr_destroy(&attr);
        }
        if (rc != 0) rc = pthread_create(&p->th[i], NULL, worker_main, w);
        if (rc != 0) {
            /* Tear down the workers that did start. */
            p->n = i;
            atomic_store(&p->stop, 1);
            ev_bump(&p->start);
            for (int j = 0; j < i; j++) pthread_join(p->th[j], NULL);
            pthread_mutex_destroy(&p->submit);
            free(p->w); free(p->th); free(p->group_first); free(p->gbar); free(p);
            errno = rc;
            return NULL;
        }
        p->npinned += w->pinned;
    }
    return p;
}

void np_pool_destroy(np_pool_t *p) {
    if (!p) return;
    pthread_mutex_lock(&p->submit);
    atomic_store_explicit(&p->stop, 1, memory_order_release);
    ev_bump(&p->start);
    for (int i = 0; i < p->n; i++) pthread_join(p->th[i], NULL);
    pthread_mutex_unlock(&p->submit);
    pthread_mutex_destroy(&p->submit);
    free(p->w); free(p->th); free(p->group_first); free(p->gbar);
    free(p);
}

int np_pool_size(const np_pool_t *p) { return p->n; }
int np_pool_groups(const np_pool_t *p) { return p->ngroups; }
int np_pool_pinned(const np_pool_t *p) { return p->npinned; }
const np_worker_t *np_pool_worker(const np_pool_t *p, int i) {
    return (i >= 0 && i < p->n) ? &p->w[i] : NULL;
}
int np_pool_group_first(const np_pool_t *p, int g) {
    return (g >= 0 && g <= p->ngroups) ? p->group_first[g] : -1;
}

int np_pool_run(np_pool_t *p, np_run_fn fn, void *ctx) {
    if (tls_worker && tls_worker->pool == p) { errno = EDEADLK; return -1; }
    pthread_mutex_lock(&p->submit);
    p->fn = fn;
    p->ctx = ctx;
    atomic_store_explicit(&p->remaining, p->n, memory_order_relaxed);
    uint32_t d = atomic_load_explicit(&p->done.gen, memory_order_acquire);
    ev_bump(&p->start);                 /* seq_cst: publishes fn, ctx, remaining */
    ev_wait(&p->done, d, p->spin);
    pthread_mutex_unlock(&p->submit);
    return 0;
}

typedef struct {
    np_for_fn fn;
    void *ctx;
    long n, chunk;
    _Alignas(64) _Atomic long next;
} for_ctx_t;

static void for_body(const np_worker_t *w, void *arg) {
    for_ctx_t *f = arg;
    for (;;) {
        long i = atomic_fetch_add_explicit(&f->next, f->chunk, memory_order_relaxed);
        if (i >= f->n) break;
        long e = i + f->chunk < f->n ? i + f->chunk : f->n;
        for (; i < e; i++) f->fn((int)i, w, f->ctx);
    }
}

void np_pool_parallel_for(np_pool_t *p, int n, int chunk, np_for_fn fn, void *ctx) {
    if (n <= 0) return;
    if (tls_worker && tls_worker->pool == p) {       /* nested: run inline */
        for (int i = 0; i < n; i++) fn(i, tls_worker, ctx);
        return;
    }
    if (chunk <= 0) {
        chunk = n / (p->n * 4);
        if (chunk < 1) chunk = 1;
    }
    if (chunk > n) chunk = n;
    /* next is a long: it overshoots n by at most one chunk per worker, never wraps. */
    for_ctx_t f = { fn, ctx, n, chunk, 0 };
    np_pool_run(p, for_body, &f);
}

void np_pool_barrier(const np_worker_t *w) {
    bar_wait(&w->pool->bar, w->pool->spin);
}

void np_pool_group_barrier(const np_worker_t *w) {
    bar_wait(&w->pool->gbar[w->group], w->pool->spin);
}

/* ================================================================ memory */

#define NP_MPOL_DEFAULT    0
#define NP_MPOL_PREFERRED  1
#define NP_MPOL_BIND       2
#define NP_MPOL_INTERLEAVE 3
#define NP_MPOL_F_NODE     (1u << 0)
#define NP_MPOL_F_ADDR     (1u << 1)

#define NP_MASK_LONGS ((NP_MAX_NODES + 8 * (int)sizeof(unsigned long) - 1) / (8 * (int)sizeof(unsigned long)))

static void mask_set(unsigned long *m, int node) {
    m[node / (8 * (int)sizeof(unsigned long))] |= 1ul << (node % (8 * (int)sizeof(unsigned long)));
}

/* The kernel treats maxnode as "bits + 1" (it decrements it before use). */
static long sys_mbind(void *addr, unsigned long len, int mode, const unsigned long *mask, unsigned flags) {
#ifdef SYS_mbind
    return syscall(SYS_mbind, addr, len, mode, mask, (unsigned long)NP_MAX_NODES + 1, flags);
#else
    (void)addr; (void)len; (void)mode; (void)mask; (void)flags;
    errno = ENOSYS; return -1;
#endif
}

static size_t page_round(size_t size) {
    long pg = sysconf(_SC_PAGESIZE);
    size_t ps = pg > 0 ? (size_t)pg : 4096;
    if (size == 0) size = 1;
    return (size + ps - 1) / ps * ps;
}

static void *map_anon(size_t size) {
    void *p = mmap(NULL, page_round(size), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return p == MAP_FAILED ? NULL : p;
}

static int bind_status(long rc) {
    if (rc == 0) return NP_MEM_BOUND;
    return NP_MEM_UNSUPPORTED;      /* ENOSYS (no NUMA kernel), EPERM (seccomp), EINVAL */
}

void *np_mem_alloc_node(const np_topo_t *t, size_t size, int node, int strict, int *status) {
    int st = NP_MEM_NONE;
    void *p = map_anon(size);
    if (!p) { if (status) *status = st; return NULL; }
    if (t && t->nnodes <= 1) st = NP_MEM_SINGLE;
    else if (node < 0 || node >= NP_MAX_NODES) st = NP_MEM_NONE;
    else {
        unsigned long m[NP_MASK_LONGS] = { 0 };
        mask_set(m, node);
        st = bind_status(sys_mbind(p, page_round(size), strict ? NP_MPOL_BIND : NP_MPOL_PREFERRED, m, 0));
    }
    if (status) *status = st;
    return p;
}

void *np_mem_alloc_interleave(const np_topo_t *t, size_t size, int *status) {
    int st = NP_MEM_NONE;
    void *p = map_anon(size);
    if (!p) { if (status) *status = st; return NULL; }
    if (!t || t->nnodes <= 1) st = NP_MEM_SINGLE;
    else {
        unsigned long m[NP_MASK_LONGS] = { 0 };
        for (int i = 0; i < t->nnodes; i++) if (t->nodes[i].id < NP_MAX_NODES) mask_set(m, t->nodes[i].id);
        st = bind_status(sys_mbind(p, page_round(size), NP_MPOL_INTERLEAVE, m, 0));
    }
    if (status) *status = st;
    return p;
}

void np_mem_free(void *p, size_t size) {
    if (p) munmap(p, page_round(size));
}

int np_mem_page_node(const void *addr) {
#ifdef SYS_get_mempolicy
    int node = -1;
    if (syscall(SYS_get_mempolicy, &node, NULL, 0ul, addr, NP_MPOL_F_NODE | NP_MPOL_F_ADDR) != 0) return -1;
    return node;
#else
    (void)addr; return -1;
#endif
}

int np_mem_set_thread_node(int node, int strict) {
#ifdef SYS_set_mempolicy
    if (node < 0) return (int)syscall(SYS_set_mempolicy, NP_MPOL_DEFAULT, NULL, 0ul);
    if (node >= NP_MAX_NODES) { errno = EINVAL; return -1; }
    unsigned long m[NP_MASK_LONGS] = { 0 };
    mask_set(m, node);
    return (int)syscall(SYS_set_mempolicy, strict ? NP_MPOL_BIND : NP_MPOL_PREFERRED, m,
                        (unsigned long)NP_MAX_NODES + 1);
#else
    (void)node; (void)strict; errno = ENOSYS; return -1;
#endif
}

void np_mem_touch(void *p, size_t size) {
    long pg = sysconf(_SC_PAGESIZE);
    size_t ps = pg > 0 ? (size_t)pg : 4096;
    volatile unsigned char *b = p;
    for (size_t off = 0; off < size; off += ps) b[off] = 0;
}
