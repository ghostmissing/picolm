/* test_numa_pool: topology parsing on synthetic sysfs trees, pool / barrier /
 * parallel-for correctness and stress, and the node-allocation fallbacks of
 * experimental/numa_pool.{h,c}.
 *
 *   make test-numa-pool                          build and run
 *   ./tests/test_numa_pool [stress_runs]         default 3000 runs per stress phase
 *
 * Fixtures: tests/fixtures/numa_sysfs/sparse_2node is a checked-in tree; the
 * larger layouts are written into a mkdtemp() directory from the descriptions in
 * make_fixture() below. Multi-node behaviour can only be checked against these
 * fixtures on a single-node machine; on the live system the test checks whatever
 * topology it finds, plus real mbind() calls against node 0.
 *
 * A watchdog turns a deadlock into a failure instead of a hang: it is re-armed
 * before every stress run and phase, so it bounds the time of one step (WATCHDOG_S),
 * not of the whole test, and long runs under TSan on a busy machine do not trip it. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "../experimental/numa_pool.h"

#include <errno.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ftw.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef FIXTURE_DIR
#define FIXTURE_DIR "tests/fixtures/numa_sysfs"
#endif

#define WATCHDOG_S 120
static int failures;
#define CHECK(cond, ...) do { if (!(cond)) { failures++; printf("FAIL %s:%d: ", __FILE__, __LINE__); \
    printf(__VA_ARGS__); printf("\n"); } } while (0)

static unsigned rs = 0x9e3779b9u;
static unsigned rnd(unsigned n) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return n ? rs % n : 0; }

static void on_alarm(int sig) {
    (void)sig;
    static const char m[] = "FAIL watchdog: one step hung for minutes (deadlock?)\n";
    ssize_t r = write(2, m, sizeof m - 1);
    (void)r;
    _exit(2);
}

/* ------------------------------------------------------------ fixture writer */

static char tmp_root[256];

static void mkdirs(const char *path) {
    char b[512];
    snprintf(b, sizeof b, "%s", path);
    for (char *p = b + 1; *p; p++)
        if (*p == '/') { *p = 0; mkdir(b, 0755); *p = '/'; }
    mkdir(b, 0755);
}

static void fx_write(const char *root, const char *rel, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void fx_write(const char *root, const char *rel, const char *fmt, ...) {
    char path[512];
    snprintf(path, sizeof path, "%s/%s", root, rel);
    char dir[512];
    snprintf(dir, sizeof dir, "%s", path);
    char *slash = strrchr(dir, '/');
    if (slash) { *slash = 0; mkdirs(dir); }
    FILE *f = fopen(path, "w");
    if (!f) { perror(path); exit(1); }
    va_list ap; va_start(ap, fmt); vfprintf(f, fmt, ap); va_end(ap);
    fputc('\n', f);
    fclose(f);
}

/* Layout description: `cores` physical cores, `smt` threads each (Linux x86
 * numbering: thread t of core c is CPU c + t*cores), `cores_per_l3` cores per L3
 * group, `cores_per_node` cores per node (0: no node directory), `with_l3` writes
 * L1/L2/L3 cache dirs (index0..3), `with_online` writes cpu/online and node/online. */
typedef struct {
    const char *name;
    int cores, smt, cores_per_l3, cores_per_node, with_l3, with_online, with_siblings;
} layout_t;

static void list_of_cores(char *out, size_t cap, int c0, int c1, int cores, int smt) {
    /* CPUs of cores [c0, c1) over all SMT threads, as a sysfs range list */
    size_t n = 0;
    out[0] = 0;
    for (int t = 0; t < smt; t++) {
        int a = c0 + t * cores, b = c1 - 1 + t * cores;
        n += (size_t)snprintf(out + n, cap - n, "%s%d", n ? "," : "", a);
        if (b > a) n += (size_t)snprintf(out + n, cap - n, "-%d", b);
    }
}

static void make_fixture(const layout_t *L, char *root, size_t cap) {
    snprintf(root, cap, "%s/%s", tmp_root, L->name);
    char rel[256], list[512];
    int ncpu = L->cores * L->smt;
    mkdirs(root);
    if (L->with_online) fx_write(root, "cpu/online", "0-%d", ncpu - 1);
    if (L->cores_per_node > 0) {
        int nn = L->cores / L->cores_per_node;
        if (L->with_online) {
            if (nn > 1) fx_write(root, "node/online", "0-%d", nn - 1);
            else fx_write(root, "node/online", "0");
        }
        for (int n = 0; n < nn; n++) {
            list_of_cores(list, sizeof list, n * L->cores_per_node, (n + 1) * L->cores_per_node, L->cores, L->smt);
            snprintf(rel, sizeof rel, "node/node%d/cpulist", n);
            fx_write(root, rel, "%s", list);
        }
    }
    for (int cpu = 0; cpu < ncpu; cpu++) {
        int core = cpu % L->cores;
        snprintf(rel, sizeof rel, "cpu/cpu%d", cpu);
        char d[512]; snprintf(d, sizeof d, "%s/%s", root, rel); mkdirs(d);
        if (L->with_siblings) {
            list_of_cores(list, sizeof list, core, core + 1, L->cores, L->smt);
            snprintf(rel, sizeof rel, "cpu/cpu%d/topology/thread_siblings_list", cpu);
            fx_write(root, rel, "%s", list);
        }
        if (L->with_l3) {
            for (int k = 0; k < 4; k++) {
                static const int level[4] = { 1, 1, 2, 3 };
                snprintf(rel, sizeof rel, "cpu/cpu%d/cache/index%d/level", cpu, k);
                fx_write(root, rel, "%d", level[k]);
                int g0 = core, g1 = core + 1;
                if (level[k] == 3) { g0 = core / L->cores_per_l3 * L->cores_per_l3; g1 = g0 + L->cores_per_l3; }
                list_of_cores(list, sizeof list, g0, g1, L->cores, L->smt);
                snprintf(rel, sizeof rel, "cpu/cpu%d/cache/index%d/shared_cpu_list", cpu, k);
                fx_write(root, rel, "%s", list);
            }
        }
    }
}

/* ------------------------------------------------------------ parse tests */

static void test_parse_list(void) {
    unsigned char b[128];
    CHECK(np_parse_list("0-3,8,10-11\n", b, 1024) == 7, "range list");
    CHECK((b[0] & 0x0f) == 0x0f && (b[1] & 0x0d) == 0x0d && !(b[0] & 0x10), "range bits");
    CHECK(np_parse_list("\n", b, 1024) == 0, "empty list");
    CHECK(np_parse_list("", b, 1024) == 0, "empty string");
    CHECK(np_parse_list("5", b, 1024) == 1 && (b[0] & 0x20), "single");
    CHECK(np_parse_list("0,0,0-1", b, 1024) == 2, "duplicates counted once");
    CHECK(np_parse_list("3-1", b, 1024) == -1, "reversed range");
    CHECK(np_parse_list("a", b, 1024) == -1, "garbage");
    CHECK(np_parse_list("1,,2", b, 1024) == -1, "empty element");
    CHECK(np_parse_list("1-", b, 1024) == -1, "open range");
    CHECK(np_parse_list("-1", b, 1024) == -1, "negative");
    CHECK(np_parse_list("0-2000", b, 1024) == 1024, "clipped at nbits");
    CHECK(np_parse_list("0-1 x", b, 1024) == -1, "trailing junk");
}

static int cpu_order_is(const np_topo_t *t, int g, const int *ids, int n) {
    if (t->groups[g].ncpus != n) return 0;
    for (int i = 0; i < n; i++) if (t->cpus[t->groups[g].first + i].id != ids[i]) return 0;
    return 1;
}

static void test_sparse_2node(void) {
    np_topo_t *t = np_topo_discover(FIXTURE_DIR "/sparse_2node", 0);
    CHECK(t != NULL, "sparse_2node discover (run from the picolm directory)");
    if (!t) return;
    CHECK(t->ncpus == 7, "offline cpu7 ignored: %d cpus", t->ncpus);
    CHECK(t->nnodes == 2 && t->nodes[0].id == 0 && t->nodes[1].id == 2, "sparse node ids");
    CHECK(t->ngroups == 2 && t->have_l3 && t->have_nodes && t->smt == 2, "groups %d l3 %d smt %d", t->ngroups, t->have_l3, t->smt);
    static const int g0[] = { 0, 4, 1, 5 }, g1[] = { 2, 6, 3 };
    CHECK(cpu_order_is(t, 0, g0, 4), "group 0 order");
    CHECK(cpu_order_is(t, 1, g1, 3), "group 1 order");
    CHECK(t->groups[0].ncores == 2 && t->groups[1].ncores == 2, "cores per group");
    CHECK(t->groups[1].node == 2, "group node id");
    CHECK(t->cpus[0].primary && !t->cpus[1].primary && t->cpus[2].primary, "primaries");
    CHECK(t->cpus[6].id == 3 && t->cpus[6].primary, "core with offline sibling keeps a primary");
    np_topo_free(t);
}

typedef struct { layout_t L; int ncpus, nnodes, ngroups, cores_per_group, have_l3, have_nodes, smt; } case_t;

static void test_generated(void) {
    const case_t cases[] = {
        /* 1 socket, 8 CCDs x 2 CCX (Zen 2): 64 cores, L3 per 4-core CCX, one node (NPS1) */
        { { "rome_1s_nps1", 64, 2, 4, 64, 1, 1, 1 }, 128, 1, 16, 4, 1, 1, 2 },
        /* same part in NPS4: 4 nodes of 2 CCDs */
        { { "rome_1s_nps4", 64, 2, 4, 16, 1, 1, 1 }, 128, 4, 16, 4, 1, 1, 2 },
        /* 2 sockets x 32 cores, L3 per 8-core CCD (Zen 3 style), one node per socket */
        { { "epyc_2s", 64, 2, 8, 32, 1, 1, 1 }, 128, 2, 8, 8, 1, 1, 2 },
        /* small single-node desktop, no SMT */
        { { "single_node", 4, 1, 4, 4, 1, 1, 1 }, 4, 1, 1, 4, 1, 1, 1 },
        /* bare tree: cpuN directories only (no online files, nodes, caches or siblings) */
        { { "bare", 6, 1, 6, 0, 0, 0, 0 }, 6, 1, 1, 6, 0, 0, 1 },
    };
    for (size_t k = 0; k < sizeof cases / sizeof cases[0]; k++) {
        const case_t *c = &cases[k];
        char root[512];
        make_fixture(&c->L, root, sizeof root);
        np_topo_t *t = np_topo_discover(root, 0);
        CHECK(t != NULL, "%s: discover", c->L.name);
        if (!t) continue;
        CHECK(t->ncpus == c->ncpus && t->nnodes == c->nnodes && t->ngroups == c->ngroups,
              "%s: cpus %d nodes %d groups %d", c->L.name, t->ncpus, t->nnodes, t->ngroups);
        CHECK(t->have_l3 == c->have_l3 && t->have_nodes == c->have_nodes && t->smt == c->smt,
              "%s: have_l3 %d have_nodes %d smt %d", c->L.name, t->have_l3, t->have_nodes, t->smt);
        int per_node_groups = c->ngroups / c->nnodes;
        for (int g = 0; g < t->ngroups; g++) {
            const np_group_t *gr = &t->groups[g];
            CHECK(gr->ncores == c->cores_per_group && gr->ncpus == c->cores_per_group * c->smt,
                  "%s: group %d cores %d cpus %d", c->L.name, g, gr->ncores, gr->ncpus);
            CHECK(gr->node == g / per_node_groups, "%s: group %d on node %d", c->L.name, g, gr->node);
            int base = g * c->cores_per_group;      /* first core of this L3 */
            for (int i = 0; i < gr->ncpus; i++) {
                const np_cpu_t *cp = &t->cpus[gr->first + i];
                int core = cp->id % c->L.cores;
                CHECK(core >= base && core < base + c->cores_per_group && cp->group == g,
                      "%s: cpu %d in group %d", c->L.name, cp->id, g);
                CHECK(cp->primary == (cp->id < c->L.cores), "%s: cpu %d primary flag", c->L.name, cp->id);
                CHECK(t->nodes[cp->node_idx].id == cp->node, "%s: node_idx", c->L.name);
            }
        }
        for (int n = 0; n < t->nnodes; n++)
            CHECK(t->nodes[n].ngroups == per_node_groups && t->nodes[n].ncpus == c->ncpus / c->nnodes,
                  "%s: node %d", c->L.name, n);
        np_topo_free(t);
    }
    CHECK(np_topo_discover("/nonexistent-numa-root", 0) == NULL && errno == ENOENT, "missing root");
}

/* ------------------------------------------------------------ pool tests */

#define MAXW 512
typedef struct {
    int nw, phases;
    _Atomic int slot[MAXW];
    _Atomic int gslot[MAXW];
    _Atomic int bad;
    _Atomic int ran[MAXW];
} bar_ctx_t;

/* Each phase: write my slot, barrier, check every slot holds this phase, barrier.
 * A barrier that releases early shows up as a stale slot. */
static void bar_body(const np_worker_t *w, void *arg) {
    bar_ctx_t *c = arg;
    atomic_fetch_add(&c->ran[w->index], 1);
    int gf = np_pool_group_first(w->pool, w->group);
    for (int ph = 1; ph <= c->phases; ph++) {
        atomic_store_explicit(&c->slot[w->index], ph, memory_order_relaxed);
        atomic_store_explicit(&c->gslot[w->index], ph, memory_order_relaxed);
        np_pool_group_barrier(w);
        for (int i = 0; i < w->group_size; i++)
            if (atomic_load_explicit(&c->gslot[gf + i], memory_order_relaxed) != ph) atomic_store(&c->bad, 1);
        np_pool_barrier(w);
        for (int i = 0; i < c->nw; i++)
            if (atomic_load_explicit(&c->slot[i], memory_order_relaxed) != ph) atomic_store(&c->bad, 2);
        np_pool_barrier(w);
    }
}

typedef struct { int n; _Atomic int hits[1 << 16]; _Atomic int wrong_worker; } for_ctx_t;
static void for_body(int idx, const np_worker_t *w, void *arg) {
    for_ctx_t *c = arg;
    if (!w || w->index < 0 || w->index >= w->nworkers) atomic_store(&c->wrong_worker, 1);
    atomic_fetch_add_explicit(&c->hits[idx], 1, memory_order_relaxed);
}

static int check_for(np_pool_t *p, for_ctx_t *c, int n, int chunk) {
    for (int i = 0; i < n; i++) atomic_store_explicit(&c->hits[i], 0, memory_order_relaxed);
    np_pool_parallel_for(p, n, chunk, for_body, c);
    for (int i = 0; i < n; i++)
        if (atomic_load_explicit(&c->hits[i], memory_order_relaxed) != 1) {
            printf("FAIL parallel_for n=%d chunk=%d idx %d hit %d times\n", n, chunk, i, atomic_load(&c->hits[i]));
            failures++;
            return 1;
        }
    return 0;
}

static void check_worker_layout(const np_pool_t *p, const np_topo_t *t, const char *name) {
    int n = np_pool_size(p);
    for (int i = 0; i < n; i++) {
        const np_worker_t *w = np_pool_worker(p, i);
        int gf = np_pool_group_first(p, w->group);
        CHECK(w->index == i && w->nworkers == n && w->rank == i - gf, "%s: worker %d index/rank", name, i);
        CHECK(w->group_size == np_pool_group_first(p, w->group + 1) - gf, "%s: worker %d group size", name, i);
        CHECK(t->cpus[t->groups[w->topo_group].first].node == w->node, "%s: worker %d node", name, i);
        if (i > 0) {
            const np_worker_t *v = np_pool_worker(p, i - 1);
            CHECK(v->group == w->group || v->group + 1 == w->group, "%s: groups contiguous", name);
        }
    }
    CHECK(np_pool_group_first(p, np_pool_groups(p)) == n, "%s: group_first sentinel", name);
}

static void test_pool_fixture(void) {
    const layout_t L = { "rome_1s_nps1", 64, 2, 4, 64, 1, 1, 1 };
    char root[512];
    make_fixture(&L, root, sizeof root);
    np_topo_t *t = np_topo_discover(root, 0);
    if (!t) { CHECK(0, "rome fixture"); return; }

    /* One worker per core: 16 groups x 4, no pinning (these CPUs do not exist here). */
    np_pool_opts_t o = NP_POOL_OPTS_DEFAULT;
    o.pin = 0;
    np_pool_t *p = np_pool_create(t, &o);
    CHECK(p && np_pool_size(p) == 64 && np_pool_groups(p) == 16 && np_pool_pinned(p) == 0, "rome pool 64x16");
    if (p) { check_worker_layout(p, t, "rome"); np_pool_destroy(p); }

    o.use_smt = 1;
    p = np_pool_create(t, &o);
    CHECK(p && np_pool_size(p) == 128, "rome pool with SMT");
    if (p) {
        check_worker_layout(p, t, "rome-smt");
        const np_worker_t *w = np_pool_worker(p, 0), *w4 = np_pool_worker(p, 4);
        CHECK(w->cpu == 0 && w4->cpu == 64 && w4->rank == 4, "SMT siblings after primaries in a group");
        np_pool_destroy(p);
    }

    o.use_smt = 0; o.threads_per_group = 1;
    p = np_pool_create(t, &o);
    CHECK(p && np_pool_size(p) == 16 && np_pool_groups(p) == 16, "one worker per L3");
    if (p) np_pool_destroy(p);

    o.threads_per_group = 0; o.max_threads = 10;
    p = np_pool_create(t, &o);
    CHECK(p && np_pool_size(p) == 10 && np_pool_groups(p) == 3, "max_threads fills groups in order");
    if (p) { check_worker_layout(p, t, "rome-max10"); np_pool_destroy(p); }

    /* Pinning to CPUs that do not exist on this machine falls back to unpinned. */
    o.max_threads = 0; o.pin = 1; o.use_smt = 1;
    p = np_pool_create(t, &o);
    CHECK(p && np_pool_size(p) == 128, "pinned pool over foreign CPUs still starts");
    if (p) {
        int online = (int)sysconf(_SC_NPROCESSORS_ONLN);
        CHECK(np_pool_pinned(p) <= online, "at most the real CPUs got pinned (%d)", np_pool_pinned(p));
        np_pool_destroy(p);
    }
    np_topo_free(t);
}

typedef struct { np_pool_t *p; int runs, bad; } submit_arg_t;
static void *submitter(void *arg) {
    submit_arg_t *a = arg;
    for_ctx_t *c = calloc(1, sizeof *c);
    if (!c) { a->bad = 1; return NULL; }
    for (int r = 0; r < a->runs; r++) {
        alarm(WATCHDOG_S);                 /* process-wide; any submitter's progress re-arms it */
        int n = 1 + (int)((unsigned)(r * 2654435761u) % 3000u);
        for (int i = 0; i < n; i++) atomic_store_explicit(&c->hits[i], 0, memory_order_relaxed);
        np_pool_parallel_for(a->p, n, 0, for_body, c);
        for (int i = 0; i < n; i++) if (atomic_load_explicit(&c->hits[i], memory_order_relaxed) != 1) { a->bad = 1; break; }
        if (a->bad) break;
    }
    free(c);
    return NULL;
}

typedef struct { np_pool_t *p; _Atomic int nested_rc; _Atomic int inner_hits; } nest_ctx_t;
static void nest_inner(int idx, const np_worker_t *w, void *arg) { (void)idx; (void)w; atomic_fetch_add(&((nest_ctx_t *)arg)->inner_hits, 1); }
static void nest_noop(const np_worker_t *w, void *arg) { (void)w; (void)arg; }
static void nest_outer(const np_worker_t *w, void *arg) {
    nest_ctx_t *c = arg;
    if (np_pool_run(c->p, nest_noop, NULL) != -1) atomic_store(&c->nested_rc, 1);
    np_pool_parallel_for(c->p, 5, 0, nest_inner, c);     /* runs inline */
    (void)w;
}

static void stress_pool(np_pool_t *p, int runs, const char *name) {
    int nw = np_pool_size(p);
    bar_ctx_t *bc = calloc(1, sizeof *bc);
    for_ctx_t *fc = calloc(1, sizeof *fc);
    bc->nw = nw;
    int fail0 = failures;
    for (int r = 0; r < runs && failures == fail0; r++) {
        alarm(WATCHDOG_S);
        int kind = (int)rnd(4);
        if (kind == 0) {
            bc->phases = 1 + (int)rnd(4);
            for (int i = 0; i < nw; i++) { atomic_store(&bc->slot[i], 0); atomic_store(&bc->gslot[i], 0); atomic_store(&bc->ran[i], 0); }
            np_pool_run(p, bar_body, bc);
            CHECK(atomic_load(&bc->bad) == 0, "%s run %d: barrier released early (%d)", name, r, atomic_load(&bc->bad));
            for (int i = 0; i < nw; i++) CHECK(atomic_load(&bc->ran[i]) == 1, "%s: worker %d ran %d times", name, i, atomic_load(&bc->ran[i]));
        } else {
            static const int sizes[] = { 0, 1, 2, 3, 7, 64, 1000, 65536 };
            int n = kind == 1 ? sizes[rnd(8)] : 1 + (int)rnd(5000);
            int chunk = rnd(3) == 0 ? 1 + (int)rnd(300) : 0;
            check_for(p, fc, n, chunk);
        }
        if (rnd(200) == 0) usleep(2000);    /* idle gap: workers fall asleep on the futex */
    }
    CHECK(atomic_load(&fc->wrong_worker) == 0, "%s: bad worker pointer", name);
    free(bc); free(fc);
}

static void test_pool_live(int runs) {
    np_topo_t *t = np_topo_discover(NULL, NP_TOPO_RESPECT_AFFINITY);
    CHECK(t != NULL, "live topology");
    if (!t) return;
    np_topo_print(t, stdout);

    np_pool_opts_t o = NP_POOL_OPTS_DEFAULT;
    o.use_smt = 1;
    np_pool_t *p = np_pool_create(t, &o);
    CHECK(p != NULL, "live pool");
    if (!p) { np_topo_free(t); return; }
    printf("  live pool: %d workers, %d groups, %d pinned\n", np_pool_size(p), np_pool_groups(p), np_pool_pinned(p));
    check_worker_layout(p, t, "live");

    nest_ctx_t nc = { p, 0, 0 };
    CHECK(np_pool_run(p, nest_outer, &nc) == 0, "outer run");
    CHECK(atomic_load(&nc.nested_rc) == 0, "nested np_pool_run must return -1");
    CHECK(atomic_load(&nc.inner_hits) == 5 * np_pool_size(p), "nested parallel_for inline (%d)", atomic_load(&nc.inner_hits));

    stress_pool(p, runs, "live-spin");

    /* Several threads submitting to one pool at once: runs serialise, none is lost. */
    enum { NSUB = 3 };
    pthread_t th[NSUB];
    submit_arg_t sa[NSUB];
    for (int i = 0; i < NSUB; i++) { sa[i].p = p; sa[i].runs = runs / 4 + 1; sa[i].bad = 0; pthread_create(&th[i], NULL, submitter, &sa[i]); }
    for (int i = 0; i < NSUB; i++) { pthread_join(th[i], NULL); CHECK(!sa[i].bad, "concurrent submitter %d", i); }
    np_pool_destroy(p);

    /* No spinning at all: every wait goes through the futex. */
    o.spin = 0;
    p = np_pool_create(t, &o);
    if (p) { stress_pool(p, runs, "live-nospin"); np_pool_destroy(p); }

    /* Create / destroy churn, including destroy right after create. */
    for_ctx_t *fc = calloc(1, sizeof *fc);
    for (int i = 0; i < 100 && fc; i++) {
        alarm(WATCHDOG_S);
        o.spin = (int)rnd(2) ? 0 : 100;
        np_pool_t *q = np_pool_create(t, &o);
        CHECK(q != NULL, "churn create %d", i);
        if (!q) break;
        if (i & 1) check_for(q, fc, 1 + (int)rnd(100), 0);
        np_pool_destroy(q);
    }
    free(fc);
    np_topo_free(t);
}

/* Oversubscribed: 128 workers from the fixture on a few real CPUs, no spinning. */
static void test_pool_oversubscribed(int runs) {
    const layout_t L = { "rome_1s_nps1", 64, 2, 4, 64, 1, 1, 1 };
    char root[512];
    make_fixture(&L, root, sizeof root);
    np_topo_t *t = np_topo_discover(root, 0);
    if (!t) { CHECK(0, "fixture"); return; }
    np_pool_opts_t o = NP_POOL_OPTS_DEFAULT;
    o.pin = 0; o.use_smt = 1; o.spin = 0;
    np_pool_t *p = np_pool_create(t, &o);
    CHECK(p != NULL, "oversubscribed pool");
    if (p) { stress_pool(p, runs / 10 + 1, "oversub-128"); np_pool_destroy(p); }
    np_topo_free(t);
}

/* Pinned workers really run on their CPU. */
static void where_body(const np_worker_t *w, void *arg) {
    _Atomic int *bad = arg;
    if (w->pinned && sched_getcpu() != w->cpu) atomic_store(bad, 1);
}
static void test_pinning(void) {
    np_topo_t *t = np_topo_discover(NULL, NP_TOPO_RESPECT_AFFINITY);
    if (!t) return;
    np_pool_opts_t o = NP_POOL_OPTS_DEFAULT;
    o.use_smt = 1;
    np_pool_t *p = np_pool_create(t, &o);
    if (p) {
        _Atomic int bad = 0;
        for (int i = 0; i < 50; i++) np_pool_run(p, where_body, &bad);
        CHECK(atomic_load(&bad) == 0, "pinned worker ran on another CPU");
        CHECK(np_pool_pinned(p) == np_pool_size(p), "all live workers pinned (%d/%d)", np_pool_pinned(p), np_pool_size(p));
        np_pool_destroy(p);
    }
    np_topo_free(t);
}

/* ------------------------------------------------------------ memory tests */

static const char *st_name(int s) {
    static const char *n[] = { "none", "bound", "single-node", "unsupported" };
    return s >= 0 && s <= 3 ? n[s] : "?";
}

static void test_memory(void) {
    np_topo_t *live = np_topo_discover(NULL, 0);
    if (!live) { CHECK(0, "live topology"); return; }
    size_t sz = (size_t)4 << 20;
    int st = -1;
    unsigned char *a = np_mem_alloc_node(live, sz, live->nodes[0].id, 1, &st);
    CHECK(a != NULL, "alloc on node");
    if (a) {
        CHECK(((size_t)a & 4095) == 0, "page aligned");
        memset(a, 0x5a, sz);
        int nd = np_mem_page_node(a + sz / 2);
        printf("  alloc_node(live node %d): status %s, page node %d\n", live->nodes[0].id, st_name(st), nd);
        CHECK(live->nnodes > 1 || st == NP_MEM_SINGLE, "single-node status");
        CHECK(nd == -1 || nd == live->nodes[0].id || live->nnodes > 1, "page on the requested node");
        np_mem_free(a, sz);
    }
    unsigned char *b = np_mem_alloc_interleave(live, sz, &st);
    CHECK(b != NULL, "interleave alloc");
    if (b) { np_mem_touch(b, sz); np_mem_free(b, sz); }

    /* A two-node fixture topology drives the real mbind path on this machine:
     * node 0 exists everywhere, node 1 only on multi-node hosts. */
    const layout_t L = { "epyc_2s", 64, 2, 8, 32, 1, 1, 1 };
    char root[512];
    make_fixture(&L, root, sizeof root);
    np_topo_t *two = np_topo_discover(root, 0);
    if (two) {
        a = np_mem_alloc_node(two, sz, 0, 1, &st);
        CHECK(a && (st == NP_MEM_BOUND || st == NP_MEM_UNSUPPORTED), "mbind node 0: %s", st_name(st));
        printf("  mbind(node 0) on this kernel: %s\n", st_name(st));
        if (a) {
            memset(a, 1, sz);
            int nd = np_mem_page_node(a);
            CHECK(st != NP_MEM_BOUND || nd == 0 || nd == -1, "bound page on node 0 (got %d)", nd);
            np_mem_free(a, sz);
        }
        int st1;
        a = np_mem_alloc_node(two, sz, 1, 1, &st1);
        int expect1 = live->nnodes > 1 ? 1 : 0;
        CHECK(a && (expect1 || st1 == NP_MEM_UNSUPPORTED), "mbind to a missing node falls back: %s", st_name(st1));
        if (a) { memset(a, 2, sz); np_mem_free(a, sz); }
        a = np_mem_alloc_interleave(two, sz, &st1);
        CHECK(a != NULL, "interleave over fixture nodes: %s", st_name(st1));
        if (a) { memset(a, 3, sz); np_mem_free(a, sz); }
        a = np_mem_alloc_node(two, sz, NP_MAX_NODES + 5, 1, &st1);
        CHECK(a && st1 == NP_MEM_NONE, "out-of-range node: plain mapping");
        if (a) np_mem_free(a, sz);
        np_topo_free(two);
    }

    int rc = np_mem_set_thread_node(live->nodes[0].id, 0);
    int e = errno;
    CHECK(rc == 0 || e == ENOSYS || e == EPERM, "set_mempolicy preferred: rc %d errno %d", rc, e);
    rc = np_mem_set_thread_node(-1, 0);
    CHECK(rc == 0 || errno == ENOSYS || errno == EPERM, "set_mempolicy default");
    errno = 0;
    CHECK(np_mem_set_thread_node(NP_MAX_NODES, 1) == -1 && errno == EINVAL, "set_mempolicy range check");
    np_topo_free(live);
}

/* ------------------------------------------------------------ main */

static int rm_entry(const char *path, const struct stat *sb, int flag, struct FTW *ftw) {
    (void)sb; (void)flag; (void)ftw;
    return remove(path);
}
static void rm_tree(const char *path) {
    if (nftw(path, rm_entry, 16, FTW_DEPTH | FTW_PHYS) != 0) fprintf(stderr, "warning: could not remove %s\n", path);
}

int main(int argc, char **argv) {
    int runs = argc > 1 ? atoi(argv[1]) : 3000;
    if (runs < 1) runs = 1;
    signal(SIGALRM, on_alarm);
    setvbuf(stdout, NULL, _IOLBF, 0);

    snprintf(tmp_root, sizeof tmp_root, "/tmp/numa-pool-fixtures-XXXXXX");
    if (!mkdtemp(tmp_root)) { perror("mkdtemp"); return 1; }

    printf("parse lists\n");        alarm(WATCHDOG_S); test_parse_list();
    printf("sparse_2node fixture\n"); alarm(WATCHDOG_S); test_sparse_2node();
    printf("generated fixtures\n");  alarm(WATCHDOG_S); test_generated();
    printf("pool over fixtures\n");  alarm(WATCHDOG_S); test_pool_fixture();
    printf("live pool + stress (%d runs)\n", runs); alarm(WATCHDOG_S); test_pool_live(runs);
    printf("oversubscribed pool\n"); alarm(WATCHDOG_S); test_pool_oversubscribed(runs);
    printf("pinning\n");             alarm(WATCHDOG_S); test_pinning();
    printf("memory\n");              alarm(WATCHDOG_S); test_memory();

    rm_tree(tmp_root);
    if (failures) { printf("test_numa_pool: %d FAILED\n", failures); return 1; }
    printf("test_numa_pool: all passed\n");
    return 0;
}
