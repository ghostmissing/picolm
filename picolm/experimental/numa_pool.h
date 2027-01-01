/* numa_pool.h -- standalone NUMA / L3-domain topology, pinned worker pool and
 * node-local allocation helpers (experimental, Linux only).
 *
 * Nothing in the main build uses this yet. It is a self-contained module with its
 * own test (tests/test_numa_pool.c, `make test-numa-pool`) and benchmark
 * (experimental/bench_numa_moe.c), meant to be measured on its own before any of it
 * goes near the matmul paths.
 *
 * Three parts:
 *
 *  1. Topology (np_topo_*). Read from a sysfs root, "/sys/devices/system" by default,
 *     so that tests can point it at a synthetic tree. Reads node/online,
 *     node/nodeN/cpulist, cpu/online, cpu/cpuN/topology/thread_siblings_list and the
 *     cache/indexK whose `level` is 3 (K is searched, not assumed). CPUs that share
 *     an L3 form one "L3 group". On AMD Zen 2 (Rome) that is a CCX of 4 cores, so an
 *     8-CCD Rome part shows 16 groups; on Zen 3 and later an L3 group is a whole CCD.
 *     sysfs does not say which CCXs share a die, so the grouping here is by L3, which
 *     is what matters for cache locality. Missing files degrade gracefully: no node
 *     directory means one node, no L3 info means one group per node, no sibling list
 *     means no SMT.
 *
 *  2. Pool (np_pool_*). One pinned worker thread per chosen CPU, ordered group by
 *     group. Work is submitted SPMD style (np_pool_run: every worker calls the
 *     function once) or as a dynamic parallel-for. Inside a run, workers can meet at
 *     a pool-wide or an L3-group barrier. Waiting spins briefly, then sleeps on a
 *     futex, so an oversubscribed pool (more workers than CPUs) still makes progress.
 *
 *  3. Memory (np_mem_*). Page-aligned anonymous mappings bound to a node with raw
 *     mbind(2) / set_mempolicy(2) / get_mempolicy(2) syscalls (no libnuma). On a
 *     single-node machine, or where the calls fail with ENOSYS / EPERM (seccomp,
 *     containers), the helpers still return memory and report that no policy was
 *     applied.
 *
 * Thread safety: a topology is read-only after discovery. A pool accepts one run at
 * a time; concurrent np_pool_run() callers are serialised. Calling np_pool_run()
 * from inside a task of the same pool returns -1 (it would deadlock);
 * np_pool_parallel_for() called from inside a task runs inline instead. */
#ifndef NUMA_POOL_H
#define NUMA_POOL_H

#include <stddef.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NP_MAX_CPUS   1024   /* logical CPU ids 0..NP_MAX_CPUS-1 */
#define NP_MAX_NODES  256    /* NUMA node ids 0..NP_MAX_NODES-1 */

#define NP_DEFAULT_SYSFS "/sys/devices/system"

/* ---------------------------------------------------------------- topology */

typedef struct {
    int id;        /* logical CPU number */
    int node;      /* NUMA node id (sysfs number, may be sparse) */
    int node_idx;  /* dense index into np_topo_t.nodes[] */
    int group;     /* dense L3 group index into np_topo_t.groups[] */
    int core;      /* first CPU of its thread_siblings_list (physical core id) */
    int primary;   /* 1 if this CPU is the first SMT thread of its core */
} np_cpu_t;

typedef struct {
    int node;      /* NUMA node id of every CPU in the group */
    int first;     /* index of the group's first CPU in np_topo_t.cpus[] */
    int ncpus;     /* logical CPUs in the group */
    int ncores;    /* physical cores in the group */
} np_group_t;

typedef struct {
    int id;        /* sysfs node number */
    int ncpus;
    int ngroups;
} np_node_t;

typedef struct {
    int ncpus, ngroups, nnodes;
    int smt;                 /* max threads per core seen */
    int have_l3;             /* 0: groups fell back to one per node */
    int have_nodes;          /* 0: no node/ directory, everything is node 0 */
    np_cpu_t  cpus[NP_MAX_CPUS];     /* sorted by (node, group, core, id) */
    np_group_t groups[NP_MAX_CPUS];
    np_node_t nodes[NP_MAX_NODES];
    char root[256];
} np_topo_t;

enum {
    NP_TOPO_RESPECT_AFFINITY = 1  /* drop CPUs outside this process's affinity mask */
};

/* Discover the topology under `sysfs_root` (NULL: NP_DEFAULT_SYSFS). Returns a heap
 * object (free with np_topo_free) or NULL with errno set (ENOENT: no CPUs found). */
np_topo_t *np_topo_discover(const char *sysfs_root, int flags);
void np_topo_free(np_topo_t *t);
/* Print a compact human-readable summary. */
void np_topo_print(const np_topo_t *t, FILE *f);

/* Parse a sysfs CPU/node list ("0-3,8,10-11\n") into a bitmap of `nbits` bits.
 * Returns the number of bits set, or -1 on a malformed list. Ids >= nbits are
 * ignored (counted out). Exposed for tests. */
int np_parse_list(const char *s, unsigned char *bits, int nbits);

/* ---------------------------------------------------------------- pool */

typedef struct np_pool np_pool_t;

typedef struct {
    int index;      /* 0 .. nworkers-1, group-major */
    int nworkers;
    int group;      /* dense pool group index, 0 .. ngroups-1 (groups with no worker are skipped) */
    int ngroups;
    int rank;       /* index within the group */
    int group_size;
    int topo_group; /* np_topo_t.groups[] index */
    int node;       /* NUMA node id */
    int cpu;        /* CPU the worker was assigned */
    int pinned;     /* 1 if the affinity call succeeded */
    np_pool_t *pool;
} np_worker_t;

typedef struct {
    int threads_per_group; /* 0: every eligible CPU of each group */
    int use_smt;           /* 0: only the first SMT thread of each core */
    int max_threads;       /* 0: no cap; else stop after this many workers (groups filled in order) */
    int pin;               /* 1: pin each worker to its CPU */
    int spin;              /* spin iterations before sleeping; <0: default */
} np_pool_opts_t;

#define NP_POOL_OPTS_DEFAULT { 0, 0, 0, 1, -1 }

typedef void (*np_run_fn)(const np_worker_t *w, void *ctx);
typedef void (*np_for_fn)(int idx, const np_worker_t *w, void *ctx);

/* Create a pool over `t` (which must outlive the pool). NULL on failure. */
np_pool_t *np_pool_create(const np_topo_t *t, const np_pool_opts_t *opts);
void np_pool_destroy(np_pool_t *p);

int np_pool_size(const np_pool_t *p);
int np_pool_groups(const np_pool_t *p);
int np_pool_pinned(const np_pool_t *p);             /* workers whose pin succeeded */
const np_worker_t *np_pool_worker(const np_pool_t *p, int i);
int np_pool_group_first(const np_pool_t *p, int g);  /* first worker index of group g */

/* Every worker calls fn(w, ctx) once; returns when all have returned.
 * 0 on success, -1 if called from inside a task of this pool. */
int np_pool_run(np_pool_t *p, np_run_fn fn, void *ctx);

/* fn(idx, w, ctx) for idx in [0, n), handed out dynamically in chunks of `chunk`
 * (<=0: automatic). From inside a task of the same pool it runs inline on the
 * calling worker. */
void np_pool_parallel_for(np_pool_t *p, int n, int chunk, np_for_fn fn, void *ctx);

/* Barriers, callable only from inside np_pool_run tasks. Every worker of the pool
 * (or of the caller's group) must reach the barrier. */
void np_pool_barrier(const np_worker_t *w);
void np_pool_group_barrier(const np_worker_t *w);

/* ---------------------------------------------------------------- memory */

enum {
    NP_MEM_NONE = 0,       /* plain mapping, no policy applied */
    NP_MEM_BOUND = 1,      /* mbind succeeded */
    NP_MEM_SINGLE = 2,     /* single-node system: no policy needed */
    NP_MEM_UNSUPPORTED = 3 /* mbind returned ENOSYS / EPERM / EINVAL; plain mapping */
};

/* Allocate `size` bytes (rounded up to pages) whose pages are bound to `node`
 * (MPOL_BIND, or MPOL_PREFERRED when `strict` is 0). `*status` (may be NULL)
 * receives NP_MEM_*. Pages are not touched; the first writer faults them in on the
 * bound node. NULL on mmap failure. Free with np_mem_free. */
void *np_mem_alloc_node(const np_topo_t *t, size_t size, int node, int strict, int *status);
/* Same, pages interleaved across every node of the topology. */
void *np_mem_alloc_interleave(const np_topo_t *t, size_t size, int *status);
void np_mem_free(void *p, size_t size);

/* Node currently backing the page at `addr`, or -1 when the kernel does not tell
 * (ENOSYS / EPERM). Write to the page first: an untouched anonymous page reads as
 * the shared zero page, whose node says nothing about the mapping. */
int np_mem_page_node(const void *addr);

/* Set the calling thread's default policy: prefer / bind to `node`, or node < 0
 * to go back to MPOL_DEFAULT. 0 on success, -1 with errno. */
int np_mem_set_thread_node(int node, int strict);

/* Fault in [p, p+size) by writing one byte per page from the calling thread. */
void np_mem_touch(void *p, size_t size);

#ifdef __cplusplus
}
#endif
#endif /* NUMA_POOL_H */
