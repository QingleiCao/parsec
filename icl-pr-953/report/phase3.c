/*
 * phase3.c: py-parsec's benchmarks/c_overhead.c with hardware counters around three phases:
 * insert, execute (what is left when the insertion returns), and flush of the tiles.
 * With the default window (PARSEC_MCA_dtd_window_size=8000) the inserting thread runs most
 * tasks itself during the insertion; with a window larger than the task count, the three
 * phases are pure.
 *
 * phase3 <cores> <tasks> <c-1tile|c-3tiles|c-values>
 *
 * Counters of the calling thread (all the work, with cores = 1), Haswell-EP:
 *   instructions and cycles in user mode, cycles in the kernel,
 *   MEM_UOPS_RETIRED.LOCK_LOADS (0x21d0: atomic read-modify-write instructions),
 *   MEM_LOAD_UOPS_RETIRED.L1_MISS (0x08d1) and .L3_MISS (0x20d1), page faults.
 * One CSV line: mode,phase,tasks,ns,instr,cycles,kcycles,locks,l1miss,l3miss,faults,scale (per task).
 */
#include <errno.h>
#include <linux/perf_event.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include "parsec.h"
#include "parsec/data_dist/matrix/two_dim_rectangle_cyclic.h"
#include "parsec/interfaces/dtd/insert_function.h"

enum { INSTR, CYC, KCYC, LOCKS, L1M, L3M, FAULTS, NEV };
static int fd[NEV];

static int ev_open(uint32_t type, uint64_t config, int user, int kernel)
{
    struct perf_event_attr a;
    memset(&a, 0, sizeof a);
    a.size = sizeof a;
    a.type = type;
    a.config = config;
    a.exclude_user = !user;
    a.exclude_kernel = !kernel;
    a.exclude_hv = 1;
    a.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
    int f = (int)syscall(SYS_perf_event_open, &a, 0, -1, -1, 0);
    if( f < 0 ) { fprintf(stderr, "perf_event_open(%x): %s\n", (unsigned)config, strerror(errno)); exit(2); }
    return f;
}

typedef struct { double v[NEV]; double ns; double scale; } snap_t;

static void snap(snap_t *s)
{
    struct timespec ts;
    s->scale = 1.0;
    for( int i = 0; i < NEV; i++ ) {
        uint64_t r[3];
        if( sizeof r != read(fd[i], r, sizeof r) ) { perror("read"); exit(2); }
        double k = r[2] ? (double)r[1] / (double)r[2] : 0.0;
        s->v[i] = (double)r[0] * k;
        if( k > s->scale ) s->scale = k;
    }
    clock_gettime(CLOCK_MONOTONIC, &ts);
    s->ns = 1e9 * (double)ts.tv_sec + (double)ts.tv_nsec;
}

static void report(const char *mode, const char *phase, long n, const snap_t *a, const snap_t *b)
{
    printf("%s,%s,%ld,%.1f", mode, phase, n, (b->ns - a->ns) / n);
    for( int i = 0; i < NEV; i++ ) printf(",%.3f", (b->v[i] - a->v[i]) / n);
    printf(",%.3f\n", b->scale);
}

static parsec_hook_return_t noop(parsec_execution_stream_t *es, parsec_task_t *task)
{
    (void)es; (void)task;
    return PARSEC_HOOK_RETURN_DONE;
}

#define TILE(M, m, n) \
    parsec_dtd_tile_of(&(M).super.super, (M).super.super.data_key(&(M).super.super, (m), (n)))

static void matrix_init(parsec_matrix_block_cyclic_t *M, int side, const char *name)
{
    parsec_matrix_block_cyclic_init(M, PARSEC_MATRIX_DOUBLE, PARSEC_MATRIX_TILE, 0,
                                    1, 1, side, side, 0, 0, side, side, 1, 1, 1, 1, 0, 0);
    M->mat = parsec_data_allocate((size_t)M->super.nb_local_tiles * M->super.bsiz * sizeof(double));
    memset(M->mat, 0, (size_t)M->super.nb_local_tiles * M->super.bsiz * sizeof(double));
    parsec_data_collection_set_key(&M->super.super, (char *)name);
    parsec_dtd_data_collection_init(&M->super.super);
}

int main(int argc, char *argv[])
{
    int cores = (argc > 1) ? atoi(argv[1]) : 1;
    long ntasks = (argc > 2) ? atol(argv[2]) : 200000;
    const char *mode = (argc > 3) ? argv[3] : "c-1tile";
    int side = (int)ceil(sqrt((double)ntasks));
    int three = !strcmp(mode, "c-3tiles"), values = !strcmp(mode, "c-values");
    parsec_matrix_block_cyclic_t A, B, C;
    parsec_arena_datatype_t *adt;
    parsec_datatype_t dtt;
    int adt_id;
    snap_t s0, s1, s2, s3;

    parsec_context_t *ctx = parsec_init(cores, NULL, NULL);
    matrix_init(&A, side, "A");
    matrix_init(&B, side, "B");
    matrix_init(&C, side, "C");
    parsec_translate_matrix_type(PARSEC_MATRIX_DOUBLE, &dtt);
    adt = parsec_matrix_adt_new_rect(dtt, 1, 1, 1);
    parsec_dtd_attach_arena_datatype(ctx, adt, &adt_id);

    parsec_taskpool_t *tp = parsec_dtd_taskpool_new();
    parsec_context_add_taskpool(ctx, tp);
    parsec_context_start(ctx);

    parsec_task_class_t *tc;
    if( three ) {
        tc = parsec_dtd_create_task_class(tp, "c-3tiles",
                                          PASSED_BY_REF, PARSEC_INPUT | adt_id,
                                          PASSED_BY_REF, PARSEC_INPUT | adt_id,
                                          PASSED_BY_REF, PARSEC_INOUT | PARSEC_AFFINITY | adt_id,
                                          PARSEC_DTD_ARG_END);
    } else if( values ) {
        tc = parsec_dtd_create_task_class(tp, "c-values",
                                          PASSED_BY_REF, PARSEC_INOUT | PARSEC_AFFINITY | adt_id,
                                          sizeof(int), PARSEC_VALUE, sizeof(double), PARSEC_VALUE,
                                          PARSEC_DTD_ARG_END);
    } else {
        tc = parsec_dtd_create_task_class(tp, "c-1tile",
                                          PASSED_BY_REF, PARSEC_INOUT | PARSEC_AFFINITY | adt_id,
                                          PARSEC_DTD_ARG_END);
    }
    parsec_dtd_task_class_add_chore(tp, tc, PARSEC_DEV_CPU, noop);

    fd[INSTR]  = ev_open(PERF_TYPE_HARDWARE, PERF_COUNT_HW_INSTRUCTIONS, 1, 0);
    fd[CYC]    = ev_open(PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES, 1, 0);
    fd[KCYC]   = ev_open(PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES, 0, 1);
    fd[LOCKS]  = ev_open(PERF_TYPE_RAW, 0x21d0, 1, 0);
    fd[L1M]    = ev_open(PERF_TYPE_RAW, 0x08d1, 1, 0);
    fd[L3M]    = ev_open(PERF_TYPE_RAW, 0x20d1, 1, 0);
    fd[FAULTS] = ev_open(PERF_TYPE_SOFTWARE, PERF_COUNT_SW_PAGE_FAULTS, 1, 1);

    snap(&s0);
    for( long i = 0; i < ntasks; i++ ) {
        int m = (int)(i / side), n = (int)(i % side);
        int iv = (int)i;
        double dv = 0.5;
        if( three ) {
            parsec_dtd_insert_task_with_task_class(tp, tc, 0, PARSEC_DEV_ALL,
                PARSEC_INPUT, TILE(A, m, n),
                PARSEC_INPUT, TILE(B, m, n),
                PARSEC_INOUT | PARSEC_AFFINITY, TILE(C, m, n),
                PARSEC_DTD_ARG_END);
        } else if( values ) {
            parsec_dtd_insert_task_with_task_class(tp, tc, 0, PARSEC_DEV_ALL,
                PARSEC_INOUT | PARSEC_AFFINITY, TILE(A, m, n),
                PARSEC_VALUE, &iv, PARSEC_VALUE, &dv, PARSEC_DTD_ARG_END);
        } else {
            parsec_dtd_insert_task_with_task_class(tp, tc, 0, PARSEC_DEV_ALL,
                PARSEC_INOUT | PARSEC_AFFINITY, TILE(A, m, n),
                PARSEC_DTD_ARG_END);
        }
    }
    snap(&s1);
    parsec_taskpool_wait(tp);
    snap(&s2);
    parsec_dtd_data_flush_all(tp, &A.super.super);
    parsec_dtd_data_flush_all(tp, &B.super.super);
    parsec_dtd_data_flush_all(tp, &C.super.super);
    parsec_taskpool_wait(tp);
    snap(&s3);
    report(mode, "insert", ntasks, &s0, &s1);
    report(mode, "execute", ntasks, &s1, &s2);
    report(mode, "flush", ntasks, &s2, &s3);
    fflush(stdout);

    parsec_dtd_task_class_release(tp, tc);
    parsec_taskpool_free(tp);
    parsec_context_wait(ctx);
    parsec_dtd_free_arena_datatype(ctx, adt_id);
    parsec_dtd_data_collection_fini(&A.super.super);
    parsec_dtd_data_collection_fini(&B.super.super);
    parsec_dtd_data_collection_fini(&C.super.super);
    parsec_data_free(A.mat);
    parsec_data_free(B.mat);
    parsec_data_free(C.mat);
    parsec_tiled_matrix_destroy(&A.super);
    parsec_tiled_matrix_destroy(&B.super);
    parsec_tiled_matrix_destroy(&C.super);
    parsec_fini(&ctx);
    return 0;
}
