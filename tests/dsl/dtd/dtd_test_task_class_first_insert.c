/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

/*
 * A DTD task class that is described before its taskpool has a context gets
 * its task mempools at the first insertion. When that first insertion comes
 * from several threads at once (tasks that insert tasks), all but one of them
 * must wait until the mempools are complete: a thread that sees them half built
 * allocates its task from a per-thread pool that is not constructed yet.
 *
 * Each round takes a task class that has no mempools yet and runs one root
 * task per thread. The roots wait for each other, so that every thread is in
 * a root, then each inserts one task of the class, after a short delay of its
 * own that spreads the insertions over the time the mempools take to build.
 * The test repeats this over many classes and taskpools; it fails by crashing,
 * and checks that every inserted task ran.
 *
 * With --implicit the classes are not described at all: the roots insert with
 * parsec_dtd_insert_task(), which creates the class of a function at its first
 * insertion. The threads of a round must end up with one class between them:
 * the taskpool has room for PARSEC_DTD_NB_TASK_CLASSES of them, and a class per
 * thread uses it up. The test then also checks the number of classes of each
 * taskpool.
 *
 * With --fences the roots each have a tile, and read it, write it with
 * PARSEC_ATOMIC_WRITE and read it again. The runtime puts an empty task in front
 * of the writer and one behind it, of two classes of its own that it creates when
 * the first ones are needed: these too must exist once in a taskpool.
 *
 * With --flush a class is described, with its body, before its taskpool has a
 * context, then used, and the tiles are flushed. The runtime tells the flush tasks
 * by the id of their class, which must not go to the class of the application.
 */

#include "parsec.h"
#include "parsec/interfaces/dtd/insert_function_internal.h"
#include "parsec/sys/atomic.h"
#include "parsec/data_dist/matrix/two_dim_rectangle_cyclic.h"
#include "tests/tests_runtime.h"

#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* The first roots of a round wait this long for the last one, then go on
 * anyway: the round is then less likely to hit the window, never wrong. */
#define ROUND_GATHER_TIMEOUT_NS  2000000000LL
/* A taskpool stays well below the DTD insertion window (dtd_window_size), so
 * that the thread inserting the roots is never made to execute one before it
 * has inserted them all. */
#define MAX_TASKS_PER_TASKPOOL   3000

typedef struct round_s {
    parsec_task_class_t  *leaf_tc;   /* its first tasks are inserted by this round, */
    parsec_dtd_funcptr_t *leaf_body; /* or the first tasks of this function if NULL */
    int32_t              nb_roots;
    int32_t              max_delay;  /* upper bound of a root's delay, in spins */
    volatile int32_t     arrived;    /* roots that are running */
} round_t;

static volatile int32_t leaves_run = 0;
static volatile int32_t gather_timeouts = 0;

static int64_t
now_ns(void)
{
    struct timespec ts;

    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

/* One body per class of a taskpool: an implicit class is found by its body.
 * The bodies differ, so that no compiler makes one function of them. */
#define NB_LEAF_BODIES 16
static volatile int32_t leaves_run_by_body[NB_LEAF_BODIES];

#define LEAF_BODY(N)                                                        \
    static int                                                              \
    leaf_##N(parsec_execution_stream_t *es, parsec_task_t *this_task)       \
    {                                                                       \
        int value;                                                          \
                                                                            \
        parsec_dtd_unpack_args(this_task, &value);                          \
        (void)parsec_atomic_fetch_add_int32(&leaves_run_by_body[N], value); \
        (void)parsec_atomic_fetch_add_int32(&leaves_run, value);            \
                                                                            \
        (void)es;                                                           \
        return PARSEC_HOOK_RETURN_DONE;                                     \
    }
LEAF_BODY(0)  LEAF_BODY(1)  LEAF_BODY(2)  LEAF_BODY(3)
LEAF_BODY(4)  LEAF_BODY(5)  LEAF_BODY(6)  LEAF_BODY(7)
LEAF_BODY(8)  LEAF_BODY(9)  LEAF_BODY(10) LEAF_BODY(11)
LEAF_BODY(12) LEAF_BODY(13) LEAF_BODY(14) LEAF_BODY(15)

static parsec_dtd_funcptr_t *leaf_bodies[NB_LEAF_BODIES] = {
    leaf_0,  leaf_1,  leaf_2,  leaf_3,  leaf_4,  leaf_5,  leaf_6,  leaf_7,
    leaf_8,  leaf_9,  leaf_10, leaf_11, leaf_12, leaf_13, leaf_14, leaf_15
};

/* Returns once every thread is in a root, and after the delay of this one. The
 * roots of a round get different numbers. */
static int32_t
root_gather(round_t *round)
{
    int32_t me;
    uint32_t delay;
    int64_t start = 0;

    /* Every thread holds one root before any of them inserts */
    me = parsec_atomic_fetch_inc_int32(&round->arrived);
    for( uint32_t spins = 0; round->arrived < round->nb_roots; spins++ ) {
        if( spins < (1U << 14) ) {
            continue;
        }
        if( 0 == start ) {
            start = now_ns();
        } else if( (now_ns() - start) > ROUND_GATHER_TIMEOUT_NS ) {
            (void)parsec_atomic_fetch_inc_int32(&gather_timeouts);
            break;
        }
        sched_yield();
    }

    /* The roots are released together, while the mempools of the class are
     * complete only some time after the first of them asked for them. Each
     * root waits for a time of its own, so that some of them arrive while
     * the mempools are being built. */
    delay = ((uint32_t)me * 2654435761U) % (uint32_t)round->max_delay;
    for( volatile uint32_t spins = 0; spins < delay; spins++ ) {
        /* spin */
    }
    return me;
}

static int
root(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    round_t *round;
    int value = 1;

    parsec_dtd_unpack_args(this_task, &round);
    (void)root_gather(round);

    if( NULL != round->leaf_tc ) {
        parsec_dtd_insert_task_with_task_class(this_task->taskpool, round->leaf_tc, 0,
                                               PARSEC_DEV_CPU,
                                               PARSEC_DTD_EMPTY_FLAG, &value,
                                               PARSEC_DTD_ARG_END);
    } else {
        parsec_dtd_insert_task(this_task->taskpool, round->leaf_body, 0,
                               PARSEC_DEV_CPU, "leaf",
                               sizeof(int), &value, PARSEC_VALUE,
                               PARSEC_DTD_ARG_END);
    }

    (void)es;
    return PARSEC_HOOK_RETURN_DONE;
}

static int TILE_FULL;                       /* the arena datatype of the tiles of --fences */
static parsec_dtd_tile_t **fence_tiles;     /* the tile of each root */
static volatile int32_t fence_errors = 0;

static int
fence_read(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    int *data, expected;

    parsec_dtd_unpack_args(this_task, &data, &expected);
    if( expected != *data ) {
        parsec_warning("Read %d instead of %d around a PARSEC_ATOMIC_WRITE task\n", *data, expected);
        (void)parsec_atomic_fetch_inc_int32(&fence_errors);
    }
    (void)parsec_atomic_fetch_inc_int32(&leaves_run);
    (void)es;
    return PARSEC_HOOK_RETURN_DONE;
}

static int
fence_write(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    int *data;

    parsec_dtd_unpack_args(this_task, &data);
    (*data)++;
    (void)parsec_atomic_fetch_inc_int32(&leaves_run);
    (void)es;
    return PARSEC_HOOK_RETURN_DONE;
}

static int
root_fences(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    parsec_taskpool_t *dtd_tp = this_task->taskpool;
    parsec_dtd_tile_t *tile;
    round_t *round;
    int before, after;

    parsec_dtd_unpack_args(this_task, &round, &before);
    after = before + 1;
    tile = fence_tiles[root_gather(round)];

    parsec_dtd_insert_task(dtd_tp, fence_read, 0, PARSEC_DEV_CPU, "read",
                           PASSED_BY_REF, tile, PARSEC_INPUT | TILE_FULL,
                           sizeof(int), &before, PARSEC_VALUE,
                           PARSEC_DTD_ARG_END);
    parsec_dtd_insert_task(dtd_tp, fence_write, 0, PARSEC_DEV_CPU, "write",
                           PASSED_BY_REF, tile, PARSEC_ATOMIC_WRITE | TILE_FULL,
                           PARSEC_DTD_ARG_END);
    parsec_dtd_insert_task(dtd_tp, fence_read, 0, PARSEC_DEV_CPU, "read",
                           PASSED_BY_REF, tile, PARSEC_INPUT | TILE_FULL,
                           sizeof(int), &after, PARSEC_VALUE,
                           PARSEC_DTD_ARG_END);
    (void)es;
    return PARSEC_HOOK_RETURN_DONE;
}

/* One round per taskpool, as each has the classes of the fences once */
static int
run_fences(parsec_context_t *parsec, int threads, int taskpools, int rank)
{
    /* The flush class, the class of the roots, the reader, the writer, the two fences, and
     * the placeholder of the runtime for what a tile went through before its first reader */
    const uint32_t expected_classes = 7;
    parsec_matrix_block_cyclic_t descA;
    parsec_data_collection_t *A = &descA.super.super;
    parsec_arena_datatype_t *adt;
    int rc, ret = 0;

    parsec_matrix_block_cyclic_init(&descA, PARSEC_MATRIX_INTEGER, PARSEC_MATRIX_TILE, 0,
                                    1, 1, 1, threads, 0, 0, 1, threads, 1, 1, 1, 1, 0, 0);
    descA.mat = parsec_data_allocate(threads * sizeof(int));
    memset(descA.mat, 0, threads * sizeof(int));
    parsec_data_collection_set_key(A, "A");
    parsec_dtd_data_collection_init(A);
    adt = parsec_matrix_adt_new_rect(parsec_datatype_int32_t, 1, 1, 1);
    parsec_dtd_attach_arena_datatype(parsec, adt, &TILE_FULL);
    fence_tiles = (parsec_dtd_tile_t **)malloc(threads * sizeof(parsec_dtd_tile_t *));

    for( int t = 0; t < taskpools; t++ ) {
        parsec_taskpool_t *dtd_tp = parsec_dtd_taskpool_new();
        parsec_task_class_t *root_tc;
        round_t round = { .nb_roots = threads, .max_delay = 1 + (t % 4) * 32, .arrived = 0 };
        round_t *round_ptr = &round;

        rc = parsec_context_add_taskpool(parsec, dtd_tp);
        PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");
        root_tc = parsec_dtd_create_task_class(dtd_tp, "root",
                                               sizeof(round_t *), PARSEC_VALUE,
                                               sizeof(int), PARSEC_VALUE,
                                               PARSEC_DTD_ARG_END);
        rc = parsec_dtd_task_class_add_chore(dtd_tp, root_tc, PARSEC_DEV_CPU, root_fences);
        PARSEC_CHECK_ERROR(rc, "parsec_dtd_task_class_add_chore");

        /* The handles of the tiles exist before the threads use them */
        for( int k = 0; k < threads; k++ ) {
            fence_tiles[k] = PARSEC_DTD_TILE_OF_KEY(A, k);
        }
        for( int k = 0; k < threads; k++ ) {
            parsec_dtd_insert_task_with_task_class(dtd_tp, root_tc, 0, PARSEC_DEV_CPU,
                                                   PARSEC_DTD_EMPTY_FLAG, &round_ptr,
                                                   PARSEC_DTD_EMPTY_FLAG, &t,
                                                   PARSEC_DTD_ARG_END);
        }
        /* Only this thread may flush, once the roots have inserted everything */
        rc = parsec_taskpool_wait(dtd_tp);
        PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait");
        parsec_dtd_data_flush_all(dtd_tp, A);
        rc = parsec_taskpool_wait(dtd_tp);
        PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait");

        if( expected_classes != dtd_tp->nb_task_classes ) {
            parsec_warning("Taskpool %d has %u task classes, %u were expected\n",
                           t, dtd_tp->nb_task_classes, expected_classes);
            ret = 1;
        }
        parsec_dtd_task_class_release(dtd_tp, root_tc);
        parsec_taskpool_free(dtd_tp);
    }
    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");

    if( (3 * threads * taskpools) != leaves_run ) {
        parsec_warning("%d tasks ran, %d were inserted\n", (int)leaves_run, 3 * threads * taskpools);
        ret = 1;
    }
    if( 0 != fence_errors ) {
        ret = 1;
    }
    if( 0 == rank ) {
        printf("%d threads, %d taskpools: the first PARSEC_ATOMIC_WRITE fences of %d threads at once, "
               "%d rounds started before every thread was in a root\n",
               threads, taskpools, threads, (int)gather_timeouts);
    }

    free(fence_tiles);
    parsec_dtd_free_arena_datatype(parsec, TILE_FULL);
    parsec_dtd_data_collection_fini(A);
    parsec_data_free(descA.mat);
    parsec_tiled_matrix_destroy((parsec_tiled_matrix_t *)&descA);
    return ret;
}

static int
flush_write(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    int *data;

    parsec_dtd_unpack_args(this_task, &data);
    (*data)++;
    (void)es;
    return PARSEC_HOOK_RETURN_DONE;
}

/* A class that gets its body before its taskpool has a context, then a flush */
static int
run_flush(parsec_context_t *parsec, int threads, int taskpools)
{
    parsec_matrix_block_cyclic_t descA;
    parsec_data_collection_t *A = &descA.super.super;
    parsec_arena_datatype_t *adt;
    int rc, ret = 0;

    parsec_matrix_block_cyclic_init(&descA, PARSEC_MATRIX_INTEGER, PARSEC_MATRIX_TILE, 0,
                                    1, 1, 1, threads, 0, 0, 1, threads, 1, 1, 1, 1, 0, 0);
    descA.mat = parsec_data_allocate(threads * sizeof(int));
    memset(descA.mat, 0, threads * sizeof(int));
    parsec_data_collection_set_key(A, "A");
    parsec_dtd_data_collection_init(A);
    adt = parsec_matrix_adt_new_rect(parsec_datatype_int32_t, 1, 1, 1);
    parsec_dtd_attach_arena_datatype(parsec, adt, &TILE_FULL);

    for( int t = 0; t < taskpools; t++ ) {
        parsec_taskpool_t *dtd_tp = parsec_dtd_taskpool_new();
        parsec_task_class_t *write_tc;

        write_tc = parsec_dtd_create_task_class(dtd_tp, "write",
                                                PASSED_BY_REF, PARSEC_INOUT | TILE_FULL,
                                                PARSEC_DTD_ARG_END);
        rc = parsec_dtd_task_class_add_chore(dtd_tp, write_tc, PARSEC_DEV_CPU, flush_write);
        PARSEC_CHECK_ERROR(rc, "parsec_dtd_task_class_add_chore");
        rc = parsec_context_add_taskpool(parsec, dtd_tp);
        PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");

        for( int k = 0; k < threads; k++ ) {
            parsec_dtd_insert_task_with_task_class(dtd_tp, write_tc, 0, PARSEC_DEV_CPU,
                                                   PARSEC_DTD_EMPTY_FLAG, PARSEC_DTD_TILE_OF_KEY(A, k),
                                                   PARSEC_DTD_ARG_END);
        }
        parsec_dtd_data_flush_all(dtd_tp, A);
        rc = parsec_taskpool_wait(dtd_tp);
        PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait");

        for( int k = 0; k < threads; k++ ) {
            if( (t + 1) != ((int *)descA.mat)[k] ) {
                parsec_warning("Taskpool %d: tile %d is %d after the flush, %d was expected\n",
                               t, k, ((int *)descA.mat)[k], t + 1);
                ret = 1;
            }
        }
        parsec_dtd_task_class_release(dtd_tp, write_tc);
        parsec_taskpool_free(dtd_tp);
    }
    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");

    parsec_dtd_free_arena_datatype(parsec, TILE_FULL);
    parsec_dtd_data_collection_fini(A);
    parsec_data_free(descA.mat);
    parsec_tiled_matrix_destroy((parsec_tiled_matrix_t *)&descA);
    return ret;
}

/* Take "flag" and "flag value" out of the command line, which PaRSEC parses next */
static int
consume_flag(int *argc, char **argv, const char *flag)
{
    for( int i = 1; i < *argc; i++ ) {
        if( 0 != strcmp(argv[i], flag) ) continue;
        for( int j = i; j < *argc; j++ ) argv[j] = argv[j+1];
        (*argc)--;
        return 1;
    }
    return 0;
}

static int
consume_value(int *argc, char **argv, const char *flag, int default_value)
{
    for( int i = 1; i < *argc - 1; i++ ) {
        if( 0 != strcmp(argv[i], flag) ) continue;
        int value = atoi(argv[i+1]);
        for( int j = i; j < *argc - 1; j++ ) argv[j] = argv[j+2];
        (*argc) -= 2;
        return value;
    }
    return default_value;
}

int
main(int argc, char **argv)
{
    parsec_context_t *parsec;
    parsec_taskpool_t *dtd_tp;
    parsec_task_class_t *root_tc, **leaf_tc;
    round_t round;
    int rc, ret = 0, rank = 0;
    /* A fixed number of threads rather than one per core, so that the rounds
     * hit the window on a small machine too, where the threads share the
     * cores. */
    int threads = consume_value(&argc, argv, "--threads", 8);
    int taskpools = consume_value(&argc, argv, "--taskpools", 20);
    int classes = consume_value(&argc, argv, "--classes", NB_LEAF_BODIES);
    int implicit = consume_flag(&argc, argv, "--implicit");
    int fences = consume_flag(&argc, argv, "--fences");
    int flush = consume_flag(&argc, argv, "--flush");
    int expected = 0;
    /* The time the mempools take to build depends on the machine and on the
     * number of threads: sweep the delay over three orders of magnitude. */
    static const int32_t delays[] = { 1, 8, 32, 128, 512, 2048, 8192 };
    const int nb_delays = (int)(sizeof(delays) / sizeof(delays[0]));

    rc = parsec_tests_context_init(threads, PARSEC_TEST_THREAD_SERIALIZED,
                                   &argc, &argv, &parsec, &rank, NULL);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");

    rc = parsec_context_query(parsec, PARSEC_CONTEXT_QUERY_CORES);
    PARSEC_CHECK_ERROR(rc, "parsec_context_query");
    threads = rc;

    if( fences || flush ) {
        rc = parsec_context_start(parsec);
        PARSEC_CHECK_ERROR(rc, "parsec_context_start");
        ret = fences ? run_fences(parsec, threads, 10 * taskpools, rank)
                     : run_flush(parsec, threads, taskpools);
        rc = parsec_tests_context_fini(&parsec);
        PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
        return ret;
    }

    /* The flush class and the class of the roots take two of the slots */
    if( classes > PARSEC_DTD_NB_TASK_CLASSES - 2 ) {
        classes = PARSEC_DTD_NB_TASK_CLASSES - 2;
    }
    if( classes > NB_LEAF_BODIES ) {
        classes = NB_LEAF_BODIES;
    }
    if( classes > MAX_TASKS_PER_TASKPOOL / (2 * threads) ) {
        classes = MAX_TASKS_PER_TASKPOOL / (2 * threads);
    }
    if( classes < 1 ) {
        classes = 1;
    }
    leaf_tc = (parsec_task_class_t **)malloc(classes * sizeof(parsec_task_class_t *));

    rc = parsec_context_start(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_start");

    for( int t = 0; t < taskpools; t++ ) {
        dtd_tp = parsec_dtd_taskpool_new();

        /* Before the taskpool has a context: these classes have no mempools
         * until their first task is inserted. */
        for( int c = 0; c < classes; c++ ) {
            if( implicit ) {
                leaf_tc[c] = NULL;
                continue;
            }
            leaf_tc[c] = parsec_dtd_create_task_class(dtd_tp, "leaf",
                                                      sizeof(int), PARSEC_VALUE,
                                                      PARSEC_DTD_ARG_END);
            rc = parsec_dtd_task_class_add_chore(dtd_tp, leaf_tc[c], PARSEC_DEV_CPU,
                                                 leaf_bodies[c]);
            PARSEC_CHECK_ERROR(rc, "parsec_dtd_task_class_add_chore");
        }

        rc = parsec_context_add_taskpool(parsec, dtd_tp);
        PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");

        /* With a context: the mempools of the roots are built here */
        root_tc = parsec_dtd_create_task_class(dtd_tp, "root",
                                               sizeof(round_t *), PARSEC_VALUE,
                                               PARSEC_DTD_ARG_END);
        rc = parsec_dtd_task_class_add_chore(dtd_tp, root_tc, PARSEC_DEV_CPU, root);
        PARSEC_CHECK_ERROR(rc, "parsec_dtd_task_class_add_chore");

        for( int c = 0; c < classes; c++ ) {
            round_t *round_ptr = &round;

            round.leaf_tc = leaf_tc[c];
            round.leaf_body = leaf_bodies[c];
            round.nb_roots = threads;
            round.max_delay = delays[(t * classes + c) % nb_delays];
            round.arrived = 0;

            for( int r = 0; r < threads; r++ ) {
                parsec_dtd_insert_task_with_task_class(dtd_tp, root_tc, 0,
                                                       PARSEC_DEV_CPU,
                                                       PARSEC_DTD_EMPTY_FLAG, &round_ptr,
                                                       PARSEC_DTD_ARG_END);
            }
            expected += threads;

            rc = parsec_taskpool_wait(dtd_tp);
            PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait");
        }

        /* The flush class, the class of the roots, and one per round */
        if( (uint32_t)(classes + 2) != dtd_tp->nb_task_classes ) {
            parsec_warning("Taskpool %d has %u task classes, %d were expected\n",
                           t, dtd_tp->nb_task_classes, classes + 2);
            ret = 1;
        }

        parsec_dtd_task_class_release(dtd_tp, root_tc);
        for( int c = 0; c < classes; c++ ) {
            if( NULL != leaf_tc[c] ) {
                parsec_dtd_task_class_release(dtd_tp, leaf_tc[c]);
            }
        }
        parsec_taskpool_free(dtd_tp);
    }

    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");

    if( expected != leaves_run ) {
        parsec_warning("%d tasks ran, %d were inserted\n", (int)leaves_run, expected);
        ret = 1;
    }
    for( int c = 0; c < classes; c++ ) {
        if( taskpools * threads != leaves_run_by_body[c] ) {
            parsec_warning("%d tasks ran body %d, %d were inserted\n",
                           (int)leaves_run_by_body[c], c, taskpools * threads);
            ret = 1;
        }
    }
    if( 0 == rank ) {
        printf("%d threads, %d taskpools of %d %s classes: %d first insertions, "
               "%d rounds started before every thread was in a root\n",
               threads, taskpools, classes, implicit ? "implicit" : "described",
               expected, (int)gather_timeouts);
    }

    free(leaf_tc);
    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");

    return ret;
}
