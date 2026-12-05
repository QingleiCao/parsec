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
 */

#include "parsec.h"
#include "parsec/interfaces/dtd/insert_function_internal.h"
#include "parsec/sys/atomic.h"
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
    parsec_task_class_t *leaf_tc;    /* its first tasks are inserted by this round */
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

static int
leaf(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    int value;

    parsec_dtd_unpack_args(this_task, &value);
    (void)parsec_atomic_fetch_add_int32(&leaves_run, value);

    (void)es;
    return PARSEC_HOOK_RETURN_DONE;
}

static int
root(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    round_t *round;
    int value = 1;
    int32_t me;
    uint32_t delay;
    int64_t start = 0;

    parsec_dtd_unpack_args(this_task, &round);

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

    parsec_dtd_insert_task_with_task_class(this_task->taskpool, round->leaf_tc, 0,
                                           PARSEC_DEV_CPU,
                                           PARSEC_DTD_EMPTY_FLAG, &value,
                                           PARSEC_DTD_ARG_END);

    (void)es;
    return PARSEC_HOOK_RETURN_DONE;
}

/* Takes "flag value" out of the command line, which PaRSEC parses next */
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
    int classes = consume_value(&argc, argv, "--classes", 16);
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

    /* The flush class and the class of the roots take two of the slots */
    if( classes > PARSEC_DTD_NB_TASK_CLASSES - 2 ) {
        classes = PARSEC_DTD_NB_TASK_CLASSES - 2;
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
            leaf_tc[c] = parsec_dtd_create_task_class(dtd_tp, "leaf",
                                                      sizeof(int), PARSEC_VALUE,
                                                      PARSEC_DTD_ARG_END);
            rc = parsec_dtd_task_class_add_chore(dtd_tp, leaf_tc[c], PARSEC_DEV_CPU, leaf);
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

        parsec_dtd_task_class_release(dtd_tp, root_tc);
        for( int c = 0; c < classes; c++ ) {
            parsec_dtd_task_class_release(dtd_tp, leaf_tc[c]);
        }
        parsec_taskpool_free(dtd_tp);
    }

    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");

    if( expected != leaves_run ) {
        parsec_warning("%d tasks ran, %d were inserted\n", (int)leaves_run, expected);
        ret = 1;
    }
    if( 0 == rank ) {
        printf("%d threads, %d taskpools of %d classes: %d first insertions, "
               "%d rounds started before every thread was in a root\n",
               threads, taskpools, classes, expected, (int)gather_timeouts);
    }

    free(leaf_tc);
    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");

    return ret;
}
