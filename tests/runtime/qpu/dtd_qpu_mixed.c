/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

/**
 * A DTD task class with a CPU chore and a QPU chore, each with its own body.
 *
 * For each k, three tasks are inserted:
 *
 *   prep    writes a circuit and its parameters into two new tiles
 *   mixed   the class with two chores: the QPU body submits the job, the
 *           CPU body writes a mark of its own into the result
 *   check   reads the result: a result of the QPU when the QPU body ran,
 *           the mark when the CPU body ran
 *
 * Each body counts itself, and checks that the device the task was given is
 * of its own type. The run says which body it expects every task to run:
 * with a QPU in the context the runtime prefers the QPU chore to the CPU
 * one (device_qpu.h); without one, the CPU chore runs. The chores are added
 * in the order the run says, since the class once kept one body for all the
 * chores on the host and the last one added ran whatever was selected.
 *
 * Options, before "--":
 *   -n NT     tasks (default 8)
 *   -c        add the CPU chore first (default: the QPU chore first)
 *   -x WHICH  the body every task has to run: qpu or cpu (default qpu)
 *   -t        another run instead: with a QPU in the context, take the QPU
 *             chore away with parsec_taskpool_trim_chores(). The CPU chore
 *             moves to its place, and has to keep its own body
 *   -v        verbose
 */

#include "qpu_test_common.h"
#include "parsec/parsec_internal.h"
#include "parsec/execution_stream.h"
#include "parsec/interfaces/dtd/insert_function_internal.h"
#include "parsec/sys/atomic.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CPU_MARK 0xc5

static int verbose = 0;
static int shots = 100;
static int32_t nb_errors = 0;
static int32_t nb_checked = 0;
static int32_t ran_cpu = 0, ran_qpu = 0;

static int prep_body(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    void *circuit, *params;
    int k;

    (void)es;
    parsec_dtd_unpack_args(this_task, &circuit, &params, &k);
    qpu_test_make_circuit(circuit, k, 0, 0);
    qpu_test_make_params(params, k, 0);
    return PARSEC_HOOK_RETURN_DONE;
}

static int cpu_body(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    void *circuit, *params, *result;

    (void)es;
    parsec_dtd_unpack_args(this_task, &circuit, &params, &result);
    if( !(PARSEC_DEV_CPU & this_task->selected_device->type) ) {
        fprintf(stderr, "the CPU body runs a task given the device %s\n", this_task->selected_device->name);
        (void)parsec_atomic_fetch_inc_int32(&nb_errors);
    }
    memset(result, CPU_MARK, QPU_TEST_BLOCK);
    (void)parsec_atomic_fetch_inc_int32(&ran_cpu);
    return PARSEC_HOOK_RETURN_DONE;
}

static int qpu_body(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    void *circuit, *params, *result;

    parsec_dtd_unpack_args(this_task, &circuit, &params, &result);
    if( !(PARSEC_DEV_QPU & this_task->selected_device->type) ) {
        fprintf(stderr, "the QPU body runs a task given the device %s\n", this_task->selected_device->name);
        (void)parsec_atomic_fetch_inc_int32(&nb_errors);
    }
    (void)parsec_atomic_fetch_inc_int32(&ran_qpu);
    memset(result, 0xff, QPU_TEST_BLOCK);
    return parsec_qpu_submit_dtd(es, this_task, 0, 1, 2, shots,
                                 qpu_test_key(qpu_test_params_a((const double*)params), 0));
}

static int expect_qpu = 1;

static int check_body(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    unsigned char circuit[QPU_TEST_BLOCK], params[QPU_TEST_BLOCK];
    const unsigned char *result;
    int k, errors = 0;

    (void)es;
    parsec_dtd_unpack_args(this_task, &result, &k);
    if( expect_qpu ) {
        qpu_test_make_circuit(circuit, k, 0, 0);
        qpu_test_make_params(params, k, 0);
        errors = qpu_test_check_result(result, circuit, params, shots, qpu_test_key(k, 0), "check", k, 0);
    } else {
        for( int i = 0; i < QPU_TEST_BLOCK; i++ ) {
            if( CPU_MARK != result[i] ) {
                fprintf(stderr, "check(%d): byte %d of the result is %#x, not the mark of the CPU body\n", k, i, result[i]);
                errors = 1;
                break;
            }
        }
    }
    if( errors > 0 ) (void)parsec_atomic_fetch_add_int32(&nb_errors, errors);
    (void)parsec_atomic_fetch_inc_int32(&nb_checked);
    return PARSEC_HOOK_RETURN_DONE;
}

static int cpu_count_body(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    (void)es; (void)this_task;
    (void)parsec_atomic_fetch_inc_int32(&ran_cpu);
    return PARSEC_HOOK_RETURN_DONE;
}

static int qpu_count_body(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    (void)es; (void)this_task;
    (void)parsec_atomic_fetch_inc_int32(&ran_qpu);
    return PARSEC_HOOK_RETURN_DONE;
}

/* A class with both chores loses the QPU chore before its taskpool is given to
 * the context: all its tasks run the CPU body. */
static int run_trimmed(parsec_context_t *parsec, int nt, int rank)
{
    parsec_taskpool_t *dtd_tp = parsec_dtd_taskpool_new();
    parsec_task_class_t *tc;
    int rc, errors = 0;

    tc = parsec_dtd_create_task_class(dtd_tp, "trimmed", sizeof(int), PARSEC_VALUE, PARSEC_DTD_ARG_END);
    rc = parsec_dtd_task_class_add_chore(dtd_tp, tc, PARSEC_DEV_QPU, qpu_count_body);
    PARSEC_CHECK_ERROR(rc, "add the QPU chore");
    rc = parsec_dtd_task_class_add_chore(dtd_tp, tc, PARSEC_DEV_CPU, cpu_count_body);
    PARSEC_CHECK_ERROR(rc, "add the CPU chore");
    rc = parsec_taskpool_trim_chores(dtd_tp, "trimmed:qpu");
    if( 1 != rc ) {
        fprintf(stderr, "parsec_taskpool_trim_chores() took %d chores away, expected 1\n", rc);
        errors++;
    }

    rc = parsec_context_add_taskpool(parsec, dtd_tp);
    PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");
    rc = parsec_context_start(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_start");
    for( int k = 0; k < nt; k++ ) {
        parsec_dtd_insert_task_with_task_class(dtd_tp, tc, 0, PARSEC_DEV_CPU | PARSEC_DEV_QPU,
                                               PARSEC_DTD_EMPTY_FLAG, &k,
                                               PARSEC_DTD_ARG_END);
    }
    rc = parsec_taskpool_wait(dtd_tp);
    PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait");
    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");

    if( (nt != ran_cpu) || (0 != ran_qpu) ) {
        fprintf(stderr, "without its QPU chore, the class ran the CPU body %d times and the QPU body %d times; "
                "expected %d and 0\n", (int)ran_cpu, (int)ran_qpu, nt);
        errors++;
    } else if( 0 == rank ) {
        printf("%d tasks of a class without its QPU chore ran the CPU body\n", nt);
    }
    parsec_dtd_task_class_release(dtd_tp, tc);
    parsec_taskpool_free(dtd_tp);
    return errors;
}

int main(int argc, char *argv[])
{
    parsec_context_t *parsec;
    parsec_taskpool_t *dtd_tp;
    parsec_task_class_t *prep_tc, *mixed_tc, *check_tc;
    parsec_arena_datatype_t *adt;
    parsec_dtd_tile_t **tiles;
    int nt = 8, cpu_first = 0, trim = 0, TILE;
    int rank, world, rc, test_argc, pargc;
    long errors, checked, cpu_runs, qpu_runs;
    char **pargv;

    qpu_test_split_args(argc, argv, &test_argc, &pargc, &pargv);
    for( int i = 1; i < test_argc; i++ ) {
        if( 0 == strcmp(argv[i], "-v") ) { verbose = 1; continue; }
        if( 0 == strcmp(argv[i], "-c") ) { cpu_first = 1; continue; }
        if( 0 == strcmp(argv[i], "-t") ) { trim = 1; continue; }
        if( i + 1 >= test_argc ) break;
        if( 0 == strcmp(argv[i], "-n") ) nt = atoi(argv[++i]);
        else if( 0 == strcmp(argv[i], "-x") ) {
            i++;
            if( 0 == strcmp(argv[i], "qpu") ) expect_qpu = 1;
            else if( 0 == strcmp(argv[i], "cpu") ) expect_qpu = 0;
            else { fprintf(stderr, "-x takes qpu or cpu, not %s\n", argv[i]); return 1; }
        }
    }

    rc = parsec_tests_context_init(-1, PARSEC_TEST_THREAD_MULTIPLE, &pargc, &pargv, &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");

    if( trim ) {
        errors = run_trimmed(parsec, nt, rank);
        rc = parsec_tests_context_fini(&parsec);
        PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
        return (0 != errors);
    }

    dtd_tp = parsec_dtd_taskpool_new();
    adt = PARSEC_OBJ_NEW(parsec_arena_datatype_t);
    qpu_test_block_type_set(adt);
    parsec_dtd_attach_arena_datatype(parsec, adt, &TILE);

    rc = parsec_context_add_taskpool(parsec, dtd_tp);
    PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");
    rc = parsec_context_start(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_start");

    prep_tc = parsec_dtd_create_task_class(dtd_tp, "prep",
                                           PASSED_BY_REF, PARSEC_OUTPUT | TILE | PARSEC_AFFINITY,
                                           PASSED_BY_REF, PARSEC_OUTPUT | TILE,
                                           sizeof(int), PARSEC_VALUE,
                                           PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(dtd_tp, prep_tc, PARSEC_DEV_CPU, prep_body);

    mixed_tc = parsec_dtd_create_task_class(dtd_tp, "mixed",
                                            PASSED_BY_REF, PARSEC_INPUT | TILE,
                                            PASSED_BY_REF, PARSEC_INPUT | TILE,
                                            PASSED_BY_REF, PARSEC_OUTPUT | TILE | PARSEC_AFFINITY,
                                            PARSEC_DTD_ARG_END);
    /* A context without a QPU refuses the QPU chore, as it refuses the chore
     * of any device it does not have: the class keeps its CPU chore. */
    for( int c = 0; c < 2; c++ ) {
        if( (0 == c) == (0 != cpu_first) ) {
            rc = parsec_dtd_task_class_add_chore(dtd_tp, mixed_tc, PARSEC_DEV_CPU, cpu_body);
            PARSEC_CHECK_ERROR(rc, "add the CPU chore");
        } else {
            rc = parsec_dtd_task_class_add_chore(dtd_tp, mixed_tc, PARSEC_DEV_QPU, qpu_body);
            if( expect_qpu ) {
                PARSEC_CHECK_ERROR(rc, "add the QPU chore");
            } else if( verbose && (0 == rank) ) {
                printf("the QPU chore was %s\n", (PARSEC_SUCCESS == rc) ? "added" : "refused");
            }
        }
    }

    check_tc = parsec_dtd_create_task_class(dtd_tp, "check",
                                            PASSED_BY_REF, PARSEC_INPUT | TILE | PARSEC_AFFINITY,
                                            sizeof(int), PARSEC_VALUE,
                                            PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(dtd_tp, check_tc, PARSEC_DEV_CPU, check_body);

    /* Everything on rank 0, which owns the QPU when there is one. */
    tiles = (parsec_dtd_tile_t**)calloc((size_t)3 * nt, sizeof(parsec_dtd_tile_t*));
    for( int k = 0; k < nt; k++ ) {
        parsec_dtd_tile_t *circuit = tiles[3 * k]     = parsec_dtd_tile_new(dtd_tp, 0);
        parsec_dtd_tile_t *params  = tiles[3 * k + 1] = parsec_dtd_tile_new(dtd_tp, 0);
        parsec_dtd_tile_t *result  = tiles[3 * k + 2] = parsec_dtd_tile_new(dtd_tp, 0);

        parsec_dtd_insert_task_with_task_class(dtd_tp, prep_tc, 0, PARSEC_DEV_CPU,
                                               PARSEC_DTD_EMPTY_FLAG, circuit,
                                               PARSEC_DTD_EMPTY_FLAG, params,
                                               PARSEC_DTD_EMPTY_FLAG, &k,
                                               PARSEC_DTD_ARG_END);
        parsec_dtd_insert_task_with_task_class(dtd_tp, mixed_tc, 0, PARSEC_DEV_CPU | PARSEC_DEV_QPU,
                                               PARSEC_DTD_EMPTY_FLAG, circuit,
                                               PARSEC_DTD_EMPTY_FLAG, params,
                                               PARSEC_DTD_EMPTY_FLAG, result,
                                               PARSEC_DTD_ARG_END);
        parsec_dtd_insert_task_with_task_class(dtd_tp, check_tc, 0, PARSEC_DEV_CPU,
                                               PARSEC_DTD_EMPTY_FLAG, result,
                                               PARSEC_DTD_EMPTY_FLAG, &k,
                                               PARSEC_DTD_ARG_END);
    }
    for( int i = 0; i < 3 * nt; i++ ) {
        parsec_dtd_data_flush(dtd_tp, tiles[i]);
    }

    rc = parsec_taskpool_wait(dtd_tp);
    PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait");
    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");

    if( expect_qpu ) {
        nb_errors += qpu_test_check_service(0 == rank, nt, 0, verbose && (0 == rank));
    }
    errors   = qpu_test_sum(parsec, nb_errors);
    checked  = qpu_test_sum(parsec, nb_checked);
    cpu_runs = qpu_test_sum(parsec, ran_cpu);
    qpu_runs = qpu_test_sum(parsec, ran_qpu);
    if( checked != nt ) {
        if( 0 == rank ) fprintf(stderr, "%ld check tasks ran, expected %d\n", checked, nt);
        errors++;
    }
    if( (expect_qpu ? qpu_runs : cpu_runs) != nt || (expect_qpu ? cpu_runs : qpu_runs) != 0 ) {
        if( 0 == rank ) fprintf(stderr, "the QPU body ran %ld times and the CPU body %ld times; expected the %s body %d times\n",
                                qpu_runs, cpu_runs, expect_qpu ? "QPU" : "CPU", nt);
        errors++;
    }

    free(tiles);
    parsec_dtd_task_class_release(dtd_tp, prep_tc);
    parsec_dtd_task_class_release(dtd_tp, mixed_tc);
    parsec_dtd_task_class_release(dtd_tp, check_tc);
    parsec_dtd_free_arena_datatype(parsec, TILE);
    parsec_taskpool_free(dtd_tp);

    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");

    if( 0 == rank ) {
        printf("dtd_qpu_mixed: %d tasks, %s chore first, the QPU body ran %ld times and the CPU body %ld: %s\n",
               nt, cpu_first ? "CPU" : "QPU", qpu_runs, cpu_runs, errors ? "FAILED" : "passed");
    }
    return errors ? 1 : 0;
}
