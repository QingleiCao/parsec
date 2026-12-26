/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

/*
 * A chain of GPU tasks advances while CPU tasks keep all the workers busy.
 *
 * Each task of the chain updates the same tile, so it can start only once the
 * completion of the one before has run. Many independent CPU tasks are ready
 * all along. A completion that is scheduled behind all of them stops the chain,
 * and leaves the GPU idle, until the last CPU task has run.
 *
 * A first CPU task on the tile holds the chain back until everything has been
 * inserted, so the chain starts with all the CPU tasks waiting. The chain needs
 * a few percent of the time the CPU tasks take: the test fails if half of them have
 * run when the chain ends. The GPU bodies do nothing, no kernel is needed.
 *
 * usage: dtd_test_gpu_chain_busy_cpu [--mca ...]
 */

#include "parsec/runtime.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "tests/tests_data.h"
#include "tests/tests_runtime.h"
#include "tests/tests_timing.h"
#include "parsec/interfaces/dtd/insert_function_internal.h"
#include "parsec/mca/device/device.h"
#include "parsec/mca/device/device_gpu.h"
#include "parsec/data_dist/matrix/two_dim_rectangle_cyclic.h"
#include "parsec/sys/atomic.h"

#define CHAIN_LENGTH   20
#define NB_CPU_TASKS   2000
#define CPU_TASK_TIME  100e-6  /* seconds */

static int TILE_FULL;
static volatile int32_t all_inserted = 0;
static volatile int32_t cpu_tasks_done = 0;
static volatile int32_t chain_done = 0;          /* only the manager of the device writes it */
static volatile int32_t cpu_tasks_at_chain_end = -1;

/* Holds the tile, and so the chain, until every task has been inserted */
static int chain_start(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    (void)es; (void)this_task;
    while( !all_inserted ) ;
    return PARSEC_HOOK_RETURN_DONE;
}

static int gpu_link(parsec_device_gpu_module_t *gpu_device,
                    parsec_gpu_task_t *gpu_task,
                    parsec_gpu_exec_stream_t *gpu_stream)
{
    (void)gpu_device; (void)gpu_task; (void)gpu_stream;
    if( CHAIN_LENGTH == ++chain_done )
        cpu_tasks_at_chain_end = cpu_tasks_done;
    return PARSEC_HOOK_RETURN_DONE;
}

static int cpu_work(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    double start = get_cur_time();
    (void)es; (void)this_task;
    while( get_cur_time() - start < CPU_TASK_TIME ) ;
    (void)parsec_atomic_fetch_inc_int32(&cpu_tasks_done);
    return PARSEC_HOOK_RETURN_DONE;
}

int main(int argc, char **argv)
{
    parsec_context_t *parsec;
    int rank, world, rc, passed, gpu_type = 0;

    rc = parsec_tests_context_init(-1, PARSEC_TEST_THREAD_SERIALIZED, &argc, &argv, &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");

    for( unsigned int i = 0; i < parsec_nb_devices; i++ ) {
        if( PARSEC_DEV_IS_GPU(parsec_mca_device_get(i)->type) ) gpu_type = parsec_mca_device_get(i)->type;
    }
    if( 0 == gpu_type || parsec_context_query(parsec, PARSEC_CONTEXT_QUERY_CORES) < 3 ) {
        /* One thread holds the chain back, and then manages the GPU, one inserts, and one more is
         * to be kept busy. Nothing to check otherwise (see SKIP_RETURN_CODE in tests/CMakeLists.txt). */
        fprintf(stderr, "Warning: test disabled because it needs a GPU and three threads\n");
        rc = parsec_tests_context_fini(&parsec);
        PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
        return -PARSEC_ERR_DEVICE;
    }

    parsec_arena_datatype_t *adt = parsec_matrix_adt_new_rect(parsec_datatype_double_t, 1, 1, 1);
    parsec_dtd_attach_arena_datatype(parsec, adt, &TILE_FULL);
    parsec_taskpool_t *dtd_tp = parsec_dtd_taskpool_new();
    rc = parsec_context_add_taskpool(parsec, dtd_tp);
    PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");
    rc = parsec_context_start(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_start");

    parsec_task_class_t *start_tc = parsec_dtd_create_task_class(dtd_tp, "chain_start",
                                        PASSED_BY_REF, PARSEC_OUTPUT | TILE_FULL | PARSEC_AFFINITY,
                                        PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(dtd_tp, start_tc, PARSEC_DEV_CPU, chain_start);
    parsec_task_class_t *link_tc = parsec_dtd_create_task_class(dtd_tp, "gpu_link",
                                        PASSED_BY_REF, PARSEC_INOUT | TILE_FULL | PARSEC_AFFINITY,
                                        PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(dtd_tp, link_tc, gpu_type, gpu_link);
    parsec_task_class_t *work_tc = parsec_dtd_create_task_class(dtd_tp, "cpu_work",
                                        sizeof(int), PARSEC_VALUE,
                                        PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(dtd_tp, work_tc, PARSEC_DEV_CPU, cpu_work);

    parsec_dtd_tile_t *tile = parsec_dtd_tile_new(dtd_tp, rank);
    parsec_dtd_insert_task_with_task_class(dtd_tp, start_tc, 0, PARSEC_DEV_CPU,
                                           PARSEC_DTD_EMPTY_FLAG, tile, PARSEC_DTD_ARG_END);
    for( int i = 0; i < CHAIN_LENGTH; i++ ) {
        parsec_dtd_insert_task_with_task_class(dtd_tp, link_tc, 0, gpu_type,
                                               PARSEC_DTD_EMPTY_FLAG, tile, PARSEC_DTD_ARG_END);
    }
    for( int i = 0; i < NB_CPU_TASKS; i++ ) {
        parsec_dtd_insert_task_with_task_class(dtd_tp, work_tc, 0, PARSEC_DEV_CPU,
                                               PARSEC_DTD_EMPTY_FLAG, &i, PARSEC_DTD_ARG_END);
    }
    all_inserted = 1;
    parsec_dtd_data_flush(dtd_tp, tile);
    rc = parsec_taskpool_wait(dtd_tp);
    PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait");
    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");

    passed = (CHAIN_LENGTH == chain_done) && (cpu_tasks_at_chain_end < NB_CPU_TASKS / 2);
    printf("%s: %d of %d GPU tasks ran, the last one after %d of %d CPU tasks\n", passed ? "PASSED" : "FAILED",
           chain_done, CHAIN_LENGTH, cpu_tasks_at_chain_end, NB_CPU_TASKS);

    parsec_dtd_task_class_release(dtd_tp, start_tc);
    parsec_dtd_task_class_release(dtd_tp, link_tc);
    parsec_dtd_task_class_release(dtd_tp, work_tc);
    parsec_taskpool_free(dtd_tp);
    parsec_dtd_free_arena_datatype(parsec, TILE_FULL);
    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
    return passed ? 0 : 1;
}
