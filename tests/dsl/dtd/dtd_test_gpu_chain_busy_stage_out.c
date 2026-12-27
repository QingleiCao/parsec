/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

/*
 * A chain of GPU tasks advances while the copies to the host are stuck.
 *
 * The first tasks each send a tile to the host, and take all the event slots of
 * the stream of these copies. The stream itself waits for the end of the chain.
 * The tasks of the chain send nothing to the host, so none of them may wait for
 * that stream: if one does, the chain cannot end, and the stream gives up after
 * STREAM_TIMEOUT seconds. The GPU bodies do nothing, no kernel is needed.
 *
 * usage: dtd_test_gpu_chain_busy_stage_out [--mca ...]
 */

#include "parsec/runtime.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#include "tests/tests_data.h"
#include "tests/tests_runtime.h"
#include "tests/tests_timing.h"
#include "parsec/interfaces/dtd/insert_function_internal.h"
#include "parsec/mca/device/device.h"
#include "parsec/mca/device/device_gpu.h"
#include "parsec/mca/device/cuda/device_cuda.h"
#include "parsec/data_dist/matrix/two_dim_rectangle_cyclic.h"
#include "parsec/sys/atomic.h"

#define NB_COPIES       PARSEC_MAX_EVENTS_PER_STREAM
#define CHAIN_LENGTH    20
#define STREAM_TIMEOUT  10.0  /* seconds */

static int TILE_FULL;
static volatile int32_t copies_queued = 0;       /* only the manager of the device writes it */
static volatile int32_t chain_done = 0;          /* only the manager of the device writes it */
static volatile int32_t chain_done_at_copy = -1;

/* Runs on the stream of the copies to the host */
static void CUDART_CB wait_for_chain(void *unused)
{
    double start = get_cur_time();
    (void)unused;
    while( (chain_done < CHAIN_LENGTH) && (get_cur_time() - start < STREAM_TIMEOUT) ) {
        usleep(100);
    }
    chain_done_at_copy = chain_done;
}

/* Stands for a slow copy to the host. Nothing is copied: a copy to memory that
 * is not pinned would block the manager of the device, and not only the stream. */
static int slow_stage_out(parsec_gpu_task_t *gpu_task, uint32_t flow_mask,
                          parsec_gpu_exec_stream_t *gpu_stream)
{
    (void)gpu_task; (void)flow_mask;
    if( 0 == copies_queued ) {
        cudaError_t status = cudaLaunchHostFunc(((parsec_cuda_exec_stream_t *)gpu_stream)->cuda_stream,
                                                wait_for_chain, NULL);
        PARSEC_CUDA_CHECK_ERROR("cudaLaunchHostFunc", status, { return PARSEC_ERROR; });
    }
    copies_queued++;
    return PARSEC_SUCCESS;
}

static int gpu_send(parsec_device_gpu_module_t *gpu_device,
                    parsec_gpu_task_t *gpu_task,
                    parsec_gpu_exec_stream_t *gpu_stream)
{
    (void)gpu_device; (void)gpu_stream;
    gpu_task->stage_out = slow_stage_out;
    return PARSEC_HOOK_RETURN_DONE;
}

/* Holds the chain back until the copies take all the event slots */
static int chain_start(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    (void)es; (void)this_task;
    while( copies_queued < NB_COPIES ) ;
    return PARSEC_HOOK_RETURN_DONE;
}

static int gpu_link(parsec_device_gpu_module_t *gpu_device,
                    parsec_gpu_task_t *gpu_task,
                    parsec_gpu_exec_stream_t *gpu_stream)
{
    (void)gpu_device; (void)gpu_task; (void)gpu_stream;
    chain_done++;
    return PARSEC_HOOK_RETURN_DONE;
}

int main(int argc, char **argv)
{
    parsec_context_t *parsec;
    int rank, world, rc, passed, nb_gpus = 0;

    rc = parsec_tests_context_init(-1, PARSEC_TEST_THREAD_SERIALIZED, &argc, &argv, &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");

    for( unsigned int i = 0; i < parsec_nb_devices; i++ ) {
        if( PARSEC_DEV_CUDA == parsec_mca_device_get(i)->type ) nb_gpus++;
    }
    if( 1 != nb_gpus || parsec_context_query(parsec, PARSEC_CONTEXT_QUERY_CORES) < 3 ) {
        /* One thread manages the GPU, one holds the chain back, and one more completes the
         * GPU tasks. Nothing to check otherwise (see SKIP_RETURN_CODE in tests/CMakeLists.txt). */
        fprintf(stderr, "Warning: test disabled because it needs one CUDA device and three threads\n");
        rc = parsec_tests_context_fini(&parsec);
        PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
        return -PARSEC_ERR_DEVICE;
    }

    parsec_arena_datatype_t *adt = parsec_matrix_adt_new_rect(parsec_datatype_double_t, 1024, 1, 1024);
    parsec_dtd_attach_arena_datatype(parsec, adt, &TILE_FULL);
    parsec_taskpool_t *dtd_tp = parsec_dtd_taskpool_new();
    rc = parsec_context_add_taskpool(parsec, dtd_tp);
    PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");
    rc = parsec_context_start(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_start");

    parsec_task_class_t *send_tc = parsec_dtd_create_task_class(dtd_tp, "gpu_send",
                                        PASSED_BY_REF, PARSEC_OUTPUT | TILE_FULL | PARSEC_AFFINITY,
                                        PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(dtd_tp, send_tc, PARSEC_DEV_CUDA, gpu_send);
    parsec_task_class_t *start_tc = parsec_dtd_create_task_class(dtd_tp, "chain_start",
                                        PASSED_BY_REF, PARSEC_OUTPUT | TILE_FULL | PARSEC_AFFINITY,
                                        PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(dtd_tp, start_tc, PARSEC_DEV_CPU, chain_start);
    parsec_task_class_t *link_tc = parsec_dtd_create_task_class(dtd_tp, "gpu_link",
                                        PASSED_BY_REF, PARSEC_INOUT | TILE_FULL | PARSEC_AFFINITY,
                                        PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(dtd_tp, link_tc, PARSEC_DEV_CUDA, gpu_link);

    parsec_dtd_tile_t *sent[NB_COPIES], *tile = parsec_dtd_tile_new(dtd_tp, rank);
    for( int i = 0; i < NB_COPIES; i++ ) {
        sent[i] = parsec_dtd_tile_new(dtd_tp, rank);
        parsec_dtd_insert_task_with_task_class(dtd_tp, send_tc, 0, PARSEC_DEV_CUDA,
                                               PARSEC_PUSHOUT, sent[i], PARSEC_DTD_ARG_END);
    }
    parsec_dtd_insert_task_with_task_class(dtd_tp, start_tc, 0, PARSEC_DEV_CPU,
                                           PARSEC_DTD_EMPTY_FLAG, tile, PARSEC_DTD_ARG_END);
    for( int i = 0; i < CHAIN_LENGTH; i++ ) {
        parsec_dtd_insert_task_with_task_class(dtd_tp, link_tc, 0, PARSEC_DEV_CUDA,
                                               PARSEC_DTD_EMPTY_FLAG, tile, PARSEC_DTD_ARG_END);
    }
    for( int i = 0; i < NB_COPIES; i++ ) {
        parsec_dtd_data_flush(dtd_tp, sent[i]);
    }
    parsec_dtd_data_flush(dtd_tp, tile);
    rc = parsec_taskpool_wait(dtd_tp);
    PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait");
    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");

    passed = (CHAIN_LENGTH == chain_done) && (CHAIN_LENGTH == chain_done_at_copy);
    printf("%s: %d of %d tasks of the chain ran, %d of them during the first copy to the host\n",
           passed ? "PASSED" : "FAILED", chain_done, CHAIN_LENGTH, chain_done_at_copy);

    parsec_dtd_task_class_release(dtd_tp, send_tc);
    parsec_dtd_task_class_release(dtd_tp, start_tc);
    parsec_dtd_task_class_release(dtd_tp, link_tc);
    parsec_taskpool_free(dtd_tp);
    parsec_dtd_free_arena_datatype(parsec, TILE_FULL);
    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
    return passed ? 0 : 1;
}
