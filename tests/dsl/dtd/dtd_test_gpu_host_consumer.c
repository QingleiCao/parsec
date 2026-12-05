/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

/* A CPU task handed a version that only a GPU holds must stop the run.
 *
 *   W  on the GPU: tile += 1, inserted without PARSEC_PUSHOUT
 *   R  on the CPU: reads the tile
 *
 * DTD hands R the copy W wrote on the GPU, and the host copy is one version
 * behind it. Reading the host copy would read the old value. The run must stop
 * in parsec_fatal(), with a message that names R, its flow and the tile, and
 * says to insert W with PARSEC_PUSHOUT. ctest looks for that message. If the
 * run goes on, R reports what it read and the test fails.
 *
 * With "remote", rank 0 runs W and rank 1 runs R. When the communication
 * engine of rank 0 cannot read GPU memory (for instance with
 * --mca runtime_comm_use_device_types ^gpu), the send of the tile to rank 1
 * must stop the run the same way. With an engine that can read GPU memory
 * there is nothing to stop, and the test is skipped.
 *
 * The test is skipped as well when some GPU cannot read the memory of another:
 * then the runtime pushes out every GPU write by itself.
 *
 * usage: dtd_test_gpu_host_consumer [local|remote [ints per tile]] [-- PaRSEC options]
 */

#include "parsec/runtime.h"

#include <assert.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <cuda_runtime.h>

#include "tests/tests_data.h"
#include "tests/tests_runtime.h"
#include "parsec/interfaces/dtd/insert_function_internal.h"
#include "parsec/mca/device/cuda/device_cuda.h"
#include "parsec/parsec_comm_engine.h"
#include "parsec/utils/debug.h"
#include "parsec/data_dist/matrix/two_dim_rectangle_cyclic.h"

#define DEFAULT_INTS_PER_TILE     1024
/* The code that parsec_addtest_cmd() in tests/CMakeLists.txt gives ctest as
 * SKIP_RETURN_CODE. */
#define SKIPPED_RETURN_CODE       10

static int ints_per_tile = DEFAULT_INTS_PER_TILE;
static int32_t count_read, count_old, count_new;

static int read_kernel(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    int where, *data, old = 0, new = 0;
    (void)es;

    parsec_dtd_unpack_args(this_task, &where, &data);
    for( int i = 0; i < ints_per_tile; i++ ) {
        old |= (0 == data[i]);
        new |= (1 == data[i]);
    }
    (void)parsec_atomic_fetch_inc_int32(&count_read);
    if( old ) (void)parsec_atomic_fetch_inc_int32(&count_old);
    if( new ) (void)parsec_atomic_fetch_inc_int32(&count_new);
    return PARSEC_HOOK_RETURN_DONE;
}

static int gpu_write_kernel(parsec_device_gpu_module_t *gpu_device,
                            parsec_gpu_task_t *gpu_task,
                            parsec_gpu_exec_stream_t *gpu_stream)
{
    parsec_task_t *this_task = gpu_task->ec;
    cudaStream_t stream = ((parsec_cuda_exec_stream_t *)gpu_stream)->cuda_stream;
    size_t bytes = (size_t)ints_per_tile * sizeof(int);
    int where, *dev, *host, rc = PARSEC_HOOK_RETURN_DONE;
    (void)gpu_device;

    /* The flow unpacks as the memory on the device */
    parsec_dtd_unpack_args(this_task, &where, &dev);
    host = (int *)malloc(bytes);
    if( (NULL == host) ||
        (cudaSuccess != cudaMemcpyAsync(host, dev, bytes, cudaMemcpyDeviceToHost, stream)) ||
        (cudaSuccess != cudaStreamSynchronize(stream)) ) {
        free(host);
        return PARSEC_HOOK_RETURN_ERROR;
    }
    for( int i = 0; i < ints_per_tile; i++ ) host[i] += 1;
    if( (cudaSuccess != cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, stream)) ||
        (cudaSuccess != cudaStreamSynchronize(stream)) ) {
        rc = PARSEC_HOOK_RETURN_ERROR;
    }
    free(host);
    return rc;
}

int main(int argc, char **argv)
{
    parsec_context_t *parsec;
    int rank, world, rc, nb_gpus = 0, remote = 0, TILE_FULL;
    parsec_tiled_matrix_t *dcA;
    parsec_arena_datatype_t *adt;
    const char *why = NULL;

    /* The options of the test come first, those of PaRSEC after a -- */
    int nargs = argc, pargc = argc;
    char **pargv = argv;
    for( int i = 1; i < argc; i++ ) {
        if( 0 == strcmp(argv[i], "--") ) { nargs = i; pargc = argc - i; pargv = argv + i; break; }
    }
    if( nargs > 1 ) {
        if( 0 == strcmp(argv[1], "remote") ) remote = 1;
        else if( 0 != strcmp(argv[1], "local") ) ints_per_tile = -1;
    }
    if( nargs > 2 ) ints_per_tile = atoi(argv[2]);
    if( ints_per_tile < 1 ) {
        fprintf(stderr, "usage: %s [local|remote [ints per tile]] [-- PaRSEC options]\n", argv[0]);
        return 1;
    }

    rc = parsec_tests_context_init(-1, PARSEC_TEST_THREAD_SERIALIZED, &pargc, &pargv, &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");

    for( unsigned int i = 0; i < parsec_nb_devices; i++ ) {
        parsec_device_module_t *dev = parsec_mca_device_get(i);
        if( (NULL != dev) && (PARSEC_DEV_CUDA & dev->type) ) nb_gpus++;
    }
    /* Rank 0 runs W on its GPU */
    int skip_gpu = (0 == rank) && (0 == nb_gpus);
    int skip_mesh = (0 == rank) && parsec_device_peer_mesh_incomplete;
    int skip_engine = remote && (0 == rank) && (parsec_comm_buffer_device_types & PARSEC_DEV_CUDA);
    int skip_world = remote && (world < 2);
    rc = parsec_tests_allreduce(parsec, NULL, &skip_gpu, 1, parsec_datatype_int_t, PARSEC_TESTS_REDUCE_SUM);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_allreduce");
    rc = parsec_tests_allreduce(parsec, NULL, &skip_mesh, 1, parsec_datatype_int_t, PARSEC_TESTS_REDUCE_SUM);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_allreduce");
    rc = parsec_tests_allreduce(parsec, NULL, &skip_engine, 1, parsec_datatype_int_t, PARSEC_TESTS_REDUCE_SUM);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_allreduce");
    if( skip_gpu )         why = "there is no CUDA device on rank 0";
    else if( skip_mesh )   why = "some GPU of rank 0 cannot read another, so the runtime pushes out every GPU write";
    else if( skip_world )  why = "the remote mode needs two ranks or more";
    else if( skip_engine ) why = "the communication engine of rank 0 can read GPU memory, so the send needs no host copy";
    if( NULL != why ) {
        if( 0 == rank )
            printf("%s: skipped\n", why);
        rc = parsec_tests_context_fini(&parsec);
        PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
        return (0 == rank) ? SKIPPED_RETURN_CODE : 0;
    }

    parsec_taskpool_t *dtd_tp = parsec_dtd_taskpool_new();
    adt = parsec_matrix_adt_new_rect(parsec_datatype_int32_t, ints_per_tile, 1, ints_per_tile);
    parsec_dtd_attach_arena_datatype(parsec, adt, &TILE_FULL);
    /* Tile 0 is on rank 0 */
    dcA = create_and_distribute_data(rank, world, ints_per_tile, world);
    memset(((parsec_matrix_block_cyclic_t *)dcA)->mat, 0,
           (size_t)dcA->nb_local_tiles * (size_t)dcA->bsiz * (size_t)parsec_datadist_getsizeoftype(dcA->mtype));
    parsec_data_collection_set_key((parsec_data_collection_t *)dcA, "A");
    parsec_data_collection_t *A = (parsec_data_collection_t *)dcA;
    parsec_dtd_data_collection_init(A);

    rc = parsec_context_add_taskpool(parsec, dtd_tp);
    PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");
    rc = parsec_context_start(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_start");

    parsec_task_class_t *write_tc = parsec_dtd_create_task_class(dtd_tp, "Write",
                                        sizeof(int), PARSEC_VALUE | PARSEC_AFFINITY,
                                        PASSED_BY_REF, PARSEC_INOUT | TILE_FULL,
                                        PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(dtd_tp, write_tc, PARSEC_DEV_CUDA, gpu_write_kernel);
    parsec_task_class_t *read_tc = parsec_dtd_create_task_class(dtd_tp, "Read",
                                        sizeof(int), PARSEC_VALUE | PARSEC_AFFINITY,
                                        PASSED_BY_REF, PARSEC_INPUT | TILE_FULL,
                                        PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(dtd_tp, read_tc, PARSEC_DEV_CPU, read_kernel);

    int key = A->data_key(A, 0, 0);
    parsec_dtd_tile_t *tile = PARSEC_DTD_TILE_OF_KEY(A, key);
    int writer = 0, reader = remote ? 1 : 0;
    assert(0 == A->rank_of_key(A, key));
    parsec_dtd_insert_task_with_task_class(dtd_tp, write_tc, 0, PARSEC_DEV_CUDA,
                                           PARSEC_DTD_EMPTY_FLAG, &writer,
                                           PARSEC_DTD_EMPTY_FLAG, tile,  /* no PARSEC_PUSHOUT */
                                           PARSEC_DTD_ARG_END);
    parsec_dtd_insert_task_with_task_class(dtd_tp, read_tc, 0, PARSEC_DEV_CPU,
                                           PARSEC_DTD_EMPTY_FLAG, &reader,
                                           PARSEC_DTD_EMPTY_FLAG, tile,
                                           PARSEC_DTD_ARG_END);
    parsec_dtd_data_flush_all(dtd_tp, A);
    rc = parsec_taskpool_wait(dtd_tp);
    PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait");
    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");

    /* Only reached if nothing stopped the run */
    if( rank == reader ) {
        fprintf(stderr, "TEST FAILED: the run went on: %d reads on rank %d, %d saw the value before the GPU write, "
                        "%d the value after it\n", count_read, rank, count_old, count_new);
    }

    parsec_dtd_task_class_release(dtd_tp, write_tc);
    parsec_dtd_task_class_release(dtd_tp, read_tc);
    parsec_taskpool_free(dtd_tp);
    parsec_dtd_data_collection_fini(A);
    free_data(dcA);
    parsec_dtd_free_arena_datatype(parsec, TILE_FULL);
    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
    return (0 == rank) ? 1 : 0;
}
