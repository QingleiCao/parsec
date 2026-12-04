/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

/* A flush returns the latest version of a tile even when its last writer ran
 * on a GPU without PARSEC_PUSHOUT.
 *
 * Tile t belongs to rank t % world. A task that only has a CUDA chore adds 1
 * to it NB_WRITES times, on the rank of the tile when t % 4 < 2 and on the next
 * rank otherwise (with two ranks or more, the flush then moves the tile from
 * the writer to its owner). Only for odd t does the last write carry
 * PARSEC_PUSHOUT. The tiles with t % 3 == 0 are flushed one by one with
 * parsec_dtd_data_flush(), the others with parsec_dtd_data_flush_all(). After
 * the wait, every tile must hold NB_WRITES on its owner.
 *
 * Before the flush put the data back to the host by itself, a tile whose last
 * write had no PARSEC_PUSHOUT kept its initial value in Release builds, and
 * Debug builds stopped in __parsec_execute().
 *
 * usage: dtd_test_gpu_flush [tiles per rank [ints per tile]] [-- PaRSEC options]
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
#include "parsec/utils/debug.h"
#include "parsec/data_dist/matrix/two_dim_rectangle_cyclic.h"

#define DEFAULT_TILES_PER_RANK    12
#define DEFAULT_INTS_PER_TILE     4096
#define NB_WRITES                 3
/* The code that parsec_addtest_cmd() in tests/CMakeLists.txt gives ctest as
 * SKIP_RETURN_CODE. */
#define SKIPPED_RETURN_CODE       10

static int ints_per_tile = DEFAULT_INTS_PER_TILE;

static int gpu_add_kernel(parsec_device_gpu_module_t *gpu_device,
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
    int rank, world, rc, failed = 0, nb_gpus = 0, TILE_FULL;
    int tiles_per_rank = DEFAULT_TILES_PER_RANK, nb_tiles, checked = 0;
    int wrong[4] = { 0, 0, 0, 0 };  /* by t % 4: local, local+pushout, remote, remote+pushout */
    parsec_tiled_matrix_t *dcA;
    parsec_arena_datatype_t *adt;

    /* The options of the test come first, those of PaRSEC after a -- */
    int nargs = argc, pargc = argc;
    char **pargv = argv;
    for( int i = 1; i < argc; i++ ) {
        if( 0 == strcmp(argv[i], "--") ) { nargs = i; pargc = argc - i; pargv = argv + i; break; }
    }
    if( nargs > 1 ) tiles_per_rank = atoi(argv[1]);
    if( nargs > 2 ) ints_per_tile = atoi(argv[2]);
    if( (tiles_per_rank < 1) || (ints_per_tile < 1) ) {
        fprintf(stderr, "usage: %s [tiles per rank [ints per tile]] [-- PaRSEC options]\n", argv[0]);
        return 1;
    }

    rc = parsec_tests_context_init(-1, PARSEC_TEST_THREAD_SERIALIZED, &pargc, &pargv, &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");

    for( unsigned int i = 0; i < parsec_nb_devices; i++ ) {
        parsec_device_module_t *dev = parsec_mca_device_get(i);
        if( (NULL != dev) && (PARSEC_DEV_CUDA & dev->type) ) nb_gpus++;
    }
    /* Every rank writes on its GPU */
    int skip = (0 == nb_gpus);
    rc = parsec_tests_allreduce(parsec, NULL, &skip, 1, parsec_datatype_int_t, PARSEC_TESTS_REDUCE_SUM);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_allreduce");
    if( skip ) {
        if( 0 == rank )
            printf("this test needs a CUDA device on every rank; %d ranks have none: skipped\n", skip);
        rc = parsec_tests_context_fini(&parsec);
        PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
        return (0 == rank) ? SKIPPED_RETURN_CODE : 0;
    }

    nb_tiles = tiles_per_rank * world;
    parsec_taskpool_t *dtd_tp = parsec_dtd_taskpool_new();
    adt = parsec_matrix_adt_new_rect(parsec_datatype_int32_t, ints_per_tile, 1, ints_per_tile);
    parsec_dtd_attach_arena_datatype(parsec, adt, &TILE_FULL);
    /* Tile t is on rank t % world */
    dcA = create_and_distribute_data(rank, world, ints_per_tile, nb_tiles);
    memset(((parsec_matrix_block_cyclic_t *)dcA)->mat, 0,
           (size_t)dcA->nb_local_tiles * (size_t)dcA->bsiz * (size_t)parsec_datadist_getsizeoftype(dcA->mtype));
    parsec_data_collection_set_key((parsec_data_collection_t *)dcA, "A");
    parsec_data_collection_t *A = (parsec_data_collection_t *)dcA;
    parsec_dtd_data_collection_init(A);

    rc = parsec_context_add_taskpool(parsec, dtd_tp);
    PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");
    rc = parsec_context_start(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_start");

    parsec_task_class_t *add_tc = parsec_dtd_create_task_class(dtd_tp, "Add",
                                        sizeof(int), PARSEC_VALUE | PARSEC_AFFINITY,
                                        PASSED_BY_REF, PARSEC_INOUT | TILE_FULL,
                                        PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(dtd_tp, add_tc, PARSEC_DEV_CUDA, gpu_add_kernel);

    for( int t = 0; t < nb_tiles; t++ ) {
        int key = A->data_key(A, t, 0);
        parsec_dtd_tile_t *tile = PARSEC_DTD_TILE_OF_KEY(A, key);
        int owner = (int)A->rank_of_key(A, key);
        int writer = (t % 4 < 2) ? owner : (owner + 1) % world;
        assert(owner == t % world);
        for( int w = 0; w < NB_WRITES; w++ ) {
            int last_pushout = (w == NB_WRITES - 1) && (t % 2);
            parsec_dtd_insert_task_with_task_class(dtd_tp, add_tc, 0, PARSEC_DEV_CUDA,
                                                   PARSEC_DTD_EMPTY_FLAG, &writer,
                                                   last_pushout ? PARSEC_PUSHOUT : PARSEC_DTD_EMPTY_FLAG, tile,
                                                   PARSEC_DTD_ARG_END);
        }
        if( 0 == t % 3 ) {
            parsec_dtd_data_flush(dtd_tp, tile);
        }
    }
    parsec_dtd_data_flush_all(dtd_tp, A);
    rc = parsec_taskpool_wait(dtd_tp);
    PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait");
    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");

    for( int t = 0; t < nb_tiles; t++ ) {
        int key = A->data_key(A, t, 0);
        if( (int)A->rank_of_key(A, key) != rank ) continue;
        parsec_data_t *data = A->data_of_key(A, key);
        int *ptr = PARSEC_DATA_COPY_GET_PTR(parsec_data_get_copy(data, 0));
        checked++;
        for( int i = 0; i < ints_per_tile; i++ ) {
            if( NB_WRITES != ptr[i] ) {
                if( 0 == wrong[t % 4] ) {
                    fprintf(stderr, "rank %d: tile %d holds %d at %d, expected %d\n", rank, t, ptr[i], i, NB_WRITES);
                }
                wrong[t % 4]++;
                break;
            }
        }
    }
    failed = wrong[0] + wrong[1] + wrong[2] + wrong[3];
    printf("rank %d of %d: %d tiles checked, wrong after a last GPU write without PARSEC_PUSHOUT: %d written here, "
           "%d written on the next rank; with PARSEC_PUSHOUT: %d written here, %d on the next rank: %s\n",
           rank, world, checked, wrong[0], wrong[2], wrong[1], wrong[3], failed ? "FAILED" : "passed");

    /* Only rank 0 reports a failure through its exit code: a launcher seeing
     * several ranks fail at once can get stuck tearing the job down. */
    rc = parsec_tests_allreduce(parsec, NULL, &failed, 1, parsec_datatype_int_t, PARSEC_TESTS_REDUCE_SUM);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_allreduce");

    parsec_dtd_task_class_release(dtd_tp, add_tc);
    parsec_taskpool_free(dtd_tp);
    parsec_dtd_data_collection_fini(A);
    free_data(dcA);
    parsec_dtd_free_arena_datatype(parsec, TILE_FULL);
    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
    if( 0 != rank ) return 0;
    return failed ? 1 : 0;
}
