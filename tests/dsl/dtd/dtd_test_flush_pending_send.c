/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

/* A flush while an older version of the tile is still being sent.
 *
 * The owner of a tile sends version 1 of it to a reader on another rank, from
 * the memory of the matrix. In the meantime another rank writes version 2, and
 * the flush brings it back to the owner. The flush must not write version 2 in
 * the matrix before version 1 has left, or the reader gets the wrong version.
 *
 * The reader's rank inserts its task late, and a message is only fetched once
 * the task it is for is inserted. The tiles are too large to travel with the
 * activation, so version 1 is pending on the owner until then, while version 2
 * is back long before.
 *
 * The first argument is the mode:
 *  0  the owner writes version 1 in the matrix. The second writer is inserted
 *     once version 1 is on its way to the reader, so each of them gets a
 *     message of its own (3 ranks);
 *  1  version 1 comes from another rank, the owner receives it in the memory
 *     of the matrix and forwards it to the reader (4 ranks, in the order of the
 *     chain broadcast, the default);
 *  2  as 0, but the owner writes version 1 on its GPU, in a buffer the
 *     application attached to the tile. An engine that reads the memory of the
 *     GPU sends it from there, and the flush refreshes that buffer too
 *     (3 ranks, CUDA).
 */

#include "parsec/runtime.h"

#include <stdatomic.h>
#include <stdlib.h>
#include <stdio.h>
#include <unistd.h>

#include "tests/tests_data.h"
#include "tests/tests_runtime.h"
#include "parsec/interfaces/dtd/insert_function_internal.h"
#include "parsec/utils/debug.h"
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
#include <cuda_runtime.h>
#include "parsec/mca/device/cuda/device_cuda.h"
#endif  /* defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) */

#define TILE_SIZE       8192    /* double complex: 128 KB */
#define NB_ROUNDS       10
#define READER_DELAY_US 50000   /* how late the reader is inserted */
#define WRITER_DELAY_US 10000   /* for the first writer to complete, once its body ran */

static int TILE_FULL;
static _Atomic int wrong_values;
static _Atomic int reads_done;
static _Atomic int writes_done;

static void
check_tile(const char *who, const double *data, double expected)
{
    for( int k = 0; k < 2 * TILE_SIZE; k++ ) {
        if( data[k] != expected ) {
            parsec_output(0, "%s found %g at word %d instead of %g\n", who, data[k], k, expected);
            atomic_fetch_add(&wrong_values, 1);
            return;
        }
    }
}

static int
write_tile(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    int rank, version;
    double *data;

    (void)es;
    parsec_dtd_unpack_args(this_task, &rank, &version, &data);
    check_tile("a writer", data, version - 1);
    for( int k = 0; k < 2 * TILE_SIZE; k++ ) data[k] = version;
    atomic_fetch_add(&writes_done, 1);
    return PARSEC_HOOK_RETURN_DONE;
}

static int
read_tile(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    int rank, version;
    double *data;

    (void)es;
    parsec_dtd_unpack_args(this_task, &rank, &version, &data);
    check_tile("a reader", data, version);
    atomic_fetch_add(&reads_done, 1);
    return PARSEC_HOOK_RETURN_DONE;
}

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
#define TILE_BYTES (2 * TILE_SIZE * sizeof(double))
#define CHECK_CUDA(call) PARSEC_CUDA_CHECK_ERROR(#call, (call), { parsec_fatal("CUDA operation failed"); })

static double *staging;                 /* pinned: what the GPU task copies into the tile */
static double *gpu_buffer;              /* attached to the tile */
static parsec_data_copy_t *gpu_copy;

static int
write_tile_on_cuda(parsec_device_gpu_module_t *device, parsec_gpu_task_t *gpu_task,
                   parsec_gpu_exec_stream_t *stream)
{
    int version;
    double *data;

    (void)device;
    parsec_dtd_unpack_args(gpu_task->ec, &version, &data);
    if( data != gpu_buffer ) {
        parsec_fatal("The GPU task received %p instead of the attached buffer %p", (void*)data, (void*)gpu_buffer);
    }
    for( int k = 0; k < 2 * TILE_SIZE; k++ ) staging[k] = version;
    CHECK_CUDA(cudaMemcpyAsync(data, staging, TILE_BYTES, cudaMemcpyHostToDevice,
                               ((parsec_cuda_exec_stream_t *)stream)->cuda_stream));
    atomic_fetch_add(&writes_done, 1);
    return PARSEC_HOOK_RETURN_DONE;
}

/* Attach a buffer on the first GPU of this rank to the tile. Return the index of the GPU, 0 if there is none */
static int
attach_gpu_buffer(parsec_data_t *tile, parsec_datatype_t dtt)
{
    for( uint32_t i = 1; i < parsec_nb_devices; i++ ) {
        parsec_device_module_t *device = parsec_mca_device_get(i);
        if( (NULL == device) || (PARSEC_DEV_CUDA != device->type) ) continue;
        CHECK_CUDA(cudaSetDevice(((parsec_device_cuda_module_t *)device)->cuda_index));
        CHECK_CUDA(cudaMalloc((void**)&gpu_buffer, TILE_BYTES));
        CHECK_CUDA(cudaMallocHost((void**)&staging, TILE_BYTES));
        gpu_copy = parsec_data_copy_new(tile, i, dtt, 0);
        if( NULL == gpu_copy ) parsec_fatal("Could not attach the GPU buffer");
        gpu_copy->device_private = gpu_buffer;
        return i;
    }
    return 0;
}

static void
check_and_detach_gpu_buffer(parsec_data_t *tile, int gpu, double expected)
{
    CHECK_CUDA(cudaMemcpy(staging, gpu_buffer, TILE_BYTES, cudaMemcpyDeviceToHost));
    check_tile("the GPU buffer", staging, expected);
    int rc = parsec_data_copy_detach(tile, gpu_copy, gpu);
    PARSEC_CHECK_ERROR(rc, "parsec_data_copy_detach");
    parsec_data_copy_release(gpu_copy);
    CHECK_CUDA(cudaFree(gpu_buffer));
    CHECK_CUDA(cudaFreeHost(staging));
}
#endif  /* defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) */

static void
insert(parsec_taskpool_t *tp, parsec_dtd_funcptr_t *body, const char *name,
       int where, int version, parsec_dtd_tile_t *tile, int access)
{
    parsec_dtd_insert_task(tp, body, 0, PARSEC_DEV_CPU, name,
                           sizeof(int), &where,   PARSEC_VALUE | PARSEC_AFFINITY,
                           sizeof(int), &version, PARSEC_VALUE,
                           PASSED_BY_REF, tile, access | TILE_FULL,
                           PARSEC_DTD_ARG_END);
}

/* Go on only once the bodies of nb tasks of this rank ran */
static void
wait_for(_Atomic int *done, int nb)
{
    while( atomic_load(done) < nb ) usleep(100);
}

int main(int argc, char **argv)
{
    parsec_context_t *parsec;
    parsec_tiled_matrix_t *dcA;
    double *matrix = NULL;
    int rank, world, rc, mode = 0, gpu = 0;

    if( (argc > 1) && (argv[1][0] != '-') ) {
        mode = atoi(argv[1]);
        /* PaRSEC reads its options up to the first argument it does not know */
        for( int k = 1; k < argc; k++ ) argv[k] = argv[k + 1];
        argc--;
    }

    /* One thread inserts, and another one has to run the tasks meanwhile */
    rc = parsec_tests_context_init(2, PARSEC_TEST_THREAD_SERIALIZED,
                                   &argc, &argv, &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");
    if( world < ((1 == mode) ? 4 : 3) ) {
        parsec_fatal("mode %d needs %d ranks\n", mode, (1 == mode) ? 4 : 3);
    }

    const int first  = 0;
    const int second = 1;
    const int owner  = (1 == mode) ? 2 : first;
    const int reader = (1 == mode) ? 3 : 2;

    parsec_arena_datatype_t *adt = parsec_matrix_adt_new_rect(parsec_datatype_double_complex_t, TILE_SIZE, 1, TILE_SIZE);
    rc = parsec_dtd_attach_arena_datatype(parsec, adt, &TILE_FULL);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_attach_arena_datatype");

    /* one tile per rank: the tile of a rank has its number */
    dcA = create_and_distribute_data(rank, world, TILE_SIZE, world);
    parsec_data_collection_t *A = (parsec_data_collection_t *)dcA;
    parsec_data_collection_set_key(A, "A");
    parsec_dtd_data_collection_init(A);
    parsec_data_key_t key = A->data_key(A, owner, 0);
    if( owner == rank ) {
        matrix = PARSEC_DATA_COPY_GET_PTR(A->data_of_key(A, key)->device_copies[0]);
        for( int k = 0; k < 2 * TILE_SIZE; k++ ) matrix[k] = 0.0;
    }
    if( 2 == mode ) {
        int found;
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
        if( owner == rank ) gpu = attach_gpu_buffer(A->data_of_key(A, key), A->default_dtt);
#endif  /* defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) */
        rc = parsec_tests_allreduce(parsec, &gpu, &found, 1, parsec_datatype_int_t, PARSEC_TESTS_REDUCE_SUM);
        PARSEC_CHECK_ERROR(rc, "parsec_tests_allreduce");
        if( 0 == found ) {
            parsec_output(0, "mode 2 needs a CUDA device on the owner of the tile: skipping\n");
            parsec_dtd_data_collection_fini(A);
            free_data(dcA);
            parsec_dtd_free_arena_datatype(parsec, TILE_FULL);
            parsec_tests_context_fini(&parsec);
            return -PARSEC_ERR_DEVICE;
        }
    }

    rc = parsec_context_start(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_start");

    for( int round = 0, reads = 0; round < NB_ROUNDS; round++ ) {
        parsec_taskpool_t *tp = parsec_dtd_taskpool_new();
        rc = parsec_context_add_taskpool(parsec, tp);
        PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");
        parsec_dtd_tile_t *tile = PARSEC_DTD_TILE_OF_KEY(A, key);

        parsec_task_class_t *on_gpu = NULL;
        if( 2 == mode ) {
            int version = 2 * round + 1;
            on_gpu = parsec_dtd_create_task_class(tp, "first_writer_on_gpu",
                                                  sizeof(int), PARSEC_VALUE,
                                                  PASSED_BY_REF, PARSEC_INOUT | TILE_FULL | PARSEC_AFFINITY,
                                                  PARSEC_DTD_ARG_END);
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
            rc = parsec_dtd_task_class_add_chore(tp, on_gpu, PARSEC_DEV_CUDA, write_tile_on_cuda);
            PARSEC_CHECK_ERROR(rc, "parsec_dtd_task_class_add_chore");
#endif  /* defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) */
            parsec_dtd_insert_task_with_task_class(tp, on_gpu, 0, PARSEC_DEV_CUDA,
                                                   PARSEC_DTD_EMPTY_FLAG, &version,
                                                   PARSEC_DTD_EMPTY_FLAG, tile, PARSEC_DTD_ARG_END);
        } else {
            insert(tp, write_tile, "first_writer", first, 2 * round + 1, tile, PARSEC_INOUT);
        }
        if( owner != first ) {
            /* gives the owner a reason to receive version 1 */
            insert(tp, read_tile, "owner_reads", owner, 2 * round + 1, tile, PARSEC_INPUT);
            if( owner == rank ) wait_for(&reads_done, ++reads);
        }
        if( reader == rank ) usleep(READER_DELAY_US);
        insert(tp, read_tile, "late_reader", reader, 2 * round + 1, tile, PARSEC_INPUT);
        if( reader == rank ) wait_for(&reads_done, ++reads);
        if( (1 != mode) && (owner == rank) ) {
            wait_for(&writes_done, round + 1);
            usleep(WRITER_DELAY_US);
        }
        insert(tp, write_tile, "second_writer", second, 2 * round + 2, tile, PARSEC_INOUT);
        parsec_dtd_data_flush(tp, tile);

        rc = parsec_taskpool_wait(tp);
        PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait");
        if( NULL != on_gpu ) parsec_dtd_task_class_release(tp, on_gpu);
        parsec_taskpool_free(tp);
        if( owner == rank ) check_tile("the matrix", matrix, 2 * round + 2);
    }

    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");

    parsec_dtd_data_collection_fini(A);
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
    if( 0 != gpu ) check_and_detach_gpu_buffer(A->data_of_key(A, key), gpu, 2 * NB_ROUNDS);
#endif  /* defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) */
    free_data(dcA);
    parsec_dtd_free_arena_datatype(parsec, TILE_FULL);

    rc = (0 != atomic_load(&wrong_values));
    parsec_tests_context_fini(&parsec);
    return rc;
}
