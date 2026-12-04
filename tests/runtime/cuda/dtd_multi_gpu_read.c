/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

/* A DTD task on one GPU reads what a task on another GPU wrote (issue #878).
 *
 * Tile X is written on the first GPU and tile Y on the second: the preferred
 * device of each tile steers its writers there. Each step k does:
 *
 *   R1  on the second GPU:  Y += X   (sees X = k)
 *   W   on the first GPU:   X += 1   (X = k + 1)
 *   R2  on the second GPU:  Y += X   (must see X = k + 1)
 *   C   on the CPU, on the steps where W pushes X out: reads X (k + 1)
 *
 * R1 leaves the second GPU with a copy of X at the version before W. R2 must be
 * handed the copy W wrote, at the version W gave it. When it is handed the host
 * copy instead, which W did not change, the second GPU finds its own copy at
 * the version it was told to expect, and R2 reads k.
 *
 * A flow written on a GPU reaches a CPU task through PARSEC_PUSHOUT: W pushes X
 * out on the steps followed by C, and the last step pushes both tiles out
 * before the flush, so the host holds the final values.
 *
 * The test needs two GPUs in the process (--mca device_cuda_enabled 2). With
 * fewer, or when no R2 ran on another GPU than its W, it exits with the skip
 * code (10, see SKIP_RETURN_CODE in tests/CMakeLists.txt).
 *
 * usage: dtd_multi_gpu_read [steps [trials]] [-- PaRSEC options]
 */

#include "parsec/runtime.h"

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

#define INTS_PER_TILE   256
#define SKIPPED_RETURN_CODE 10

enum { SEEN_R1 = 0, SEEN_R2 = 1, SEEN_C = 2, NB_SEEN = 3 };
static const char *seen_name[NB_SEEN] = { "R1", "R2", "C" };

static int nb_steps = 32;
static int *seen[NB_SEEN];   /* per step, the value of X a task saw (-1: not run, -2: not uniform) */
static int *gpu_of_w;        /* per step, the CUDA ordinal W ran on */
static int *gpu_of_r2;       /* per step, the CUDA ordinal R2 ran on */

static int uniform_value(const int *x)
{
    for( int i = 1; i < INTS_PER_TILE; i++ )
        if( x[i] != x[0] ) return -2;
    return x[0];
}

/* R1 and R2: Y += X on the device; record what X held */
static int gpu_accumulate(parsec_device_gpu_module_t *gpu_device,
                          parsec_gpu_task_t *gpu_task,
                          parsec_gpu_exec_stream_t *gpu_stream)
{
    parsec_task_t *this_task = gpu_task->ec;
    cudaStream_t stream = ((parsec_cuda_exec_stream_t *)gpu_stream)->cuda_stream;
    int step, which, *dy, *dx, x[INTS_PER_TILE], y[INTS_PER_TILE];

    /* The flows unpack as the memory on the device the task runs on */
    parsec_dtd_unpack_args(this_task, &step, &which, &dy, &dx);
    if( cudaSuccess != cudaMemcpyAsync(x, dx, sizeof(x), cudaMemcpyDeviceToHost, stream) ||
        cudaSuccess != cudaMemcpyAsync(y, dy, sizeof(y), cudaMemcpyDeviceToHost, stream) ||
        cudaSuccess != cudaStreamSynchronize(stream) ) {
        return PARSEC_HOOK_RETURN_ERROR;
    }
    seen[which][step] = uniform_value(x);
    if( SEEN_R2 == which ) gpu_of_r2[step] = ((parsec_device_cuda_module_t *)gpu_device)->cuda_index;
    for( int i = 0; i < INTS_PER_TILE; i++ ) y[i] += x[i];
    if( cudaSuccess != cudaMemcpyAsync(dy, y, sizeof(y), cudaMemcpyHostToDevice, stream) ||
        cudaSuccess != cudaStreamSynchronize(stream) ) {
        return PARSEC_HOOK_RETURN_ERROR;
    }
    return PARSEC_HOOK_RETURN_DONE;
}

/* W: X += 1 on the device */
static int gpu_increment(parsec_device_gpu_module_t *gpu_device,
                         parsec_gpu_task_t *gpu_task,
                         parsec_gpu_exec_stream_t *gpu_stream)
{
    parsec_task_t *this_task = gpu_task->ec;
    cudaStream_t stream = ((parsec_cuda_exec_stream_t *)gpu_stream)->cuda_stream;
    int step, *dx, x[INTS_PER_TILE];

    parsec_dtd_unpack_args(this_task, &step, &dx);
    if( cudaSuccess != cudaMemcpyAsync(x, dx, sizeof(x), cudaMemcpyDeviceToHost, stream) ||
        cudaSuccess != cudaStreamSynchronize(stream) ) {
        return PARSEC_HOOK_RETURN_ERROR;
    }
    for( int i = 0; i < INTS_PER_TILE; i++ ) x[i] += 1;
    if( cudaSuccess != cudaMemcpyAsync(dx, x, sizeof(x), cudaMemcpyHostToDevice, stream) ||
        cudaSuccess != cudaStreamSynchronize(stream) ) {
        return PARSEC_HOOK_RETURN_ERROR;
    }
    gpu_of_w[step] = ((parsec_device_cuda_module_t *)gpu_device)->cuda_index;
    return PARSEC_HOOK_RETURN_DONE;
}

/* C: read X on the CPU */
static int cpu_peek(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    int step, *x;
    (void)es;
    parsec_dtd_unpack_args(this_task, &step, &x);
    seen[SEEN_C][step] = uniform_value(x);
    return PARSEC_HOOK_RETURN_DONE;
}

int main(int argc, char **argv)
{
    parsec_context_t *parsec;
    int rank, world, rc, trials = 4, failed = 0, nb_gpus = 0, split = 0;
    parsec_device_module_t *gpus[2] = { NULL, NULL };

    /* The options of the test come first, those of PaRSEC after a -- */
    int nargs = argc, pargc = argc;
    char **pargv = argv;
    for( int i = 1; i < argc; i++ ) {
        if( 0 == strcmp(argv[i], "--") ) { nargs = i; pargc = argc - i; pargv = argv + i; break; }
    }
    if( nargs > 1 ) nb_steps = atoi(argv[1]);
    if( nargs > 2 ) trials = atoi(argv[2]);
    if( (nb_steps < 2) || (trials < 1) ) {
        fprintf(stderr, "usage: %s [steps (2 or more) [trials]] [-- PaRSEC options]\n", argv[0]);
        return 1;
    }

    rc = parsec_tests_context_init(-1, PARSEC_TEST_THREAD_SERIALIZED, &pargc, &pargv, &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");

    for( unsigned int i = 0; i < parsec_nb_devices; i++ ) {
        parsec_device_module_t *dev = parsec_mca_device_get(i);
        if( (NULL != dev) && (PARSEC_DEV_CUDA & dev->type) ) {
            if( nb_gpus < 2 ) gpus[nb_gpus] = dev;
            nb_gpus++;
        }
    }
    if( (1 != world) || (nb_gpus < 2) ) {
        printf("this test runs in one process with two GPUs; here %d processes, %d GPUs: skipped\n", world, nb_gpus);
        rc = parsec_tests_context_fini(&parsec);
        PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
        return SKIPPED_RETURN_CODE;
    }

    for( int s = 0; s < NB_SEEN; s++ ) seen[s] = malloc(nb_steps * sizeof(int));
    gpu_of_w  = malloc(nb_steps * sizeof(int));
    gpu_of_r2 = malloc(nb_steps * sizeof(int));

    for( int trial = 0; trial < trials; trial++ ) {
        int TILE_FULL, wrong = 0;
        parsec_tiled_matrix_t *dcA = create_and_distribute_data(rank, world, INTS_PER_TILE, 2);
        parsec_data_collection_t *A = (parsec_data_collection_t *)dcA;
        parsec_arena_datatype_t *adt;

        memset(((parsec_matrix_block_cyclic_t *)dcA)->mat, 0,
               (size_t)dcA->nb_local_tiles * (size_t)dcA->bsiz * (size_t)parsec_datadist_getsizeoftype(dcA->mtype));
        parsec_data_collection_set_key(A, "A");
        parsec_dtd_data_collection_init(A);
        adt = parsec_matrix_adt_new_rect(parsec_datatype_int32_t, INTS_PER_TILE, 1, INTS_PER_TILE);
        parsec_dtd_attach_arena_datatype(parsec, adt, &TILE_FULL);

        int key_x = A->data_key(A, 0, 0), key_y = A->data_key(A, 1, 0);
        parsec_advise_data_on_device(A->data_of_key(A, key_x), gpus[0]->device_index, PARSEC_DEV_DATA_ADVICE_PREFERRED_DEVICE);
        parsec_advise_data_on_device(A->data_of_key(A, key_y), gpus[1]->device_index, PARSEC_DEV_DATA_ADVICE_PREFERRED_DEVICE);
        for( int s = 0; s < NB_SEEN; s++ )
            for( int k = 0; k < nb_steps; k++ ) seen[s][k] = -1;
        for( int k = 0; k < nb_steps; k++ ) gpu_of_w[k] = gpu_of_r2[k] = -1;

        parsec_taskpool_t *tp = parsec_dtd_taskpool_new();
        rc = parsec_context_add_taskpool(parsec, tp);
        PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");
        rc = parsec_context_start(parsec);
        PARSEC_CHECK_ERROR(rc, "parsec_context_start");

        parsec_task_class_t *acc_tc = parsec_dtd_create_task_class(tp, "accumulate",
                                          sizeof(int), PARSEC_VALUE, sizeof(int), PARSEC_VALUE,
                                          PASSED_BY_REF, PARSEC_INOUT | TILE_FULL | PARSEC_AFFINITY,
                                          PASSED_BY_REF, PARSEC_INPUT | TILE_FULL,
                                          PARSEC_DTD_ARG_END);
        parsec_dtd_task_class_add_chore(tp, acc_tc, PARSEC_DEV_CUDA, gpu_accumulate);
        parsec_task_class_t *inc_tc = parsec_dtd_create_task_class(tp, "increment",
                                          sizeof(int), PARSEC_VALUE,
                                          PASSED_BY_REF, PARSEC_INOUT | TILE_FULL | PARSEC_AFFINITY,
                                          PARSEC_DTD_ARG_END);
        parsec_dtd_task_class_add_chore(tp, inc_tc, PARSEC_DEV_CUDA, gpu_increment);
        parsec_task_class_t *peek_tc = parsec_dtd_create_task_class(tp, "peek",
                                          sizeof(int), PARSEC_VALUE,
                                          PASSED_BY_REF, PARSEC_INPUT | TILE_FULL,
                                          PARSEC_DTD_ARG_END);
        parsec_dtd_task_class_add_chore(tp, peek_tc, PARSEC_DEV_CPU, cpu_peek);

        parsec_dtd_tile_t *X = PARSEC_DTD_TILE_OF_KEY(A, key_x);
        parsec_dtd_tile_t *Y = PARSEC_DTD_TILE_OF_KEY(A, key_y);
        for( int k = 0; k < nb_steps; k++ ) {
            int last = (k == nb_steps - 1), w_push = last || (k & 1);
            int r1 = SEEN_R1, r2 = SEEN_R2;
            parsec_dtd_insert_task_with_task_class(tp, acc_tc, 0, PARSEC_DEV_CUDA,
                                                   PARSEC_DTD_EMPTY_FLAG, &k, PARSEC_DTD_EMPTY_FLAG, &r1,
                                                   PARSEC_DTD_EMPTY_FLAG, Y, PARSEC_DTD_EMPTY_FLAG, X,
                                                   PARSEC_DTD_ARG_END);
            parsec_dtd_insert_task_with_task_class(tp, inc_tc, 0, PARSEC_DEV_CUDA,
                                                   PARSEC_DTD_EMPTY_FLAG, &k,
                                                   w_push ? PARSEC_PUSHOUT : PARSEC_DTD_EMPTY_FLAG, X,
                                                   PARSEC_DTD_ARG_END);
            parsec_dtd_insert_task_with_task_class(tp, acc_tc, 0, PARSEC_DEV_CUDA,
                                                   PARSEC_DTD_EMPTY_FLAG, &k, PARSEC_DTD_EMPTY_FLAG, &r2,
                                                   last ? PARSEC_PUSHOUT : PARSEC_DTD_EMPTY_FLAG, Y,
                                                   PARSEC_DTD_EMPTY_FLAG, X,
                                                   PARSEC_DTD_ARG_END);
            if( w_push ) {
                parsec_dtd_insert_task_with_task_class(tp, peek_tc, 0, PARSEC_DEV_CPU,
                                                       PARSEC_DTD_EMPTY_FLAG, &k, PARSEC_DTD_EMPTY_FLAG, X,
                                                       PARSEC_DTD_ARG_END);
            }
        }
        parsec_dtd_data_flush_all(tp, A);
        rc = parsec_taskpool_wait(tp);
        PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait");
        rc = parsec_context_wait(parsec);
        PARSEC_CHECK_ERROR(rc, "parsec_context_wait");
        parsec_dtd_task_class_release(tp, acc_tc);
        parsec_dtd_task_class_release(tp, inc_tc);
        parsec_dtd_task_class_release(tp, peek_tc);
        parsec_taskpool_free(tp);

        for( int k = 0; k < nb_steps; k++ ) {
            int expected[NB_SEEN] = { k, k + 1, ((k == nb_steps - 1) || (k & 1)) ? k + 1 : -1 };
            if( (gpu_of_w[k] >= 0) && (gpu_of_r2[k] >= 0) && (gpu_of_w[k] != gpu_of_r2[k]) ) split++;
            for( int s = 0; s < NB_SEEN; s++ ) {
                if( seen[s][k] == expected[s] ) continue;
                if( wrong < 8 )
                    printf("trial %d step %d: %s saw X = %d, expected %d (W on GPU %d, R2 on GPU %d)\n",
                           trial, k, seen_name[s], seen[s][k], expected[s], gpu_of_w[k], gpu_of_r2[k]);
                wrong++;
            }
        }
        /* The final values, on the host after the flush */
        int *x = PARSEC_DATA_COPY_GET_PTR(parsec_data_get_copy(A->data_of_key(A, key_x), 0));
        int *y = PARSEC_DATA_COPY_GET_PTR(parsec_data_get_copy(A->data_of_key(A, key_y), 0));
        if( uniform_value(x) != nb_steps ) {
            printf("trial %d: X holds %d on the host after the flush, expected %d\n", trial, uniform_value(x), nb_steps);
            wrong++;
        }
        if( uniform_value(y) != nb_steps * nb_steps ) {
            printf("trial %d: Y holds %d on the host after the flush, expected %d\n", trial, uniform_value(y), nb_steps * nb_steps);
            wrong++;
        }
        failed += wrong;

        parsec_dtd_data_collection_fini(A);
        parsec_dtd_free_arena_datatype(parsec, TILE_FULL);
        free_data(dcA);
    }

    printf("%d trials of %d steps: %d wrong values; %d steps had R2 on another GPU than W: %s\n",
           trials, nb_steps, failed, split,
           failed ? "FAILED" : (split ? "passed" : "skipped (no read across GPUs)"));
    for( int s = 0; s < NB_SEEN; s++ ) free(seen[s]);
    free(gpu_of_w);
    free(gpu_of_r2);
    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
    if( failed ) return 1;
    return split ? 0 : SKIPPED_RETURN_CODE;
}
