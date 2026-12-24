/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

/* A writer on another rank stays known for as long as the local reader before
 * it waits.
 *
 * Rank 0 owns a tile and writes it three times; rank 1 reads it between the
 * first and the second write. On rank 1 the three writers are placeholders,
 * and the reader waits for the data of the first one. When that data arrives,
 * the runtime releases the reader and goes on to what follows it, the
 * placeholder of the second writer, to find where the readers end. That
 * placeholder is held as the last writer of the tile, but only until the third
 * writer is inserted. It needs a reference of its own for as long as the reader
 * waits: without one it goes back to its mempool, and the runtime later reads a
 * free task, or the task that was given its memory in the meantime.
 *
 * The first writer cannot run before rank 1 has inserted every task: it also
 * reads a tile of rank 1, which a task holds there until the insertions are
 * done. Rank 1 then looks at the placeholder of the second writer, which must
 * still be referenced. After that everything runs to the end: the reader sees
 * the value of the first writer, the tile ends with the value of the third,
 * and the taskpool completes, which it does not if the reference is never
 * given back.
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

#define FIRST_VALUE   1
#define SECOND_VALUE  2
#define THIRD_VALUE   3

static int TILE_FULL;
static _Atomic int insertions_done;
static _Atomic int failures;
static _Atomic int reads_done;

/* Holds its tile until this rank has inserted every task */
static int
hold_tile(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    (void)es;
    int *held;

    parsec_dtd_unpack_args(this_task, &held);
    while( !atomic_load(&insertions_done) ) {
        usleep(100);
    }
    *held = 0;
    return PARSEC_HOOK_RETURN_DONE;
}

static int
first_write(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    (void)es;
    int *data, *held;

    parsec_dtd_unpack_args(this_task, &data, &held);
    *data = FIRST_VALUE;
    return PARSEC_HOOK_RETURN_DONE;
}

static int
write_value(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    (void)es;
    int value;
    int *data;

    parsec_dtd_unpack_args(this_task, &value, &data);
    *data = value;
    return PARSEC_HOOK_RETURN_DONE;
}

static int
read_first_value(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    (void)es;
    int rank;
    int *data;

    parsec_dtd_unpack_args(this_task, &rank, &data);
    if( FIRST_VALUE != *data ) {
        parsec_output(0, "[%d] the reader found %d instead of %d\n", rank, *data, FIRST_VALUE);
        atomic_fetch_add(&failures, 1);
    }
    atomic_fetch_add(&reads_done, 1);
    return PARSEC_HOOK_RETURN_DONE;
}

static parsec_dtd_task_t *
last_writer_of(parsec_dtd_tile_t *tile)
{
    parsec_dtd_task_t *task;

    parsec_dtd_last_user_lock(&tile->last_user);
    task = tile->last_writer.task;
    parsec_dtd_last_user_unlock(&tile->last_user);
    return task;
}

int main(int argc, char **argv)
{
    parsec_context_t *parsec;
    parsec_taskpool_t *dtd_tp;
    parsec_tiled_matrix_t *dcA;
    parsec_dtd_task_t *second_writer = NULL;
    int rank, world, rc, failed;
    int cores = -1;

    if( (argc > 1) && (argv[1][0] != '-') ) {
        cores = atoi(argv[1]);
    }

    rc = parsec_tests_context_init(cores, PARSEC_TEST_THREAD_SERIALIZED,
                                   &argc, &argv, &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");

    const int writer_rank = 0;
    const int reader_rank = 1 % world;

    parsec_arena_datatype_t *adt = parsec_matrix_adt_new_rect(parsec_datatype_int32_t, 1, 1, 1);
    rc = parsec_dtd_attach_arena_datatype(parsec, adt, &TILE_FULL);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_attach_arena_datatype");

    /* tile i of the matrix lives on rank i % world */
    dcA = create_and_distribute_data(rank, world, 1, 2 * world);
    parsec_data_collection_t *A = (parsec_data_collection_t *)dcA;
    parsec_data_collection_set_key(A, "A");
    parsec_dtd_data_collection_init(A);

    const parsec_data_key_t written_key = A->data_key(A, writer_rank, 0);
    const parsec_data_key_t held_key    = A->data_key(A, world + reader_rank, 0);
    if( ((int)A->rank_of_key(A, written_key) != writer_rank) ||
        ((int)A->rank_of_key(A, held_key) != reader_rank) ) {
        parsec_output(0, "[%d] the tiles are not where the test expects them\n", rank);
        parsec_tests_abort(parsec, 1);
    }
    if( rank == writer_rank ) {
        *(int *)PARSEC_DATA_COPY_GET_PTR(A->data_of_key(A, written_key)->device_copies[0]) = 0;
    }

    rc = parsec_context_start(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_start");

    dtd_tp = parsec_dtd_taskpool_new();
    rc = parsec_context_add_taskpool(parsec, dtd_tp);
    PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");

    parsec_dtd_tile_t *written = PARSEC_DTD_TILE_OF_KEY(A, written_key);
    parsec_dtd_tile_t *held    = PARSEC_DTD_TILE_OF_KEY(A, held_key);
    int second_value = SECOND_VALUE, third_value = THIRD_VALUE;

    parsec_dtd_insert_task(dtd_tp, hold_tile, 0, PARSEC_DEV_CPU, "hold_tile",
                           PASSED_BY_REF, held, PARSEC_INOUT | TILE_FULL | PARSEC_AFFINITY,
                           PARSEC_DTD_ARG_END);
    parsec_dtd_insert_task(dtd_tp, first_write, 0, PARSEC_DEV_CPU, "first_write",
                           PASSED_BY_REF, written, PARSEC_INOUT | TILE_FULL | PARSEC_AFFINITY,
                           PASSED_BY_REF, held,    PARSEC_INPUT | TILE_FULL,
                           PARSEC_DTD_ARG_END);
    parsec_dtd_insert_task(dtd_tp, read_first_value, 0, PARSEC_DEV_CPU, "read_first_value",
                           sizeof(int), &reader_rank, PARSEC_VALUE | PARSEC_AFFINITY,
                           PASSED_BY_REF, written, PARSEC_INPUT | TILE_FULL,
                           PARSEC_DTD_ARG_END);
    parsec_dtd_insert_task(dtd_tp, write_value, 0, PARSEC_DEV_CPU, "write_value",
                           sizeof(int), &second_value, PARSEC_VALUE,
                           PASSED_BY_REF, written, PARSEC_INOUT | TILE_FULL | PARSEC_AFFINITY,
                           PARSEC_DTD_ARG_END);
    if( (rank == reader_rank) && (reader_rank != writer_rank) ) {
        second_writer = last_writer_of(written);
    }
    parsec_dtd_insert_task(dtd_tp, write_value, 0, PARSEC_DEV_CPU, "write_value",
                           sizeof(int), &third_value, PARSEC_VALUE,
                           PASSED_BY_REF, written, PARSEC_INOUT | TILE_FULL | PARSEC_AFFINITY,
                           PARSEC_DTD_ARG_END);
    if( NULL != second_writer ) {
        /* The reader still waits: the first writer waits for the tile held here. A task that
         * is referenced by nothing but its mempool has a count of one. */
        int32_t references = ((parsec_object_t *)second_writer)->obj_reference_count;
        if( references < 2 ) {
            parsec_output(0, "[%d] the second writer was released (%d reference) while the reader "
                          "before it waits for the data of the first one\n", rank, (int)references);
            atomic_fetch_add(&failures, 1);
        }
    }
    atomic_store(&insertions_done, 1);

    parsec_dtd_data_flush_all(dtd_tp, A);
    rc = parsec_taskpool_wait(dtd_tp);
    PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait");
    parsec_taskpool_free(dtd_tp);

    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");

    if( rank == writer_rank ) {
        int value = *(int *)PARSEC_DATA_COPY_GET_PTR(A->data_of_key(A, written_key)->device_copies[0]);
        if( THIRD_VALUE != value ) {
            parsec_output(0, "[%d] the tile ends with %d instead of %d\n", rank, value, THIRD_VALUE);
            atomic_fetch_add(&failures, 1);
        }
    }
    if( (rank == reader_rank) && (1 != atomic_load(&reads_done)) ) {
        parsec_output(0, "[%d] %d readers ran instead of 1\n", rank, atomic_load(&reads_done));
        atomic_fetch_add(&failures, 1);
    }

    /* Only rank 0 reports a failure through its exit code */
    failed = atomic_load(&failures);
    rc = parsec_tests_allreduce(parsec, NULL, &failed, 1, parsec_datatype_int_t, PARSEC_TESTS_REDUCE_SUM);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_allreduce");

    parsec_dtd_data_collection_fini(A);
    free_data(dcA);
    parsec_dtd_free_arena_datatype(parsec, TILE_FULL);
    parsec_tests_context_fini(&parsec);

    return ((0 == rank) && (0 != failed)) ? 1 : 0;
}
