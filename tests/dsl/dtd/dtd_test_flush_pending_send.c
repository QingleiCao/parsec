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
 *     chain broadcast, the default).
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
    int rank, world, rc, mode = 0;

    if( (argc > 1) && (argv[1][0] != '-') ) mode = atoi(argv[1]);

    /* One thread inserts, and another one has to run the tasks meanwhile */
    rc = parsec_tests_context_init(2, PARSEC_TEST_THREAD_SERIALIZED,
                                   &argc, &argv, &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");
    if( world < 3 + mode ) {
        parsec_fatal("mode %d needs %d ranks\n", mode, 3 + mode);
    }

    const int first  = 0;
    const int second = 1;
    const int owner  = (0 == mode) ? first : 2;
    const int reader = 2 + mode;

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

    rc = parsec_context_start(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_start");

    for( int round = 0, reads = 0; round < NB_ROUNDS; round++ ) {
        parsec_taskpool_t *tp = parsec_dtd_taskpool_new();
        rc = parsec_context_add_taskpool(parsec, tp);
        PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");
        parsec_dtd_tile_t *tile = PARSEC_DTD_TILE_OF_KEY(A, key);

        insert(tp, write_tile, "first_writer", first, 2 * round + 1, tile, PARSEC_INOUT);
        if( owner != first ) {
            /* gives the owner a reason to receive version 1 */
            insert(tp, read_tile, "owner_reads", owner, 2 * round + 1, tile, PARSEC_INPUT);
            if( owner == rank ) wait_for(&reads_done, ++reads);
        }
        if( reader == rank ) usleep(READER_DELAY_US);
        insert(tp, read_tile, "late_reader", reader, 2 * round + 1, tile, PARSEC_INPUT);
        if( reader == rank ) wait_for(&reads_done, ++reads);
        if( (0 == mode) && (owner == rank) ) {
            wait_for(&writes_done, round + 1);
            usleep(WRITER_DELAY_US);
        }
        insert(tp, write_tile, "second_writer", second, 2 * round + 2, tile, PARSEC_INOUT);
        parsec_dtd_data_flush(tp, tile);

        rc = parsec_taskpool_wait(tp);
        PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait");
        parsec_taskpool_free(tp);
        if( owner == rank ) check_tile("the matrix", matrix, 2 * round + 2);
    }

    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");

    parsec_dtd_data_collection_fini(A);
    free_data(dcA);
    parsec_dtd_free_arena_datatype(parsec, TILE_FULL);

    rc = (0 != atomic_load(&wrong_values));
    parsec_tests_context_fini(&parsec);
    return rc;
}
