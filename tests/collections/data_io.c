/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

/*
 * parsec_tiled_matrix_data_write() then parsec_tiled_matrix_data_read(): each
 * process writes its part of a matrix, clears it, reads it back and compares
 * it. The matrix has partial tiles in its last row and column, a tile or a
 * LAPACK storage, and each element type in turn. The bytes behind the local
 * part must not change.
 */

#include "parsec/runtime.h"
#include "parsec/data_dist/matrix/two_dim_rectangle_cyclic.h"
#include "tests/tests_runtime.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define M 35
#define N 37
#define B 8
#define GUARD 256

static const struct { parsec_matrix_type_t type; const char *name; } types[] = {
    { PARSEC_MATRIX_BYTE, "byte" },
    { PARSEC_MATRIX_INTEGER, "integer" },
    { PARSEC_MATRIX_FLOAT, "float" },
    { PARSEC_MATRIX_DOUBLE, "double" },
    { PARSEC_MATRIX_COMPLEX_FLOAT, "complex float" },
    { PARSEC_MATRIX_COMPLEX_DOUBLE, "complex double" },
};

/* The elements of a dimension of `size` that process `me` of `procs` stores */
static int local_elements(int size, int procs, int me)
{
    int e, count = 0;
    for( e = 0; e < size; e++ ) count += ((e / B) % procs) == me;
    return count;
}

static unsigned char value(size_t byte, int rank)
{
    return (unsigned char)(1 + (byte * 7 + byte / 251 + rank) % 200);
}

static int round_trip(parsec_matrix_block_cyclic_t *dc, const char *what, int rank)
{
    size_t bytes = (size_t)dc->super.llm * dc->super.lln * parsec_datadist_getsizeoftype(dc->super.mtype);
    unsigned char *mat = malloc(bytes + GUARD);
    char filename[64];
    int rc, nb_errors = 0;
    size_t b;

    snprintf(filename, sizeof(filename), "data_io.%d.%ld.dat", rank, (long)getpid());
    for( b = 0; b < bytes + GUARD; b++ ) mat[b] = value(b, rank);
    dc->mat = mat;

    rc = parsec_tiled_matrix_data_write(&dc->super, filename);
    if( PARSEC_SUCCESS != rc ) {
        fprintf(stderr, "rank %d, %s: write returned %d\n", rank, what, rc);
        nb_errors++;
    }
    memset(mat, 0, bytes);
    rc = parsec_tiled_matrix_data_read(&dc->super, filename);
    if( PARSEC_SUCCESS != rc ) {
        fprintf(stderr, "rank %d, %s: read returned %d\n", rank, what, rc);
        nb_errors++;
    }
    for( b = 0; b < bytes + GUARD; b++ ) {
        if( mat[b] != value(b, rank) ) {
            fprintf(stderr, "rank %d, %s: byte %zu of %zu is %d, expected %d\n",
                    rank, what, b, bytes, mat[b], value(b, rank));
            nb_errors++;
            break;
        }
    }
    (void)unlink(filename);
    dc->mat = NULL;
    parsec_tiled_matrix_destroy(&dc->super);
    free(mat);
    return nb_errors;
}

int main(int argc, char *argv[])
{
    parsec_context_t *parsec;
    parsec_matrix_block_cyclic_t dc;
    int rc, rank = 0, world = 1, P, Q, nb_errors = 0;
    char what[64];

    rc = parsec_tests_context_init(1, PARSEC_TEST_THREAD_SERIALIZED,
                                   &argc, &argv, &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");
    P = (0 == world % 2) ? 2 : 1;
    Q = world / P;

    for( size_t t = 0; t < sizeof(types) / sizeof(types[0]); t++ ) {
        parsec_matrix_block_cyclic_init(&dc, types[t].type, PARSEC_MATRIX_TILE, rank,
                                        B, B, M, N, 0, 0, M, N, P, Q, 1, 1, 0, 0);
        snprintf(what, sizeof(what), "tile storage, %s", types[t].name);
        nb_errors += round_trip(&dc, what, rank);

        parsec_matrix_block_cyclic_lapack_init(&dc, types[t].type, PARSEC_MATRIX_LAPACK, rank,
                                               B, B, M, N, 0, 0, M, N, P, Q, 1, 1, 0, 0,
                                               local_elements(M, P, rank / Q),
                                               local_elements(N, Q, rank % Q));
        snprintf(what, sizeof(what), "LAPACK storage, %s", types[t].name);
        nb_errors += round_trip(&dc, what, rank);
    }
    printf("data_io: rank %d of %d (%dx%d grid): %d errors\n", rank, world, P, Q, nb_errors);

    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
    return (0 == nb_errors) ? EXIT_SUCCESS : EXIT_FAILURE;
}
