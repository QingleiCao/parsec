/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

/*
 * slm and sln of a block-cyclic matrix with LAPACK storage: the rows
 * (columns) of the submatrix A(i:i+m-1, j:j+n-1) that a process stores.
 * For each submatrix, grid and k-cyclicity below, the test plays every
 * process row (column) of the grid, compares slm (sln) with a count of the
 * rows (columns) whose tile the process owns, and checks that the counts of
 * all the process rows (columns) add up to m (n). No memory is allocated.
 */

#include "parsec/runtime.h"
#include "parsec/data_dist/matrix/two_dim_rectangle_cyclic.h"
#include "tests/tests_runtime.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

/* The elements of [start, start + size) whose tile of b elements belongs to
 * process `me` of `procs`, tiles dealt out k at a time */
static int expected(int start, int size, int b, int k, int procs, int me)
{
    int e, count = 0;
    for( e = start; e < start + size; e++ ) {
        if( ((e / b / k) % procs) == me ) count++;
    }
    return count;
}

int main(int argc, char *argv[])
{
    parsec_context_t *parsec;
    int rc, rank = 0, world = 1, nb_errors = 0, nb_checks = 0;
    int pargc = 0;
    char **pargv = NULL;
    /* mb, lm, i, m, P, kp: the column cases use the same values as nb, ln, j, n, Q, kq */
    const int cases[][6] = {
        { 4, 40,  0, 40, 1, 1 },
        { 4, 40,  6, 20, 1, 1 },  /* i > mb, not on a tile boundary */
        { 4, 40,  6, 20, 3, 1 },
        { 4, 40, 13, 26, 2, 1 },
        { 4, 40, 13, 26, 2, 2 },  /* k-cyclic */
        { 5, 57,  9, 41, 3, 2 },
        { 5, 57, 50,  1, 2, 1 },  /* one element */
        /* the last tile would end at 2^31: its end does not fit in an int */
        { 1 << 20, INT_MAX, INT_MAX - 1000, 1000, 2, 1 },
        { 1 << 20, INT_MAX, INT_MAX - (3 << 20), 3 << 20, 3, 2 },
    };

    for( int a = 1; a < argc; a++ ) {
        if( 0 == strcmp(argv[a], "--") ) {
            pargc = argc - a;
            pargv = argv + a;
            break;
        }
    }
    rc = parsec_tests_context_init(1, PARSEC_TEST_THREAD_SERIALIZED,
                                   &pargc, &pargv, &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");

    for( size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++ ) {
        const int b = cases[c][0], l = cases[c][1], s = cases[c][2], z = cases[c][3];
        const int P = cases[c][4], k = cases[c][5];
        int sum_rows = 0, sum_cols = 0;

        for( int r = 0; r < P; r++ ) {
            parsec_matrix_block_cyclic_t dc;
            int want;

            /* rows: process row r of a P x 1 grid */
            parsec_matrix_block_cyclic_init(&dc, PARSEC_MATRIX_DOUBLE, PARSEC_MATRIX_LAPACK, r,
                                            b, 3, l, 9, s, 0, z, 9, P, 1, k, 1, 0, 0);
            want = expected(s, z, b, k, P, r);
            nb_checks++;
            if( dc.super.slm != want ) {
                nb_errors++;
                fprintf(stderr, "case %zu, process row %d: slm is %d, expected %d\n", c, r, dc.super.slm, want);
            }
            sum_rows += dc.super.slm;
            parsec_tiled_matrix_destroy(&dc.super);

            /* columns: process column r of a 1 x P grid */
            parsec_matrix_block_cyclic_init(&dc, PARSEC_MATRIX_DOUBLE, PARSEC_MATRIX_LAPACK, r,
                                            3, b, 9, l, 0, s, 9, z, 1, P, 1, k, 0, 0);
            want = expected(s, z, b, k, P, r);
            nb_checks++;
            if( dc.super.sln != want ) {
                nb_errors++;
                fprintf(stderr, "case %zu, process column %d: sln is %d, expected %d\n", c, r, dc.super.sln, want);
            }
            sum_cols += dc.super.sln;
            parsec_tiled_matrix_destroy(&dc.super);
        }
        if( (sum_rows != z) || (sum_cols != z) ) {
            nb_errors++;
            fprintf(stderr, "case %zu: the process rows hold %d rows and the process columns %d columns, expected %d\n",
                    c, sum_rows, sum_cols, z);
        }
    }
    printf("lapack_extents: %d checks, %d errors\n", nb_checks, nb_errors);

    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
    return (0 == nb_errors) ? EXIT_SUCCESS : EXIT_FAILURE;
}
