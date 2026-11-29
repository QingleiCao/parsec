/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

/*
 * The local tiles of an SBC matrix: for patterns of size 2 to 7, basic and
 * extended, lower and upper storage, square and rectangular tile counts,
 * every process must count the tiles of the stored triangle that rank_of
 * gives it, and data_of must place each in the slot of its rank in
 * triangular column-major order. The test plays every process; no memory
 * is allocated.
 */

#include "parsec/runtime.h"
#include "parsec/data_dist/matrix/sbc.h"
#include "tests/tests_runtime.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int nb_errors = 0, nb_checks = 0;

static void check(int r, int nodes, int uplo, int mt, int nt)
{
    for( int me = 0; me < nodes; me++ ) {
        parsec_matrix_sbc_t dc;
        parsec_data_collection_t *d = &dc.super.super;
        int expected = 0;

        if( PARSEC_SUCCESS != parsec_matrix_sbc_init(&dc, PARSEC_MATRIX_DOUBLE, me, 2, 2, 2 * mt, 2 * nt,
                                                     0, 0, 2 * mt, 2 * nt, nodes, r, uplo) ) {
            nb_errors++;
            fprintf(stderr, "r %d, %d nodes: init failed\n", r, nodes);
            return;
        }
        for( int n = 0; n < nt; n++ ) {
            int first = (PARSEC_MATRIX_UPPER == uplo) ? 0 : n;
            int last  = (PARSEC_MATRIX_UPPER == uplo) ? n : mt - 1;
            if( last > mt - 1 ) last = mt - 1;
            for( int m = first; m <= last; m++ ) {
                parsec_data_t *data;
                if( d->rank_of(d, m, n) != (uint32_t)me ) continue;
                data = d->data_of(d, m, n);
                nb_checks++;
                if( (expected >= dc.super.nb_local_tiles) || (dc.super.data_map[expected] != data) ) {
                    nb_errors++;
                    if( nb_errors <= 10 )
                        fprintf(stderr, "r %d, %d nodes, %s, %d x %d tiles, process %d: tile (%d, %d) is not in slot %d\n",
                                r, nodes, (PARSEC_MATRIX_UPPER == uplo) ? "upper" : "lower", mt, nt, me, m, n, expected);
                }
                expected++;
            }
        }
        nb_checks++;
        if( expected != dc.super.nb_local_tiles ) {
            nb_errors++;
            fprintf(stderr, "r %d, %d nodes, %s, %d x %d tiles, process %d: %d local tiles counted, rank_of gives %d\n",
                    r, nodes, (PARSEC_MATRIX_UPPER == uplo) ? "upper" : "lower", mt, nt, me,
                    dc.super.nb_local_tiles, expected);
        }
        parsec_tiled_matrix_destroy(&dc.super);
    }
}

int main(int argc, char *argv[])
{
    parsec_context_t *parsec;
    int rc, rank = 0, world = 1;
    int pargc = 0;
    char **pargv = NULL;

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

    for( int r = 2; r <= 7; r++ ) {
        const int sizes[][2] = { {1, 1}, {r, r}, {3 * r + 2, 3 * r + 2}, {2 * r + 1, 4 * r}, {5 * r - 1, 2 * r} };
        for( int u = 0; u < 2; u++ ) {
            int uplo = u ? PARSEC_MATRIX_UPPER : PARSEC_MATRIX_LOWER;
            for( size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); s++ ) {
                if( r >= 3 ) check(r, r * (r - 1) / 2, uplo, sizes[s][0], sizes[s][1]);  /* extended */
                if( 0 == r % 2 ) check(r, r * r / 2, uplo, sizes[s][0], sizes[s][1]);    /* basic */
            }
        }
    }
    printf("sbc_layout: %d checks, %d errors\n", nb_checks, nb_errors);

    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
    return (0 == nb_errors) ? EXIT_SUCCESS : EXIT_FAILURE;
}
