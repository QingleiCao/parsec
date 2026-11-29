/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

/*
 * The segments of a distributed vector, for each distribution (row, column,
 * diagonal) on process grids of every shape: rank_of must give each process
 * the segments its init counted (nb_local_tiles), and data_of must place
 * them in distinct slots of its local storage, each holding the key of its
 * segment. Vector lengths with and without a partial last cycle. The test plays every process of each grid; no memory is
 * allocated.
 */

#include "parsec/runtime.h"
#include "parsec/data_dist/matrix/vector_two_dim_cyclic.h"
#include "tests/tests_runtime.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *distrib_name(enum parsec_vector_two_dim_cyclic_distrib_t d)
{
    switch(d) {
    case PARSEC_VECTOR_DISTRIB_ROW: return "row";
    case PARSEC_VECTOR_DISTRIB_COL: return "column";
    default: return "diagonal";
    }
}

int main(int argc, char *argv[])
{
    parsec_context_t *parsec;
    int rc, rank = 0, world = 1, nb_errors = 0, nb_checks = 0;
    int pargc = 0;
    char **pargv = NULL;
    const int grids[][2] = { {1, 1}, {1, 4}, {4, 1}, {2, 3}, {3, 2}, {2, 2} };
    const enum parsec_vector_two_dim_cyclic_distrib_t distribs[] =
        { PARSEC_VECTOR_DISTRIB_ROW, PARSEC_VECTOR_DISTRIB_COL, PARSEC_VECTOR_DISTRIB_DIAG };
    const int mb = 3;
    const int lengths[] = { 23, 24, 5 };   /* segments of 3 elements */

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

    for( size_t d = 0; d < sizeof(distribs) / sizeof(distribs[0]); d++ ) {
        for( size_t g = 0; g < sizeof(grids) / sizeof(grids[0]); g++ ) {
            const int P = grids[g][0], Q = grids[g][1];
            for( size_t s = 0; s < sizeof(lengths) / sizeof(lengths[0]); s++ ) {
                const int mt = lengths[s];
                int owners = 0;

                for( int r = 0; r < P * Q; r++ ) {
                    parsec_vector_two_dim_cyclic_t v;
                    parsec_data_collection_t *dc = &v.super.super;
                    int owned = 0, filled = 0;

                    parsec_vector_two_dim_cyclic_init(&v, PARSEC_MATRIX_DOUBLE, distribs[d], r,
                                                      mb, mt * mb, 0, mt * mb, P, Q);
                    for( int m = 0; m < mt; m++ ) {
                        parsec_data_t *data;
                        if( dc->rank_of(dc, m) != (uint32_t)r ) continue;
                        owned++;
                        data = dc->data_of(dc, m);
                        nb_checks++;
                        if( data->key != (parsec_data_key_t)m ) {
                            nb_errors++;
                            fprintf(stderr, "%s distribution, %dx%d grid, %d segments, process %d: "
                                    "segment %d has the data of key %llu\n", distrib_name(distribs[d]),
                                    P, Q, mt, r, m, (unsigned long long)data->key);
                        }
                    }
                    for( int t = 0; t < v.super.nb_local_tiles; t++ ) {
                        if( NULL != v.super.data_map[t] ) filled++;
                    }
                    nb_checks++;
                    if( (filled != owned) || (owned != v.super.nb_local_tiles) ) {
                        nb_errors++;
                        fprintf(stderr, "%s distribution, %dx%d grid, %d segments, process %d: "
                                "rank_of gives it %d segments, init counted %d, data_of filled %d slots\n",
                                distrib_name(distribs[d]), P, Q, mt, r, owned,
                                v.super.nb_local_tiles, filled);
                    }
                    owners += owned;
                    parsec_tiled_matrix_destroy(&v.super);
                }
                nb_checks++;
                if( owners != mt ) {
                    nb_errors++;
                    fprintf(stderr, "%s distribution, %dx%d grid: %d segments owned, expected %d\n",
                            distrib_name(distribs[d]), P, Q, owners, mt);
                }
            }
        }
    }
    printf("vector_layout: %d checks, %d errors\n", nb_checks, nb_errors);

    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
    return (0 == nb_errors) ? EXIT_SUCCESS : EXIT_FAILURE;
}
