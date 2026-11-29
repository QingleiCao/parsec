/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

/*
 * parsec_reduce_col_New and parsec_reduce_row_New on a matrix of 5 x 3 tiles
 * (neither square nor a power of two in either dimension), on a process grid
 * of every size: each rank checks the column and row sums it holds, and that
 * the source is unchanged.
 */

#include "parsec/runtime.h"
#include "parsec/data_dist/matrix/two_dim_rectangle_cyclic.h"
#include "parsec/utils/debug.h"
#include "tests/tests_runtime.h"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MT 5
#define NT 3
#define MB 4
#define NB 3

/* The value of element e of tile (m, n) of the source; sums stay exact in float */
static float value(int m, int n, int e)
{
    return (float)(m * 1000 + n * 10 + (e % 7));
}

/* result += tile, over the MB * NB elements of a tile */
static int add_tile(struct parsec_execution_stream_s *es, const void *tile, void *result,
                    void *op_data, ...)
{
    const float *t = (const float*)tile;
    float *r = (float*)result;
    int i, n = *(int*)op_data;

    (void)es;
    for( i = 0; i < n; i++ ) {
        r[i] += t[i];
    }
    return 0;
}

static float *tile_of(parsec_matrix_block_cyclic_t *dc, int m, int n)
{
    parsec_data_collection_t *d = &dc->super.super;
    return (float*)parsec_data_get_ptr(d->data_of(d, m, n), 0);
}

static void init_matrix(parsec_matrix_block_cyclic_t *dc, int rank, int lm, int ln, int P, int Q)
{
    parsec_matrix_block_cyclic_init(dc, PARSEC_MATRIX_FLOAT, PARSEC_MATRIX_TILE, rank,
                                    MB, NB, lm, ln, 0, 0, lm, ln, P, Q, 1, 1, 0, 0);
    dc->mat = parsec_data_allocate((size_t)dc->super.nb_local_tiles * (size_t)dc->super.bsiz *
                                   (size_t)parsec_datadist_getsizeoftype(dc->super.mtype));
    memset(dc->mat, 0, (size_t)dc->super.nb_local_tiles * (size_t)dc->super.bsiz * sizeof(float));
}

static int run(parsec_context_t *parsec, parsec_taskpool_t *tp, const char *name)
{
    int rc;
    if( NULL == tp ) {
        fprintf(stderr, "%s: the taskpool was not created\n", name);
        return 1;
    }
    rc = parsec_context_add_taskpool(parsec, tp);
    PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");
    rc = parsec_context_start(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_start");
    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");
    parsec_taskpool_free(tp);
    return 0;
}

int main(int argc, char *argv[])
{
    parsec_context_t *parsec;
    parsec_matrix_block_cyclic_t A, C, R;
    parsec_data_collection_t *a, *c, *r;
    int rc, rank = 0, world = 1, P, Q, m, n, e, count = MB * NB, nb_errors = 0;
    int pargc = 0;
    char **pargv = NULL;

    for( int i = 1; i < argc; i++ ) {
        if( 0 == strcmp(argv[i], "--") ) {
            pargc = argc - i;
            pargv = argv + i;
            break;
        }
    }
    rc = parsec_tests_context_init(-1, PARSEC_TEST_THREAD_SERIALIZED,
                                   &pargc, &pargv, &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");

    P = (0 == world % 2) ? 2 : 1;
    Q = world / P;
    init_matrix(&A, rank, MT * MB, NT * NB, P, Q);  /* the source */
    init_matrix(&C, rank, MB, NT * NB, P, Q);       /* 1 x NT column sums */
    init_matrix(&R, rank, MT * MB, NB, P, Q);       /* MT x 1 row sums */
    a = &A.super.super; c = &C.super.super; r = &R.super.super;

    for( n = 0; n < NT; n++ ) {
        for( m = 0; m < MT; m++ ) {
            if( a->rank_of(a, m, n) != a->myrank ) continue;
            float *t = tile_of(&A, m, n);
            for( e = 0; e < count; e++ ) t[e] = value(m, n, e);
        }
    }

    nb_errors += run(parsec, parsec_reduce_col_New(&A.super, &C.super, add_tile, &count), "reduce_col");
    nb_errors += run(parsec, parsec_reduce_row_New(&A.super, &R.super, add_tile, &count), "reduce_row");

    for( n = 0; n < NT; n++ ) {
        if( c->rank_of(c, 0, n) != c->myrank ) continue;
        float *t = tile_of(&C, 0, n);
        for( e = 0; e < count; e++ ) {
            float want = 0.0f;
            for( m = 0; m < MT; m++ ) want += value(m, n, e);
            if( t[e] != want ) {
                if( nb_errors++ < 10 )
                    fprintf(stderr, "rank %d: column %d, element %d: %g, expected %g\n", rank, n, e, t[e], want);
            }
        }
    }
    for( m = 0; m < MT; m++ ) {
        if( r->rank_of(r, m, 0) != r->myrank ) continue;
        float *t = tile_of(&R, m, 0);
        for( e = 0; e < count; e++ ) {
            float want = 0.0f;
            for( n = 0; n < NT; n++ ) want += value(m, n, e);
            if( t[e] != want ) {
                if( nb_errors++ < 10 )
                    fprintf(stderr, "rank %d: row %d, element %d: %g, expected %g\n", rank, m, e, t[e], want);
            }
        }
    }
    for( n = 0; n < NT; n++ ) {
        for( m = 0; m < MT; m++ ) {
            if( a->rank_of(a, m, n) != a->myrank ) continue;
            float *t = tile_of(&A, m, n);
            for( e = 0; e < count; e++ ) {
                if( t[e] != value(m, n, e) ) {
                    if( nb_errors++ < 10 )
                        fprintf(stderr, "rank %d: source tile (%d, %d) was changed\n", rank, m, n);
                    break;
                }
            }
        }
    }
    printf("reduce_rowcol: rank %d of %d (%dx%d grid): %d errors\n", rank, world, P, Q, nb_errors);

    parsec_data_free(A.mat); parsec_tiled_matrix_destroy(&A.super);
    parsec_data_free(C.mat); parsec_tiled_matrix_destroy(&C.super);
    parsec_data_free(R.mat); parsec_tiled_matrix_destroy(&R.super);
    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
    return (0 == nb_errors) ? EXIT_SUCCESS : EXIT_FAILURE;
}
