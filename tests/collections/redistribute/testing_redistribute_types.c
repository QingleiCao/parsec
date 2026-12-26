/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

/*
 * parsec_redistribute() and parsec_redistribute_dtd() with every element type:
 * a region of a source matrix goes to a target matrix with another process
 * grid. The region must arrive byte by byte. The rest of the target, and the
 * bytes behind its local tiles, must not change.
 */

#include "parsec/runtime.h"
#include "parsec/data_dist/matrix/matrix.h"
#include "parsec/data_dist/matrix/two_dim_rectangle_cyclic.h"
#include "tests/tests_runtime.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define M 40
#define N 36
#define GUARD 256
#define UNTOUCHED 0xEE

static const struct { parsec_matrix_type_t type; const char *name; } types[] = {
    { PARSEC_MATRIX_BYTE, "byte" },
    { PARSEC_MATRIX_INTEGER, "integer" },
    { PARSEC_MATRIX_FLOAT, "float" },
    { PARSEC_MATRIX_DOUBLE, "double" },
    { PARSEC_MATRIX_COMPLEX_FLOAT, "complex float" },
    { PARSEC_MATRIX_COMPLEX_DOUBLE, "complex double" },
};

/* The tiles of the source and of the target, the size of the region and its
 * displacement in both. Whole tiles are copied when the tiles have the same size
 * and the displacements are at the start of a tile. */
static const struct {
    const char *name;
    int mb_Y, nb_Y, mb_T, nb_T, rows, cols, i_Y, j_Y, i_T, j_T;
} layouts[] = {
    { "whole tiles",            8, 6,  8, 6, 30, 28, 8, 6, 0, 0 },
    { "same tiles, displaced",  8, 6,  8, 6, 30, 28, 3, 5, 1, 2 },
    { "other tiles, displaced", 8, 6, 10, 4, 30, 28, 3, 5, 9, 7 },
};

/* Byte b of element (i, j) of the source */
static unsigned char value(int i, int j, size_t b)
{
    return (unsigned char)((131 * i + 17 * j + 29 * (int)b) % 199);
}

static size_t local_bytes(const parsec_matrix_block_cyclic_t *dc)
{
    return (size_t)dc->super.nb_local_tiles * dc->super.bsiz * parsec_datadist_getsizeoftype(dc->super.mtype);
}

static void init_matrix(parsec_matrix_block_cyclic_t *dc, parsec_matrix_type_t type, int rank,
                        int mb, int nb, int P, int Q)
{
    parsec_matrix_block_cyclic_init(dc, type, PARSEC_MATRIX_TILE, rank, mb, nb, M, N, 0, 0, M, N,
                                    P, Q, 1, 1, 0, 0);
    dc->mat = parsec_data_allocate(local_bytes(dc) + GUARD);
    memset(dc->mat, UNTOUCHED, local_bytes(dc) + GUARD);
}

static unsigned char *local_tile(parsec_matrix_block_cyclic_t *dc, int m, int n)
{
    parsec_data_collection_t *d = &dc->super.super;
    if( d->rank_of(d, m, n) != d->myrank ) return NULL;
    return parsec_data_copy_get_ptr(parsec_data_get_copy(d->data_of(d, m, n), 0));
}

static int check_target(parsec_matrix_block_cyclic_t *dc, int layout, const char *what)
{
    size_t size = parsec_datadist_getsizeoftype(dc->super.mtype), b;
    int mb = dc->super.mb, nb = dc->super.nb, rank = dc->super.super.myrank;
    int m, n, i, j;

    for( m = 0; m < dc->super.mt; m++ ) {
        for( n = 0; n < dc->super.nt; n++ ) {
            unsigned char *tile = local_tile(dc, m, n);
            if( NULL == tile ) continue;
            for( j = 0; j < nb; j++ ) {
                for( i = 0; i < mb; i++ ) {
                    /* The position of the element in the region */
                    int ri = m * mb + i - layouts[layout].i_T, rj = n * nb + j - layouts[layout].j_T;
                    int inside = ri >= 0 && ri < layouts[layout].rows && rj >= 0 && rj < layouts[layout].cols;
                    for( b = 0; b < size; b++ ) {
                        unsigned char got = tile[(j * mb + i) * size + b];
                        unsigned char want = inside ? value(ri + layouts[layout].i_Y, rj + layouts[layout].j_Y, b)
                                                    : UNTOUCHED;
                        if( got == want ) continue;
                        fprintf(stderr, "rank %d, %s: byte %zu of element (%d, %d) of tile (%d, %d) is %d, expected %d\n",
                                rank, what, b, i, j, m, n, got, want);
                        return 1;
                    }
                }
            }
        }
    }
    for( b = 0; b < GUARD; b++ ) {
        if( ((unsigned char*)dc->mat)[local_bytes(dc) + b] != UNTOUCHED ) {
            fprintf(stderr, "rank %d, %s: wrote behind the local tiles\n", rank, what);
            return 1;
        }
    }
    return 0;
}

int main(int argc, char *argv[])
{
    parsec_context_t *parsec;
    int rc, rank = 0, world = 1, P, Q, nb_errors = 0;
    char what[128];

    rc = parsec_tests_context_init(-1, PARSEC_TEST_THREAD_SERIALIZED,
                                   &argc, &argv, &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");
    P = (0 == world % 2) ? 2 : 1;
    Q = world / P;

    for( size_t t = 0; t < sizeof(types) / sizeof(types[0]); t++ ) {
        size_t size = parsec_datadist_getsizeoftype(types[t].type);
        for( int l = 0; l < (int)(sizeof(layouts) / sizeof(layouts[0])); l++ ) {
            for( int dtd = 0; dtd <= 1; dtd++ ) {
                parsec_matrix_block_cyclic_t Y, T;
                int mb = layouts[l].mb_Y, nb = layouts[l].nb_Y;

                init_matrix(&Y, types[t].type, rank, mb, nb, P, Q);
                init_matrix(&T, types[t].type, rank, layouts[l].mb_T, layouts[l].nb_T, 1, world);
                for( int m = 0; m < Y.super.mt; m++ ) {
                    for( int n = 0; n < Y.super.nt; n++ ) {
                        unsigned char *tile = local_tile(&Y, m, n);
                        for( size_t e = 0; (NULL != tile) && (e < (size_t)mb * nb * size); e++ )
                            tile[e] = value(m * mb + (int)(e / size) % mb, n * nb + (int)(e / size) / mb, e % size);
                    }
                }

                rc = (dtd ? parsec_redistribute_dtd : parsec_redistribute)
                    (parsec, &Y.super, &T.super, layouts[l].rows, layouts[l].cols,
                     layouts[l].i_Y, layouts[l].j_Y, layouts[l].i_T, layouts[l].j_T);
                PARSEC_CHECK_ERROR(rc, "parsec_redistribute");

                snprintf(what, sizeof(what), "%s, %s, %s", dtd ? "DTD" : "PTG", layouts[l].name, types[t].name);
                nb_errors += check_target(&T, l, what);

                parsec_data_free(Y.mat); parsec_tiled_matrix_destroy(&Y.super);
                parsec_data_free(T.mat); parsec_tiled_matrix_destroy(&T.super);
            }
        }
    }
    printf("testing_redistribute_types: rank %d of %d: %d errors\n", rank, world, nb_errors);

    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
    return (0 == nb_errors) ? EXIT_SUCCESS : EXIT_FAILURE;
}
