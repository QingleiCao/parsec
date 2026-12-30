/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

/*
 * The local tiles of the band collections: their init counts the tiles of
 * the band by asking rank_of, and the tiles off the band by the grid of the
 * off-band collection. On random shapes, submatrix offsets (whole tiles and
 * inside a tile), process grids, k-cyclic blocks, grid origins, band sizes
 * and ranks (one past the grid too), for the general band (2DBC off band,
 * also as a k-cyclic view, which init must ask tile by tile) and the
 * symmetric band (sym-2DBC off band, lower and upper), nb_local_tiles must
 * be the number of tiles (of the stored triangle) that rank_of gives the
 * process. The test plays every process; no memory is allocated. The
 * symmetric cases keep the same tile offset for rows and columns: with
 * different ones, rank_of asserts on tiles of the view's triangle that the
 * whole matrix does not store.
 */

#include "parsec/runtime.h"
#include "parsec/data_dist/matrix/two_dim_rectangle_cyclic.h"
#include "parsec/data_dist/matrix/two_dim_rectangle_cyclic_band.h"
#include "parsec/data_dist/matrix/sym_two_dim_rectangle_cyclic_band.h"
#include "tests/tests_runtime.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int nb_errors = 0, nb_checks = 0;
static uint64_t rnd_state = 88172645463325252ULL;

static int rnd(int n)
{
    rnd_state ^= rnd_state << 13;
    rnd_state ^= rnd_state >> 7;
    rnd_state ^= rnd_state << 17;
    return (int)(rnd_state % (uint64_t)n);
}

/* The tiles rank_of gives this process, asked one by one */
static int walk(parsec_tiled_matrix_t *A, int sym, parsec_matrix_uplo_t uplo)
{
    parsec_data_collection_t *d = &A->super;
    int count = 0;

    for( int n = 0; n < A->nt; n++ ) {
        for( int m = 0; m < A->mt; m++ ) {
            if( sym && (((PARSEC_MATRIX_LOWER == uplo) && (m < n)) ||
                        ((PARSEC_MATRIX_UPPER == uplo) && (m > n))) ) {
                continue;
            }
            if( d->rank_of(d, m, n) == d->myrank ) count++;
        }
    }
    return count;
}

static void check(void)
{
    const int sizes[] = { 1, 2, 3, 4, 5, 7, 8, 11, 13, 17, 24 };
    int mb = 1 + rnd(3), nb = 1 + rnd(3);
    int lmt = sizes[rnd(11)], lnt = sizes[rnd(11)];
    int P = 1 + rnd(4), Q = 1 + rnd(4), nodes = P * Q;
    int kp = 1 + rnd(3), kq = 1 + rnd(3), ip = rnd(P + 2), jq = rnd(Q + 2);
    int bs = (0 == rnd(8)) ? 50 : rnd(6);
    int Pb = 1 + rnd(4), kpb = 1 + rnd(2), kqb = 1 + rnd(2);
    int kview = (0 == rnd(6)), sym = rnd(2);
    parsec_matrix_uplo_t uplo = rnd(2) ? PARSEC_MATRIX_LOWER : PARSEC_MATRIX_UPPER;
    int io, jo, i, j, lm, ln, m, n;

    if( sym ) {
        lnt = lmt;
        nb = mb;
    }
    io = rnd(lmt);
    jo = sym ? io : rnd(lnt);
    lm = lmt * mb;
    ln = lnt * nb;
    i = io * mb + rnd(mb);
    j = jo * nb + rnd(nb);
    m = lm - i;
    n = ln - j;
    if( (0 == rnd(4)) && (m > 1) ) m -= rnd(m);  /* a view that stops early */
    if( (0 == rnd(4)) && (n > 1) ) n -= rnd(n);

    for( int r = 0; r <= nodes; r++ ) {
        parsec_tiled_matrix_t *A;
        int expected;

        if( !sym ) {
            parsec_matrix_block_cyclic_band_t d;
            int rows = (bs > 0) ? 2 * bs - 1 : 1;
            parsec_matrix_block_cyclic_init(&d.off_band, PARSEC_MATRIX_DOUBLE, PARSEC_MATRIX_TILE, r,
                                            mb, nb, lm, ln, i, j, m, n, P, Q,
                                            kview ? 1 : kp, kview ? 1 : kq, ip, jq);
            if( kview ) {
                parsec_matrix_block_cyclic_kview(&d.off_band, &d.off_band, kp, kq);
            }
            parsec_matrix_block_cyclic_init(&d.band, PARSEC_MATRIX_DOUBLE, PARSEC_MATRIX_TILE, r,
                                            mb, nb, mb * rows, nb * d.off_band.super.nt, 0, 0,
                                            mb * rows, nb * d.off_band.super.nt,
                                            Pb, (nodes + Pb - 1) / Pb, kpb, kqb, 0, 0);
            parsec_matrix_block_cyclic_band_init(&d, nodes, r, bs);
            A = &d.super;
            expected = walk(A, 0, uplo);
            nb_checks++;
            if( A->nb_local_tiles != expected ) {
                if( nb_errors++ < 10 )
                    fprintf(stderr, "band: %d x %d tiles of %d x %d, i %d j %d m %d n %d, %d x %d grid, k %d x %d%s, origin (%d, %d), "
                            "band %d, process %d: %d local tiles, rank_of gives %d\n",
                            lmt, lnt, mb, nb, i, j, m, n, P, Q, kp, kq, kview ? " (view)" : "", ip, jq,
                            bs, r, A->nb_local_tiles, expected);
            }
            parsec_tiled_matrix_destroy(&d.super);
            parsec_tiled_matrix_destroy(&d.band.super);
            parsec_tiled_matrix_destroy(&d.off_band.super);
        } else {
            parsec_matrix_sym_block_cyclic_band_t d;
            int rows = (bs > 0) ? bs : 1;
            parsec_matrix_sym_block_cyclic_init(&d.off_band, PARSEC_MATRIX_DOUBLE, r,
                                                mb, nb, lm, ln, i, j, m, n, P, Q, uplo);
            parsec_matrix_block_cyclic_init(&d.band, PARSEC_MATRIX_DOUBLE, PARSEC_MATRIX_TILE, r,
                                            mb, nb, mb * rows, nb * d.off_band.super.nt, 0, 0,
                                            mb * rows, nb * d.off_band.super.nt,
                                            Pb, (nodes + Pb - 1) / Pb, kpb, kqb, 0, 0);
            parsec_matrix_sym_block_cyclic_band_init(&d, nodes, r, bs);
            A = &d.super;
            expected = walk(A, 1, uplo);
            nb_checks++;
            if( A->nb_local_tiles != expected ) {
                if( nb_errors++ < 10 )
                    fprintf(stderr, "sym band %s: %d x %d tiles of %d, i %d j %d m %d n %d, %d x %d grid, "
                            "band %d, process %d: %d local tiles, rank_of gives %d\n",
                            (PARSEC_MATRIX_LOWER == uplo) ? "lower" : "upper", lmt, lnt, mb, i, j, m, n, P, Q,
                            bs, r, A->nb_local_tiles, expected);
            }
            parsec_tiled_matrix_destroy(&d.super);
            parsec_tiled_matrix_destroy(&d.band.super);
            parsec_tiled_matrix_destroy(&d.off_band.super);
        }
    }
}

int main(int argc, char *argv[])
{
    parsec_context_t *parsec;
    int rc, nb_configs = 2000;
    int pargc = 0;
    char **pargv = NULL;

    for( int a = 1; a < argc; a++ ) {
        if( 0 == strcmp(argv[a], "--") ) {
            pargc = argc - a;
            pargv = argv + a;
            break;
        }
        if( (0 == strcmp(argv[a], "-n")) && (a + 1 < argc) ) {
            nb_configs = atoi(argv[++a]);
        }
    }
    rc = parsec_tests_context_init(1, PARSEC_TEST_THREAD_SERIALIZED,
                                   &pargc, &pargv, &parsec, NULL, NULL);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");

    for( int c = 0; c < nb_configs; c++ ) {
        check();
    }
    printf("band_local_tiles: %d collections, %d errors\n", nb_checks, nb_errors);

    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
    return (0 == nb_errors) ? EXIT_SUCCESS : EXIT_FAILURE;
}
