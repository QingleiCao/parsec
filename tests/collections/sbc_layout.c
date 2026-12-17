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
 * triangular column-major order. The same holds for a submatrix that starts
 * at tile row io and tile column jo of a larger matrix: its tile (m, n) is
 * tile (m + io, n + jo) of the whole matrix, with the same owner, data key
 * and slot. The test plays every process; no memory is allocated.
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

/* A submatrix of an lmt x lnt tile matrix that starts at tile (io, jo); the
 * element offset is io * 2 + ei rows and jo * 2 + ej columns, so ei and ej
 * of 1 start the submatrix inside a tile. Each of its tiles in the stored
 * triangle must have the owner, data key and slot of the same tile of the
 * whole matrix. */
static void check_offset(int r, int nodes, int uplo, int lmt, int lnt,
                         int io, int jo, int ei, int ej)
{
    const char *tri = (PARSEC_MATRIX_UPPER == uplo) ? "upper" : "lower";
    int i = 2 * io + ei, j = 2 * jo + ej;
    int *slot = (int*)malloc((size_t)lmt * lnt * sizeof(int));

    for( int me = 0; me < nodes; me++ ) {
        parsec_matrix_sbc_t full, sub;
        parsec_data_collection_t *f = &full.super.super, *s = &sub.super.super;
        int next = 0;

        if( PARSEC_SUCCESS != parsec_matrix_sbc_init(&full, PARSEC_MATRIX_DOUBLE, me, 2, 2, 2 * lmt, 2 * lnt,
                                                     0, 0, 2 * lmt, 2 * lnt, nodes, r, uplo) ) {
            nb_errors++;
            fprintf(stderr, "r %d, %d nodes: init failed\n", r, nodes);
            break;
        }
        if( PARSEC_SUCCESS != parsec_matrix_sbc_init(&sub, PARSEC_MATRIX_DOUBLE, me, 2, 2, 2 * lmt, 2 * lnt,
                                                     i, j, 2 * lmt - i, 2 * lnt - j, nodes, r, uplo) ) {
            nb_errors++;
            fprintf(stderr, "r %d, %d nodes, offset (%d, %d): init failed\n", r, nodes, i, j);
            parsec_tiled_matrix_destroy(&full.super);
            break;
        }
        nb_checks++;
        if( (sub.super.mt != lmt - io) || (sub.super.nt != lnt - jo) ||
            (sub.super.nb_local_tiles != full.super.nb_local_tiles) ) {
            nb_errors++;
            fprintf(stderr, "r %d, %d nodes, %s, %d x %d tiles, offset (%d, %d), process %d: "
                    "%d x %d tiles and %d local tiles, expected %d x %d and %d\n",
                    r, nodes, tri, lmt, lnt, i, j, me, sub.super.mt, sub.super.nt,
                    sub.super.nb_local_tiles, lmt - io, lnt - jo, full.super.nb_local_tiles);
        }
        /* the slots of the whole matrix, in triangular column-major order */
        for( int n = 0; n < lnt; n++ ) {
            for( int m = 0; m < lmt; m++ ) {
                int stored = (PARSEC_MATRIX_UPPER == uplo) ? (m <= n) : (m >= n);
                slot[n * lmt + m] = (stored && (f->rank_of(f, m, n) == (uint32_t)me)) ? next++ : -1;
            }
        }
        for( int n = 0; n < sub.super.nt; n++ ) {
            for( int m = 0; m < sub.super.mt; m++ ) {
                int gm = m + io, gn = n + jo;
                int stored = (PARSEC_MATRIX_UPPER == uplo) ? (gm <= gn) : (gm >= gn);
                parsec_data_key_t key;
                parsec_data_t *data;
                int k;

                if( !stored ) continue;
                key = s->data_key(s, m, n);
                nb_checks++;
                if( (s->rank_of(s, m, n) != f->rank_of(f, gm, gn)) ||
                    (key != f->data_key(f, gm, gn)) ||
                    (s->rank_of_key(s, key) != f->rank_of(f, gm, gn)) ) {
                    nb_errors++;
                    if( nb_errors <= 10 )
                        fprintf(stderr, "r %d, %d nodes, %s, %d x %d tiles, offset (%d, %d), process %d: "
                                "tile (%d, %d) has the owner or key of another tile than (%d, %d)\n",
                                r, nodes, tri, lmt, lnt, i, j, me, m, n, gm, gn);
                    continue;
                }
                if( (k = slot[gn * lmt + gm]) < 0 ) continue;
                data = s->data_of(s, m, n);
                nb_checks++;
                if( (k >= sub.super.nb_local_tiles) || (sub.super.data_map[k] != data) ||
                    (s->data_of_key(s, key) != data) ) {
                    nb_errors++;
                    if( nb_errors <= 10 )
                        fprintf(stderr, "r %d, %d nodes, %s, %d x %d tiles, offset (%d, %d), process %d: "
                                "tile (%d, %d) is not in slot %d\n",
                                r, nodes, tri, lmt, lnt, i, j, me, m, n, k);
                }
            }
        }
        parsec_tiled_matrix_destroy(&sub.super);
        parsec_tiled_matrix_destroy(&full.super);
    }
    free(slot);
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
            /* submatrices of a 3r+2 x 2r+3 tile matrix: (tile row, tile column,
             * row inside the tile, column inside the tile) where they start */
            const int offsets[][4] = { {1, 0, 0, 0}, {0, 1, 0, 1}, {r + 1, 2, 1, 0}, {2, r + 1, 1, 1} };
            for( size_t o = 0; o < sizeof(offsets) / sizeof(offsets[0]); o++ ) {
                const int *off = offsets[o];
                if( r >= 3 )
                    check_offset(r, r * (r - 1) / 2, uplo, 3 * r + 2, 2 * r + 3, off[0], off[1], off[2], off[3]);
                if( 0 == r % 2 )
                    check_offset(r, r * r / 2, uplo, 3 * r + 2, 2 * r + 3, off[0], off[1], off[2], off[3]);
            }
        }
    }
    printf("sbc_layout: %d checks, %d errors\n", nb_checks, nb_errors);

    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
    return (0 == nb_errors) ? EXIT_SUCCESS : EXIT_FAILURE;
}
