/*
 * Copyright (c) 2009-2022 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */
#ifndef __MATRIX_INTERNAL_H__
#define __MATRIX_INTERNAL_H__

#include "parsec/runtime.h"
#include "parsec/data.h"
#include "parsec/data_dist/matrix/two_dim_rectangle_cyclic.h"
#include "parsec/data_dist/matrix/sym_two_dim_rectangle_cyclic.h"

BEGIN_C_DECLS

/* The x of [0, last] with (x / k) % p == t, for k, p > 0 and 0 <= t < p:
 * the tiles of a block-cyclic dimension, dealt k at a time over p
 * processes, that go to the process of index t */
static inline int64_t parsec_matrix_cyclic_count_upto(int64_t last, int64_t k, int64_t p, int64_t t)
{
    int64_t period = k * p, rem, part;

    if( last < 0 ) {
        return 0;
    }
    rem  = (last + 1) % period;
    part = rem - t * k;
    part = (part < 0) ? 0 : ((part > k) ? k : part);
    return ((last + 1) / period) * k + part;
}

/* The tiles (m, n) of tile column n with first <= m <= last, in the
 * coordinates rank_of takes, that the rank_of of dc gives to rank, counted
 * without asking rank_of. They return -1 when they cannot: when rank_of is
 * not the one of the collection's init (a k-cyclic view, or a rank_of the
 * caller replaced), or for a grid or an offset that rank_of does not
 * support; the caller then asks rank_of tile by tile. */
int64_t parsec_matrix_block_cyclic_column_local_tiles(const parsec_matrix_block_cyclic_t *dc,
                                                      uint32_t rank, int n, int first, int last);
int64_t parsec_matrix_sym_block_cyclic_column_local_tiles(const parsec_matrix_sym_block_cyclic_t *dc,
                                                          uint32_t rank, int n, int first, int last);

/* Also use in *band* structure */
void parsec_matrix_block_cyclic_key2coords(parsec_data_collection_t *desc,
                                           parsec_data_key_t key, int *m, int *n);


size_t parsec_matrix_sym_block_cyclic_coord2pos(
    parsec_matrix_sym_block_cyclic_t *dc,
    int m,
    int n);


END_C_DECLS

#endif /* __MATRIX_INTERNAL_H__*/
