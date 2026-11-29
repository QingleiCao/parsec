/*
 * Copyright (c) 2011-2026 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

#include "parsec/parsec_config.h"
#include "parsec/parsec_internal.h"
#include "parsec/data_dist/matrix/matrix.h"
#include "parsec/utils/output.h"
#include "parsec/utils/debug.h"
#include "parsec/arena.h"
#include "reduce_col.h"
#include "reduce_row.h"

/*
 * Checks what both reductions need: tile storage (the tiles are copied whole
 * and sent as mb * nb contiguous elements), the same element type and tile
 * size in src and dest, and enough tiles in dest for the results.
 */
static int
reduce_check(const char *name,
             const parsec_tiled_matrix_t* src, const parsec_tiled_matrix_t* dest,
             int dest_mt, int dest_nt)
{
    if( (PARSEC_MATRIX_TILE != src->storage) || (PARSEC_MATRIX_TILE != dest->storage) ) {
        parsec_warning("%s: src and dest must use tile storage", name);
        return 0;
    }
    if( (src->mtype != dest->mtype) || (src->mb != dest->mb) || (src->nb != dest->nb) ) {
        parsec_warning("%s: dest must have the element type and the tile size of src", name);
        return 0;
    }
    if( (dest->mt < dest_mt) || (dest->nt < dest_nt) ) {
        parsec_warning("%s: dest has %d x %d tiles, %d x %d are needed",
                       name, dest->mt, dest->nt, dest_mt, dest_nt);
        return 0;
    }
    return 1;
}

static int
reduce_set_type(parsec_arena_datatype_t *adt, const parsec_tiled_matrix_t* src)
{
    parsec_datatype_t oldtype, newtype;

    if( PARSEC_SUCCESS != parsec_translate_matrix_type(src->mtype, &oldtype) ) {
        parsec_debug_verbose(3, parsec_debug_output, "Unknown matrix type %d.", src->mtype );
        return 0;
    }
    /* Size the arena from the element count: without a communication
     * backend parsec_type_extent() reports 0 for a derived type. */
    parsec_type_create_contiguous(src->mb*src->nb, oldtype, &newtype);
    /* On failure the type stays attached to adt, and the destructor of the
     * taskpool frees it */
    if( PARSEC_SUCCESS != parsec_arena_datatype_set_type(adt,
                                                         (size_t)src->mb * (size_t)src->nb *
                                                         (size_t)parsec_datadist_getsizeoftype(src->mtype),
                                                         PARSEC_ARENA_ALIGNMENT_SSE, newtype) ) {
        parsec_warning("reduce: cannot set up the arena for tiles of %d x %d elements",
                       src->mb, src->nb);
        return 0;
    }
    return 1;
}

static void
__parsec_reduce_col_destructor(parsec_reduce_col_taskpool_t* tp)
{
    parsec_type_free(&tp->arenas_datatypes[PARSEC_reduce_col_DEFAULT_ADT_IDX].opaque_dtt);
}

PARSEC_OBJ_CLASS_INSTANCE(parsec_reduce_col_taskpool_t, parsec_taskpool_t,
                          NULL, __parsec_reduce_col_destructor);

/*
 * Reduces each tile column n of src into the tile dest(0, n), calling
 * operation(es, tile, result, op_data, m, n) to add the tiles together.
 */
parsec_taskpool_t*
parsec_reduce_col_New( const parsec_tiled_matrix_t* src,
                      parsec_tiled_matrix_t* dest,
                      parsec_operator_t operation,
                      void* op_data )
{
    parsec_reduce_col_taskpool_t* tp;

    if( !reduce_check("parsec_reduce_col_New", src, dest, 1, src->nt) ) {
        return NULL;
    }
    tp = parsec_reduce_col_new( src, dest, operation, op_data );
    if( !reduce_set_type(&tp->arenas_datatypes[PARSEC_reduce_col_DEFAULT_ADT_IDX], src) ) {
        parsec_taskpool_free((parsec_taskpool_t*)tp);
        return NULL;
    }
    return (parsec_taskpool_t*)tp;
}

void parsec_reduce_col_Destruct( parsec_taskpool_t *tp )
{
    parsec_taskpool_free(tp);
}

static void
__parsec_reduce_row_destructor(parsec_reduce_row_taskpool_t* tp)
{
    parsec_type_free(&tp->arenas_datatypes[PARSEC_reduce_row_DEFAULT_ADT_IDX].opaque_dtt);
}

PARSEC_OBJ_CLASS_INSTANCE(parsec_reduce_row_taskpool_t, parsec_taskpool_t,
                          NULL, __parsec_reduce_row_destructor);

/*
 * Reduces each tile row m of src into the tile dest(m, 0), calling
 * operation(es, tile, result, op_data, m, n) to add the tiles together.
 */
parsec_taskpool_t*
parsec_reduce_row_New( const parsec_tiled_matrix_t* src,
                      parsec_tiled_matrix_t* dest,
                      parsec_operator_t operation,
                      void* op_data )
{
    parsec_reduce_row_taskpool_t* tp;

    if( !reduce_check("parsec_reduce_row_New", src, dest, src->mt, 1) ) {
        return NULL;
    }
    tp = parsec_reduce_row_new( src, dest, operation, op_data );
    if( !reduce_set_type(&tp->arenas_datatypes[PARSEC_reduce_row_DEFAULT_ADT_IDX], src) ) {
        parsec_taskpool_free((parsec_taskpool_t*)tp);
        return NULL;
    }
    return (parsec_taskpool_t*)tp;
}

void parsec_reduce_row_Destruct( parsec_taskpool_t *tp )
{
    parsec_taskpool_free(tp);
}
