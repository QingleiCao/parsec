/*
 * Copyright (c) 2009-2018 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

#ifndef HBBUFFER_H_HAS_BEEN_INCLUDED
#define HBBUFFER_H_HAS_BEEN_INCLUDED

/** @addtogroup parsec_internal_scheduling
 *  @{ */

#include"parsec/parsec_config.h"
#include "parsec/class/list_item.h"

BEGIN_C_DECLS

typedef struct parsec_hbbuffer_s parsec_hbbuffer_t;

/**
 * Hierarchical Bounded Buffers:
 *
 *   bounded buffers with a parent storage, to store elements
 *   that will be ejected from the current buffer at push time.
 */

/**
 * Generic push function: takes a pointer to a store object, a pointer to a
 * ring of items (usually tasks), and a distance where to start inserting
 * the elements. The store object can be of any type, it will internally be
 * able to cast itself to the right type. The provided elements should be
 * stored before this functions returns.
 */
typedef void (*parsec_hbbuffer_parent_push_fct_t)(void *store,
                                                  parsec_list_item_t *elt,
                                                  int32_t distance);

struct parsec_hbbuffer_s {
    size_t size;       /**< the size of the buffer, in number of void* */
    size_t ideal_fill; /**< hint on the number of elements that should be there to increase parallelism */
    unsigned int assoc_core_num; // only exists for scheduler instrumentation
    void    *parent_store; /**< pointer to this buffer parent store */
    /** function to push element to the parent store */
    parsec_hbbuffer_parent_push_fct_t parent_push_fct;
    volatile parsec_list_item_t *items[1]; /**< array of elements */
};

parsec_hbbuffer_t*
parsec_hbbuffer_new(size_t size,  size_t ideal_fill,
                    parsec_hbbuffer_parent_push_fct_t parent_push_fct,
                    void *parent_store);

void parsec_hbbuffer_destruct(parsec_hbbuffer_t *b);

void
parsec_hbbuffer_push_all(parsec_hbbuffer_t *b,
                         parsec_list_item_t *elt,
                         int32_t distance);

void
parsec_hbbuffer_push_all_by_priority(parsec_hbbuffer_t *b,
                                     parsec_list_item_t *list,
                                     int32_t distance);

/* This code is unsafe, since another thread may be inserting new elements.
 * Use is_empty in safe-checking only
 */
static inline int
parsec_hbbuffer_is_empty(parsec_hbbuffer_t *b)
{
    unsigned int i;
    for(i = 0; i < b->size; i++)
        if( NULL != b->items[i] )
            return 0;
    return 1;
}

/**
 * @brief Remove and return the element of highest priority of the bounded buffer
 *
 * @details The priority of every element found in the buffer is read before
 *   one of them is taken, so an element can be read after another thread
 *   removed it from the buffer. The element is then taken only if the
 *   compare-and-swap finds it in its slot again. Usually it is not there
 *   anymore and the CAS fails. But a recycled element can be back: another
 *   thread may have emptied it, returned it to its memory pool, taken it out
 *   again, filled it and pushed it into the same slot. The CAS then succeeds,
 *   and this is still correct: the element is in the buffer at that moment,
 *   fully published by the thread that pushed it (a write barrier before its
 *   CAS, a read barrier after this one), and it now belongs to the caller.
 *   Only the priority it was chosen on is stale, which costs scheduling
 *   quality and nothing else.
 *
 *   All this holds only if the storage is still there: an element stored in
 *   a bounded buffer must not be freed as long as a thread may call this
 *   function on the buffer. Task heaps satisfy this because they are
 *   recycled through memory pools. So do tasks, except when a taskpool
 *   releases the memory of its tasks (the DTD task classes do), see the known
 *   limitation noted in the implementation.
 *
 * @param[inout] b the bounded buffer
 * @param[in] priority_offset the offset of the priority (an int) in the elements
 * @return the element removed, that now belongs to the caller, or NULL if
 *   the buffer was found empty
 */
parsec_list_item_t*
parsec_hbbuffer_pop_best(parsec_hbbuffer_t *b, off_t priority_offset);

/**
 * Access to the priority of an element that parsec_hbbuffer_pop_best() may
 * read without owning it, as int at byte offset off of the element (see
 * COMPARISON_VAL). The scan reads it while the owner of the element may be
 * writing it: both sides must use single atomic accesses for this not to be
 * a data race. No ordering is needed (relaxed): the value only steers the
 * choice of an element, and the CAS that takes the element orders the
 * rest. These are plain loads and stores on x86 and aarch64.
 *
 * The scan always reads with PARSEC_HBBUFFER_LOAD_PRIORITY. An element whose
 * priority can change while a scanner may read it, such as a task heap of
 * ltq whose storage is recycled, must write it with
 * PARSEC_HBBUFFER_STORE_PRIORITY.
 */
#if defined(__GNUC__) || defined(__clang__)
#define PARSEC_HBBUFFER_LOAD_PRIORITY(elt, off)                         \
    __atomic_load_n((int*)((uintptr_t)(elt) + (off)), __ATOMIC_RELAXED)
#define PARSEC_HBBUFFER_STORE_PRIORITY(ptr, value)                      \
    __atomic_store_n((int*)(ptr), (int)(value), __ATOMIC_RELAXED)
#else
/* volatile accesses are single accesses on the toolchains that lack the builtins */
#define PARSEC_HBBUFFER_LOAD_PRIORITY(elt, off)                         \
    (*(volatile int*)((uintptr_t)(elt) + (off)))
#define PARSEC_HBBUFFER_STORE_PRIORITY(ptr, value)                      \
    (*(volatile int*)(ptr) = (int)(value))
#endif

/**
 * @brief Returns (approximately) how many items are in the bounded buffer
 *
 * @details This iterates over the bounded buffer, and counts the number of
 *   items not null at the time of execution. This function is thread safe but
 *   may return an incorrect number of items if other threads insert or remove
 *   concurrently. It is used by SDE counters to get an approximate number of
 *   pending tasks.
 *
 * @param[IN] b the bounded buffer
 * @return the number of items in the buffer
 */
long long int parsec_hbbuffer_approx_occupency(parsec_hbbuffer_t *b);

END_C_DECLS

/** @} */

#endif /* HBBUFFER_H_HAS_BEEN_INCLUDED */
