/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

/*
 * parsec_arena_set_default_allocator() chooses the allocator pair of the
 * arenas constructed afterwards, refuses half a pair, and leaves the arenas
 * that exist with the pair they were constructed with.
 */

#include "parsec.h"
#include "parsec/arena.h"
#include "parsec/data_internal.h"
#include "parsec/datatype.h"
#include "parsec/sys/atomic.h"
#include "parsec/utils/debug.h"
#include "tests/tests_runtime.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ELEM_SIZE 4096

static int32_t nb_allocated = 0;
static int32_t nb_freed = 0;

static void *counting_allocate(size_t size)
{
    parsec_atomic_fetch_inc_int32(&nb_allocated);
    return malloc(size);
}

static void counting_free(void *ptr)
{
    parsec_atomic_fetch_inc_int32(&nb_freed);
    free(ptr);
}

static int errors = 0;

#define EXPECT(cond, ...) do {                     \
        if( !(cond) ) {                            \
            fprintf(stderr, "Error: " __VA_ARGS__); \
            fprintf(stderr, "\n");                 \
            errors++;                              \
        }                                          \
    } while(0)

static parsec_data_copy_t *new_copy(parsec_arena_t *arena, size_t elem_size, size_t count)
{
    parsec_data_copy_t *copy = parsec_arena_get_new_copy(arena, count, 0, parsec_datatype_uint8_t);
    void *ptr = (NULL != copy) ? PARSEC_DATA_COPY_GET_PTR(copy) : NULL;
    if( NULL != ptr ) {
        memset(ptr, 0x5a, count * elem_size);  /* the memory must be usable */
    }
    return copy;
}

int main(int argc, char *argv[])
{
    parsec_context_t *parsec;
    parsec_arena_t *chosen, *kept, *plain;
    parsec_data_copy_t *copies[7];
    int rc;

    /* Chosen before parsec_init(), the pair also serves PARSEC_ARENA_AUTO. */
    rc = parsec_arena_set_default_allocator(counting_allocate, counting_free);
    PARSEC_CHECK_ERROR(rc, "parsec_arena_set_default_allocator");

    rc = parsec_tests_context_init(1, PARSEC_TEST_THREAD_SERIALIZED,
                                   &argc, &argv, &parsec, NULL, NULL);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");

    copies[0] = new_copy(PARSEC_ARENA_AUTO, PARSEC_ARENA_AUTO_GRAIN, 1);
    EXPECT(NULL != copies[0], "PARSEC_ARENA_AUTO failed to allocate");
    EXPECT(1 == nb_allocated, "PARSEC_ARENA_AUTO allocated %d time(s) with the pair chosen before parsec_init, expected 1",
           nb_allocated);

    /* An arena constructed after the choice uses the pair ... */
    chosen = PARSEC_OBJ_NEW(parsec_arena_t);
    parsec_arena_construct(chosen, ELEM_SIZE, PARSEC_ARENA_ALIGNMENT_SSE);

    /* ... half a pair is refused and changes nothing ... */
    rc = parsec_arena_set_default_allocator(malloc, NULL);
    EXPECT(PARSEC_ERR_BAD_PARAM == rc, "an allocator alone returned %d, expected PARSEC_ERR_BAD_PARAM", rc);
    rc = parsec_arena_set_default_allocator(NULL, free);
    EXPECT(PARSEC_ERR_BAD_PARAM == rc, "a deallocator alone returned %d, expected PARSEC_ERR_BAD_PARAM", rc);
    kept = PARSEC_OBJ_NEW(parsec_arena_t);
    parsec_arena_construct(kept, ELEM_SIZE, PARSEC_ARENA_ALIGNMENT_SSE);

    /* ... and NULL twice restores the default. */
    rc = parsec_arena_set_default_allocator(NULL, NULL);
    EXPECT(PARSEC_SUCCESS == rc, "restoring the default returned %d", rc);
    plain = PARSEC_OBJ_NEW(parsec_arena_t);
    parsec_arena_construct(plain, ELEM_SIZE, PARSEC_ARENA_ALIGNMENT_SSE);

    /* The first arenas keep the pair they were constructed with. Single
     * elements come from the free list, several at once straight from the
     * allocator. */
    copies[1] = new_copy(chosen, ELEM_SIZE, 1);
    copies[2] = new_copy(chosen, ELEM_SIZE, 1);
    copies[3] = new_copy(chosen, ELEM_SIZE, 3);
    copies[4] = new_copy(kept, ELEM_SIZE, 1);
    EXPECT((NULL != copies[1]) && (NULL != copies[2]) && (NULL != copies[3]) && (NULL != copies[4]),
           "an arena constructed with the pair failed to allocate");
    EXPECT(5 == nb_allocated, "%d allocations with the pair, expected 5", nb_allocated);

    copies[5] = new_copy(plain, ELEM_SIZE, 1);
    copies[6] = new_copy(plain, ELEM_SIZE, 2);
    EXPECT((NULL != copies[5]) && (NULL != copies[6]),
           "an arena constructed with the default failed to allocate");
    EXPECT(5 == nb_allocated, "an arena constructed with the default allocated with the pair (%d allocations, expected 5)",
           nb_allocated);

    /* A new copy is handed out with a reference for its user, and its data
     * goes away with the release of the last one. */
    for( int i = 0; i < 7; i++ ) {
        if( NULL != copies[i] ) PARSEC_DATA_COPY_RELEASE(copies[i]);
    }
    /* The block of three went back to the allocator, the single elements to
     * the free lists. */
    EXPECT(1 == nb_freed, "releasing the copies freed %d block(s) with the pair, expected 1", nb_freed);

    PARSEC_OBJ_RELEASE(chosen);
    PARSEC_OBJ_RELEASE(kept);
    PARSEC_OBJ_RELEASE(plain);
    EXPECT(4 == nb_freed, "releasing the arenas left %d block(s) freed with the pair, expected 4", nb_freed);

    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
    /* parsec_fini() released PARSEC_ARENA_AUTO, long after the pair was unset */
    EXPECT(nb_allocated == nb_freed, "%d block(s) allocated with the pair, but %d freed with it",
           nb_allocated, nb_freed);

    if( errors ) fprintf(stderr, "arena_allocator: %d error(s)\n", errors);
    return (0 == errors) ? EXIT_SUCCESS : EXIT_FAILURE;
}
