/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

/* The virtual processes that a file given to runtime_vpmap describes.
 *
 * Usage: vpmap_file <mode>
 *
 *   named     the file has lines for rank 0 and for rank 1
 *   missing   the file has a line for rank 0 only: the others get one virtual
 *             process with one thread
 *   everyone  the lines have no rank and are for every process
 *
 * It runs on one or two processes. PaRSEC knows the rank of the process while it
 * reads the file if MPI is up, so the test initializes it.
 */

#include "parsec/runtime.h"
#include "parsec/vpmap.h"
#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#if defined(PARSEC_HAVE_MPI)
#include <mpi.h>
#endif

static const struct {
    const char *mode, *lines;
    struct { int nb_vp, threads[2]; } expected[2];  /* of rank 0 and rank 1 */
} modes[] = {
    /* The last line has no end of line */
    { "named",    "0:2:0\n1:1\n1:3",  { { 1, { 2 } },    { 2, { 1, 3 } } } },
    { "missing",  "0:2\n",            { { 1, { 2 } },    { 1, { 1 } } } },
    { "everyone", ":2\n:1:0\n",       { { 2, { 2, 1 } }, { 2, { 2, 1 } } } },
};

int main(int argc, char *argv[])
{
    char filename[64], parameter[80];
    char *pargs[] = { argv[0], "--mca", "runtime_vpmap", parameter, NULL }, **pargv = pargs;
    int pargc = 4, rank = 0, mode, vp, total = 0, nb_errors = 0;
    parsec_context_t *parsec;
    FILE *f;

    assert(2 == argc);
    for( mode = 0; strcmp(modes[mode].mode, argv[1]); mode++ )
        assert(mode + 1 < (int)(sizeof(modes) / sizeof(modes[0])));
#if defined(PARSEC_HAVE_MPI)
    int provided;
    MPI_Init_thread(NULL, NULL, MPI_THREAD_SERIALIZED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif
    assert(rank < 2);

    snprintf(filename, sizeof(filename), "vpmap_file.%s.%d.%ld", argv[1], rank, (long)getpid());
    snprintf(parameter, sizeof(parameter), "file:%s", filename);
    f = fopen(filename, "w");
    assert(NULL != f);
    fputs(modes[mode].lines, f);
    fclose(f);

    parsec = parsec_init(4, &pargc, &pargv);
    assert(NULL != parsec);
    unlink(filename);

    if( modes[mode].expected[rank].nb_vp != parsec_vpmap_get_nb_vp() ) {
        fprintf(stderr, "rank %d: %d virtual processes, expected %d\n",
                rank, parsec_vpmap_get_nb_vp(), modes[mode].expected[rank].nb_vp);
        nb_errors++;
    }
    for( vp = 0; vp < modes[mode].expected[rank].nb_vp; vp++ ) {
        total += modes[mode].expected[rank].threads[vp];
        if( modes[mode].expected[rank].threads[vp] != parsec_vpmap_get_vp_threads(vp) ) {
            fprintf(stderr, "rank %d: virtual process %d has %d threads, expected %d\n",
                    rank, vp, parsec_vpmap_get_vp_threads(vp), modes[mode].expected[rank].threads[vp]);
            nb_errors++;
        }
    }
    if( total != parsec_context_query(parsec, PARSEC_CONTEXT_QUERY_CORES) ) {
        fprintf(stderr, "rank %d: %d threads, expected %d\n",
                rank, parsec_context_query(parsec, PARSEC_CONTEXT_QUERY_CORES), total);
        nb_errors++;
    }

    parsec_fini(&parsec);
#if defined(PARSEC_HAVE_MPI)
    MPI_Finalize();
#endif
    return (0 == nb_errors) ? EXIT_SUCCESS : EXIT_FAILURE;
}
