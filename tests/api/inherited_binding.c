/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

/* PaRSEC binds its threads inside the CPU binding it inherits.
 *
 * The process takes the place of the launcher: it restricts itself to the last
 * half of its cores before parsec_init(), then reads the binding of each of its
 * threads from the system. The OS may number the PUs in another order than
 * hwloc, for instance alternately over the sockets, so a binding computed with
 * the wrong index leaves the restriction.
 *
 *   core  all the PUs of these cores
 *   pu    only the last PU of each of these cores, as for two processes that
 *         share cores and own one hyperthread each
 *
 * With the argument comm, for two processes or more, one of these cores gets no
 * worker. The communication thread must be bound to that core. The argument
 * bind_comm does the same, but names the core with the MCA parameter bind_comm.
 *
 * Usage: inherited_binding <core|pu> [comm|bind_comm] [-- <parsec parameters>]
 */

#include "parsec.h"
#include "parsec/utils/debug.h"
#include "tests/tests_runtime.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TEST_SKIPPED 10  /* SKIP_RETURN_CODE in tests/CMakeLists.txt */

#if defined(PARSEC_HAVE_HWLOC) && defined(PARSEC_HAVE_HWLOC_BITMAP) && defined(__linux__)

#include <dirent.h>
#include <hwloc.h>
#include <hwloc/linux.h>

/* Restrict the process to the last half of its cores. Return their number, or 0 if that is not possible. */
static int restrict_process(hwloc_topology_t topology, int one_pu, hwloc_bitmap_t mask)
{
    hwloc_bitmap_t inherited = hwloc_bitmap_alloc();
    int nb_cores, nb = 0;

    if( 0 != hwloc_get_cpubind(topology, inherited, HWLOC_CPUBIND_PROCESS) ) {
        hwloc_bitmap_free(inherited);
        return 0;
    }
    nb_cores = 0;
    for( hwloc_obj_t core = NULL; NULL != (core = hwloc_get_next_obj_by_type(topology, HWLOC_OBJ_CORE, core)); )
        nb_cores += hwloc_bitmap_intersects(core->cpuset, inherited);

    int skip = nb_cores - nb_cores / 2;
    for( hwloc_obj_t core = NULL; NULL != (core = hwloc_get_next_obj_by_type(topology, HWLOC_OBJ_CORE, core)); ) {
        if( !hwloc_bitmap_intersects(core->cpuset, inherited) || skip-- > 0 )
            continue;
        hwloc_bitmap_t pus = hwloc_bitmap_dup(core->cpuset);
        hwloc_bitmap_and(pus, pus, inherited);
        if( one_pu )
            hwloc_bitmap_only(pus, hwloc_bitmap_last(pus));
        hwloc_bitmap_or(mask, mask, pus);
        hwloc_bitmap_free(pus);
        nb++;
    }
    hwloc_bitmap_free(inherited);
    /* With a single core left, a thread that is bound and one that is not look the same */
    if( nb < 2 || 0 != hwloc_set_cpubind(topology, mask, HWLOC_CPUBIND_PROCESS) )
        return 0;
    return nb;
}

/* Count the threads of the process that can run outside of the mask, and the cores that have a thread bound to them:
 * a worker to one of the PUs of the core, the communication thread to all those in the mask */
static void read_threads(hwloc_topology_t topology, hwloc_bitmap_t mask, int *nb_outside, int *nb_bound)
{
    hwloc_bitmap_t cpuset = hwloc_bitmap_alloc(), bound = hwloc_bitmap_alloc();
    DIR *tasks = opendir("/proc/self/task");
    struct dirent *entry;

    *nb_outside = *nb_bound = 0;
    while( NULL != tasks && NULL != (entry = readdir(tasks)) ) {
        int tid = atoi(entry->d_name);
        hwloc_obj_t core;
        char *str;
        if( tid <= 0 || 0 != hwloc_linux_get_tid_cpubind(topology, tid, cpuset) )
            continue;
        core = hwloc_get_next_obj_covering_cpuset_by_type(topology, cpuset, HWLOC_OBJ_CORE, NULL);
        if( NULL != core && hwloc_bitmap_isincluded(cpuset, core->cpuset) )
            hwloc_bitmap_set(bound, core->logical_index);
        if( hwloc_bitmap_isincluded(cpuset, mask) )
            continue;
        hwloc_bitmap_list_asprintf(&str, cpuset);
        fprintf(stderr, "thread %d can run on PU %s, outside of the inherited binding\n", tid, str);
        free(str);
        (*nb_outside)++;
    }
    if( NULL != tasks )
        closedir(tasks);
    *nb_bound = hwloc_bitmap_weight(bound);
    hwloc_bitmap_free(cpuset);
    hwloc_bitmap_free(bound);
}

int main(int argc, char *argv[])
{
    parsec_context_t *parsec = NULL;
    hwloc_topology_t topology;
    hwloc_bitmap_t mask;
    int rc, nb_cores, nb_workers, nb_outside, nb_bound, world, pargc = 0;
    int one_pu = (argc > 1 && 0 == strcmp(argv[1], "pu"));
    int bind_comm = (argc > 2 && 0 == strcmp(argv[2], "bind_comm"));
    int comm = bind_comm || (argc > 2 && 0 == strcmp(argv[2], "comm"));
    char **pargv = NULL, *str;

    for( int a = 1; a < argc; a++ ) {
        if( 0 == strcmp(argv[a], "--") ) {
            pargc = argc - a;
            pargv = argv + a;
            break;
        }
    }

    hwloc_topology_init(&topology);
    hwloc_topology_load(topology);
    mask = hwloc_bitmap_alloc();
    /* The MPI launcher may have left a single core to each process: start from all of them */
    if( comm )
        (void)hwloc_set_cpubind(topology, hwloc_topology_get_topology_cpuset(topology), HWLOC_CPUBIND_PROCESS);
    nb_cores = restrict_process(topology, one_pu, mask);
    if( 0 == nb_cores ) {
        printf("skipped: this test needs four cores and a system that can bind\n");
        hwloc_bitmap_free(mask);
        hwloc_topology_destroy(topology);
        return TEST_SKIPPED;
    }

    nb_workers = nb_cores - comm;
    if( bind_comm ) {  /* the workers take the first cores */
        char core[16];
        snprintf(core, sizeof(core), "%d", nb_cores - 1);
        setenv("PARSEC_MCA_bind_comm", core, 1);
    }
    rc = parsec_tests_context_init(nb_workers, PARSEC_TEST_THREAD_SERIALIZED, &pargc, &pargv, &parsec, NULL, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");
    read_threads(topology, mask, &nb_outside, &nb_bound);
    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");

    hwloc_bitmap_list_asprintf(&str, mask);
    printf("inherited PUs %s: %d threads outside, %d cores with a bound thread for %d workers%s\n",
           str, nb_outside, nb_bound, nb_workers, comm ? " and the communication thread" : "");
    free(str);
    hwloc_bitmap_free(mask);
    hwloc_topology_destroy(topology);
    if( comm && world < 2 ) {
        fprintf(stderr, "a single process has no communication thread\n");
        return EXIT_FAILURE;
    }
    return (0 == nb_outside && nb_bound >= nb_cores) ? EXIT_SUCCESS : EXIT_FAILURE;
}

#else

int main(void)
{
    printf("skipped: this test needs hwloc and Linux\n");
    return TEST_SKIPPED;
}

#endif
