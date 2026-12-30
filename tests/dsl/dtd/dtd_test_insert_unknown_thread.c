/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

/* A thread that PaRSEC does not know inserts a task: this has to stop with an error
 * message. The task class is new ("first"), or already used by the main thread
 * ("again"). */

#include "parsec/runtime.h"

#include <pthread.h>
#include <stdio.h>
#include <string.h>

#include "tests/tests_timing.h"
#include "parsec/interfaces/dtd/insert_function.h"

static int empty_body(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    (void)es; (void)this_task;
    return PARSEC_HOOK_RETURN_DONE;
}

static void *insert_one(void *tp)
{
    parsec_dtd_insert_task((parsec_taskpool_t *)tp, empty_body, 0, PARSEC_DEV_CPU, "empty",
                           PASSED_BY_REF, NULL, PARSEC_INOUT, PARSEC_DTD_ARG_END);
    return NULL;
}

int main(int argc, char **argv)
{
    parsec_context_t *parsec;
    pthread_t thread;
    int rank, rc, again = (argc > 1) && !strcmp(argv[1], "again");

    rc = parsec_tests_context_init(2, PARSEC_TEST_THREAD_SERIALIZED, &argc, &argv, &parsec, &rank, NULL);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");

    parsec_taskpool_t *tp = parsec_dtd_taskpool_new();
    rc = parsec_context_add_taskpool(parsec, tp);
    PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");
    rc = parsec_context_start(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_start");

    if( again ) insert_one(tp);

    pthread_create(&thread, NULL, insert_one, tp);
    pthread_join(thread, NULL);

    printf("The insertion was not refused\n");
    return 1;
}
