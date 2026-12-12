/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

/*
 * lfq takes several tasks from the overflow queue in one visit: the thread
 * executes the first one and keeps the others in its refill list, which the
 * other threads take from only late. A thread that stops selecting tasks for
 * a long time, to manage a device, calls __parsec_schedule_flush_private()
 * first. That call must hand back the refill list too: its tasks go back to
 * the front of the overflow queue, which they left before the tasks that are
 * still in it, and the next thread that visits the queue takes them first.
 *
 * This test drives the lfq module of two execution streams directly (the
 * context is never started, so the thread of the second stream waits). It
 * schedules NB_TASKS tasks at distance 1, which sends them all to the overflow
 * queue, lets stream 0 select one, flushes stream 0, and checks that stream 1
 * then selects every other task once, in the order of the queue. Without the
 * flush, stream 1 would take the tasks still in the queue first, and the ones
 * of the refill list of stream 0 only after them.
 */
#include "parsec.h"
#include "parsec/parsec_internal.h"
#include "parsec/scheduling.h"
#include "parsec/mca/sched/sched.h"
#include "tests/tests_runtime.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* More than the default batch (32), so that the order tells whether the
 * refill list was handed back even if the batch below is not taken. */
#define NB_TASKS 100
#define BATCH    "4"

static int task_id(parsec_task_t **tasks, parsec_task_t *task)
{
    int id = task->locals[0].value;
    return (id >= 0 && id < NB_TASKS && tasks[id] == task) ? id : -1;
}

int main(int argc, char *argv[])
{
    parsec_context_t *parsec = NULL;
    parsec_execution_stream_t *es0, *es1;
    parsec_task_t *tasks[NB_TASKS], *task, *ring = NULL;
    parsec_vp_t *vp;
    const char *sched_name, *error = NULL;
    int32_t distance;
    int rc, i, id, expected = 1, nb_left;

    /* this test is about lfq, whatever the environment asks for */
    setenv("PARSEC_MCA_mca_sched", "lfq", 1);
    setenv("PARSEC_MCA_sched_lfq_overflow_batch", BATCH, 1);

    rc = parsec_tests_context_init(2, PARSEC_TEST_THREAD_SERIALIZED,
                                   &argc, &argv, &parsec, NULL, NULL);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");

    sched_name = parsec_current_scheduler->component->base_version.mca_component_name;
    vp = parsec_my_execution_stream()->virtual_process;
    if( 0 != strcmp(sched_name, "lfq") ) {
        fprintf(stderr, "FAIL the selected scheduler is %s, not lfq\n", sched_name);
        (void)parsec_tests_context_fini(&parsec);
        return EXIT_FAILURE;
    }
    if( vp->nb_cores < 2 ) {
        fprintf(stderr, "FAIL the context has %d execution stream, not 2\n", vp->nb_cores);
        (void)parsec_tests_context_fini(&parsec);
        return EXIT_FAILURE;
    }
    es0 = vp->execution_streams[0];
    es1 = vp->execution_streams[1];

    for( i = 0; i < NB_TASKS; i++ ) {
        tasks[i] = PARSEC_OBJ_NEW(parsec_task_t);
        tasks[i]->priority = 0;
        tasks[i]->locals[0].value = i;
        PARSEC_LIST_ITEM_SINGLETON(tasks[i]);
        if( NULL == ring ) {
            ring = tasks[i];
        } else {
            parsec_list_item_ring_push(&ring->super, &tasks[i]->super);
        }
    }
    /* at distance 1, the bounded buffer of stream 0 passes the whole ring on
     * to the overflow queue, in the order of the ring */
    parsec_current_scheduler->module.schedule(es0, ring, 1);

    /* stream 0 takes a batch from the queue: it gets the first task, the next
     * ones wait in its refill list */
    task = parsec_current_scheduler->module.select(es0, &distance);
    if( NULL == task || 0 != task_id(tasks, task) ) {
        error = "stream 0 did not select the first task of the queue";
        goto empty_queues;
    }

    /* stream 0 is about to stop selecting tasks */
    rc = __parsec_schedule_flush_private(es0);
    if( PARSEC_SUCCESS != rc ) {
        error = "__parsec_schedule_flush_private() failed";
        goto empty_queues;
    }

    while( expected <= NB_TASKS &&
           NULL != (task = parsec_current_scheduler->module.select(es1, &distance)) ) {
        id = task_id(tasks, task);
        if( id < 0 ) {
            error = "stream 1 selected an unknown task";
            break;
        }
        if( id != expected ) {
            fprintf(stderr, "stream 1 selected task %d where task %d was expected\n", id, expected);
            error = "stream 1 did not select the tasks in the order of the queue";
            break;
        }
        expected++;
    }
    if( NULL == error && expected != NB_TASKS ) {
        fprintf(stderr, "stream 1 selected %d of the %d tasks left\n", expected - 1, NB_TASKS - 1);
        error = "stream 1 did not find every task";
    }
    if( NULL == error && NULL != parsec_current_scheduler->module.select(es0, &distance) ) {
        error = "stream 0 still had a task";
    }

  empty_queues:
    /* Empty the queues before the tasks are released: a run that went wrong
     * may stop with tasks still queued. If they do not empty, the tasks are
     * kept. */
    for( nb_left = 0; nb_left <= NB_TASKS; nb_left++ ) {
        if( NULL == parsec_current_scheduler->module.select(es1, &distance) &&
            NULL == parsec_current_scheduler->module.select(es0, &distance) ) break;
    }
    if( nb_left <= NB_TASKS ) {
        for( i = 0; i < NB_TASKS; i++ ) {
            PARSEC_OBJ_RELEASE(tasks[i]);
        }
    }

    if( NULL != error ) {
        fprintf(stderr, "FAIL %s\n", error);
    } else {
        printf("ok   stream 1 selected the %d tasks left in the order of the queue after stream 0 was flushed\n",
               NB_TASKS - 1);
    }

    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");

    return NULL == error ? EXIT_SUCCESS : EXIT_FAILURE;
}
