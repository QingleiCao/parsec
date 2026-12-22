/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

#include "parsec/parsec_config.h"
#include "parsec/parsec_internal.h"
#include "parsec/constants.h"
#include "parsec/runtime.h"
#include "parsec/scheduling.h"
#include "parsec/execution_stream.h"
#include "parsec/data_internal.h"
#include "parsec/sys/atomic.h"
#include "parsec/bindthread.h"
#include "parsec/utils/debug.h"
#include "parsec/utils/output.h"
#include "parsec/mca/device/device.h"
#include "parsec/mca/device/qpu/device_qpu_internal.h"
#include "parsec/mca/device/qpu/device_qpu_qiskit.h"

#include <pthread.h>
#include <sched.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/**
 * The QPU service: submission, admission, progress and completion.
 *
 * Who owns a task.
 *   - Until its body calls parsec_qpu_submit(), the worker running it.
 *   - From the moment its record is pushed on the submission stack, this
 *     file: one progress thread at a time, the one of the QPU that holds it,
 *     or whichever holds the lock of the pool while the task waits. The
 *     worker that ran the body returns ASYNC and leaves the task alone.
 *   - From the hand-off on, the scheduler and then whichever worker picks
 *     the task up. No progress thread keeps a pointer to the task, to its
 *     data or to its taskpool past that point: the worker may complete the
 *     task, and the taskpool may terminate and be freed, at any moment.
 *
 * Where it runs. On the ranks that own a QPU. Each QPU of a rank has a
 * service of its own: a backend, opened when the device of that QPU is
 * attached, so that a backend that cannot be used gives no device; and a
 * progress thread, which starts with the first submission of the rank. All
 * of them stop when the context is finalized, before the workers are
 * joined. A submission on a rank that owns no QPU is refused.
 *
 * Which QPU runs a task. The QPUs of a rank share the tasks that wait: the
 * pool. A task is bound to a QPU when that QPU has a place for its job and
 * takes it, not before; a QPU holds no data, so nothing has to be decided
 * earlier. A QPU takes, of the tasks it may run, the first by priority and
 * then by arrival. It may run a task that named it (parsec_qpu_submit_on),
 * and a task that named none when its backend takes the circuit and the
 * shots. So no place stays empty while a task that could use it waits, a
 * faster QPU takes more tasks without anybody estimating anything, and a QPU
 * that stops answering keeps only the tasks it has.
 *   That is device_qpu_bind = free, the default. With finish, a QPU that has
 * a free place may leave a task it could run to another QPU for a while: for
 * as long as running it here would cost more than there. See
 * waiting_next_finish(). Then a place can stay empty while a task waits, on
 * purpose and for a time that the estimates bound. The QPU that left the
 * task tells the ones it left it for, and looks again by itself when it may
 * take it (qpu_looked_in_vain()).
 *   With width, a QPU whose last task had a circuit of another number of
 * qubits than the task the default gives it takes instead, of the tasks it
 * may run that have the priority of that one, the first whose circuit has
 * the width of its last task: a simulator spends time of its own on a job
 * whose register differs from the one before it. Nothing waits for that:
 * with no such task it takes the default one, and a task passed over
 * QPU_BIND_WIDTH_PASSES times is taken next. See waiting_next_width().
 *   The device layer selected a QPU module for the task before its body ran,
 * always the same one, and added the task's load to it. The body takes that
 * load off again; the QPU that takes the task makes itself the task's device
 * and carries its load until the task completes or goes back to wait. The
 * scheduler takes the load off the task's device when the task completes,
 * as it does for every device.
 *
 * How a task is completed. No progress thread ever calls
 * __parsec_complete_execution(). It marks the task as past its body
 * (PARSEC_TASK_STATUS_COMPLETE) and gives it to the scheduler; the worker that
 * selects it goes straight to the completion in __parsec_task_progress(). So
 * the dependencies are released, the inputs unpinned and the task counted
 * out of its taskpool on a worker's execution stream, exactly as for a task
 * whose body returned DONE. Nothing here touches a termination detector or
 * a task count.
 *
 * What a failure does. Nothing that goes wrong with a job reaches the
 * scheduler as an error: the task completes normally, and its result says
 * what happened.
 *   - A job that fails, cannot give its results, is refused for good, or
 *     takes longer than its QPU's job_timeout for each task it carries (it
 *     is then cancelled) sends its tasks back to wait, each for a new job
 *     with a new tag, on whichever QPU takes it, until the task has had
 *     1 + max_retries jobs.
 *   - A submission the backend cannot take for now is asked again on the
 *     same QPU, with the same tag, after a back-off that doubles; that QPU
 *     submits nothing else in between, because the provider may have the
 *     job all the same. When that has lasted the QPU's unavailable_timeout,
 *     the submission is given up on at the backend (which cancels the job if
 *     it is there), and the QPU is taken for down. A task of that job, and a
 *     task that waits, completes as "unavailable" when no QPU of the rank
 *     that may run it is up; the others wait for a QPU that is.
 *   - A QPU that is down takes the tasks that have nowhere else to go. After
 *     a while it is tried again with one job; if that one is not taken
 *     either, it is given back at once and the QPU is left alone for twice
 *     as long.
 *   - A final state for a job that is not in flight is counted and ignored:
 *     the first final state of a job is the only one acted upon.
 *
 * How tasks share a job. A job carries the circuit of one task, or those of
 * several (max_batch, and what the backend takes per job). No task is held
 * back to fill a job: a task that arrives while a job can be submitted goes
 * at once. Tasks share a job only when they wait together and there are
 * more of them than jobs that can be submitted at that moment, on all the
 * QPUs of the rank; then they are spread evenly over those jobs, in the
 * order they wait in. Each task keeps its own result and completes on its
 * own. Tasks that share a job ask for the same number of shots and are at
 * their first job: a job that fails, with one task or with several, sends
 * each of its tasks back to be retried alone. Sharing a job takes nothing
 * from a task that it had alone: a job of n tasks may stay at the backend n
 * times as long as a job of one before it is given up on.
 *
 * Who wakes whom. A progress thread sleeps in its backend. A QPU shows the
 * places it has (room) only while its thread sleeps or is about to: a thread
 * at work may be inside a call to its backend, which lasts as long as a
 * provider takes to answer, and a task must not wait for that while another
 * QPU sleeps. A body pushes its task, then reads the rooms and wakes a QPU
 * that shows one. A thread that puts tasks into the pool, from the stack or
 * because a job failed, wakes the others that show room, before it calls
 * its backend again. And a thread that is done shows its room first and then
 * looks once more at the stack and at the pool before it sleeps. Whoever
 * comes with a task either sees the room and wakes the thread, or came
 * before the room was shown and is found by that last look: a task is never
 * left beside a free place for longer than it takes a thread to wake up.
 * Nobody is woken for a task it cannot take, so threads do not keep each
 * other awake; with device_qpu_bind = finish a QPU is woken for a task left
 * to it, on which the task costs least (qpu_weigh()), and which it takes
 * at once if it has a place and may submit.
 */

#define QPU_LOAD(PTR)        PARSEC_QPU_LOAD(PTR)
#define QPU_STORE(PTR, VAL)  PARSEC_QPU_STORE(PTR, VAL)

#define QPU_SVC_DOWN      0
#define QPU_SVC_STARTING  1
#define QPU_SVC_UP        2
#define QPU_SVC_FAILED    3

#define QPU_MAX_EVENTS    64
#define QPU_MAX_BACKENDS  8
#define QPU_MAX_QPUS      PARSEC_QPU_MAX_QPUS
/* The longest the service waits before asking an unavailable backend again. */
#define QPU_BACKOFF_MAX_NS  30000000000LL
/* A QPU that is down is left alone for its unavailable_timeout, then for
 * twice that, and so on up to this many times. */
#define QPU_COOLDOWN_MAX  8

/* device_qpu_bind: which of the tasks that wait a QPU takes. */
#define QPU_BIND_FREE     0
#define QPU_BIND_FINISH   1
#define QPU_BIND_WIDTH    2
/* With finish and with width: the tasks one look weighs beside the one the
 * default would take (the first ones of the heap); with finish, the shortest
 * time after which a QPU that took none looks again by itself. */
#define QPU_BIND_WINDOW   64
#define QPU_LEFT_MIN_NS   100000LL
/* With width: a task passed over this many times for tasks of the width of
 * a QPU's last task is taken next all the same. */
#define QPU_BIND_WIDTH_PASSES 16
/* A QPU counts as slower than another when its jobs take more than this many
 * times as long, once what they vary by is taken off: less than that is the
 * noise of two averages. */
#define QPU_BIND_SLOWER   2
/* A slower QPU that has stood idle beside tasks for this many times what a
 * job costs more on it takes one all the same: what a job takes there is
 * measured again, and one job in so many is what that costs at most. */
#define QPU_BIND_PROBE    20
/* A QPU whose jobs so far all carried a circuit that was new to it says what
 * a job takes there from this many of them on. */
#define QPU_BIND_ALL_FIRST 4
/* The last jobs of each kind a QPU remembers the times of; and the last jobs
 * whose run it remembers, to see how many its backend runs at once. */
#define QPU_BIND_TIMES    8
#define QPU_BIND_RAN      32
/* The most later jobs of a circuit that keeping it on a slower QPU is taken
 * to cost: enough for a first job of a thousand times a job's difference. */
#define QPU_BIND_LATER    1024
/* Idle time a QPU held back, because a QPU that has the circuit was about to
 * be free, pays for a task all the same once it is this many times the first
 * job, and is then spent whole (qpu_verdict()). A holder that is never far
 * from free can still be one that is never short of tasks: beside it a QPU
 * that stands idle for that long takes its share. */
#define QPU_BIND_HELD     6
/* What a look makes of a task that waits. */
#define QPU_TAKE_NOT      0     /* not for this QPU yet */
#define QPU_TAKE_NOW      1     /* it costs no more here than anywhere */
#define QPU_TAKE_DUE      2     /* it costs more here, and has waited for that long, or this QPU has */
/* A circuit on a QPU. */
#define QPU_CIRCUIT_FIRST 1     /* in its first job there, which has not ended */
#define QPU_CIRCUIT_DONE  2     /* a job with it ended well there */
/* What a look found for the task it returns. */
#define QPU_TOOK_NAMED    0     /* it named this QPU */
#define QPU_TOOK_HOME     1     /* its circuit is on this QPU */
#define QPU_TOOK_NEW      2     /* its circuit is on no QPU */
#define QPU_TOOK_MOVED    3     /* its circuit is on other QPUs only */

/* A task between its body and its completion. */
typedef struct qpu_task_s {
    struct qpu_task_s    *next;        /* submission stack, and lists of tasks to complete */
    parsec_task_t        *task;
    parsec_qpu_request_t  request;
    parsec_qpu_result_t  *result;      /* inside the task's output copy */
    uint64_t              seq;         /* arrival order */
    uint64_t              tag;         /* of the task; a job's tag is that of its first task plus
                                        * the number of the attempt this job is for that task */
    int64_t               t_hook;
    int64_t               t_submit;    /* when its last job was first asked for */
    int32_t               priority;
    int                   vp_id;
    uint32_t              batch;       /* tasks in the last job a backend took for it */
    uint16_t              attempts;    /* jobs the backends took for this task, or refused for good */
    uint16_t              formed;      /* jobs put together for it, taken by a backend or not: the
                                        * low byte of the tag of the next one */
    uint16_t              may_run;     /* the QPUs of this rank that may run it, one bit each */
    int16_t               pin;         /* the QPU it named, among those of this rank; -1 for any */
    int16_t               ran_on;      /* the QPU that had its last job; -1 before the first */
    int16_t               avoid;       /* the QPU whose job for it just failed: its next job goes
                                        * to another one when there is one; -1 for none */
    int16_t               bound;       /* the QPU that carries its load now; -1 while it waits */
    uint8_t               typed;       /* its body is of the QPU type: its device and its load are
                                        * the scheduler's, and ours to move between QPUs */
    uint16_t              passed;      /* device_qpu_bind = width: the times a QPU took another task
                                        * before it, for the width of the QPU's last task */
    /* device_qpu_bind = finish */
    uint64_t              circuit_id;  /* the digest of its circuit */
    int64_t               t_wait;      /* since when it waits, this time */
} qpu_task_t;

/* What a backend is asked to run in one go: the circuit of one task, or
 * those of several that were waiting together. It exists from the moment it
 * is put together until its end is known; its tasks outlive it. */
typedef struct qpu_job_s {
    parsec_qpu_job_id_t   id;          /* at the backend, while in flight */
    uint64_t              tag;
    int64_t               t_submit;    /* when it was first asked for */
    int64_t               deadline;    /* in flight: when it has taken too long */
    int64_t               t_taken;     /* when the backend took it */
    int                   first;       /* device_qpu_bind = finish: how many of its circuits were new to its QPU */
    int                   probe;       /* ... it was taken to find out what a job takes there */
    uint32_t              nb;          /* tasks it carries, at least one */
    parsec_qpu_request_t *requests;    /* [nb] what the backend is given, in the order they waited in */
    qpu_task_t          **tasks;       /* [nb] */
    parsec_qpu_result_t **results;     /* [nb] where the backend writes */
} qpu_job_t;

/* Tasks that wait: a binary heap, highest task priority first and, among
 * equal priorities, first come first served. */
typedef struct qpu_heap_s {
    qpu_task_t **items;
    uint32_t     n, cap;
} qpu_heap_t;

/* device_qpu_bind = finish: a circuit a QPU ran, or runs. */
typedef struct qpu_circuit_s {
    uint64_t id;          /* its digest */
    uint32_t state;       /* QPU_CIRCUIT_* */
    uint32_t jobs;        /* the tasks with it that ended well there */
} qpu_circuit_t;

/* One QPU of this rank. */
typedef struct qpu_service_s {
    int                         index;      /* among the QPUs of this rank */
    int                         number;     /* in the list of the run */
    parsec_device_qpu_module_t *device;
    parsec_qpu_backend_t       *backend;    /* open from the attachment of the device, or from the start */
    parsec_qpu_caps_t           caps;
    pthread_t                   thread;
    parsec_execution_stream_t   es;         /* the progress thread's own stream */
    uint32_t                    max_outstanding;
    uint32_t                    max_batch;              /* tasks a job may carry */
    uint32_t                    max_attempts;           /* jobs a task may have: 1 + retries */
    int64_t                     poll_max_ns;
    int64_t                     submit_interval_ns;
    int64_t                     job_timeout_ns;         /* 0: none */
    int64_t                     unavailable_timeout_ns;
    int64_t                     backoff_min_ns;

    /* Used by its progress thread only. */
    qpu_job_t                 **in_flight;
    uint32_t                    in_flight_n;
    qpu_job_t                  *deferred;    /* its submission was not taken: it is the next one asked */
    int64_t                     t_next_submit; /* nothing is submitted before */
    int64_t                     t_interval;    /* ... and, by submit_interval alone, nothing before */
    int64_t                     t_retry;       /* when it has to look again by itself; INT64_MAX: not */
    int64_t                     t_unavailable; /* since when the backend takes nothing; 0 when it does */
    int64_t                     backoff_ns;
    int64_t                     latency_ns;    /* moving average of the time a job takes; 0 before the first */
    int64_t                     t_probe;       /* down: when it is tried again */
    int64_t                     cooldown_ns;   /* down: how long it is left alone the next time */
    int                         probing;       /* it was down, and its next job tells whether it still is */
    uint16_t                    put_back;      /* QPUs that may run what it put into the pool and left there */
    uint16_t                    put_back_pinned; /* ... of which: tasks that named their QPU */
    /* device_qpu_bind = finish */
    int                         left;          /* its last look left tasks to other QPUs, and took none */
    int64_t                     left_since;    /* when it last looked, had a free place and left tasks; 0: it did not */
    int64_t                     left_seen;     /* ... and for how long tasks had waited in all, then */
    int64_t                     idle_ns;       /* how long it stood idle beside tasks that waited, less what it took tasks for */
    /* What its jobs took, per task: a moving average of those whose circuit
     * was here, and one of those that carried a circuit that was new here;
     * how far a job was from its average, on average; how many jobs are
     * behind each; what it was given to start from; and the last times of
     * each kind, of which the shortest tell what a first job adds. */
    int64_t                     avg_home_ns, avg_first_ns;
    int64_t                     dev_home_ns, dev_first_ns;
    int64_t                     jobs_timed_home, jobs_timed_first;
    int64_t                     given_job_ns, given_first_ns;
    int64_t                     home_times[QPU_BIND_TIMES], first_times[QPU_BIND_TIMES];
    uint32_t                    first_tasks[QPU_BIND_TIMES];   /* the tasks of each of those first jobs, */
    uint32_t                    first_new[QPU_BIND_TIMES];     /* and how many circuits each carried that were new */
    uint32_t                    home_n, home_at, first_n, first_at;
    /* When its last jobs ran, as its backend says: for how many it runs at
     * once (qpu_note_concurrency()). */
    int64_t                     ran_from[QPU_BIND_RAN], ran_to[QPU_BIND_RAN];
    uint32_t                    ran_n, ran_at;
    int32_t                     ran_most;      /* the most of them seen to run at once */
    int64_t                     wait_least;    /* the shortest time a job waited at its backend before it ran */

    /* Read by others. */
    int32_t                     room;        /* the places it has, shown while its thread sleeps or is
                                              * about to; 0 while the thread is at work, which may be
                                              * inside a call to its backend */
    int32_t                     places;      /* jobs it could submit now: places left, or 0 while a
                                              * submission is being asked again */
    int64_t                     submit_at;   /* device_qpu_bind = finish: it submits nothing before this; */
    int32_t                     conc;        /* ... and the jobs its backend runs at once, once a job was seen
                                              * to wait there; 0 before; */
    int64_t                     free_at;     /* ... and when it is expected to have a place free again, 0 for
                                              * now (qpu_publish_free_at()) */
    int32_t                     down;        /* its backend took nothing for too long */
    qpu_heap_t                  pinned;      /* tasks that named it and wait; under the lock of the pool */
    /* device_qpu_bind = finish. The circuits this QPU ran, or runs, the
     * oldest replaced first; and where each is, by its digest (open
     * addressing: the place in circuits[] plus one, 0 for none). Under the
     * lock of the pool. */
    qpu_circuit_t              *circuits;
    uint32_t                   *circuits_slot;
    uint32_t                    circuits_n, circuits_next, circuits_mask;
    uint64_t                    held_epoch;  /* what held() of its backend said last; by its thread, */
    int                         held_due;    /* ... which asks again, its last held() having failed */
    /* What a job is expected to take here when its circuit is here (0: not
     * known), by how much the jobs differed from that, and what one adds
     * whose circuit is not here (negative: not known). Written by its
     * thread. */
    int64_t                     est_job_ns;
    int64_t                     est_dev_ns;
    int64_t                     est_first_ns;
    int32_t                     est_from_first;  /* what a job takes was told by first jobs only */

    /* Counters, read by other threads. */
    int64_t                     jobs_submitted;
    int64_t                     wait_calls;
    int64_t                     jobs_failed;
    int64_t                     jobs_timed_out;
    int64_t                     retries;
    int64_t                     submit_deferred;
    int64_t                     submit_pending;
    int64_t                     came_back;
    int64_t                     stray_events;
    int64_t                     c_in_flight, max_in_flight;
    int64_t                     jobs_timed, latency_sum_ns;
    int64_t                     jobs_coalesced, tasks_coalesced, max_job_tasks;
    int64_t                     tasks_moved;
    int64_t                     tasks_executed;
    int64_t                     bind_home, bind_new, bind_moved, bind_waited, bind_left, first_circuits;
    int64_t                     bind_moved_idle, bind_idle_held, bind_idle_escaped;
    int64_t                     held_circuits, held_lost, first_said;
    int64_t                     width_changes, width_taken;
    int32_t                     last_width;  /* qubits of the circuit of the last task it took; -1 before
                                              * the first. Under the lock of the pool */
} qpu_service_t;

/* The QPUs of this rank, and what they share. */
typedef struct qpu_pool_s {
    int32_t                    state;      /* QPU_SVC_* */
    int32_t                    enabled;    /* the current context may use the service */
    int32_t                    stop;

    parsec_context_t          *context;
    int                        nb;         /* QPUs of this rank */
    int                        alike;      /* their backends take the same circuits and shots */
    int                        bind;       /* QPU_BIND_* */
    double                     first_weight; /* device_qpu_bind_first_weight */
    uint32_t                   circuits_kept;
    qpu_service_t              svc[QPU_MAX_QPUS];
    int64_t                    t_start;

    qpu_task_t                *submissions; /* stack, pushed by task bodies */
    int64_t                    next_seq;
    int64_t                    wake_next;   /* which QPU the next body tries first */

    /* The tasks that wait for a job: those that named no QPU, and for each
     * QPU those that named it (svc[].pinned). One lock for all of it. */
    pthread_mutex_t            lock;
    qpu_heap_t                 shared;
    /* device_qpu_bind = finish: for how long at least one task that named
     * no QPU has waited, in all; and since when one does now, 0 for none. */
    int64_t                    waited_ns, waited_since;

    /* Counters, read by other threads. */
    int64_t                    tasks_submitted;
    int64_t                    tasks_completed;
    int64_t                    empty_jobs;
    int64_t                    tasks_failed;
    int64_t                    tasks_rejected;
    int64_t                    tasks_unavailable;
    int64_t                    waiting;     /* in the heaps */
    int64_t                    c_pending;   /* that, and the tasks of submissions being asked again */
    int64_t                    max_pending;
} qpu_pool_t;

static qpu_pool_t pool = { .lock = PTHREAD_MUTEX_INITIALIZER };
/* Not reset when a service starts: it is about the process. */
static int64_t qpu_refused_hardware = 0;
/* Why task bodies cannot use the service, when they cannot. */
static const char *qpu_off_reason = "device_qpu_enabled is not set";

static inline void    ctr_add(int64_t *c, int64_t d) { (void)parsec_atomic_fetch_add_int64(c, d); }
static inline int64_t ctr_get(int64_t *c)            { return QPU_LOAD(c); }
/* For high-water marks, which several threads may move. */
static inline void    ctr_max(int64_t *c, int64_t v)
{
    int64_t cur = QPU_LOAD(c);
    while( (v > cur) && !parsec_atomic_cas_int64(c, cur, v) ) cur = QPU_LOAD(c);
}

/* ------------------------------------------------------------------------
 * Backends
 * --------------------------------------------------------------------- */

static const parsec_qpu_backend_ops_t *qpu_backends[QPU_MAX_BACKENDS + 1] = {
    &parsec_qpu_backend_mock_ops,
    &parsec_qpu_backend_adapter_ops,
#if defined(PARSEC_HAVE_QPU_QRMI)
    &parsec_qpu_backend_qrmi_ops,          /* physical: refused unless device_qpu_allow_hardware */
    &parsec_qpu_backend_qrmi_test_ops,     /* on a test's calls only */
#endif  /* defined(PARSEC_HAVE_QPU_QRMI) */
    NULL
};

const parsec_qpu_backend_ops_t *parsec_qpu_backend_find(const char *name)
{
    if( NULL == name ) return NULL;
    for( int i = 0; NULL != qpu_backends[i]; i++ ) {
        if( 0 == strcmp(name, qpu_backends[i]->name) ) return qpu_backends[i];
    }
    return NULL;
}

int parsec_qpu_backend_register(const parsec_qpu_backend_ops_t *ops)
{
    int i;

    if( (NULL == ops) || (NULL == ops->name) ) return PARSEC_ERR_BAD_PARAM;
    for( i = 0; NULL != qpu_backends[i]; i++ ) {
        if( 0 == strcmp(ops->name, qpu_backends[i]->name) ) return PARSEC_ERR_EXISTS;
    }
    if( QPU_MAX_BACKENDS == i ) return PARSEC_ERR_OUT_OF_RESOURCE;
    qpu_backends[i] = ops;
    return PARSEC_SUCCESS;
}

/* The one rule that keeps a run from reaching hardware by accident. */
static int qpu_backend_refused(const parsec_qpu_backend_ops_t *ops, int says_physical)
{
    if( (!ops->physical && !says_physical) || parsec_qpu_params.allow_hardware ) return 0;
    ctr_add(&qpu_refused_hardware, 1);
    parsec_warning("QPU: backend %s drives a quantum device and device_qpu_allow_hardware is not set; "
                   "it is not used, and quantum tasks cannot run in this context", ops->name);
    return 1;
}

/* ------------------------------------------------------------------------
 * The tasks that wait. Everything here is called with the lock of the pool
 * held, by a progress thread.
 * --------------------------------------------------------------------- */

static inline int task_before(const qpu_task_t *a, const qpu_task_t *b)
{
    if( a->priority != b->priority ) return a->priority > b->priority;
    return a->seq < b->seq;
}

static void heap_insert(qpu_heap_t *heap, qpu_task_t *item)
{
    if( heap->n == heap->cap ) {
        heap->cap   = (0 == heap->cap) ? 64 : 2 * heap->cap;
        heap->items = (qpu_task_t**)realloc(heap->items, heap->cap * sizeof(qpu_task_t*));
    }
    uint32_t i = heap->n++;
    while( i > 0 ) {
        uint32_t parent = (i - 1) / 2;
        if( !task_before(item, heap->items[parent]) ) break;
        heap->items[i] = heap->items[parent];
        i = parent;
    }
    heap->items[i] = item;
}

/* Take out the task at position pos, which is the first one for pos 0. */
static qpu_task_t *heap_remove(qpu_heap_t *heap, uint32_t pos)
{
    qpu_task_t *out = heap->items[pos], *last = heap->items[--heap->n];
    uint32_t i = pos;

    if( pos == heap->n ) return out;       /* it was the last one */
    /* The last task takes the hole, and moves to where it belongs: up when
     * it is before the parent of the hole, which can only be when the hole
     * is not the root, and down otherwise. */
    while( i > 0 ) {
        uint32_t parent = (i - 1) / 2;
        if( !task_before(last, heap->items[parent]) ) break;
        heap->items[i] = heap->items[parent];
        i = parent;
    }
    if( i == pos ) {
        for(;;) {
            uint32_t child = 2 * i + 1;
            if( child >= heap->n ) break;
            if( (child + 1 < heap->n) && task_before(heap->items[child + 1], heap->items[child]) ) child++;
            if( !task_before(heap->items[child], last) ) break;
            heap->items[i] = heap->items[child];
            i = child;
        }
    }
    heap->items[i] = last;
    return out;
}

/* The QPUs of this rank that are not down, one bit each. */
static inline uint16_t qpu_up_mask(void)
{
    uint16_t mask = 0;

    for( int i = 0; i < pool.nb; i++ ) {
        if( !QPU_LOAD(&pool.svc[i].down) ) mask |= (uint16_t)(1u << i);
    }
    return mask;
}

/* May this QPU take this task now? One it may run. But not, when a QPU
 * that is up could take the task instead: a task whose last job failed on
 * this one, which would otherwise come back to the QPU that fails fastest;
 * nor, for a QPU that is down, any task. A task that named its QPU, and one
 * that has nowhere else to go, is taken all the same. */
static inline int qpu_may_take(const qpu_service_t *s, const qpu_task_t *item, uint16_t up)
{
    const uint16_t me = (uint16_t)(1u << s->index);

    if( !(item->may_run & me) ) return 0;
    if( (up & me) && (item->avoid != s->index) ) return 1;
    return (0 == (item->may_run & up & ~me));
}

/* Put a task among those that wait. */
static void waiting_insert(qpu_task_t *item)
{
    item->t_wait = parsec_qpu_now_ns();
    if( (item->pin < 0) && (0 == pool.shared.n) ) pool.waited_since = item->t_wait;
    heap_insert((item->pin >= 0) ? &pool.svc[item->pin].pinned : &pool.shared, item);
    ctr_add(&pool.waiting, 1);
    ctr_add(&pool.c_pending, 1);
    ctr_max(&pool.max_pending, ctr_get(&pool.c_pending));
}

static qpu_task_t *waiting_take(qpu_heap_t *heap, uint32_t pos)
{
    qpu_task_t *item = heap_remove(heap, pos);

    ctr_add(&pool.waiting, -1);
    ctr_add(&pool.c_pending, -1);
    if( (heap == &pool.shared) && (0 == pool.shared.n) && (0 != pool.waited_since) ) {
        pool.waited_ns   += parsec_qpu_now_ns() - pool.waited_since;
        pool.waited_since = 0;
    }
    return item;
}

/* What a look at the tasks that wait found, beside the task it returns. */
typedef struct qpu_look_s {
    int      kind;        /* QPU_TOOK_*, of the task it returns */
    int      probe;       /* device_qpu_bind = finish: it is taken to find out what a job takes here */
    int64_t  paid;        /* ... the idle time of this QPU it is taken for; 0: it is taken for itself */
    int      held;        /* ... the idle time would have paid for a task, and did not: a QPU that
                           *     has its circuit was about to be free (qpu_verdict()) */
    int      escaped;     /* ... it is taken for idle time held back that reached QPU_BIND_HELD
                           *     first jobs, all of which it spends */
    int64_t  credit;      /* ... how long this QPU stood idle beside tasks that waited, since its last look, */
    int64_t  seen;        /* and for how long tasks have waited in all, so far */
    uint32_t left;        /* ... tasks it could have run and leaves for now, */
    uint16_t left_for;    /* the QPUs on which those cost least, */
    int64_t  again;       /* and when the first of them may be taken here; INT64_MAX: none is left */
    qpu_task_t *width_over; /* device_qpu_bind = width: the task the default gives, passed over for the
                           *     width of this QPU's last task; NULL: none */
} qpu_look_t;

/* ------------------------------------------------------------------------
 * device_qpu_bind = finish: what the QPUs have, and what they need
 * --------------------------------------------------------------------- */

static inline uint32_t qpu_circuit_place(const qpu_service_t *s, uint64_t id)
{
    return (uint32_t)parsec_qpu_mix64(id) & s->circuits_mask;
}

/* Where a circuit is in the table of a QPU, or -1. With the lock of the pool. */
static int qpu_circuit_find(const qpu_service_t *s, uint64_t id)
{
    uint32_t e;

    if( NULL == s->circuits_slot ) return -1;
    for( uint32_t h = qpu_circuit_place(s, id); 0 != (e = s->circuits_slot[h]); h = (h + 1) & s->circuits_mask ) {
        if( s->circuits[e - 1].id == id ) return (int)(e - 1);
    }
    return -1;
}

static void qpu_circuit_index(qpu_service_t *s, uint32_t at)
{
    uint32_t h = qpu_circuit_place(s, s->circuits[at].id);

    while( 0 != s->circuits_slot[h] ) h = (h + 1) & s->circuits_mask;
    s->circuits_slot[h] = at + 1;
}

static void qpu_circuit_unindex(qpu_service_t *s, uint32_t at)
{
    const uint32_t mask = s->circuits_mask;
    uint32_t i = qpu_circuit_place(s, s->circuits[at].id);

    while( s->circuits_slot[i] != at + 1 ) {
        if( 0 == s->circuits_slot[i] ) return;
        i = (i + 1) & mask;
    }
    /* Close the gap: an entry further on moves up unless its own place is
     * between the gap and where it is. */
    for( uint32_t j = (i + 1) & mask; 0 != s->circuits_slot[j]; j = (j + 1) & mask ) {
        const uint32_t k = qpu_circuit_place(s, s->circuits[s->circuits_slot[j] - 1].id);

        if( (i <= j) ? ((k <= i) || (k > j)) : ((k <= i) && (k > j)) ) {
            s->circuits_slot[i] = s->circuits_slot[j];
            i = j;
        }
    }
    s->circuits_slot[i] = 0;
}

/* This QPU has that circuit from now on, in that state: a job with it is
 * put together here, or ended well here. With the lock of the pool. */
static void qpu_circuit_set(qpu_service_t *s, uint64_t id, uint32_t state)
{
    int at = qpu_circuit_find(s, id);

    if( NULL == s->circuits_slot ) return;
    if( at >= 0 ) {
        if( QPU_CIRCUIT_DONE != s->circuits[at].state ) s->circuits[at].state = state;    /* done stays done */
        if( (QPU_CIRCUIT_DONE == state) && (s->circuits[at].jobs < UINT32_MAX) ) s->circuits[at].jobs++;
        return;
    }
    if( s->circuits_n < pool.circuits_kept ) {
        at = (int)s->circuits_n++;
    } else {
        at = (int)s->circuits_next;
        s->circuits_next = (s->circuits_next + 1) % pool.circuits_kept;
        qpu_circuit_unindex(s, (uint32_t)at);
    }
    s->circuits[at].id    = id;
    s->circuits[at].state = state;
    s->circuits[at].jobs  = (QPU_CIRCUIT_DONE == state) ? 1 : 0;
    qpu_circuit_index(s, (uint32_t)at);
}

/* A job of this QPU is over. When it ended well, its circuits are here for
 * good. When it did not (it failed, was refused, timed out, or was given up
 * on), a circuit that was new here with this job is not here after all: the
 * next job with it is a first job again, here or elsewhere. Takes the lock
 * of the pool; before the tasks of the job are given back: the task that
 * follows one of them may be submitted at once, and whoever looks at it then
 * has to find the circuits of this job where they are. */
static void qpu_job_circuits(qpu_service_t *s, const qpu_job_t *job, int ended_well)
{
    if( (QPU_BIND_FINISH != pool.bind) || (!ended_well && !job->first) ) return;
    pthread_mutex_lock(&pool.lock);
    for( uint32_t i = 0; i < job->nb; i++ ) {
        const uint64_t id = job->tasks[i]->circuit_id;

        if( ended_well ) {
            qpu_circuit_set(s, id, QPU_CIRCUIT_DONE);
        } else {
            const int at = qpu_circuit_find(s, id);

            if( (at >= 0) && (QPU_CIRCUIT_FIRST == s->circuits[at].state) ) {
                const uint32_t last = s->circuits_n - 1;

                qpu_circuit_unindex(s, (uint32_t)at);
                if( (uint32_t)at != last ) {
                    qpu_circuit_unindex(s, last);
                    s->circuits[at] = s->circuits[last];
                    qpu_circuit_index(s, (uint32_t)at);
                }
                s->circuits_n = last;
                if( s->circuits_next >= s->circuits_n ) s->circuits_next = 0;
            }
        }
    }
    pthread_mutex_unlock(&pool.lock);
}

static inline int64_t qpu_shortest(const int64_t *times, uint32_t n)
{
    int64_t least = times[0];

    for( uint32_t i = 1; i < n; i++ ) {
        if( times[i] < least ) least = times[i];
    }
    return least;
}

/* What the last first jobs took beyond their tasks at `job` each, the least
 * of them; with nothing known of a job, what they took per task. */
static int64_t qpu_first_adds(const qpu_service_t *s, int64_t job)
{
    int64_t least = INT64_MAX;

    for( uint32_t i = 0; i < s->first_n; i++ ) {
        /* Per circuit that was new: a job that carried four new ones did
         * four first jobs. */
        const int64_t t = ((job > 0) ? s->first_times[i] - (int64_t)s->first_tasks[i] * job
                                     : s->first_times[i] / (int64_t)s->first_tasks[i]) / (int64_t)s->first_new[i];
        if( t < least ) least = t;
    }
    return (least > 0) ? least : 0;
}

/* device_qpu_bind = finish: what a job and what a first job are expected to
 * take on this QPU, for when it will be free (qpu_publish_free_at()): its
 * own estimates, completed as qpu_view_init() completes them for any QPU,
 * not weighted. What nothing says yet: a job as on the fastest QPU that
 * knows, a first job what it adds on average where it is known. A job told
 * by first jobs only is taken without what a first job adds. */
static void qpu_free_estimates(const qpu_service_t *s, int64_t *job, int64_t *first)
{
    int64_t fast = 0, sum = 0;
    int known = 0;

    *job   = QPU_LOAD(&s->est_job_ns);
    *first = QPU_LOAD(&s->est_first_ns);
    for( int i = 0; i < pool.nb; i++ ) {
        const int64_t j = QPU_LOAD(&pool.svc[i].est_job_ns), f = QPU_LOAD(&pool.svc[i].est_first_ns);

        if( (j > 0) && ((0 == fast) || (j < fast)) ) fast = j;
        if( f >= 0 ) { sum += f; known++; }
    }
    if( *first < 0 ) *first = (known > 0) ? sum / known : 0;
    if( *job <= 0 ) *job = fast;
    else if( QPU_LOAD(&s->est_from_first) && (known > 0) ) *job = (*job > sum / known + 1) ? *job - sum / known : 1;
}

/* device_qpu_bind = finish: when this QPU is expected to have a place free
 * again, for the others (qpu_weigh()). 0 while it has one and may submit;
 * otherwise the earliest expected end of its jobs in flight, and of `taken`,
 * a job put together and not yet given to the backend (NULL for none), each
 * from when the backend took it (or now): a job for each task it carries
 * and what a first job adds for each circuit that was new here
 * (qpu_free_estimates()); and in any case not before it may submit again. A
 * job that runs longer than expected has an end in the past: the QPU is
 * taken to be about to be free. By its thread, whenever one of these
 * changes. */
static void qpu_publish_free_at(qpu_service_t *s, const qpu_job_t *taken)
{
    const uint32_t busy = s->in_flight_n + ((NULL != taken) ? 1 : 0);
    int64_t at = 0;

    if( QPU_BIND_FINISH != pool.bind ) return;
    if( (NULL != s->deferred) || (busy >= s->max_outstanding) ) {
        int64_t job, first;

        qpu_free_estimates(s, &job, &first);
        at = INT64_MAX;
        for( uint32_t i = 0; i <= s->in_flight_n; i++ ) {
            const qpu_job_t *j = (i < s->in_flight_n) ? s->in_flight[i] : taken;
            int64_t end;

            if( NULL == j ) continue;
            end = ((j == taken) ? parsec_qpu_now_ns() : j->t_taken) + (int64_t)j->nb * job + (int64_t)j->first * first;
            if( end < at ) at = end;
        }
        /* A submission asked again, and nothing in flight: not before it may
         * submit, below. (With a place free besides, that is when it has
         * one, as below.) */
        if( INT64_MAX == at ) at = 0;
    }
    if( s->t_next_submit > at ) at = s->t_next_submit;
    QPU_STORE(&s->free_at, at);
}

/* Say what a job is expected to take here, and what a first job adds. By
 * its thread.
 *   What a job takes is the moving average of the jobs whose circuit was
 * here. What a first job adds is the shortest of the last first jobs beyond
 * the shortest of the last others: a job is late now and then, and not
 * early, so the shortest ones tell the two apart where averages of a few
 * jobs do not. It counts when it stands out of what the jobs vary by. */
static void qpu_publish_estimates(qpu_service_t *s)
{
    const int have_home = (s->jobs_timed_home > 0) || (s->given_job_ns > 0);
    int64_t job = 0, dev = 0, first = -1;
    int32_t from_first = 0;

    if( have_home ) {
        job = s->avg_home_ns;
        dev = s->dev_home_ns;
        if( s->first_n > 0 ) {
            first = qpu_first_adds(s, (s->home_n > 0) ? qpu_shortest(s->home_times, s->home_n) : s->given_job_ns);
            /* Less than half of what the jobs vary by is not a first job:
             * the shortest of a few jobs is not as short as that of many. */
            if( first < dev / 2 ) first = 0;
        } else if( s->given_first_ns > 0 ) {
            first = s->given_first_ns;
        }
    } else if( s->jobs_timed_first >= QPU_BIND_ALL_FIRST ) {
        /* Every job so far carried a circuit that was new here: that is what
         * a job takes here, and nothing is known of what a first job adds. */
        job = s->avg_first_ns;
        dev = s->dev_first_ns;
        from_first = 1;
    } else if( s->first_n > 0 ) {
        /* A first job or a few, and no other yet: all of it is taken for
         * what a first job adds, until a job says otherwise (and see
         * qpu_view_init()). A task whose circuit is elsewhere is not taken
         * here for nothing. */
        first = qpu_first_adds(s, 0);
    } else if( s->given_first_ns > 0 ) {
        first = s->given_first_ns;
    }
    if( (job < 1) && (have_home || (s->jobs_timed_first >= QPU_BIND_ALL_FIRST)) ) job = 1;
    QPU_STORE(&s->est_job_ns, job);
    QPU_STORE(&s->est_dev_ns, dev);
    QPU_STORE(&s->est_first_ns, first);
    QPU_STORE(&s->est_from_first, from_first);
    qpu_publish_free_at(s, NULL);
}

/* What the backend of this QPU holds (its held()): circuits that ran there,
 * put in the table as such, the least recently used first, so that the most
 * recent are the last to be replaced. What a first job takes there beyond a
 * job, when the backend says it, is what the QPU starts from in place of
 * device_qpu_bind_first, unless that was given: with nothing known of first
 * jobs a circuit that is somewhere costs no more elsewhere, and a QPU that
 * holds every circuit times no first job to learn it from. `lost`: the backend lost what it held,
 * and the table forgets what it had first; a job in flight on the backend
 * that lost it fails, and one that was submitted since puts its circuits
 * back when it ends well. (A job put together between the moment the
 * backend found the other adapter and the next look at its number was put
 * together with the old table: its timing is put right by what its results
 * say, its place is not.) A held() that fails is asked again at the next
 * turn of the QPU's thread. Takes the lock of the pool. By the thread that
 * starts the service before the progress threads run, and then by the QPU's
 * own thread. */
static void qpu_take_held(qpu_service_t *s, int lost)
{
    const parsec_qpu_backend_ops_t *ops = s->backend->ops;
    uint64_t *ids = NULL, epoch = 0;
    int64_t first = -1;
    int n = 0;

    if( (QPU_BIND_FINISH != pool.bind) || (NULL == s->circuits_slot) || (NULL == ops->held) ) return;
    if( NULL != (ids = (uint64_t*)malloc((size_t)pool.circuits_kept * sizeof(uint64_t))) ) {
        n = ops->held(s->backend, ids, (int)pool.circuits_kept, &epoch, &first);
    } else {
        (void)ops->held(s->backend, NULL, 0, &epoch, &first);
    }
    if( n > (int)pool.circuits_kept ) n = (int)pool.circuits_kept;
    if( (n >= 0) && (first > 0) && (parsec_qpu_list_option_int(s->number, "first", parsec_qpu_params.bind_first_us) <= 0) ) {
        s->given_first_ns = first;
        qpu_publish_estimates(s);
    }
    pthread_mutex_lock(&pool.lock);
    if( lost ) {
        memset(s->circuits_slot, 0, ((size_t)s->circuits_mask + 1) * sizeof(uint32_t));
        s->circuits_n = s->circuits_next = 0;
    }
    for( int i = n - 1; i >= 0; i-- ) {
        qpu_circuit_set(s, ids[i], QPU_CIRCUIT_DONE);
    }
    pthread_mutex_unlock(&pool.lock);
    free(ids);
    s->held_epoch = epoch;
    s->held_due   = (n < 0);
    if( n > 0 ) ctr_add(&s->held_circuits, n);
    if( lost ) ctr_add(&s->held_lost, 1);
}

/* At every turn of the QPU's thread, before it puts jobs together: whether
 * its backend lost what it held (an adapter that was started again, found
 * by the last call to the backend), and whether a held() that failed is to
 * be asked again. Nothing is asked of the backend otherwise. */
static void qpu_check_held(qpu_service_t *s)
{
    uint64_t epoch = s->held_epoch;
    int64_t first = -1;

    if( (QPU_BIND_FINISH != pool.bind) || (NULL == s->circuits_slot) || (NULL == s->backend->ops->held) ) return;
    (void)s->backend->ops->held(s->backend, NULL, 0, &epoch, &first);
    if( epoch != s->held_epoch ) qpu_take_held(s, 1);
    else if( s->held_due )       qpu_take_held(s, 0);
}

/* A job of `nb` tasks ended well: it took this long, from the moment the
 * backend took it. Two moving averages, per task: of the jobs whose circuits
 * were here, and of those that carried one that was new here. What a QPU
 * was given to start from counts as one job. A job that was taken to find
 * out (a probe) counts for half of the average: it is there to put right
 * what is wrong. Beside each average, how far the jobs were from it: a QPU
 * whose jobs take now this long and now that is not called slower than
 * another for an average that one long job made (as a retransmission timer
 * has it), and one job alone says nothing of that. By its thread. */
static void qpu_note_job_time(qpu_service_t *s, int64_t all, uint32_t nb, int nb_new, int probe)
{
    const int first = (nb_new > 0);
    int64_t *avg = first ? &s->avg_first_ns : &s->avg_home_ns;
    int64_t *dev = first ? &s->dev_first_ns : &s->dev_home_ns;
    int64_t *n   = first ? &s->jobs_timed_first : &s->jobs_timed_home;
    const int64_t given = first ? 0 : s->given_job_ns;
    int64_t took = all / (int64_t)nb, off;

    if( first ) {
        /* Kept whole, with its tasks: what the first job added is what is
         * left once they are taken off, at what a job is known to take. */
        if( took < 1 ) took = 1;
        s->first_times[s->first_at] = (all > 0) ? all : 1;
        s->first_tasks[s->first_at] = nb;
        s->first_new[s->first_at]   = (uint32_t)nb_new;
        s->first_at = (s->first_at + 1) % QPU_BIND_TIMES;
        if( s->first_n < QPU_BIND_TIMES ) s->first_n++;
    } else {
        if( took < 1 ) took = 1;
        s->home_times[s->home_at] = took;
        s->home_at = (s->home_at + 1) % QPU_BIND_TIMES;
        if( s->home_n < QPU_BIND_TIMES ) s->home_n++;
    }
    off = (took > *avg) ? took - *avg : *avg - took;
    if( (0 == *n) && (given <= 0) ) {
        *avg = took;
        *dev = took;
    } else if( (0 == *n) || probe ) {
        *dev = (*dev + off) / 2;
        *avg = (*avg + took) / 2;
    } else {
        *dev += (off - *dev) / 4;
        *avg += (took - *avg) / 8;
    }
    (*n)++;
    if( first && (took < s->avg_home_ns) && ((s->jobs_timed_home > 0) || (s->given_job_ns > 0)) ) {
        /* A first job that took less than a job is said to take here: a job
         * takes no longer than a first one. */
        s->dev_home_ns = (s->dev_home_ns + (s->avg_home_ns - took)) / 2;
        s->avg_home_ns = (s->avg_home_ns + took) / 2;
    }
    qpu_publish_estimates(s);
}

/* A job ended well, taken by the backend at `taken`, and run from t0 to t1
 * as the backend says. Until a job is seen to wait there for half as long as
 * it ran, beyond the shortest wait any job had there (what the backend takes
 * to start a job, not a queue), nothing says the backend holds jobs it does
 * not run: conc stays 0.
 * From then on, the most of the last jobs that ran at the same moment is how
 * many it runs at once; it can only be seen, and so it never goes down. By
 * its thread. */
static void qpu_note_concurrency(qpu_service_t *s, int64_t taken, int64_t t0, int64_t t1)
{
    int32_t conc = QPU_LOAD(&s->conc);

    s->ran_from[s->ran_at] = t0;
    s->ran_to[s->ran_at]   = t1;
    s->ran_at = (s->ran_at + 1) % QPU_BIND_RAN;
    if( s->ran_n < QPU_BIND_RAN ) s->ran_n++;
    for( uint32_t i = 0; i < s->ran_n; i++ ) {
        int32_t at_once = 0;


        for( uint32_t j = 0; j < s->ran_n; j++ ) {
            if( (s->ran_from[j] <= s->ran_from[i]) && (s->ran_from[i] < s->ran_to[j]) ) at_once++;
        }
        if( at_once > s->ran_most ) s->ran_most = at_once;
    }
    if( t0 - taken < s->wait_least ) s->wait_least = t0 - taken;
    if( (0 == conc) && (t0 - taken - s->wait_least >= (t1 - t0) / 2) ) conc = 1;
    if( conc > 0 ) {
        conc = (s->ran_most > conc) ? s->ran_most : conc;
        if( conc > (int32_t)s->max_outstanding ) conc = (int32_t)s->max_outstanding;
        QPU_STORE(&s->conc, conc);
    }
}

/* What one look knows about the QPUs of the rank. */
typedef struct qpu_view_s {
    uint16_t up, me;
    int64_t  now;
    int64_t  idle;                      /* how long this QPU has had a free place beside tasks it left */
    int64_t  job[QPU_MAX_QPUS];         /* what a job is expected to take there; 0: not known */
    int64_t  dev[QPU_MAX_QPUS];         /* and by how much its jobs vary */
    int64_t  first[QPU_MAX_QPUS];       /* what a first job is taken to add there, weighted */
    int64_t  free_at[QPU_MAX_QPUS];     /* when it is expected to have a place free (qpu_publish_free_at()) */
} qpu_view_t;

static void qpu_view_init(const qpu_service_t *s, qpu_view_t *v)
{
    int64_t sum = 0, sum_all = 0, mean;
    int known = 0, known_all = 0;

    v->up   = qpu_up_mask();
    v->me   = (uint16_t)(1u << s->index);
    v->now  = parsec_qpu_now_ns();
    v->idle = s->idle_ns;
    for( int i = 0; i < pool.nb; i++ ) {
        v->job[i]   = QPU_LOAD(&pool.svc[i].est_job_ns);
        v->dev[i]   = QPU_LOAD(&pool.svc[i].est_dev_ns);
        v->first[i] = QPU_LOAD(&pool.svc[i].est_first_ns);
        v->free_at[i] = QPU_LOAD(&pool.svc[i].free_at);
        if( v->first[i] >= 0 ) {
            sum_all += v->first[i];
            known_all++;
            if( v->job[i] > 0 ) {
                sum += v->first[i];
                known++;
            }
        }
    }
    /* What a first job adds, where nothing else says it: as on the QPUs
     * that have timed both kinds of job; failing those, as on the ones that
     * have timed first jobs only, which take all of a first job for it. */
    mean = (known > 0) ? sum / known : ((known_all > 0) ? sum_all / known_all : 0);
    for( int i = 0; i < pool.nb; i++ ) {
        /* A QPU that has not timed a first job is taken to need what the
         * others do. One that has timed first jobs only, and fewer than
         * QPU_BIND_ALL_FIRST, is taken to be as fast as the others, and what
         * it timed to be what its first jobs add (qpu_publish_estimates()):
         * one long job is not taken for a slow QPU, and a first job there is
         * not taken to cost nothing. One that has timed QPU_BIND_ALL_FIRST
         * first jobs and nothing else: what a first job adds elsewhere is
         * taken off what it timed, when other QPUs know it. */
        if( QPU_LOAD(&pool.svc[i].est_from_first) && (known > 0) ) {
            v->job[i] = (v->job[i] > mean + 1) ? v->job[i] - mean : 1;
            if( v->dev[i] > v->job[i] ) v->dev[i] = v->job[i];
        }
        if( v->first[i] < 0 ) v->first[i] = mean;
        v->first[i] = (int64_t)(pool.first_weight * (double)v->first[i]);
    }
}

/* What running this task here costs more than on the QPU where it costs
 * least (*more), and how much of that is paid once and not at every job
 * (*once): the first job of its circuit here.
 *   What a task costs on a QPU: a job there, and what a first job adds when
 * the QPU has not run its circuit. Only the QPUs that could run this task
 * count. One of which nothing is known is taken to be as fast as the
 * fastest of them, and so is one whose jobs take up to QPU_BIND_SLOWER
 * times as long once what they vary by is taken off: two averages of the
 * same thing differ by that much.
 *   What a job costs at a QPU is also what waits ahead of it there: the jobs
 * its backend holds beyond those it runs at once, and the time before it
 * may submit (qpu_ahead()).
 *   Seen from a QPU on which a job costs less, a QPU that has the circuit
 * also costs what keeping the circuit there costs its later jobs: a circuit
 * that had k jobs there is taken to have as many again, each dearer by the
 * difference between the two. So a faster QPU with a free place takes a task whose
 * circuit has cost a slower QPU about as much as a first job here; weighing
 * one job at a time it never would, since each next job alone is done
 * sooner there. The slower QPU does not count that against itself: while
 * the faster ones have no place, it goes on with the circuit.
 *   Also: as what the task would be taken, and the other QPUs on which it
 * costs least; and, of the other QPUs that could run it and have its
 * circuit, or are compiling it, when the first is expected to have a place
 * free (*free_at, INT64_MAX for none), with what a job costs there
 * (*free_job). With the lock of the pool. */
/* What a new job waits at QPU o before it runs: the jobs its backend holds
 * beyond those it runs at once, each for its share of a job, once o was
 * seen to hold jobs it did not run (qpu_note_concurrency()); and the time
 * before o may submit at all, which for a QPU whose submission is being
 * asked again is when it asks next. Only for a QPU with more than one
 * place: one with a single place holds the job that runs, and a task that
 * waits for it waits in the pool, where qpu_verdict() counts the time.
 * What other QPUs publish is read without a lock and may be a moment old. */
static int64_t qpu_ahead(const qpu_service_t *s, const qpu_view_t *v, int o, int64_t job)
{
    const qpu_service_t *q = &pool.svc[o];
    const int64_t n = (o == s->index) ? (int64_t)s->in_flight_n : QPU_LOAD(&q->c_in_flight);
    const int64_t at = (o == s->index) ? s->t_next_submit : QPU_LOAD(&q->submit_at);
    const int64_t conc = QPU_LOAD(&q->conc);
    int64_t ahead = 0;

    if( (q->max_outstanding > 1) && (conc > 0) && (n + 1 > conc) ) ahead = (n + 1 - conc) * job / conc;
    if( at > v->now ) ahead += at - v->now;
    return ahead;
}

static void qpu_weigh(const qpu_service_t *s, const qpu_view_t *v, const qpu_task_t *item,
                      int64_t *more, int64_t *once, int *kind, uint16_t *best, int64_t *ready,
                      int64_t *free_at, int64_t *free_job)
{
    const uint16_t could = (uint16_t)((item->may_run & v->up & ~((item->avoid >= 0) ? (uint16_t)(1u << item->avoid) : 0)) | v->me);
    int64_t fast = INT64_MAX, least = INT64_MAX, here = 0, here_first = 0, job_of[QPU_MAX_QPUS], each[QPU_MAX_QPUS], mine = 0;
    int64_t held_cost[QPU_MAX_QPUS];
    int here_has = 0, elsewhere = 0;

    for( int o = 0; o < pool.nb; o++ ) {
        if( (could & (1u << o)) && (v->job[o] > 0) && (v->job[o] < fast) ) fast = v->job[o];
    }
    for( int o = 0; o < pool.nb; o++ ) {
        job_of[o] = (INT64_MAX == fast) ? 0
                  : (((v->job[o] <= 0) || ((v->job[o] - v->dev[o]) <= QPU_BIND_SLOWER * fast)) ? fast : v->job[o]);
    }
    /* What a job costs at each QPU: the job, and what waits ahead of it. */
    for( int o = 0; o < pool.nb; o++ ) {
        const int64_t ahead = (could & (1u << o)) ? qpu_ahead(s, v, o, job_of[o]) : 0;

        each[o] = job_of[o] + ahead;
    }
    mine      = each[s->index];
    *best     = 0;
    *free_at  = INT64_MAX;
    *free_job = 0;
    for( int o = 0; o < pool.nb; o++ ) {
        int64_t cost;
        int has, at;

        if( !(could & (1u << o)) ) continue;
        at   = qpu_circuit_find(&pool.svc[o], item->circuit_id);
        has  = (at >= 0);
        cost = each[o];
        if( !has ) {
            cost += v->first[o];
        } else if( (o != s->index) && (cost > mine) ) {
            const uint32_t k = pool.svc[o].circuits[at].jobs;

            cost += (int64_t)((k < QPU_BIND_LATER) ? k : QPU_BIND_LATER) * (cost - mine);
        }
        if( o == s->index ) {
            here       = cost;
            here_first = has ? 0 : v->first[o];
            here_has   = has;
        } else if( has ) {
            elsewhere = 1;
        }
        held_cost[o] = has ? cost : -1;
        if( cost < least ) {
            least = cost;
            *best = (uint16_t)(1u << o);
        } else if( cost == least ) {
            *best |= (uint16_t)(1u << o);
        }
    }
    *more = here - least;
    *once = (*more < here_first) ? *more : here_first;
    /* Of the other QPUs that have the circuit, those on which it costs less
     * than here, which it waits for: when the first of them is expected to
     * have a place free, and a new job not wait behind others there. */
    for( int o = 0; o < pool.nb; o++ ) {
        int64_t when;

        if( (o == s->index) || !(could & (1u << o)) || (held_cost[o] < 0) || (held_cost[o] >= here) ) continue;
        when = v->free_at[o];
        if( v->now + (each[o] - job_of[o]) > when ) when = v->now + (each[o] - job_of[o]);
        if( when < *free_at ) {
            *free_at  = when;
            *free_job = job_of[o];
        }
    }
    /* When the first of the QPUs on which it costs least may submit: until
     * then what it costs there goes down as time goes, and what it costs
     * more here up. */
    *ready = INT64_MAX;
    for( int o = 0; o < pool.nb; o++ ) {
        if( (*best & (1u << o)) && (o != s->index) ) {
            const int64_t at = QPU_LOAD(&pool.svc[o].submit_at);

            if( (at > v->now ? at : v->now) < *ready ) *ready = (at > v->now) ? at : v->now;
        }
    }
    *kind = here_has ? QPU_TOOK_HOME : (elsewhere ? QPU_TOOK_MOVED : QPU_TOOK_NEW);
    *best &= (uint16_t)~v->me;
}

/* May this QPU take the task now (QPU_TAKE_*)? At once when it costs no
 * more here than anywhere. When it costs more:
 *   - once the task has waited for as long as it costs more here: whoever
 *     waits that long for something better, and then takes what there is,
 *     is done at most twice as late as was possible;
 *   - or once this QPU has stood idle beside tasks it left for as long as
 *     the first job costs, and the task has waited for what it costs more
 *     at every job: no task is done sooner for it, but a QPU that leaves
 *     every task does none of the work. That idle time is spent then
 *     (*paid). Only while every other QPU that has the circuit, and on
 *     which it costs less, is expected to be busy for at least as long
 *     (free_at, qpu_weigh(); that time weighted as a first job is,
 *     device_qpu_bind_first_weight): the first job here then costs no more
 *     time than waiting for one of them, where with one about to be free it
 *     would cost a first job of QPU time for a few milliseconds of the
 *     task's (*held). Idle time held back that way
 *     pays all the same once it is QPU_BIND_HELD times the first job, and
 *     is spent whole (*escaped): the holders are about to be free, but
 *     never short of tasks;
 *   - or, a slower QPU, once it has stood idle for QPU_BIND_PROBE times
 *     what a job costs more on it: one job, to measure again (*probe).
 * Otherwise *when says when the first of these comes: for idle time that
 * was held back, when the first of those QPUs is expected to be free, or,
 * one that is free or late already, a job there from now; and no later
 * than when the idle time would reach QPU_BIND_HELD first jobs. */
static int qpu_verdict(const qpu_view_t *v, const qpu_task_t *item, int64_t more, int64_t once,
                       int64_t free_at, int64_t free_job, int64_t *paid, int *probe, int *held, int *escaped,
                       int64_t *when)
{
    const int64_t waited = v->now - item->t_wait, every = more - once;
    int64_t t;

    *paid    = 0;
    *probe   = 0;
    *held    = 0;
    *escaped = 0;
    *when    = INT64_MAX;
    if( 0 == more ) return QPU_TAKE_NOW;
    if( waited >= more ) return QPU_TAKE_DUE;
    if( (once > 0) && (v->idle >= once) && (waited >= every) ) {
        if( (INT64_MAX == free_at) || ((double)(free_at - v->now) * pool.first_weight >= (double)once) ) {
            *paid = once;
            return QPU_TAKE_DUE;
        }
        if( v->idle >= QPU_BIND_HELD * once ) {
            *paid    = v->idle;
            *escaped = 1;
            return QPU_TAKE_DUE;
        }
        *held = 1;
    }
    if( (every > 0) && (v->idle >= QPU_BIND_PROBE * every + once) ) {
        *paid  = (v->idle > 0) ? v->idle : 1;
        *probe = 1;
        *held  = 0;
        return QPU_TAKE_DUE;
    }
    *when = item->t_wait + more;
    if( *held ) {
        t = (free_at > v->now) ? free_at : v->now + ((free_job > QPU_LEFT_MIN_NS) ? free_job : QPU_LEFT_MIN_NS);
        if( t < *when ) *when = t;
        t = v->now + QPU_BIND_HELD * once - v->idle;
        if( t < *when ) *when = t;
    } else if( once > 0 ) {
        t = v->now + once - v->idle;
        if( t < item->t_wait + every ) t = item->t_wait + every;
        if( t < *when ) *when = t;
    }
    if( every > 0 ) {
        t = v->now + QPU_BIND_PROBE * every + once - v->idle;
        if( t < *when ) *when = t;
    }
    return QPU_TAKE_NOT;
}

/* device_qpu_bind = finish. `first` is the task the default would give this
 * QPU, at `first_at` in the heap. The task it takes instead, of those that
 * named none; NULL when it takes none for now.
 *
 * A task may be taken here at once when it costs no more here than on any
 * other QPU that could run it (qpu_weigh()): its circuit is here, or
 * nowhere, and this QPU is as fast as any. One that costs more here waits
 * for a better QPU first, for as long as it costs more, and this QPU may
 * stand idle beside it for as long (qpu_verdict()). So a task waits for the
 * QPU that has its circuit for what a first job takes, and for a faster QPU
 * for what a job takes longer here, before it may be taken here; and a
 * place stays free beside it for no longer than that. Once it may be taken
 * here it competes with this QPU's own tasks as if it had come that much
 * later.
 *
 * When the default's task costs nothing more here, that is the one: nothing
 * else is looked at, and with QPUs alike and no first job that is every
 * time, with one place a QPU.
 * Otherwise the first QPU_BIND_WINDOW tasks of the heap are weighed beside
 * it, and this QPU takes, of those it may take now, the first by priority
 * and then by when it came, where a task that costs more here counts as if
 * it had come that much later (qpu_taken_before()): its own circuits and
 * new ones go first, but they do not overtake for good a task that waits
 * for it. What is expected of a QPU is what its own jobs took
 * (qpu_note_job_time()), or what it was given. With the lock of the pool. */
/* A task is taken before another one by priority, and then by when it came,
 * where a task that costs more here counts as if it had come that much
 * later. */
static inline int qpu_taken_before(const qpu_task_t *a, int64_t a_at, const qpu_task_t *b, int64_t b_at)
{
    if( a->priority != b->priority ) return a->priority > b->priority;
    if( a_at != b_at ) return a_at < b_at;
    return a->seq < b->seq;
}

/* One task of a look: may this QPU take it now (qpu_verdict())? A task it
 * leaves for now is counted in the look, with the QPUs on which it costs
 * least, which are woken (qpu_looked_in_vain()), and the moment this QPU
 * may take it. */
static int qpu_look_at(const qpu_service_t *s, const qpu_view_t *v, const qpu_task_t *item, qpu_look_t *look,
                       int64_t *more, int64_t *paid, int *probe, int *escaped, int *kind)
{
    int64_t once, when, ready, free_at, free_job;
    uint16_t best;
    int verdict, held;

    qpu_weigh(s, v, item, more, &once, kind, &best, &ready, &free_at, &free_job);
    verdict = qpu_verdict(v, item, *more, once, free_at, free_job, paid, probe, &held, escaped, &when);
    if( held ) look->held = 1;
    if( QPU_TAKE_NOT == verdict ) {
        /* Not before the QPU it is left for may submit: that one takes it
         * then, and until then the moment this one may take it moves on as
         * fast as time does. */
        if( (INT64_MAX != ready) && (ready > when) ) when = ready;
        look->left++;
        look->left_for |= best;
        if( when < look->again ) look->again = when;
    }
    return verdict;
}

static qpu_task_t *waiting_next_finish(qpu_service_t *s, qpu_task_t *first, uint32_t first_at, uint32_t *pos, qpu_look_t *look)
{
    const uint32_t n = (pool.shared.n < QPU_BIND_WINDOW) ? pool.shared.n : QPU_BIND_WINDOW;
    qpu_task_t *chosen = NULL;
    int64_t more, paid, chosen_at = 0;
    int kind, probe, escaped, verdict;
    qpu_view_t v;

    qpu_view_init(s, &v);
    /* Since its last look, if that one left tasks, this QPU stood idle; and
     * a task was waiting beside it for as much of that time as any task
     * waited at all. Tasks that come and are taken at once by the QPU they
     * were left for are no work this QPU could have done. */
    look->seen = pool.waited_ns + ((0 != pool.waited_since) ? v.now - pool.waited_since : 0);
    if( 0 != s->left_since ) {
        look->credit = (look->seen > s->left_seen) ? look->seen - s->left_seen : 0;
        v.idle += look->credit;
    }
    verdict = qpu_look_at(s, &v, first, look, &more, &paid, &probe, &escaped, &kind);
    if( QPU_TAKE_NOW == verdict ) {
        *pos       = first_at;
        look->kind = kind;
        return first;
    }
    if( QPU_TAKE_DUE == verdict ) {
        chosen      = first;
        chosen_at   = first->t_wait + more;
        *pos        = first_at;
        look->kind    = kind;
        look->paid    = paid;
        look->probe   = probe;
        look->escaped = escaped;
    }
    for( uint32_t i = 0; i < n; i++ ) {
        qpu_task_t *item = pool.shared.items[i];
        int64_t at;

        if( (item == first) || !qpu_may_take(s, item, v.up) ) continue;
        verdict = qpu_look_at(s, &v, item, look, &more, &paid, &probe, &escaped, &kind);
        if( QPU_TAKE_NOT == verdict ) continue;
        at = item->t_wait + more;
        if( (NULL != chosen) && !qpu_taken_before(item, at, chosen, chosen_at) ) continue;
        chosen      = item;
        chosen_at   = at;
        *pos        = i;
        look->kind    = kind;
        look->paid    = paid;
        look->probe   = probe;
        look->escaped = escaped;
    }
    return chosen;
}

/* device_qpu_bind = width. `first` is the task the default gives this QPU,
 * at `at` in the pool. When its circuit has another width than the last
 * task of this QPU, the QPU takes instead the first, by arrival, of the tasks
 * it may take among the first QPU_BIND_WINDOW of the pool that have the
 * priority of `first` and a circuit of that width; with none, `first`, as
 * it does once `first` was passed over QPU_BIND_WIDTH_PASSES times. With the
 * lock of the pool. */
static qpu_task_t *waiting_next_width(qpu_service_t *s, qpu_task_t *first, uint32_t at, uint32_t *pos, qpu_look_t *look)
{
    const uint16_t up = qpu_up_mask();
    const uint32_t n  = (pool.shared.n < QPU_BIND_WINDOW) ? pool.shared.n : QPU_BIND_WINDOW;
    qpu_task_t *best = NULL;
    uint32_t best_at = 0;

    *pos = at;
    if( (s->last_width < 0) || (first->request.circuit->nb_qubits == (uint32_t)s->last_width) ||
        (first->passed >= QPU_BIND_WIDTH_PASSES) ) return first;
    for( uint32_t i = 0; i < n; i++ ) {
        qpu_task_t *item = pool.shared.items[i];

        if( (item == first) || (item->priority != first->priority) ||
            (item->request.circuit->nb_qubits != (uint32_t)s->last_width) || !qpu_may_take(s, item, up) ) continue;
        if( (NULL == best) || task_before(item, best) ) {
            best    = item;
            best_at = i;
        }
    }
    if( NULL == best ) return first;
    *pos             = best_at;
    look->width_over = first;
    return best;
}

/* The task this QPU would take next: the first, by priority and then by
 * arrival, of those that named it and of those that named none and that it
 * may take; with device_qpu_bind = finish, of the latter the one that rule
 * gives it (waiting_next_finish()), which may be none for now; with width,
 * the one that rule gives it (waiting_next_width()). With the lock of the
 * pool. */
static qpu_task_t *waiting_next(qpu_service_t *s, qpu_heap_t **heap, uint32_t *pos, qpu_look_t *look)
{
    const uint16_t up = qpu_up_mask();
    qpu_task_t *mine = (s->pinned.n > 0) ? s->pinned.items[0] : NULL, *any = NULL;
    uint32_t at = 0;

    look->kind     = QPU_TOOK_NAMED;
    look->probe    = 0;
    look->paid     = 0;
    look->held     = 0;
    look->escaped  = 0;
    look->credit   = 0;
    look->seen     = 0;
    look->left     = 0;
    look->left_for = 0;
    look->again    = INT64_MAX;
    look->width_over = NULL;
    if( pool.shared.n > 0 ) {
        if( qpu_may_take(s, pool.shared.items[0], up) ) {
            any = pool.shared.items[0];
        } else if( !pool.alike || (pool.shared.items[0]->avoid == s->index) ) {
            /* The first one is not for this QPU, and one further on may be:
             * the backends differ, or the first one just failed here and
             * waits for another QPU. Look at them all. Otherwise every task
             * that named no QPU may run on any of them, and what holds for
             * the first holds for all. */
            for( uint32_t i = 1; i < pool.shared.n; i++ ) {
                qpu_task_t *item = pool.shared.items[i];
                if( qpu_may_take(s, item, up) && ((NULL == any) || task_before(item, any)) ) {
                    any = item;
                    at  = i;
                }
            }
        }
    }
    if( (QPU_BIND_FINISH == pool.bind) && (NULL != any) ) any = waiting_next_finish(s, any, at, &at, look);
    else if( (QPU_BIND_WIDTH == pool.bind) && (NULL != any) ) any = waiting_next_width(s, any, at, &at, look);
    if( (NULL != mine) && ((NULL == any) || task_before(mine, any)) ) {
        *heap = &s->pinned;
        *pos  = 0;
        look->kind    = QPU_TOOK_NAMED;
        look->probe   = 0;
        look->paid    = 0;
        look->escaped = 0;
        look->width_over = NULL;
        return mine;
    }
    if( NULL != any ) {
        *heap = &pool.shared;
        *pos  = at;
    }
    return any;
}

/* ------------------------------------------------------------------------
 * The load of a task, which is on the QPU that holds a job for it
 * --------------------------------------------------------------------- */

/* A QPU takes a task: it is the task's device from here on. */
static inline void qpu_bind(qpu_service_t *s, qpu_task_t *item)
{
    item->bound = (int16_t)s->index;
    if( item->typed ) {
        item->task->selected_device = &s->device->super;
        item->task->load            = s->device->super.time_estimate_default;
        (void)parsec_atomic_fetch_add_int64(&s->device->super.device_load, item->task->load);
    }
}

/* The task goes back to wait: no QPU carries it. Its device stays the one it
 * was on, which is as good as any other until a QPU takes it again. */
static inline void qpu_unbind(qpu_task_t *item)
{
    if( item->bound < 0 ) return;
    if( item->typed ) {
        (void)parsec_atomic_fetch_add_int64(&pool.svc[item->bound].device->super.device_load, -item->task->load);
        item->task->load = 0;
    }
    item->bound = -1;
}

/* ------------------------------------------------------------------------
 * Completion
 * --------------------------------------------------------------------- */

/* Give a task whose job is over back to the scheduler. This is the last
 * thing the service does with it. */
static void qpu_hand_off(qpu_task_t *item)
{
    parsec_task_t *task = item->task;
    parsec_execution_stream_t *target =
        pool.context->virtual_processes[item->vp_id]->execution_streams[0];
    /* The device that counts it: the task's own when its body is of the QPU
     * type, which is the QPU that ran its last job or, for a task that never
     * had one, the QPU the device layer selected. A body of another type has
     * the device of that type; then it is the QPU that ran the job, or the
     * first one of the rank. */
    parsec_device_module_t *device = item->typed ? task->selected_device
        : &pool.svc[(item->ran_on >= 0) ? item->ran_on : 0].device->super;

    /* Everything the service keeps about the task goes first, counters
     * included: once the task is scheduled, a worker may complete it and the
     * application may read the counters or tear the taskpool down. */
    ctr_add(&pool.tasks_completed, 1);
    /* The device counts the tasks it executed itself, as an accelerator
     * does: the scheduler counts only tasks whose hook did not return ASYNC.
     * The service counts them for that QPU as well: the device layer sets
     * its count back to zero when it prints its statistics, which is before
     * the QPU prints its own. */
    (void)parsec_atomic_fetch_inc_int64((int64_t*)&device->executed_tasks);
    for( int i = 0; i < pool.nb; i++ ) {
        if( &pool.svc[i].device->super != device ) continue;
        ctr_add(&pool.svc[i].tasks_executed, 1);
        break;
    }
    free(item);

    /* Past the body: __parsec_task_progress() will not run the hook again,
     * it completes the task. */
    task->status = PARSEC_TASK_STATUS_COMPLETE;
    PARSEC_LIST_ITEM_SINGLETON(task);
    /* The stream of this thread has no scheduler queue of its own. As the
     * communication thread does, deliver to the first stream of the virtual
     * process the body ran in. */
    __parsec_schedule(target, task, 0);
}

/* A job ended well: it took this long from its submission to its result.
 * The moving average is what the device reports as the time a job takes. It
 * is not what the scheduler adds to the load of the device for a task: that
 * is PARSEC_QPU_TASK_TIME_NS, see there for why. */
static void qpu_note_latency(qpu_service_t *s, int64_t took)
{
    if( took < 1 ) took = 1;
    s->latency_ns = (0 == s->latency_ns) ? took : s->latency_ns + (took - s->latency_ns) / 8;
    if( s->latency_ns < 1 ) s->latency_ns = 1;
    ctr_add(&s->jobs_timed, 1);
    ctr_add(&s->latency_sum_ns, took);
    QPU_STORE(&s->device->latency_ns, s->latency_ns);
}

/* The parts of the result header that are the service's to write. */
static void qpu_finish(qpu_task_t *item)
{
    parsec_qpu_result_t *result = item->result;

    result->version         = PARSEC_QPU_RESULT_VERSION;
    result->shots_requested = item->request.shots;
    result->attempts        = (uint8_t)item->attempts;
    result->qpu             = (item->ran_on >= 0) ? (uint8_t)pool.svc[item->ran_on].number : (uint8_t)PARSEC_QPU_NONE;
    result->batch           = item->batch;
    result->t_hook          = item->t_hook;
    result->t_submit        = item->t_submit;
    result->t_retrieve      = parsec_qpu_now_ns();
    qpu_hand_off(item);
}

/* A task that ends without an answer completes all the same, and its
 * result says why. */
static void qpu_finish_without_result(qpu_task_t *item, parsec_qpu_status_t status)
{
    memset(item->result, 0, sizeof(parsec_qpu_result_t));
    item->result->status    = (uint8_t)status;
    item->result->nb_qubits = (uint16_t)item->request.circuit->nb_qubits;
    if( 0 == item->t_submit ) item->t_submit = parsec_qpu_now_ns();   /* it never left */
    if( PARSEC_QPU_STATUS_OK != status ) {
        ctr_add(&pool.tasks_failed, 1);
        if( PARSEC_QPU_STATUS_REJECTED == status )    ctr_add(&pool.tasks_rejected, 1);
        if( PARSEC_QPU_STATUS_UNAVAILABLE == status ) ctr_add(&pool.tasks_unavailable, 1);
        parsec_debug_verbose(5, parsec_qpu_output_stream,
                             "QPU: a task of class %s completes with status %d after %u job(s)",
                             item->task->task_class->name, (int)status, (unsigned)item->attempts);
    }
    qpu_finish(item);
}

/* Tasks were put into the pool by this thread. Wake the other QPUs that may
 * run them and have a place for them, unless nothing waits any more. This
 * is done before this thread calls its backend again: such a call may take
 * as long as a provider takes to answer, and no QPU may sleep beside a free
 * place for that long while tasks wait. A QPU that is down is woken for a
 * task that named it, and for the others when no QPU that is up may run
 * them. (When only some of them have a QPU that is up to go to, the others
 * wait until the QPU that is down looks again by itself.) */
static void qpu_wake_others(qpu_service_t *s)
{
    const uint16_t me = (uint16_t)(1u << s->index);
    const uint16_t any = (uint16_t)(s->put_back & ~me), named = (uint16_t)(s->put_back_pinned & ~me);
    uint16_t up;

    s->put_back = s->put_back_pinned = 0;
    if( (0 == (any | named)) || (0 == ctr_get(&pool.waiting)) ) return;
    up = qpu_up_mask();
    for( int i = 0; i < pool.nb; i++ ) {
        const uint16_t bit = (uint16_t)(1u << i);
        qpu_service_t *other = &pool.svc[i];

        if( (0 == ((any | named) & bit)) || (QPU_LOAD(&other->room) <= 0) ) continue;
        if( (named & bit) || (up & bit) || (0 == (any & up)) ) {
            (void)other->backend->ops->wakeup(other->backend);
        }
    }
}

/* A task goes back to wait for a job, on whichever QPU takes it. The others
 * are told at once: this QPU is the last one that should take it again. */
static void qpu_wait_again(qpu_service_t *s, qpu_task_t *item)
{
    /* Read now: once the task is in the pool another QPU may take it, run
     * it and free this record. */
    const int named = (item->pin >= 0);
    const uint16_t may_run = item->may_run;

    qpu_unbind(item);
    pthread_mutex_lock(&pool.lock);
    waiting_insert(item);
    pthread_mutex_unlock(&pool.lock);
    if( named ) s->put_back_pinned |= may_run;
    else        s->put_back        |= may_run;
    qpu_wake_others(s);
}

/* One job of a task is over without an answer. The task gets another one,
 * unless it had its share. */
static void qpu_attempt_failed(qpu_service_t *s, qpu_task_t *item, parsec_qpu_status_t status)
{
    if( item->attempts < s->max_attempts ) {
        /* It kept its place in the arrival order, and it has had a job: its
         * next one is for it alone (qpu_can_share), and on another QPU when
         * one can take it. */
        item->avoid = (int16_t)s->index;
        qpu_wait_again(s, item);
        return;
    }
    qpu_finish_without_result(item, status);
}

/* ------------------------------------------------------------------------
 * Jobs
 * --------------------------------------------------------------------- */

/* A job with room for nb tasks. One block: the requests are what the
 * backend is handed, so they are next to each other. */
static qpu_job_t *qpu_job_new(uint32_t nb)
{
    qpu_job_t *job = (qpu_job_t*)malloc(sizeof(qpu_job_t) +
                                        (size_t)nb * (sizeof(parsec_qpu_request_t) + sizeof(qpu_task_t*) +
                                                      sizeof(parsec_qpu_result_t*)));

    job->requests = (parsec_qpu_request_t*)(job + 1);
    job->tasks    = (qpu_task_t**)(job->requests + nb);
    job->results  = (parsec_qpu_result_t**)(job->tasks + nb);
    job->id       = 0;
    job->tag      = 0;
    job->t_submit = 0;
    job->deadline = INT64_MAX;
    job->t_taken  = 0;
    job->first    = 0;
    job->probe    = 0;
    job->nb       = 0;
    return job;
}

/* May a task that waits go into the job that `lead` opens? Both are at
 * their first job: a task that had one is retried alone, so that a task
 * whose jobs fail takes nobody with it twice. And they ask for the same
 * number of shots, which is what every provider takes in one job. */
static inline int qpu_can_share(const qpu_task_t *lead, const qpu_task_t *other)
{
    return (0 == lead->attempts) && (0 == other->attempts) &&
           (lead->request.shots == other->request.shots);
}

/* The jobs the other QPUs of the rank could submit right now. */
static inline uint32_t qpu_room_elsewhere(const qpu_service_t *s)
{
    uint32_t room = 0;

    for( int i = 0; i < pool.nb; i++ ) {
        if( (i != s->index) && !QPU_LOAD(&pool.svc[i].down) ) room += (uint32_t)QPU_LOAD(&pool.svc[i].places);
    }
    return room;
}

/* device_qpu_bind = finish: a task that named no QPU was taken, and as what. */
static inline void qpu_count_taken(qpu_service_t *s, const qpu_look_t *look)
{
    if( QPU_TOOK_HOME == look->kind )       ctr_add(&s->bind_home, 1);
    else if( QPU_TOOK_NEW == look->kind )   ctr_add(&s->bind_new, 1);
    else if( QPU_TOOK_MOVED == look->kind ) ctr_add(&s->bind_moved, 1);
    if( look->paid > 0 ) ctr_add(&s->bind_waited, 1);
    if( (look->paid > 0) && !look->probe && !look->escaped && (QPU_TOOK_MOVED == look->kind) ) ctr_add(&s->bind_moved_idle, 1);
    if( look->escaped ) ctr_add(&s->bind_idle_escaped, 1);
}

/* A task this QPU took, in the order its backend runs them: whether its
 * circuit has another width than the one before it here, and whether
 * device_qpu_bind = width took it before the task the default gave. With the
 * lock of the pool. */
static inline void qpu_took_width(qpu_service_t *s, const qpu_look_t *look, const qpu_task_t *item)
{
    const int32_t width = (int32_t)item->request.circuit->nb_qubits;

    if( (s->last_width >= 0) && (width != s->last_width) ) ctr_add(&s->width_changes, 1);
    s->last_width = width;
    if( NULL != look->width_over ) {
        look->width_over->passed++;
        ctr_add(&s->width_taken, 1);
    }
}

/* Put the next job of this QPU together, from the tasks it may take; NULL
 * when there is none. The job is submitted at once whatever it holds; the
 * question is only how many of the tasks that wait go with the first one. */
static qpu_job_t *qpu_job_form(qpu_service_t *s, qpu_look_t *look)
{
    qpu_task_t *lead, *more;
    int64_t now;
    qpu_heap_t *heap = NULL;
    uint32_t pos = 0, want = 1, waiting;
    qpu_look_t again;
    qpu_job_t *job;

    pthread_mutex_lock(&pool.lock);
    if( NULL == (lead = waiting_next(s, &heap, &pos, look)) ) {
        pthread_mutex_unlock(&pool.lock);
        return NULL;
    }
    (void)waiting_take(heap, pos);
    qpu_count_taken(s, look);
    qpu_took_width(s, look, lead);
    if( look->held ) ctr_add(&s->bind_idle_held, 1);
    waiting = s->pinned.n + pool.shared.n;
    if( (s->max_batch > 1) && (0 == lead->attempts) && (waiting > 0) ) {
        /* The jobs that can be submitted right now: one per free place at
         * the backend, and at those of the other QPUs when tasks wait that
         * named none; or just this one when submissions have to be spaced.
         * The tasks that wait are spread evenly over them, so that tasks
         * share a job only when there are more of them than jobs, and no
         * place stays empty next to a job that holds everything. */
        uint32_t jobs = s->max_outstanding - s->in_flight_n;
        const uint32_t tasks = waiting + 1;

        if( s->submit_interval_ns > 0 ) jobs = 1;
        else if( pool.shared.n > 0 )    jobs += qpu_room_elsewhere(s);
        want = (tasks + jobs - 1) / jobs;
        if( want > s->max_batch ) want = s->max_batch;
    }

    job = qpu_job_new(want);
    job->tasks[job->nb++] = lead;
    /* In the order they wait in, and no further than the first task that
     * cannot share: nobody overtakes a task that was there before. */
    while( job->nb < want ) {
        if( (NULL == (more = waiting_next(s, &heap, &pos, &again))) || !qpu_can_share(lead, more) ) break;
        /* Not one this QPU would take for the time it stood idle: that time
         * pays for one task, the first. */
        if( again.paid > 0 ) break;
        job->tasks[job->nb++] = waiting_take(heap, pos);
        qpu_count_taken(s, &again);
        qpu_took_width(s, &again, more);
    }
    if( QPU_BIND_FINISH == pool.bind ) {
        /* The circuits of this job are on this QPU from here on, in their
         * first job when they were not here: the others see it at once, and
         * a second task with one of them waits for this QPU for a while
         * before it is compiled elsewhere too. */
        for( uint32_t i = 0; i < job->nb; i++ ) {
            if( qpu_circuit_find(s, job->tasks[i]->circuit_id) < 0 ) {
                qpu_circuit_set(s, job->tasks[i]->circuit_id, QPU_CIRCUIT_FIRST);
                ctr_add(&s->first_circuits, 1);
                job->first++;
            }
        }
        job->probe = look->probe;
        /* The others see from now on when it will be free again: its backend
         * may take a while to take the job. */
        qpu_publish_free_at(s, job);
        /* The time it stood idle beside tasks that waited ends here, and
         * what this task was taken for comes off it: that time is spent
         * once. */
        s->idle_ns   += look->credit;
        s->idle_ns    = (look->paid < s->idle_ns) ? s->idle_ns - look->paid : 0;
        s->left_since = 0;
    }
    pthread_mutex_unlock(&pool.lock);
    /* The time the job is asked for is read once its tasks are taken: another
     * QPU's thread may have put them into the pool a moment ago, and a task
     * is not asked for before its body submitted it. */
    now = parsec_qpu_now_ns();

    /* A new job has a new tag: that of its first task with the number of
     * jobs that were put together for that task, this one included. A job
     * that is asked again is the same job and keeps its tag; a task whose
     * submission was given up on, and that is asked for again here or on
     * another QPU, is in a new job with another tag, also when no backend
     * took the first one, so no backend is ever asked twice under one tag
     * for two jobs. (The count is the low byte of the tag. A task would have
     * to be given up on some 250 times to leave it.) */
    job->t_submit = now;
    for( uint32_t i = 0; i < job->nb; i++ ) {
        qpu_task_t *item = job->tasks[i];

        item->formed++;
        qpu_bind(s, item);
        item->request.attempt = (uint32_t)item->attempts + 1;
        item->t_submit        = now;
        job->requests[i]      = item->request;
        job->results[i]       = item->result;
    }
    job->tag = lead->tag + (uint64_t)lead->formed;
    return job;
}

/* Forget a job and its tasks, which are not completed: for the end of a
 * context that did not wait for them. Returns how many tasks that was. */
static int qpu_job_drop(qpu_job_t *job)
{
    const int nb = (int)job->nb;

    for( uint32_t i = 0; i < job->nb; i++ ) {
        free(job->tasks[i]);
    }
    free(job);
    return nb;
}

/* A job is over without an answer for any of its tasks. */
static void qpu_job_failed(qpu_service_t *s, qpu_job_t *job, parsec_qpu_status_t status)
{
    for( uint32_t i = 0; i < job->nb; i++ ) {
        qpu_attempt_failed(s, job->tasks[i], status);
    }
    free(job);
}

/* A job is over, and each of its tasks completes with this status and no
 * answer. */
static void qpu_job_finish_without_result(qpu_job_t *job, parsec_qpu_status_t status)
{
    for( uint32_t i = 0; i < job->nb; i++ ) {
        qpu_finish_without_result(job->tasks[i], status);
    }
    free(job);
}

/* How many jobs this QPU could submit now, for the others when they put
 * their own jobs together. */
static inline int32_t qpu_note_places(qpu_service_t *s)
{
    const int32_t places = (NULL == s->deferred) ? (int32_t)(s->max_outstanding - s->in_flight_n) : 0;

    QPU_STORE(&s->places, places);
    return places;
}

/* Show the places of this QPU: to be woken for a task. Only by its thread,
 * and only when it is about to look for work once more and then sleep. */
static inline void qpu_publish_room(qpu_service_t *s)
{
    QPU_STORE(&s->room, qpu_note_places(s));
}

static void qpu_job_event(qpu_service_t *s, const parsec_qpu_event_t *event)
{
    qpu_job_t *job = NULL;

    for( uint32_t i = 0; i < s->in_flight_n; i++ ) {
        if( s->in_flight[i]->id == event->id ) {
            job = s->in_flight[i];
            s->in_flight[i] = s->in_flight[--s->in_flight_n];
            break;
        }
    }
    if( NULL == job ) {
        /* A final state for a job that is not in flight: a second report of
         * an end that was handled, or the end of a job that was cancelled.
         * The first final state of a job is the only one acted upon. */
        ctr_add(&s->stray_events, 1);
        parsec_debug_verbose(5, parsec_qpu_output_stream,
                             "QPU %d: ignoring a final state for job %llu, which is not in flight",
                             s->number, (unsigned long long)event->id);
        return;
    }
    ctr_add(&s->c_in_flight, -1);
    qpu_publish_free_at(s, NULL);

    if( PARSEC_QPU_JOB_DONE == event->state ) {
        for( uint32_t i = 0; i < job->nb; i++ ) {
            memset(job->results[i], 0, sizeof(parsec_qpu_result_t));
        }
        if( PARSEC_SUCCESS == s->backend->ops->results(s->backend, job->id, job->results, (int)job->nb) ) {
            /* Every result is in its buffer before the first task is given
             * back: from then on the tasks complete in any order. */
            const int64_t end = parsec_qpu_now_ns();

            qpu_note_latency(s, end - job->t_submit);
            if( QPU_BIND_FINISH == pool.bind ) {
                /* What the job took to run, as the backend says it: not the
                 * time it waited behind others in the backend, nor the time
                 * this thread took to come back for it. A backend that says
                 * nothing: from when it took the job to now. */
                int64_t t0 = INT64_MAX, t1 = 0;
                int said = 1, firsts = 0;

                for( uint32_t i = 0; i < job->nb; i++ ) {
                    if( (job->results[i]->t_start > 0) && (job->results[i]->t_start < t0) ) t0 = job->results[i]->t_start;
                    if( job->results[i]->t_end > t1 ) t1 = job->results[i]->t_end;
                    /* Whether it compiled its circuits, where the backend says it. */
                    if( !(PARSEC_QPU_RESULT_FIRST_SAID & job->results[i]->flags) ) said = 0;
                    else if( PARSEC_QPU_RESULT_FIRST & job->results[i]->flags ) firsts++;
                }
                if( said ) ctr_add(&s->first_said, firsts);
                qpu_note_job_time(s, ((INT64_MAX != t0) && (t1 > t0)) ? t1 - t0 : end - job->t_taken,
                                  job->nb, said ? firsts : job->first, job->probe);
                if( (INT64_MAX != t0) && (t1 > t0) ) qpu_note_concurrency(s, job->t_taken, t0, t1);
            }
            qpu_job_circuits(s, job, 1);
            for( uint32_t i = 0; i < job->nb; i++ ) {
                qpu_finish(job->tasks[i]);
            }
            free(job);
            return;
        }
        /* Done, and nothing to show for it. Whatever the backend wrote before
         * it gave up is not an answer: the next job of each task starts from
         * a clean header, and so does a task that ends here. */
        ctr_add(&s->jobs_failed, 1);
        qpu_job_circuits(s, job, 0);
        qpu_job_failed(s, job, PARSEC_QPU_STATUS_FAILED);
        return;
    }
    if( PARSEC_QPU_JOB_CANCELLED == event->state ) {
        /* Not by us: somebody at the provider did. That is not retried. */
        qpu_job_circuits(s, job, 0);
        qpu_job_finish_without_result(job, PARSEC_QPU_STATUS_CANCELLED);
        return;
    }
    ctr_add(&s->jobs_failed, 1);
    qpu_job_circuits(s, job, 0);
    qpu_job_failed(s, job, PARSEC_QPU_STATUS_FAILED);
}

/* Cancel the jobs that have taken too long. */
static void qpu_check_deadlines(qpu_service_t *s)
{
    const int64_t now = parsec_qpu_now_ns();

    for( uint32_t i = 0; i < s->in_flight_n; ) {
        qpu_job_t *job = s->in_flight[i];
        if( job->deadline > now ) { i++; continue; }
        s->in_flight[i] = s->in_flight[--s->in_flight_n];
        ctr_add(&s->c_in_flight, -1);
        qpu_publish_free_at(s, NULL);
        qpu_job_circuits(s, job, 0);
        /* From here on the job is not in flight: if the backend reports its
         * end all the same, the report finds nothing and is ignored. */
        (void)s->backend->ops->cancel(s->backend, job->id);
        ctr_add(&s->jobs_timed_out, 1);
        qpu_job_failed(s, job, PARSEC_QPU_STATUS_TIMED_OUT);
    }
}

/* ------------------------------------------------------------------------
 * The progress threads
 * --------------------------------------------------------------------- */

/* Does the backend of this QPU take this circuit and these shots? */
static inline int qpu_fits(const qpu_service_t *s, const qpu_task_t *item)
{
    return (item->request.circuit->nb_qubits <= s->caps.nb_qubits) &&
           ((0 == s->caps.max_shots) || (item->request.shots <= s->caps.max_shots));
}

/* Take everything task bodies submitted since the last time, whichever QPU
 * it is for, and put it among the tasks that wait. */
static void qpu_drain_submissions(qpu_service_t *s)
{
    qpu_task_t *stack, *item, *keep = NULL, *last = NULL;
    uint32_t kept = 0;

    do {
        stack = QPU_LOAD(&pool.submissions);
        if( NULL == stack ) return;
    } while( !parsec_atomic_cas_ptr(&pool.submissions, stack, NULL) );

    while( NULL != (item = stack) ) {
        stack = item->next;
        item->next = NULL;
        if( PARSEC_QPU_CIRCUIT_EMPTY & item->request.circuit->flags ) {
            /* Nothing to run: no backend, no slot, no entry. */
            ctr_add(&pool.empty_jobs, 1);
            item->t_submit = parsec_qpu_now_ns();
            qpu_finish_without_result(item, PARSEC_QPU_STATUS_OK);
            continue;
        }
        if( item->pin >= 0 ) {
            item->may_run = qpu_fits(&pool.svc[item->pin], item) ? (uint16_t)(1u << item->pin) : 0;
        } else {
            item->may_run = 0;
            for( int i = 0; i < pool.nb; i++ ) {
                if( qpu_fits(&pool.svc[i], item) ) item->may_run |= (uint16_t)(1u << i);
            }
        }
        if( 0 == item->may_run ) {
            /* No job of a backend it could go to can do that: it would fail
             * every time. */
            qpu_finish_without_result(item, PARSEC_QPU_STATUS_REJECTED);
            continue;
        }
        /* In the order of the stack, which the heap does not care about. */
        if( NULL == keep ) keep = item; else last->next = item;
        last = item;
    }
    if( NULL == keep ) return;

    pthread_mutex_lock(&pool.lock);
    while( NULL != (item = keep) ) {
        keep = item->next;
        item->next = NULL;
        if( item->pin >= 0 ) s->put_back_pinned |= item->may_run;
        else                 s->put_back        |= item->may_run;
        waiting_insert(item);
        kept++;
    }
    pthread_mutex_unlock(&pool.lock);
    /* More than this QPU has places for: the others are needed now, not
     * after this QPU has submitted its own. With fewer, it most likely takes
     * them all, and tells the others only if it turns out not to. */
    if( (NULL != s->deferred) || (kept > (s->max_outstanding - s->in_flight_n)) ) qpu_wake_others(s);
}

/* This QPU answered: it is up, and the next time it stops answering it is
 * given its whole time again. */
static inline void qpu_is_up(qpu_service_t *s)
{
    if( QPU_LOAD(&s->down) || s->probing ) {
        parsec_debug_verbose(3, parsec_qpu_output_stream, "QPU %d: its backend takes jobs again", s->number);
        QPU_STORE(&s->down, 0);
        ctr_add(&s->came_back, 1);
    }
    s->probing     = 0;
    s->cooldown_ns = s->unavailable_timeout_ns;
}

/* May every task of this job go to another QPU that is up? */
static int qpu_job_can_move(const qpu_service_t *s, const qpu_job_t *job)
{
    const uint16_t others = (uint16_t)(qpu_up_mask() & ~(1u << s->index));

    for( uint32_t i = 0; i < job->nb; i++ ) {
        if( (job->tasks[i]->pin >= 0) || (0 == (job->tasks[i]->may_run & others)) ) return 0;
    }
    return 1;
}

/* The backend of this QPU has taken nothing for too long, or took nothing
 * when it was tried again. The submission that is being asked for is given
 * up on, which settles it at the backend: the provider may have that job,
 * and nobody may read a task's buffers once the task is completed or runs
 * somewhere else. The QPU is down from here on. Then every task that has
 * no QPU left to go to completes as unavailable: of that job, and of those
 * that wait; the others wait for a QPU that is up. Whoever comes next to
 * this QPU starts asking afresh. */
static void qpu_give_up(qpu_service_t *s, qpu_job_t *asked, int64_t now)
{
    qpu_task_t *gone = NULL, *item;
    const uint32_t asked_nb = asked->nb;
    uint32_t moved = 0, flushed = 0;
    uint16_t up;

    if( NULL != s->backend->ops->abandon ) {
        (void)s->backend->ops->abandon(s->backend, asked->tag);
    }
    qpu_job_circuits(s, asked, 0);
    QPU_STORE(&s->down, 1);
    if( QPU_BIND_FINISH == pool.bind ) {
        /* Whoever left a task for this QPU has to look again: it is not a
         * QPU a task is left for any more. */
        for( int i = 0; i < pool.nb; i++ ) {
            qpu_service_t *other = &pool.svc[i];

            if( (other != s) && (QPU_LOAD(&other->room) > 0) ) (void)other->backend->ops->wakeup(other->backend);
        }
    }
    s->probing = 0;
    if( s->cooldown_ns <= 0 ) s->cooldown_ns = s->unavailable_timeout_ns;
    s->t_probe = now + s->cooldown_ns;
    if( s->cooldown_ns < QPU_COOLDOWN_MAX * s->unavailable_timeout_ns ) s->cooldown_ns *= 2;
    up = qpu_up_mask();

    for( uint32_t i = 0; i < asked->nb; i++ ) {
        item = asked->tasks[i];
        if( (item->pin < 0) && (0 != (item->may_run & up)) ) {
            /* Another QPU can run it. The backend never took this job, so it
             * was not one of the task's jobs. */
            qpu_wait_again(s, item);
            moved++;
        } else {
            item->next = gone;
            gone = item;
        }
    }
    free(asked);
    ctr_add(&s->tasks_moved, (int64_t)moved);

    /* The tasks that wait and have no QPU that is up to go to: those that
     * named this one, and of the others those that only QPUs that are down
     * may run, in the order they wait in. */
    pthread_mutex_lock(&pool.lock);
    while( s->pinned.n > 0 ) {
        item = waiting_take(&s->pinned, 0);
        item->next = gone; gone = item; flushed++;
    }
    while( (pool.shared.n > 0) && (0 == (pool.shared.items[0]->may_run & up)) ) {
        item = waiting_take(&pool.shared, 0);
        item->next = gone; gone = item; flushed++;
    }
    /* Further on, where the backends differ, some may have nowhere to go
     * while others have. Taking one out of the middle moves others about,
     * so the heap is made again from those that stay. */
    for( uint32_t i = 1; i < pool.shared.n; i++ ) {
        if( 0 != (pool.shared.items[i]->may_run & up) ) continue;
        {
            qpu_heap_t stay = { NULL, 0, 0 };

            for( uint32_t j = 0; j < pool.shared.n; j++ ) {
                item = pool.shared.items[j];
                if( 0 != (item->may_run & up) ) {
                    heap_insert(&stay, item);
                } else {
                    ctr_add(&pool.waiting, -1);
                    ctr_add(&pool.c_pending, -1);
                    item->next = gone; gone = item; flushed++;
                }
            }
            free(pool.shared.items);
            pool.shared = stay;
        }
        break;
    }
    if( (0 == pool.shared.n) && (0 != pool.waited_since) ) {
        pool.waited_ns   += now - pool.waited_since;
        pool.waited_since = 0;
    }
    pthread_mutex_unlock(&pool.lock);

    parsec_debug_verbose(3, parsec_qpu_output_stream,
                         "QPU %d: backend %s has taken no job for %.3f s and is left alone for %.3f s; "
                         "%u task(s) wait for another QPU, %u complete as unavailable",
                         s->number, s->backend->ops->name,
                         (0 != s->t_unavailable) ? (now - s->t_unavailable) * 1e-9 : 0.0,
                         (s->t_probe - now) * 1e-9, moved, flushed + (asked_nb - moved));

    /* They were put on the list one before the other; complete them in the
     * order they were found in. */
    {
        qpu_task_t *ordered = NULL;
        while( NULL != (item = gone) ) { gone = item->next; item->next = ordered; ordered = item; }
        while( NULL != (item = ordered) ) {
            ordered = item->next;
            item->next = NULL;
            qpu_unbind(item);
            qpu_finish_without_result(item, PARSEC_QPU_STATUS_UNAVAILABLE);
        }
    }
    s->t_unavailable = 0;
    s->backoff_ns    = s->backoff_min_ns;
}

static inline int qpu_unavailable_for_too_long(const qpu_service_t *s, int64_t now)
{
    return (0 != s->t_unavailable) && (s->unavailable_timeout_ns > 0) &&
           ((now - s->t_unavailable) >= s->unavailable_timeout_ns);
}

/* Does a task wait that this QPU may take, and would take now? */
static int qpu_has_work(qpu_service_t *s)
{
    qpu_heap_t *heap;
    qpu_look_t look;
    uint32_t pos;
    int work;

    pthread_mutex_lock(&pool.lock);
    work = (NULL != waiting_next(s, &heap, &pos, &look));
    pthread_mutex_unlock(&pool.lock);
    return work;
}

/* device_qpu_bind = finish: this QPU has a free place, and its look at the
 * tasks gave it none. When it left tasks it could have run, for QPUs on
 * which they cost less: a QPU they were left for that shows room sleeps, and
 * may not know of them (a body wakes one QPU, whichever shows room), so it
 * is woken; and this QPU looks again without being asked at the moment the
 * first of those tasks may be taken here. The time it stands idle beside
 * tasks that wait counts from look to look (qpu_verdict()). */
static void qpu_looked_in_vain(qpu_service_t *s, const qpu_look_t *look, int64_t now, int counted)
{
    int64_t again;

    s->idle_ns += look->credit;
    if( look->held && !counted ) ctr_add(&s->bind_idle_held, 1);
    if( 0 == look->left ) {
        s->left_since = 0;
        return;
    }
    if( !counted ) ctr_add(&s->bind_left, 1);
    for( int i = 0; i < pool.nb; i++ ) {
        qpu_service_t *other = &pool.svc[i];

        if( (look->left_for & (1u << i)) && (QPU_LOAD(&other->room) > 0) ) {
            (void)other->backend->ops->wakeup(other->backend);
        }
    }
    /* It stands idle from here on only if nothing runs here. */
    s->left_since = (0 == s->in_flight_n) ? now : 0;
    s->left_seen  = look->seen;
    again = (look->again > now + QPU_LEFT_MIN_NS) ? look->again : now + QPU_LEFT_MIN_NS;
    if( again < s->t_retry ) s->t_retry = again;
    s->left = 1;
}

/* The look a thread takes at the pool once it has shown its room, before it
 * sleeps: is there a task it takes now? With device_qpu_bind = finish, a
 * look that leaves the tasks to others is one after which the others are
 * told and this QPU looks again by itself, like any other such look. */
static int qpu_last_look(qpu_service_t *s)
{
    qpu_heap_t *heap;
    qpu_look_t look;
    uint32_t pos;
    int work;

    pthread_mutex_lock(&pool.lock);
    work = (NULL != waiting_next(s, &heap, &pos, &look));
    pthread_mutex_unlock(&pool.lock);
    if( !work && (QPU_BIND_FINISH == pool.bind) ) qpu_looked_in_vain(s, &look, parsec_qpu_now_ns(), s->left);
    return work;
}

/* Give the backend of this QPU as many jobs as its limit, the minimum
 * interval between two submissions and the state of the backend allow. */
static void qpu_admit(qpu_service_t *s)
{
    int64_t now = parsec_qpu_now_ns();

    s->t_retry = INT64_MAX;
    s->left    = 0;
    /* Not while the service stops: a submission may take a backend as long
     * as its provider takes to answer, and the stop waits for this thread. */
    while( (s->in_flight_n < s->max_outstanding) && !QPU_LOAD(&pool.stop) ) {
        qpu_job_t *job = s->deferred;
        qpu_look_t look;
        int rc;

        /* A submission asked for long enough is asked once more, as soon as
         * the minimum interval allows, whatever the back-off: its answer may
         * have come since it was last asked. It is given up below if it is
         * not taken then either. */
        const int64_t t_may = ((NULL != job) && qpu_unavailable_for_too_long(s, now)) ? s->t_interval : s->t_next_submit;
        if( now < t_may ) {
            /* Too early. Come back by itself when there is something to do then:
             * a task it would take now, or, with device_qpu_bind = finish, any
             * task at all, since what it takes then is decided then. */
            if( (NULL != job) || qpu_has_work(s) ||
                ((QPU_BIND_FINISH == pool.bind) && (ctr_get(&pool.waiting) > 0)) ) {
                s->t_retry = t_may;
            }
            break;
        }
        if( NULL != job ) {
            /* A submission that is asked again is the job it was: the same
             * tasks, the same tag, and the time of its first asking. */
            s->deferred = NULL;
            ctr_add(&pool.c_pending, -(int64_t)job->nb);
        } else {
            /* What bodies submitted while this thread was in its backend. */
            if( NULL != QPU_LOAD(&pool.submissions) ) qpu_drain_submissions(s);
            if( NULL == (job = qpu_job_form(s, &look)) ) {
                if( QPU_BIND_FINISH == pool.bind ) qpu_looked_in_vain(s, &look, parsec_qpu_now_ns(), 0);
                break;
            }
        }

        /* The backend may take its time to answer. What this thread put into
         * the pool and did not take is for the others, now. */
        qpu_wake_others(s);
        rc = s->backend->ops->submit(s->backend, job->requests, (int)job->nb, job->tag, &job->id);
        now = parsec_qpu_now_ns();
        /* The minimum interval is between two submissions, whatever the
         * backend made of them. */
        s->t_next_submit = now + s->submit_interval_ns;
        s->t_interval    = s->t_next_submit;
        QPU_STORE(&s->submit_at, s->t_next_submit);

        if( (PARSEC_ERR_OUT_OF_RESOURCE == rc) || (PARSEC_QPU_SUBMIT_PENDING == rc) ) {
            /* Not taken, or not known to be. The provider may have the job
             * all the same, so this QPU submits nothing else until this one
             * is settled: asking again with the same tag cannot run it
             * twice. Pending: the provider was asked, and its answer has
             * not come yet. That is no sign of a provider out of reach, and
             * asking again costs nothing: it is asked again at the shortest
             * interval, and a QPU that was down is not given up for it. */
            const int pending = (PARSEC_QPU_SUBMIT_PENDING == rc);

            ctr_add(&s->submit_deferred, 1);
            if( pending ) ctr_add(&s->submit_pending, 1);
            if( 0 == s->t_unavailable ) s->t_unavailable = now;
            if( qpu_unavailable_for_too_long(s, now) || (!pending && s->probing && qpu_job_can_move(s, job)) ) {
                /* For too long; or this was the job that tells whether a QPU
                 * that was down is back, and it is not: its tasks have other
                 * QPUs to go to, and do not wait here. */
                qpu_give_up(s, job, now);
                break;
            }
            s->deferred = job;
            ctr_add(&pool.c_pending, (int64_t)job->nb);
            if( pending ) {
                if( s->t_next_submit < now + s->backoff_min_ns ) s->t_next_submit = now + s->backoff_min_ns;
            } else {
                if( s->t_next_submit < now + s->backoff_ns ) s->t_next_submit = now + s->backoff_ns;
                s->backoff_ns = (2 * s->backoff_ns < QPU_BACKOFF_MAX_NS) ? 2 * s->backoff_ns : QPU_BACKOFF_MAX_NS;
            }
            QPU_STORE(&s->submit_at, s->t_next_submit);
            s->t_retry = s->t_next_submit;
            break;
        }

        /* The backend answered for good, one way or the other: it is there,
         * and that was one of the jobs of each task. */
        s->t_unavailable = 0;
        s->backoff_ns    = s->backoff_min_ns;
        qpu_is_up(s);
        if( job->requests[0].attempt > 1 ) ctr_add(&s->retries, 1);
        for( uint32_t i = 0; i < job->nb; i++ ) {
            job->tasks[i]->attempts++;
            job->tasks[i]->ran_on = (int16_t)s->index;
        }

        if( PARSEC_SUCCESS == rc ) {
            for( uint32_t i = 0; i < job->nb; i++ ) {
                job->tasks[i]->batch = job->nb;
            }
            /* The time a job may take is that of a job of one task, for
             * each task it carries: tasks that would each have been given
             * that long are not cut short for having gone together. */
            job->deadline = (s->job_timeout_ns > 0) ? now + s->job_timeout_ns * (int64_t)job->nb : INT64_MAX;
            job->t_taken    = now;
            s->in_flight[s->in_flight_n++] = job;
            ctr_add(&s->jobs_submitted, 1);
            if( job->nb > 1 ) {
                ctr_add(&s->jobs_coalesced, 1);
                ctr_add(&s->tasks_coalesced, (int64_t)job->nb);
            }
            ctr_max(&s->max_job_tasks, (int64_t)job->nb);
            ctr_add(&s->c_in_flight, 1);
            ctr_max(&s->max_in_flight, (int64_t)s->in_flight_n);
            /* The others count the places that are left when they put their
             * own jobs together, and see when it will have one again. */
            (void)qpu_note_places(s);
            qpu_publish_free_at(s, NULL);
            continue;
        }

        /* Refused. */
        ctr_add(&s->jobs_failed, 1);
        qpu_job_circuits(s, job, 0);
        qpu_job_failed(s, job, PARSEC_QPU_STATUS_FAILED);
    }
    /* A submission asked again, given up on, or refused, and the next moment
     * it may submit. */
    qpu_publish_free_at(s, NULL);
}

/* How long the progress thread may sleep: until the next thing it has to do
 * by itself, and never longer than device_qpu_poll_max. */
static int64_t qpu_wait_timeout(const qpu_service_t *s)
{
    const int64_t now = parsec_qpu_now_ns();
    int64_t until = now + s->poll_max_ns;

    /* The next submission it may make, when it has one to make. */
    if( s->t_retry < until ) until = s->t_retry;
    /* The moment a submission has been asked for long enough, and is asked
     * once more (as soon as the minimum interval allows). */
    if( (NULL != s->deferred) && (0 != s->t_unavailable) && (s->unavailable_timeout_ns > 0) ) {
        int64_t last = s->t_unavailable + s->unavailable_timeout_ns;

        if( last < s->t_interval ) last = s->t_interval;
        if( last < until ) until = last;
    }
    /* The moment a QPU that is down is tried again. */
    if( s->down && (s->t_probe < until) ) until = s->t_probe;
    for( uint32_t i = 0; i < s->in_flight_n; i++ ) {
        if( s->in_flight[i]->deadline < until ) until = s->in_flight[i]->deadline;
    }
    return (until > now) ? until - now : 0;
}

static void *qpu_progress_main(void *arg)
{
    qpu_service_t *s = (qpu_service_t*)arg;
    parsec_context_t *context = pool.context;
    parsec_qpu_event_t events[QPU_MAX_EVENTS];

#if defined(PARSEC_HAVE_HWLOC) && defined(PARSEC_HAVE_HWLOC_BITMAP)
    /* The thread that started us is a worker bound to its core. This thread
     * sleeps most of the time and must not be tied to that one core when it
     * wakes: let it run on any core the process may use. */
    (void)parsec_bindthread_mask(context->cpuset_allowed_mask);
#endif

    /* A stream of our own, as the communication thread has: instrumentation
     * looks up the calling thread's stream, and a worker's stream must never
     * be borrowed. It has no scheduler queue and no profiling stream, and
     * nothing is ever allocated or completed through it. */
    memset(&s->es, 0, sizeof(s->es));
    s->es.th_id            = 0;
    s->es.core_id          = -1;
    s->es.socket_id        = -1;
    s->es.virtual_process  = context->virtual_processes[0];
    s->es.scheduler_object = NULL;
    s->es.next_task        = (parsec_task_t*)0xdeadbeef;  /* never used, and never NULL */
    parsec_set_my_execution_stream(&s->es);

    /* At work from here on: see below. */
    QPU_STORE(&s->room, 0);
    for(;;) {
        if( s->down && (parsec_qpu_now_ns() >= s->t_probe) ) {
            /* Left alone for long enough. It takes tasks like the others
             * again, and the first job it submits tells whether it is back. */
            QPU_STORE(&s->down, 0);
            s->probing = 1;
        }
        qpu_drain_submissions(s);
        if( QPU_LOAD(&pool.stop) ) break;
        qpu_check_deadlines(s);
        qpu_check_held(s);
        qpu_admit(s);

        /* While this thread was at work its QPU showed no room, so nobody
         * woke it: a body went to another QPU, or to none. Now show the
         * room, and then look once more at what may have come meanwhile. A
         * body pushes its task and then reads the room, and a thread puts
         * tasks into the pool and then reads it: whoever did so before the
         * room was shown is found by the look that follows, and whoever
         * does so later sees the room and wakes this thread. The look at
         * the pool is left out when this QPU has to wait before it may
         * submit again: it looks by itself then. (It is not left out when
         * the QPU waits because it left tasks to others: what came since
         * may be a task it takes.) */
        qpu_publish_room(s);
        qpu_wake_others(s);
        if( (QPU_LOAD(&s->room) > 0) &&
            ((NULL != QPU_LOAD(&pool.submissions)) ||
             (((INT64_MAX == s->t_retry) || s->left) && (ctr_get(&pool.waiting) > 0) && qpu_last_look(s))) ) {
            QPU_STORE(&s->room, 0);
            continue;
        }

        /* Sleep in the backend. A submission wakes it, and so does the end
         * of a job; the timeout is for what the service has to do by itself. */
        ctr_add(&s->wait_calls, 1);
        int n = s->backend->ops->wait(s->backend, qpu_wait_timeout(s), events, QPU_MAX_EVENTS);
        /* At work: the calls that follow may each take as long as a provider
         * takes to answer, and a task that comes meanwhile is for a QPU
         * whose thread sleeps. */
        QPU_STORE(&s->room, 0);
        if( n < 0 ) {
            struct timespec pause = { 0, 1000000 };
            parsec_warning("QPU %d: backend %s failed while waiting (%d)", s->number, s->backend->ops->name, n);
            nanosleep(&pause, NULL);    /* whatever it is, do not spin on it */
            n = 0;
        }
        for( int i = 0; i < n; i++ ) {
            qpu_job_event(s, &events[i]);
        }
    }

    parsec_set_my_execution_stream(NULL);
    return NULL;
}

/* ------------------------------------------------------------------------
 * Start and stop
 * --------------------------------------------------------------------- */

static void qpu_at_fini(void *unused)
{
    (void)unused;
    (void)parsec_qpu_service_fini();
    pool.enabled = 0;
    qpu_off_reason = "device_qpu_enabled is not set";
    if( (parsec_qpu_output_stream >= 0) && (parsec_qpu_output_stream != parsec_device_output) ) {
        parsec_output_close(parsec_qpu_output_stream);
    }
    parsec_qpu_output_stream = -1;
}

void parsec_qpu_service_refuse(const char *why)
{
    qpu_off_reason = why;
}

int parsec_qpu_service_enable(void)
{
    if( pool.enabled ) return PARSEC_SUCCESS;
    /* Settle now, while the context is being initialized, whether the
     * backends that were asked for may be used at all. One that may not
     * takes the others with it: a run with some of its QPUs is not the run
     * that was asked for. */
    for( int q = 0; q < parsec_qpu_list_size(); q++ ) {
        const char *name = parsec_qpu_list_backend(q);
        const parsec_qpu_backend_ops_t *ops = parsec_qpu_backend_find(name);

        if( NULL == ops ) {
            parsec_warning("QPU: no backend named %s; quantum tasks cannot run in this context",
                           (NULL != name) ? name : "(null)");
            qpu_off_reason = "a backend named by device_qpu_backend or device_qpu_devices does not exist";
            return PARSEC_ERR_NOT_FOUND;
        }
        if( qpu_backend_refused(ops, 0) ) {
            qpu_off_reason = "a backend drives a quantum device and device_qpu_allow_hardware is not set";
            return PARSEC_ERR_NOT_SUPPORTED;
        }
    }
    /* The QPUs of this rank are told one by one, as their devices are
     * attached. What is left of the last context is what its statistics
     * were read from. */
    pool.nb = 0;
    memset(pool.svc, 0, sizeof(pool.svc));
    pool.enabled = 1;
    /* What is said to a body that submits if no QPU device makes it into
     * the context all the same; opening the backend has a better reason
     * when that is what fails. */
    qpu_off_reason = "no QPU device could be attached to this context";
    /* Stop before the workers are joined and the profiling system is torn
     * down, which is long before the device components are closed. */
    parsec_context_at_fini(qpu_at_fini, NULL);
    return PARSEC_SUCCESS;
}

/* Open the backend of a QPU and learn what it is. Called from the main
 * thread when the device of that QPU is attached, and by whoever brings the
 * service up when no backend is open then, which is the case after the
 * service was stopped by hand. Never by two threads at once. */
static int qpu_backend_open(qpu_service_t *s)
{
    const char *name = parsec_qpu_list_backend(s->number);
    const parsec_qpu_backend_ops_t *ops;
    int rc, limit;

    if( NULL != s->backend ) return PARSEC_SUCCESS;
    if( NULL == (ops = parsec_qpu_backend_find(name)) ) {
        parsec_warning("QPU %d: no backend named %s", s->number, (NULL != name) ? name : "(null)");
        return PARSEC_ERR_NOT_FOUND;
    }
    if( qpu_backend_refused(ops, 0) ) return PARSEC_ERR_NOT_SUPPORTED;
    if( (PARSEC_SUCCESS != (rc = ops->open(&s->backend, s->number))) || (NULL == s->backend) ) {
        parsec_warning("QPU %d: backend %s did not open (%d)", s->number, ops->name, rc);
        s->backend = NULL;
        return (PARSEC_SUCCESS != rc) ? rc : PARSEC_ERROR;
    }
    memset(&s->caps, 0, sizeof(s->caps));
    (void)ops->capabilities(s->backend, &s->caps);
    if( qpu_backend_refused(ops, (int)s->caps.is_physical) ) {
        /* It did not say so before it was opened. Nothing was submitted. */
        (void)ops->close(s->backend);
        s->backend = NULL;
        return PARSEC_ERR_NOT_SUPPORTED;
    }
    limit = parsec_qpu_list_option_int(s->number, "max_outstanding", parsec_qpu_params.max_outstanding);
    s->max_outstanding = (uint32_t)(limit > 0 ? limit : 1);
    if( (s->caps.max_jobs > 0) && (s->caps.max_jobs < s->max_outstanding) ) {
        s->max_outstanding = s->caps.max_jobs;
    }
    /* A job carries as many tasks as was asked for and as the backend takes
     * circuits; a backend that does not say takes one. */
    limit = parsec_qpu_list_option_int(s->number, "max_batch", parsec_qpu_params.max_batch);
    s->max_batch = (uint32_t)(limit > 0 ? limit : 1);
    if( s->max_batch > ((s->caps.max_circuits_per_job > 0) ? s->caps.max_circuits_per_job : 1) ) {
        s->max_batch = (s->caps.max_circuits_per_job > 0) ? s->caps.max_circuits_per_job : 1;
    }
    return PARSEC_SUCCESS;
}

int parsec_qpu_service_open(parsec_device_qpu_module_t *module, parsec_qpu_caps_t *caps,
                            uint32_t *max_outstanding, uint32_t *max_batch)
{
    qpu_service_t *s;
    int rc;

    if( QPU_MAX_QPUS == pool.nb ) return PARSEC_ERR_OUT_OF_RESOURCE;
    s = &pool.svc[pool.nb];
    memset(s, 0, sizeof(*s));
    s->index  = pool.nb;
    s->number = module->number;
    s->device = module;
    if( PARSEC_SUCCESS != (rc = qpu_backend_open(s)) ) {
        qpu_off_reason = "the backend of a QPU of this rank could not be used, and no other QPU is on this rank";
        memset(s, 0, sizeof(*s));
        return rc;
    }
    module->service  = pool.nb++;
    *caps            = s->caps;
    *max_outstanding = s->max_outstanding;
    *max_batch       = s->max_batch;
    return PARSEC_SUCCESS;
}

/* The device of the QPU that was opened last could not be added to the
 * context after all: it is not a QPU of this rank. Main thread only. */
void parsec_qpu_service_forget(parsec_device_qpu_module_t *module)
{
    qpu_service_t *s;

    if( (pool.nb < 1) || (pool.svc[pool.nb - 1].device != module) ) return;
    s = &pool.svc[--pool.nb];
    if( NULL != s->backend ) (void)s->backend->ops->close(s->backend);
    memset(s, 0, sizeof(*s));
    module->service = -1;
}

/* What a QPU starts a run with: nothing, and the limits of its entry. */
static void qpu_service_reset(qpu_service_t *s)
{
    const int q = s->number;
    int value;

    s->in_flight_n     = 0;
    s->deferred        = NULL;
    s->t_next_submit   = 0;
    s->t_interval      = 0;
    QPU_STORE(&s->submit_at, 0);
    QPU_STORE(&s->conc, 0);
    QPU_STORE(&s->free_at, 0);
    s->t_retry         = INT64_MAX;
    s->t_unavailable   = 0;
    s->latency_ns      = 0;
    s->t_probe         = 0;
    s->probing         = 0;
    s->put_back        = s->put_back_pinned = 0;
    s->pinned.items    = NULL;
    s->pinned.n        = s->pinned.cap = 0;
    s->left            = 0;
    s->left_since      = 0;
    s->left_seen       = 0;
    s->idle_ns         = 0;
    s->jobs_timed_home = s->jobs_timed_first = 0;
    s->home_n          = s->home_at = s->first_n = s->first_at = 0;
    s->ran_n           = s->ran_at = 0;
    s->ran_most        = 0;
    s->wait_least      = INT64_MAX;
    s->circuits_n      = s->circuits_next = 0;
    /* What it is given to start from, in microseconds: nothing, unless said.
     * A job whose circuit is here, and what a first job adds to that. */
    value = parsec_qpu_list_option_int(q, "job", parsec_qpu_params.bind_job_us);
    s->given_job_ns    = (int64_t)(value > 0 ? value : 0) * 1000LL;
    value = parsec_qpu_list_option_int(q, "first", parsec_qpu_params.bind_first_us);
    s->given_first_ns  = (int64_t)(value > 0 ? value : 0) * 1000LL;
    s->avg_home_ns     = s->given_job_ns;
    s->dev_home_ns     = s->dev_first_ns = 0;
    s->avg_first_ns    = 0;
    qpu_publish_estimates(s);
    QPU_STORE(&s->bind_home, 0);
    QPU_STORE(&s->bind_new, 0);
    QPU_STORE(&s->bind_moved, 0);
    QPU_STORE(&s->bind_waited, 0);
    QPU_STORE(&s->bind_left, 0);
    QPU_STORE(&s->bind_moved_idle, 0);
    QPU_STORE(&s->bind_idle_held, 0);
    QPU_STORE(&s->bind_idle_escaped, 0);
    QPU_STORE(&s->first_circuits, 0);
    QPU_STORE(&s->held_circuits, 0);
    QPU_STORE(&s->held_lost, 0);
    QPU_STORE(&s->first_said, 0);
    QPU_STORE(&s->width_changes, 0);
    QPU_STORE(&s->width_taken, 0);
    s->last_width      = -1;
    s->held_epoch      = 0;
    s->held_due        = 0;
    /* Somebody may be reading the counters of the previous service. */
    QPU_STORE(&s->down, 0);
    QPU_STORE(&s->jobs_submitted, 0);
    QPU_STORE(&s->wait_calls, 0);
    QPU_STORE(&s->jobs_failed, 0);
    QPU_STORE(&s->jobs_timed_out, 0);
    QPU_STORE(&s->retries, 0);
    QPU_STORE(&s->submit_deferred, 0);
    QPU_STORE(&s->submit_pending, 0);
    QPU_STORE(&s->came_back, 0);
    QPU_STORE(&s->stray_events, 0);
    QPU_STORE(&s->c_in_flight, 0);
    QPU_STORE(&s->max_in_flight, 0);
    QPU_STORE(&s->jobs_timed, 0);
    QPU_STORE(&s->latency_sum_ns, 0);
    QPU_STORE(&s->jobs_coalesced, 0);
    QPU_STORE(&s->tasks_coalesced, 0);
    QPU_STORE(&s->max_job_tasks, 0);
    QPU_STORE(&s->tasks_moved, 0);
    QPU_STORE(&s->tasks_executed, 0);

    s->poll_max_ns = (int64_t)(parsec_qpu_params.poll_max_ms > 0 ? parsec_qpu_params.poll_max_ms : 1000) * 1000000LL;
    value = parsec_qpu_list_option_int(q, "submit_interval", parsec_qpu_params.submit_interval_ms);
    s->submit_interval_ns     = (int64_t)(value > 0 ? value : 0) * 1000000LL;
    value = parsec_qpu_list_option_int(q, "job_timeout", parsec_qpu_params.job_timeout_ms);
    s->job_timeout_ns         = (int64_t)(value > 0 ? value : 0) * 1000000LL;
    value = parsec_qpu_list_option_int(q, "unavailable_timeout", parsec_qpu_params.unavailable_timeout_ms);
    s->unavailable_timeout_ns = (int64_t)(value > 0 ? value : 0) * 1000000LL;
    s->cooldown_ns            = s->unavailable_timeout_ns;
    /* At least a millisecond: with none, an unavailable backend would be asked without pause. */
    s->backoff_min_ns         = (int64_t)(parsec_qpu_params.retry_backoff_ms > 0 ? parsec_qpu_params.retry_backoff_ms : 1) * 1000000LL;
    s->backoff_ns             = s->backoff_min_ns;
    /* The attempt number is the low byte of a job's tag. */
    value = parsec_qpu_list_option_int(q, "max_retries", parsec_qpu_params.max_retries);
    s->max_attempts           = 1 + (uint32_t)(value > 0 ? (value < 200 ? value : 200) : 0);
}

/* Bring the service up for this context: every QPU of this rank. Called
 * from a task body, by as many workers at once as there are quantum tasks
 * ready. */
static int qpu_service_start(parsec_context_t *context)
{
    int started = 0;

    if( !parsec_atomic_cas_int32(&pool.state, QPU_SVC_DOWN, QPU_SVC_STARTING) ) {
        /* Somebody else is at it, or was. */
        while( QPU_SVC_STARTING == QPU_LOAD(&pool.state) ) sched_yield();
        return (QPU_SVC_UP == QPU_LOAD(&pool.state)) ? PARSEC_SUCCESS : PARSEC_ERROR;
    }

    pool.context      = context;
    pool.shared.items = NULL;
    pool.shared.n     = pool.shared.cap = 0;
    /* Somebody may be reading the counters of the previous service. */
    QPU_STORE(&pool.stop, 0);
    QPU_STORE(&pool.submissions, NULL);
    QPU_STORE(&pool.next_seq, 0);
    QPU_STORE(&pool.wake_next, 0);
    QPU_STORE(&pool.tasks_submitted, 0);
    QPU_STORE(&pool.tasks_completed, 0);
    QPU_STORE(&pool.empty_jobs, 0);
    QPU_STORE(&pool.tasks_failed, 0);
    QPU_STORE(&pool.tasks_rejected, 0);
    QPU_STORE(&pool.tasks_unavailable, 0);
    QPU_STORE(&pool.waiting, 0);
    QPU_STORE(&pool.c_pending, 0);
    QPU_STORE(&pool.max_pending, 0);

    /* How a QPU chooses among the tasks that wait. */
    pool.bind = QPU_BIND_FREE;
    if( (NULL != parsec_qpu_params.bind) && (0 == strcmp(parsec_qpu_params.bind, "finish")) ) {
        pool.bind = QPU_BIND_FINISH;
    } else if( (NULL != parsec_qpu_params.bind) && (0 == strcmp(parsec_qpu_params.bind, "width")) ) {
        pool.bind = QPU_BIND_WIDTH;
    } else if( (NULL != parsec_qpu_params.bind) && ('\0' != parsec_qpu_params.bind[0]) &&
               (0 != strcmp(parsec_qpu_params.bind, "free")) ) {
        parsec_warning("QPU: device_qpu_bind is '%s'; expected free, finish or width. It is taken as free",
                       parsec_qpu_params.bind);
    }
    pool.first_weight = 1.0;
    pool.waited_ns    = pool.waited_since = 0;
    if( (NULL != parsec_qpu_params.bind_first_weight) && ('\0' != parsec_qpu_params.bind_first_weight[0]) ) {
        char *end = NULL;
        const double weight = strtod(parsec_qpu_params.bind_first_weight, &end);

        if( (end != parsec_qpu_params.bind_first_weight) && ('\0' == *end) && (weight >= 0.0) && (weight <= 1000.0) ) {
            pool.first_weight = weight;
        } else {
            parsec_warning("QPU: device_qpu_bind_first_weight is '%s'; expected a number from 0 to 1000. It is taken as 1",
                           parsec_qpu_params.bind_first_weight);
        }
    }
    pool.circuits_kept  = (uint32_t)((parsec_qpu_params.circuits_kept > 0)
                                     ? ((parsec_qpu_params.circuits_kept < 65536) ? parsec_qpu_params.circuits_kept : 65536) : 0);

    /* The backends are open since the devices were attached, unless the
     * service was stopped in between. */
    pool.alike = 1;
    for( int i = 0; i < pool.nb; i++ ) {
        qpu_service_t *s = &pool.svc[i];

        qpu_service_reset(s);
        if( PARSEC_SUCCESS != qpu_backend_open(s) ) goto failed;
        s->in_flight = (qpu_job_t**)calloc(s->max_outstanding, sizeof(qpu_job_t*));
        free(s->circuits);
        free(s->circuits_slot);
        s->circuits = NULL;
        s->circuits_slot = NULL;
        if( (QPU_BIND_FINISH == pool.bind) && (pool.circuits_kept > 0) ) {
            /* Twice as many places as circuits, and a power of two. */
            uint32_t places = 8;

            while( places < 2 * pool.circuits_kept ) places *= 2;
            s->circuits      = (qpu_circuit_t*)calloc(pool.circuits_kept, sizeof(qpu_circuit_t));
            s->circuits_slot = (uint32_t*)calloc(places, sizeof(uint32_t));
            s->circuits_mask = places - 1;
            /* What its backend holds from before: circuits that ran there. */
            qpu_take_held(s, 0);
        }
        /* A body may read them before the thread has run. */
        QPU_STORE(&s->room, (int32_t)s->max_outstanding);
        QPU_STORE(&s->places, (int32_t)s->max_outstanding);
        if( (s->caps.nb_qubits != pool.svc[0].caps.nb_qubits) || (s->caps.max_shots != pool.svc[0].caps.max_shots) ) {
            pool.alike = 0;
        }
    }

    pool.t_start = parsec_qpu_now_ns();
    for( started = 0; started < pool.nb; started++ ) {
        qpu_service_t *s = &pool.svc[started];

        if( 0 != pthread_create(&s->thread, NULL, qpu_progress_main, s) ) {
            parsec_warning("QPU %d: could not create the progress thread", s->number);
            goto failed;
        }
        parsec_debug_verbose(4, parsec_qpu_output_stream,
                             "QPU %d: service up, backend %s, at most %u jobs outstanding of at most %u task(s) each",
                             s->number, s->backend->ops->name, s->max_outstanding, s->max_batch);
    }
    /* A job can be pushed and the backends woken from here on; the progress
     * threads find them whenever they get to run. */
    (void)parsec_atomic_cas_int32(&pool.state, QPU_SVC_STARTING, QPU_SVC_UP);
    return PARSEC_SUCCESS;

  failed:
    /* The threads that did start have nothing to do, and no body has pushed
     * anything: the service is not up. */
    (void)parsec_atomic_fetch_add_int32(&pool.stop, 1);
    for( int i = 0; i < started; i++ ) {
        (void)pool.svc[i].backend->ops->wakeup(pool.svc[i].backend);
        pthread_join(pool.svc[i].thread, NULL);
    }
    for( int i = 0; i < pool.nb; i++ ) {
        qpu_service_t *s = &pool.svc[i];

        if( NULL != s->backend ) {
            (void)s->backend->ops->close(s->backend);
            s->backend = NULL;
        }
        free(s->in_flight); s->in_flight = NULL;
        free(s->circuits);  s->circuits  = NULL;
        free(s->circuits_slot); s->circuits_slot = NULL;
    }
    (void)parsec_atomic_cas_int32(&pool.state, QPU_SVC_STARTING, QPU_SVC_FAILED);
    return PARSEC_ERROR;
}

int parsec_qpu_service_fini(void)
{
    int abandoned = 0;
    int32_t state = QPU_LOAD(&pool.state);

    if( QPU_SVC_UP == state ) {
        qpu_task_t *item;

        (void)parsec_atomic_fetch_add_int32(&pool.stop, 1);
        for( int i = 0; i < pool.nb; i++ ) {
            (void)pool.svc[i].backend->ops->wakeup(pool.svc[i].backend);
        }
        for( int i = 0; i < pool.nb; i++ ) {
            pthread_join(pool.svc[i].thread, NULL);
        }

        /* The progress threads are gone, so this thread now stands in for
         * them towards the backends. Whatever is left belongs to tasks of a
         * taskpool the application did not wait for. None of them is
         * completed: there may be no scheduler to complete them into. */
        for( int k = 0; k < pool.nb; k++ ) {
            qpu_service_t *s = &pool.svc[k];

            for( uint32_t i = 0; i < s->in_flight_n; i++ ) {
                (void)s->backend->ops->cancel(s->backend, s->in_flight[i]->id);
                abandoned += qpu_job_drop(s->in_flight[i]);
            }
            for( uint32_t i = 0; i < s->pinned.n; i++ ) {
                free(s->pinned.items[i]);
                abandoned++;
            }
            if( NULL != s->deferred ) {
                /* Its job may be at the provider. */
                if( NULL != s->backend->ops->abandon ) {
                    (void)s->backend->ops->abandon(s->backend, s->deferred->tag);
                }
                abandoned += qpu_job_drop(s->deferred);
                s->deferred = NULL;
            }
        }
        for( uint32_t i = 0; i < pool.shared.n; i++ ) {
            free(pool.shared.items[i]);
            abandoned++;
        }
        while( NULL != (item = pool.submissions) ) {
            pool.submissions = item->next;
            free(item);
            abandoned++;
        }
        if( abandoned > 0 ) {
            parsec_warning("QPU: %d quantum task(s) were still outstanding when the context was finalized; "
                           "their jobs were cancelled and the tasks never completed. A taskpool was not waited for.",
                           abandoned);
        }
        for( int k = 0; k < pool.nb; k++ ) {
            qpu_service_t *s = &pool.svc[k];

            (void)s->backend->ops->close(s->backend);
            s->backend = NULL;
            free(s->in_flight);    s->in_flight    = NULL; s->in_flight_n = 0;
            free(s->pinned.items); s->pinned.items = NULL; s->pinned.n    = s->pinned.cap = 0;
            free(s->circuits);     s->circuits     = NULL; s->circuits_n  = s->circuits_next = 0;
            free(s->circuits_slot); s->circuits_slot = NULL;
            QPU_STORE(&s->room, 0);
            QPU_STORE(&s->places, 0);
        }
        free(pool.shared.items); pool.shared.items = NULL; pool.shared.n = pool.shared.cap = 0;
        QPU_STORE(&pool.waiting, 0);
        pool.context = NULL;
        (void)parsec_atomic_cas_int32(&pool.state, QPU_SVC_UP, QPU_SVC_DOWN);
    } else {
        if( QPU_SVC_FAILED == state ) {
            /* Let the next context try again. */
            (void)parsec_atomic_cas_int32(&pool.state, QPU_SVC_FAILED, QPU_SVC_DOWN);
        }
        for( int k = 0; k < pool.nb; k++ ) {
            if( NULL != pool.svc[k].backend ) {
                /* Opened when the device was attached, and no task ever submitted. */
                (void)pool.svc[k].backend->ops->close(pool.svc[k].backend);
                pool.svc[k].backend = NULL;
            }
        }
    }
    return abandoned;
}

/* What one QPU did, added to what is there. */
static void qpu_stats_add(qpu_service_t *s, parsec_qpu_stats_t *stats)
{
    uint32_t value;

    stats->jobs_submitted  += (uint64_t)ctr_get(&s->jobs_submitted);
    stats->wait_calls      += (uint64_t)ctr_get(&s->wait_calls);
    stats->jobs_failed     += (uint64_t)ctr_get(&s->jobs_failed);
    stats->jobs_timed_out  += (uint64_t)ctr_get(&s->jobs_timed_out);
    stats->retries         += (uint64_t)ctr_get(&s->retries);
    stats->submit_deferred += (uint64_t)ctr_get(&s->submit_deferred);
    stats->submit_pending  += (uint64_t)ctr_get(&s->submit_pending);
    stats->qpus_back       += (uint64_t)ctr_get(&s->came_back);
    stats->stray_events    += (uint64_t)ctr_get(&s->stray_events);
    stats->in_flight       += (uint32_t)ctr_get(&s->c_in_flight);
    value = (uint32_t)ctr_get(&s->max_in_flight);
    if( value > stats->max_in_flight ) stats->max_in_flight = value;
    stats->jobs_timed      += (uint64_t)ctr_get(&s->jobs_timed);
    stats->latency_sum_ns  += ctr_get(&s->latency_sum_ns);
    stats->jobs_coalesced  += (uint64_t)ctr_get(&s->jobs_coalesced);
    stats->tasks_coalesced += (uint64_t)ctr_get(&s->tasks_coalesced);
    value = (uint32_t)ctr_get(&s->max_job_tasks);
    if( value > stats->max_job_tasks ) stats->max_job_tasks = value;
    stats->tasks_moved     += (uint64_t)ctr_get(&s->tasks_moved);
    stats->tasks_executed  += (uint64_t)ctr_get(&s->tasks_executed);
    stats->bind_home       += (uint64_t)ctr_get(&s->bind_home);
    stats->bind_new        += (uint64_t)ctr_get(&s->bind_new);
    stats->bind_moved      += (uint64_t)ctr_get(&s->bind_moved);
    stats->bind_waited     += (uint64_t)ctr_get(&s->bind_waited);
    stats->bind_left       += (uint64_t)ctr_get(&s->bind_left);
    stats->bind_moved_idle += (uint64_t)ctr_get(&s->bind_moved_idle);
    stats->bind_idle_held  += (uint64_t)ctr_get(&s->bind_idle_held);
    stats->bind_idle_escaped += (uint64_t)ctr_get(&s->bind_idle_escaped);
    stats->first_circuits  += (uint64_t)ctr_get(&s->first_circuits);
    stats->held_circuits   += (uint64_t)ctr_get(&s->held_circuits);
    stats->held_lost       += (uint64_t)ctr_get(&s->held_lost);
    stats->first_said      += (uint64_t)ctr_get(&s->first_said);
    stats->width_changes   += (uint64_t)ctr_get(&s->width_changes);
    stats->width_taken     += (uint64_t)ctr_get(&s->width_taken);
    if( QPU_LOAD(&s->est_job_ns) > stats->est_job_ns )     stats->est_job_ns   = QPU_LOAD(&s->est_job_ns);
    if( QPU_LOAD(&s->est_first_ns) > stats->est_first_ns ) stats->est_first_ns = QPU_LOAD(&s->est_first_ns);
    stats->nb_qpus++;
    if( QPU_LOAD(&s->down) ) stats->down++;
    if( NULL != QPU_LOAD(&s->backend) ) stats->backend_open = 1;
    if( QPU_SVC_UP == QPU_LOAD(&pool.state) ) {
        clockid_t cid;
        struct timespec ts;

        stats->running = 1;
        stats->progress_wall_ns = parsec_qpu_now_ns() - pool.t_start;
        if( (0 == pthread_getcpuclockid(s->thread, &cid)) && (0 == clock_gettime(cid, &ts)) ) {
            stats->progress_cpu_ns += (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
        }
    }
}

void parsec_qpu_service_stats(parsec_qpu_stats_t *stats)
{
    memset(stats, 0, sizeof(*stats));
    stats->tasks_submitted   = (uint64_t)ctr_get(&pool.tasks_submitted);
    stats->tasks_completed   = (uint64_t)ctr_get(&pool.tasks_completed);
    stats->empty_jobs        = (uint64_t)ctr_get(&pool.empty_jobs);
    stats->tasks_failed      = (uint64_t)ctr_get(&pool.tasks_failed);
    stats->tasks_rejected    = (uint64_t)ctr_get(&pool.tasks_rejected);
    stats->tasks_unavailable = (uint64_t)ctr_get(&pool.tasks_unavailable);
    stats->refused_hardware  = (uint64_t)ctr_get(&qpu_refused_hardware);
    stats->pending           = (uint32_t)ctr_get(&pool.c_pending);
    stats->max_pending       = (uint32_t)ctr_get(&pool.max_pending);
    for( int i = 0; i < pool.nb; i++ ) {
        qpu_stats_add(&pool.svc[i], stats);
    }
}

int parsec_qpu_service_stats_of(int qpu, parsec_qpu_stats_t *stats)
{
    memset(stats, 0, sizeof(*stats));
    stats->refused_hardware = (uint64_t)ctr_get(&qpu_refused_hardware);
    for( int i = 0; i < pool.nb; i++ ) {
        if( pool.svc[i].number != qpu ) continue;
        qpu_stats_add(&pool.svc[i], stats);
        return PARSEC_SUCCESS;
    }
    return PARSEC_ERR_NOT_FOUND;
}

/* ------------------------------------------------------------------------
 * Submission, from a task body
 * --------------------------------------------------------------------- */

/* A task wrote, or will have written before it completes, the host copy of
 * one of its flows, which it accesses as `access` says. These are the two
 * statements the PTG compiler generates before a CPU body for each flow the
 * body writes. */
static inline void qpu_host_copy_written(parsec_data_copy_t *copy, uint8_t access)
{
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) || defined(PARSEC_HAVE_DEV_HIP_SUPPORT) || defined(PARSEC_HAVE_DEV_LEVEL_ZERO_SUPPORT)
    /* An accelerator may hold another copy of the same data: it is not the
     * one to read any more. (The accelerators of the code that jdf2c
     * generates before a CPU body.) */
    if( NULL != copy->original ) {
        (void)parsec_data_transfer_ownership_to_copy(copy->original, 0, access);
    }
#else
    (void)access;
#endif  /* accelerator support */
    copy->version++;
}

/* A task was pushed: wake a QPU that can take it. `pin` is the QPU it named
 * among those of this rank, or -1. The task is not looked at: it may be
 * gone. Nobody is woken when no QPU has room; the first one that has looks
 * for itself. */
static void qpu_wake_one(int pin)
{
    const int nb = pool.nb;
    int start;

    if( pin >= 0 ) {
        if( QPU_LOAD(&pool.svc[pin].room) > 0 ) {
            (void)pool.svc[pin].backend->ops->wakeup(pool.svc[pin].backend);
        }
        return;
    }
    if( 1 == nb ) {
        if( QPU_LOAD(&pool.svc[0].room) > 0 ) {
            (void)pool.svc[0].backend->ops->wakeup(pool.svc[0].backend);
        }
        return;
    }
    /* Each body starts with another QPU, so that the same one is not woken
     * for everything while the others sleep beside free places. A QPU that
     * is down comes after all those that are up. */
    start = (int)((uint64_t)parsec_atomic_fetch_add_int64(&pool.wake_next, 1) % (uint64_t)nb);
    for( int pass = 0; pass < 2; pass++ ) {
        for( int k = 0; k < nb; k++ ) {
            qpu_service_t *s = &pool.svc[(start + k) % nb];

            if( (QPU_LOAD(&s->room) <= 0) || ((0 == pass) && QPU_LOAD(&s->down)) ) continue;
            (void)s->backend->ops->wakeup(s->backend);
            return;
        }
    }
}

parsec_hook_return_t
parsec_qpu_submit_on(parsec_execution_stream_t *es, parsec_task_t *task, int qpu,
                     parsec_data_copy_t *circuit, parsec_data_copy_t *params,
                     parsec_data_copy_t *result, int shots, uint64_t key)
{
    const parsec_qpu_circuit_t *c;
    const char *why = NULL;
    qpu_task_t *item, *top;
    size_t room;
    int pin = -1;

    if( !pool.enabled || (0 == pool.nb) ) {
        const int elsewhere = pool.enabled ? parsec_qpu_module_placeholder() : -2;

        if( -2 != elsewhere ) {
            /* Its affinity put the task on a rank that has no backend. */
            parsec_warning("QPU: a task of class %s submitted a quantum job on rank %d, which owns no QPU "
                           "(QPU 0 is on rank %d; device_qpu_devices, device_qpu_owner_rank): quantum tasks "
                           "have to be placed on a rank that owns one",
                           task->task_class->name, es->virtual_process->parsec_context->my_rank, elsewhere);
        } else {
            parsec_warning("QPU: a task of class %s submitted a quantum job, and quantum tasks cannot run in this "
                           "context: %s", task->task_class->name, qpu_off_reason);
        }
        return PARSEC_HOOK_RETURN_ERROR;
    }
    if( PARSEC_QPU_ANY != qpu ) {
        for( int i = 0; i < pool.nb; i++ ) {
            if( pool.svc[i].number == qpu ) pin = i;
        }
        if( pin < 0 ) {
            const int owner = parsec_qpu_rank_of(qpu);

            if( owner >= 0 ) {
                parsec_warning("QPU: a task of class %s asked for QPU %d on rank %d, and that QPU is on rank %d: "
                               "a task that names its QPU has to be placed on the rank that owns it",
                               task->task_class->name, qpu, es->virtual_process->parsec_context->my_rank, owner);
            } else {
                parsec_warning("QPU: a task of class %s asked for QPU %d, and this run has no such QPU "
                               "(it has %d, numbered from 0)", task->task_class->name, qpu, parsec_qpu_count());
            }
            return PARSEC_HOOK_RETURN_ERROR;
        }
    }
    if( (NULL == circuit) || (NULL == result) || (shots <= 0) ) {
        parsec_warning("QPU: task of class %s: a circuit, a result and at least one shot are needed",
                       task->task_class->name);
        return PARSEC_HOOK_RETURN_ERROR;
    }
    c = (const parsec_qpu_circuit_t*)PARSEC_DATA_COPY_GET_PTR(circuit);
    if( PARSEC_SUCCESS != parsec_qpu_circuit_check(c, (NULL != circuit->original) ? circuit->original->span : 0, &why) ) {
        parsec_warning("QPU: task of class %s: the circuit flow does not hold a well-formed circuit: %s",
                       task->task_class->name, why);
        return PARSEC_HOOK_RETURN_ERROR;
    }
    if( (c->nb_params > 0) && ((NULL == params) || (NULL == PARSEC_DATA_COPY_GET_PTR(params))) ) {
        parsec_warning("QPU: task of class %s: the circuit has %u parameter slots and no parameter flow",
                       task->task_class->name, c->nb_params);
        return PARSEC_HOOK_RETURN_ERROR;
    }
    /* A copy without a known size is trusted to hold them all. */
    room = ((NULL != params) && (NULL != params->original)) ? params->original->span : 0;
    if( (0 != room) && ((room / sizeof(double)) < c->nb_params) ) {
        parsec_warning("QPU: task of class %s: the circuit has %u parameter slots and the parameter flow holds %zu values",
                       task->task_class->name, c->nb_params, room / sizeof(double));
        return PARSEC_HOOK_RETURN_ERROR;
    }
    /* How many entries the result can take. A copy without a known size is
     * trusted to have room for one entry per shot, as documented. */
    room = (NULL != result->original) ? result->original->span : 0;
    if( (NULL == PARSEC_DATA_COPY_GET_PTR(result)) ||
        ((0 != room) && (room < sizeof(parsec_qpu_result_t))) ) {
        parsec_warning("QPU: task of class %s: the result flow is too small for a result header",
                       task->task_class->name);
        return PARSEC_HOOK_RETURN_ERROR;
    }

    if( QPU_SVC_UP != QPU_LOAD(&pool.state) ) {
        if( PARSEC_SUCCESS != qpu_service_start(es->virtual_process->parsec_context) ) {
            return PARSEC_HOOK_RETURN_ERROR;
        }
    }

    item = (qpu_task_t*)malloc(sizeof(qpu_task_t));
    item->task                = task;
    item->request.circuit     = c;
    item->request.params      = (NULL != params) ? (const double*)PARSEC_DATA_COPY_GET_PTR(params) : NULL;
    item->request.shots       = (uint32_t)shots;
    item->request.max_entries = (0 != room)
        ? (uint32_t)((room - sizeof(parsec_qpu_result_t)) / PARSEC_QPU_ENTRY_SIZE)
        : (uint32_t)shots;
    item->result              = (parsec_qpu_result_t*)PARSEC_DATA_COPY_GET_PTR(result);
    item->seq                 = (uint64_t)parsec_atomic_fetch_add_int64(&pool.next_seq, 1);
    /* Unique per task, up to the odds of two 56-bit hashes being equal: the
     * taskpool, the class and the key of the task, mixed in one after the
     * other. The attempt number is added at each submission. */
    item->tag                 = parsec_qpu_mix64(parsec_qpu_mix64(parsec_qpu_mix64((uint64_t)task->taskpool->taskpool_id)
                                                                 ^ (uint64_t)task->task_class->task_class_id)
                                                ^ (uint64_t)task->task_class->make_key(task->taskpool, task->locals)) << 8;
    item->request.key         = (PARSEC_QPU_KEY_AUTO == key) ? (item->tag >> 8) : key;
    item->request.attempt     = 0;
    item->t_hook              = parsec_qpu_now_ns();
    item->t_submit            = 0;
    item->priority            = task->priority;
    item->vp_id               = es->virtual_process->vp_id;
    item->attempts            = 0;
    item->formed              = 0;
    item->batch               = 1;
    item->may_run             = 0;
    item->pin                 = (int16_t)pin;
    item->ran_on              = -1;
    item->avoid               = -1;
    item->bound               = -1;
    item->typed               = (NULL != task->selected_device) && (0 != (PARSEC_DEV_QPU & task->selected_device->type));
    item->passed              = 0;
    /* Read by the progress threads only with device_qpu_bind = finish, and
     * worked out here, by the worker, for that case only. */
    item->circuit_id          = (QPU_BIND_FINISH == pool.bind) ? parsec_qpu_circuit_digest(c, NULL) : 0;
    ctr_add(&pool.tasks_submitted, 1);

    /* The device layer selected a QPU of this rank for the task, and the
     * scheduler added the task's load to it. Which QPU runs the job is
     * decided when one has a place for it, so the task is on no QPU while
     * it waits: take the load off again. The QPU that takes the task makes
     * itself the task's device and carries its load from then on. */
    if( item->typed ) {
        (void)parsec_atomic_fetch_add_int64(&task->selected_device->device_load, -task->load);
        task->load = 0;
    }

    /* The code a JDF generates around a body says that the body writes its
     * output flows only when the body is of a CPU type. A body of type QPU
     * works on host copies all the same, and its result is written there
     * later, from another thread. So say here, for every flow the task
     * writes, what that code says for a CPU body: the host copy is the one
     * that is right from now on, and it is a version further. (A DTD task
     * is told so by the wrapper of its class, whatever its type.) */
    if( (PARSEC_TASK_CLASS_TYPE_PTG == task->task_class->task_class_type) && (task->selected_chore >= 0) &&
        (PARSEC_DEV_QPU & task->task_class->incarnations[task->selected_chore].type) ) {
        int result_is_written = 0;

        for( int i = 0; i < task->task_class->nb_flows; i++ ) {
            const parsec_flow_t *flow = task->task_class->out[i];
            parsec_data_copy_t *copy;

            if( (NULL == flow) || !(PARSEC_FLOW_ACCESS_WRITE & flow->flow_flags) ) continue;
            if( NULL == (copy = task->data[flow->flow_index].data_in) ) continue;
            if( copy == result ) result_is_written = 1;
            qpu_host_copy_written(copy, (uint8_t)(PARSEC_FLOW_ACCESS_MASK & flow->flow_flags));
        }
        /* A result given in a flow that is not declared as written. */
        if( !result_is_written ) qpu_host_copy_written(result, PARSEC_FLOW_ACCESS_WRITE);
    }

    /* From the push on, the task is not this thread's any more: it may be
     * completed before this function returns. Whatever this thread still
     * does after the push, here and in the scheduler once the body has
     * returned, it does while the task can be completed by somebody else,
     * so the wake-up that follows must not block, and must not look at the
     * task. */
    do {
        top = QPU_LOAD(&pool.submissions);
        item->next = top;
    } while( !parsec_atomic_cas_ptr(&pool.submissions, top, item) );
    qpu_wake_one(pin);

    return PARSEC_HOOK_RETURN_ASYNC;
}

parsec_hook_return_t
parsec_qpu_submit(parsec_execution_stream_t *es, parsec_task_t *task,
                  parsec_data_copy_t *circuit, parsec_data_copy_t *params,
                  parsec_data_copy_t *result, int shots, uint64_t key)
{
    return parsec_qpu_submit_on(es, task, PARSEC_QPU_ANY, circuit, params, result, shots, key);
}

parsec_hook_return_t
parsec_qpu_submit_dtd_on(parsec_execution_stream_t *es, parsec_task_t *task, int qpu,
                         int circuit_index, int params_index, int result_index,
                         int shots, uint64_t key)
{
    parsec_data_copy_t *copies[3] = { NULL, NULL, NULL };
    int indices[3] = { circuit_index, params_index, result_index };

    for( int i = 0; i < 3; i++ ) {
        if( indices[i] < 0 ) continue;
        if( indices[i] >= task->task_class->nb_flows ) {
            parsec_warning("QPU: task of class %s has no data argument %d", task->task_class->name, indices[i]);
            return PARSEC_HOOK_RETURN_ERROR;
        }
        /* As parsec_dtd_unpack_args() does: data_out is set only when a
         * device elected a copy of its own, otherwise the copy to work on
         * is data_in. */
        copies[i] = task->data[indices[i]].data_out;
        if( NULL == copies[i] ) copies[i] = task->data[indices[i]].data_in;
    }
    return parsec_qpu_submit_on(es, task, qpu, copies[0], copies[1], copies[2], shots, key);
}

parsec_hook_return_t
parsec_qpu_submit_dtd(parsec_execution_stream_t *es, parsec_task_t *task,
                      int circuit_index, int params_index, int result_index,
                      int shots, uint64_t key)
{
    return parsec_qpu_submit_dtd_on(es, task, PARSEC_QPU_ANY, circuit_index, params_index, result_index, shots, key);
}
