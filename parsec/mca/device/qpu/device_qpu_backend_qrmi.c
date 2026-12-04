/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

#if !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include "parsec/parsec_config.h"
#include "parsec/mca/device/qpu/device_qpu_qiskit.h"

#if defined(PARSEC_HAVE_QPU_QRMI)

#include "parsec/constants.h"
#include "parsec/utils/debug.h"

#include <qrmi.h>

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/**
 * The qrmi backend: jobs sent through QRMI (the Quantum Resource Management
 * Interface) to IBM's Sampler primitive, one QPU per QRMI resource. And
 * qrmi_test, the same backend on calls a test program gives it in place of
 * QRMI's.
 *
 * A job. The requests of a job that share a circuit become one pub of the
 * Sampler, with one set of parameter values per request, and the others a
 * pub each (a circuit left with no parameter by the transpiler cannot share
 * a pub: its pub has no values to tell the requests apart). The pubs go in
 * one Sampler task, whose result is split back in the order of the
 * requests. device_qpu_qiskit.c compiles the circuits, writes the input
 * and reads the result.
 *
 * Compiling. A circuit is compiled when a job first carries it, on the
 * progress thread, and kept by its digest (parsec_qpu_circuit_digest()) for
 * the life of the backend; held() names the circuits kept, and the first
 * instance of a circuit in the job that compiled it says it was first. The
 * target is read once, when the backend is opened: from QRMI, or from a file
 * (target=), which a test gives qrmi_test, and which spares the qrmi backend
 * the question (its jobs still go to the provider).
 *
 * Tags. QRMI gives an IBM task no tag, and nothing finds a task again by
 * one, so submit() cannot be idempotent on its tag. It answers
 * PARSEC_ERR_OUT_OF_RESOURCE only when no task can have been created: QRMI
 * refused the credentials (the provider is out of reach until it takes them
 * again), or memory ran short before any call; abandon() has nothing to
 * cancel then. Any other start that fails is final for its job, whose tasks
 * the runtime retries as new jobs. When QRMI cannot say whether the task was
 * created, one may run, and be paid for, that nobody reads; that is said
 * once as a warning and counted (start_unknown).
 *
 * Waiting. QRMI says nothing by itself: wait() asks the state of each task
 * in flight, at first after `poll` milliseconds and then twice as late each
 * time, up to `poll_max`. A completed task's result is fetched at once,
 * and the job is reported done only when it is in hand; a task whose state
 * or result cannot be read for device_qpu_unavailable_timeout is reported
 * as failed, and is stopped at the provider. Only QRMI's word that it does
 * not know the task (any more) makes a job lost at once: a question refused
 * for another reason (credentials that expired, a request the service did
 * not take) says nothing of the task, and counts as no answer. wakeup()
 * writes a byte to a pipe that wait() sleeps on.
 *
 * Threads. As for every backend, the progress thread makes all the calls.
 * A QRMI call holds it as long as the service takes to answer. QRMI's HTTP
 * client for this resource type sets no time limit of its own (reqwest's
 * defaults: no time limit on a request, none on a connection; TCP ends one
 * whose peer stops answering at all), so device_qpu_job_timeout does not
 * bound a call, and the end of the context waits for it.
 *
 * What it keeps to itself. The backend reads no credential: QRMI reads its
 * own settings from the environment of the process. QRMI's error messages
 * are never logged, since nothing says what they may hold; the kind of an
 * error is.
 */

#define QRMI_NO_EVENT    (-1)
#define QRMI_CACHE_MAX   1024

/* ------------------------------------------------------------------------
 * The calls on QRMI itself
 * --------------------------------------------------------------------- */

/* QRMI keeps the message of the last error of a thread; it is dropped
 * unread. */
static void qrmi_forget_error(void)
{
    char *message = qrmi_get_last_error();
    if( NULL != message ) qrmi_string_free(message);
}

static int qrmi_code(QrmiReturnCode rc)
{
    if( QRMI_RETURN_CODE_SUCCESS == rc ) return PARSEC_QPU_QRMI_OK;
    qrmi_forget_error();
    if( QRMI_RETURN_CODE_ERROR == rc ) return PARSEC_QPU_QRMI_UNKNOWN;
    if( QRMI_RETURN_CODE_TASK_NOT_READY_ERROR == rc ) return PARSEC_QPU_QRMI_NOT_READY;
    if( QRMI_RETURN_CODE_TASK_NOT_FOUND_ERROR == rc ) return PARSEC_QPU_QRMI_GONE;
    if( QRMI_RETURN_CODE_AUTHENTICATION_FAILED_ERROR == rc ) return PARSEC_QPU_QRMI_DENIED;
    /* For a start, no task was created (QRMI's header: only ERROR leaves it
     * unknown); for a question about a task, the task may be there all the
     * same. */
    return PARSEC_QPU_QRMI_REFUSED;
}

static void *qrmi_real_open(const char *resource, const char *type, char *why, size_t room)
{
    QrmiResourceType t;
    QrmiQuantumResource *handle;

    if( QRMI_RETURN_CODE_SUCCESS != qrmi_config_resource_type_from_str(type, &t) ) {
        qrmi_forget_error();
        snprintf(why, room, "QRMI knows no resource type '%s'", type);
        return NULL;
    }
    if( NULL == (handle = qrmi_resource_new(resource, t)) ) {
        const QrmiReturnCode kind = qrmi_get_last_error_kind();
        qrmi_forget_error();
        snprintf(why, room, "QRMI could not open the resource '%s' of type %s (error kind %d); it reads its "
                 "settings from the environment, as its documentation says", resource, type, (int)kind);
    }
    return handle;
}

static void qrmi_real_close(void *handle)
{
    (void)qrmi_resource_free((QrmiQuantumResource*)handle);
}

static int qrmi_real_target(void *handle, char **text)
{
    *text = NULL;
    return qrmi_code(qrmi_resource_target((QrmiQuantumResource*)handle, text));
}

static int qrmi_real_start(void *handle, const char *input, char **task_id)
{
    QrmiPayload payload;

    memset(&payload, 0, sizeof(payload));
    payload.tag = QRMI_PAYLOAD_QISKIT_PRIMITIVE;
    payload.QISKIT_PRIMITIVE.input = (char*)(uintptr_t)input;
    payload.QISKIT_PRIMITIVE.program_id = (char*)(uintptr_t)"sampler";
    *task_id = NULL;
    return qrmi_code(qrmi_resource_task_start((QrmiQuantumResource*)handle, &payload, task_id));
}

static int qrmi_real_status(void *handle, const char *task_id, int *state)
{
    QrmiTaskStatus status;
    const int rc = qrmi_code(qrmi_resource_task_status((QrmiQuantumResource*)handle, task_id, &status));

    if( PARSEC_QPU_QRMI_OK != rc ) return rc;
    switch( status ) {
    case QRMI_TASK_STATUS_QUEUED:    *state = PARSEC_QPU_QRMI_QUEUED;    break;
    case QRMI_TASK_STATUS_RUNNING:   *state = PARSEC_QPU_QRMI_RUNNING;   break;
    case QRMI_TASK_STATUS_COMPLETED: *state = PARSEC_QPU_QRMI_COMPLETED; break;
    case QRMI_TASK_STATUS_CANCELLED: *state = PARSEC_QPU_QRMI_CANCELLED; break;
    default:                         *state = PARSEC_QPU_QRMI_FAILED;    break;
    }
    return PARSEC_QPU_QRMI_OK;
}

static int qrmi_real_result(void *handle, const char *task_id, char **text)
{
    *text = NULL;
    return qrmi_code(qrmi_resource_task_result((QrmiQuantumResource*)handle, task_id, text));
}

static int qrmi_real_stop(void *handle, const char *task_id)
{
    return qrmi_code(qrmi_resource_task_stop((QrmiQuantumResource*)handle, task_id));
}

static void qrmi_real_release(char *text)
{
    if( NULL != text ) (void)qrmi_string_free(text);
}

static const parsec_qpu_qrmi_calls_t qrmi_real_calls = {
    .open    = qrmi_real_open,
    .close   = qrmi_real_close,
    .target  = qrmi_real_target,
    .start   = qrmi_real_start,
    .status  = qrmi_real_status,
    .result  = qrmi_real_result,
    .stop    = qrmi_real_stop,
    .release = qrmi_real_release
};

/* The calls of qrmi_test: a test's, never QRMI's. */
static const parsec_qpu_qrmi_calls_t *qrmi_test_calls = NULL;

void parsec_qpu_qrmi_test_calls(const parsec_qpu_qrmi_calls_t *calls)
{
    qrmi_test_calls = calls;
}

/* ------------------------------------------------------------------------
 * The backend
 * --------------------------------------------------------------------- */

static parsec_qpu_qrmi_stats_t qrmi_stats_all;
#define QRMI_COUNT(FIELD, N)  ((void)__atomic_fetch_add(&qrmi_stats_all.FIELD, (uint64_t)(N), __ATOMIC_RELAXED))

void parsec_qpu_qrmi_stats(parsec_qpu_qrmi_stats_t *stats)
{
    uint64_t *to = (uint64_t*)stats;
    const uint64_t *from = (const uint64_t*)&qrmi_stats_all;
    for( size_t i = 0; i < sizeof(*stats) / sizeof(uint64_t); i++ ) to[i] = __atomic_load_n(&from[i], __ATOMIC_RELAXED);
}

typedef struct qrmi_circuit_s {
    uint64_t                 digest, check;
    uint64_t                 used;          /* the submission that last used it */
    parsec_qpu_qk_compiled_t compiled;
} qrmi_circuit_t;

typedef struct qrmi_entry_s {
    uint32_t set;                /* its counts among those of the result, pub after pub */
    uint32_t shots, max_entries, nb_qubits;
    int      first;              /* the job compiled its circuit, and this is its first instance */
} qrmi_entry_t;

typedef struct qrmi_job_s {
    struct qrmi_job_s     *next;
    parsec_qpu_job_id_t    id;
    char                  *task;          /* QRMI's name for it */
    char                  *result;        /* the result, once in hand */
    int                    completed;     /* QRMI said so; the result is still to be fetched */
    int                    reported;      /* reported done; results not taken yet */
    int                    pending;       /* a final state not reported yet, or QRMI_NO_EVENT */
    int64_t                t_start, t_end, t_poll, poll_ns, t_errors;
    uint32_t               nb, nb_pubs, nb_sets;
    parsec_qpu_qk_expect_t *expect;
    qrmi_entry_t           entries[];
} qrmi_job_t;

typedef struct qrmi_backend_s {
    parsec_qpu_backend_t           super;
    const parsec_qpu_qrmi_calls_t *calls;
    void                          *handle;
    int                            number;
    int                            wake[2];
    parsec_qpu_qk_target_t        *target;
    parsec_qpu_qk_target_info_t    info;
    parsec_qpu_caps_t              caps;
    int                            optimization;
    int64_t                        seed;
    int64_t                        poll_min_ns, poll_max_ns, unavailable_ns;
    qrmi_circuit_t                *circuits;
    uint32_t                       nb_circuits;
    uint64_t                       submissions;
    uint64_t                       epoch;
    uint64_t                       compile_ns, compiles;
    qrmi_job_t                    *jobs;
    parsec_qpu_job_id_t            next_id;
    parsec_qpu_text_t              input;
    int                            warned_unknown;
} qrmi_backend_t;

static int qrmi_close(parsec_qpu_backend_t *backend);

static char *qrmi_read_file(const char *path, size_t *length)
{
    FILE *f = fopen(path, "rb");
    char *text = NULL;
    long n;

    if( NULL == f ) return NULL;
    if( (0 == fseek(f, 0, SEEK_END)) && ((n = ftell(f)) >= 0) && (0 == fseek(f, 0, SEEK_SET)) &&
        (NULL != (text = (char*)malloc((size_t)n + 1))) ) {
        if( fread(text, 1, (size_t)n, f) != (size_t)n ) {
            free(text);
            text = NULL;
        } else {
            text[n] = '\0';
            *length = (size_t)n;
        }
    }
    fclose(f);
    return text;
}

static int qrmi_open_with(const parsec_qpu_backend_ops_t *ops, const parsec_qpu_qrmi_calls_t *calls,
                          parsec_qpu_backend_t **backend, int device_index)
{
    const char *resource = parsec_qpu_list_option_string(device_index, "resource", NULL);
    const char *type     = parsec_qpu_list_option_string(device_index, "type", "ibm-quantum-compute-service");
    const char *file     = parsec_qpu_list_option_string(device_index, "target", NULL);
    const int max_circuits = parsec_qpu_list_option_int(device_index, "max_circuits", 1);
    const int max_shots    = parsec_qpu_list_option_int(device_index, "max_shots", 0);
    const int poll_ms      = parsec_qpu_list_option_int(device_index, "poll", 500);
    const int poll_max_ms  = parsec_qpu_list_option_int(device_index, "poll_max", 5000);
    const int unavailable_ms = parsec_qpu_list_option_int(device_index, "unavailable_timeout", parsec_qpu_params.unavailable_timeout_ms);
    qrmi_backend_t *be;
    char why[256] = "", *text = NULL;
    size_t length = 0;
    int rc;

    *backend = NULL;
    if( NULL == calls ) {
        parsec_warning("QPU %d: backend %s has no calls to make: only a test program gives it some", device_index, ops->name);
        return PARSEC_ERR_NOT_FOUND;
    }
    if( (NULL == resource) || ('\0' == resource[0]) ) {
        parsec_warning("QPU %d: backend %s needs the QRMI resource it sends jobs to: resource= in device_qpu_devices",
                       device_index, ops->name);
        return PARSEC_ERR_BAD_PARAM;
    }
    if( NULL == (be = (qrmi_backend_t*)calloc(1, sizeof(qrmi_backend_t))) ) return PARSEC_ERR_OUT_OF_RESOURCE;
    be->super.ops     = ops;
    be->calls         = calls;
    be->number        = device_index;
    be->wake[0]       = be->wake[1] = -1;
    be->next_id       = 1;
    be->optimization  = parsec_qpu_list_option_int(device_index, "optimization", 2);
    be->seed          = parsec_qpu_list_option_int(device_index, "seed", 12345);
    be->poll_min_ns   = (int64_t)((poll_ms > 0) ? poll_ms : 500) * 1000000LL;
    be->poll_max_ns   = (int64_t)((poll_max_ms > poll_ms) ? poll_max_ms : poll_ms) * 1000000LL;
    be->unavailable_ns = (int64_t)((unavailable_ms > 0) ? unavailable_ms : 60000) * 1000000LL;
    be->epoch         = parsec_qpu_mix64((uint64_t)parsec_qpu_now_ns() ^ (uint64_t)(uintptr_t)be);
    if( (be->optimization < 0) || (be->optimization > 3) ) {
        parsec_warning("QPU %d: optimization=%d is not a level of Qiskit's transpiler (0 to 3)", device_index, be->optimization);
        free(be);
        return PARSEC_ERR_BAD_PARAM;
    }
    if( 0 != pipe2(be->wake, O_NONBLOCK | O_CLOEXEC) ) {
        free(be);
        return PARSEC_ERR_OUT_OF_RESOURCE;
    }

    if( NULL == (be->handle = calls->open(resource, type, why, sizeof(why))) ) {
        parsec_warning("QPU %d: %s", device_index, why);
        (void)qrmi_close(&be->super);
        return PARSEC_ERR_NOT_FOUND;
    }
    if( (NULL != file) && ('\0' != file[0]) ) {
        if( NULL == (text = qrmi_read_file(file, &length)) ) {
            parsec_warning("QPU %d: the target file %s cannot be read", device_index, file);
            (void)qrmi_close(&be->super);
            return PARSEC_ERR_NOT_FOUND;
        }
        rc = parsec_qpu_qk_target_read(text, length, &be->target, why, sizeof(why));
        free(text);
    } else {
        if( PARSEC_QPU_QRMI_OK != calls->target(be->handle, &text) ) {
            parsec_warning("QPU %d: QRMI did not give the target of %s", device_index, resource);
            (void)qrmi_close(&be->super);
            return PARSEC_ERR_NOT_FOUND;
        }
        if( NULL == text ) {
            parsec_warning("QPU %d: QRMI gave no target for %s", device_index, resource);
            (void)qrmi_close(&be->super);
            return PARSEC_ERR_NOT_FOUND;
        }
        rc = parsec_qpu_qk_target_read(text, strlen(text), &be->target, why, sizeof(why));
        calls->release(text);
    }
    if( PARSEC_SUCCESS != rc ) {
        parsec_warning("QPU %d: the target of %s cannot be used: %s", device_index, resource, why);
        (void)qrmi_close(&be->super);
        return PARSEC_ERR_NOT_SUPPORTED;
    }
    parsec_qpu_qk_target_info(be->target, &be->info);
    be->caps.nb_qubits = be->info.nb_qubits - be->info.nb_faulty;
    if( be->caps.nb_qubits > PARSEC_QPU_MAX_QUBITS ) be->caps.nb_qubits = PARSEC_QPU_MAX_QUBITS;
    be->caps.max_shots = (max_shots > 0) ? (uint32_t)max_shots : be->info.max_shots;
    be->caps.max_jobs = 0;
    /* A job's circuits stay in the cache while it is formed: half of it at most. */
    be->caps.max_circuits_per_job = (max_circuits > 0) ? (uint32_t)max_circuits : 1;
    if( be->caps.max_circuits_per_job > QRMI_CACHE_MAX / 2 ) be->caps.max_circuits_per_job = QRMI_CACHE_MAX / 2;
    be->caps.is_physical = (uint32_t)ops->physical;
    QRMI_COUNT(opens, 1);
    parsec_debug_verbose(3, parsec_qpu_output_stream,
                         "QPU %d: %s on %s, %u qubits (%u not operational), gates %s measure, %u two-qubit entries, "
                         "properties of %s%s", device_index, ops->name, be->info.name, be->info.nb_qubits, be->info.nb_faulty,
                         be->info.gates, be->info.nb_two_qubit, ('\0' != be->info.date[0]) ? be->info.date : "(none)",
                         ((NULL != file) && ('\0' != file[0])) ? ", from a file" : "");
    *backend = &be->super;
    return PARSEC_SUCCESS;
}

static int qrmi_open(parsec_qpu_backend_t **backend, int device_index)
{
    /* The runtime opens no physical backend unless device_qpu_allow_hardware
     * is set; the same here, whoever else opens it. */
    *backend = NULL;
    if( !parsec_qpu_params.allow_hardware ) {
        parsec_warning("QPU %d: the qrmi backend drives a device, and device_qpu_allow_hardware is not set", device_index);
        return PARSEC_ERR_NOT_SUPPORTED;
    }
    return qrmi_open_with(&parsec_qpu_backend_qrmi_ops, &qrmi_real_calls, backend, device_index);
}

static int qrmi_test_open(parsec_qpu_backend_t **backend, int device_index)
{
    return qrmi_open_with(&parsec_qpu_backend_qrmi_test_ops, qrmi_test_calls, backend, device_index);
}

static int qrmi_capabilities(parsec_qpu_backend_t *backend, parsec_qpu_caps_t *caps)
{
    *caps = ((qrmi_backend_t*)backend)->caps;
    return PARSEC_SUCCESS;
}

/* The compiled circuit, from the cache or compiled now (*compiled_now). */
static int qrmi_compiled(qrmi_backend_t *be, const parsec_qpu_circuit_t *circuit, const parsec_qpu_qk_compiled_t **compiled,
                         int *compiled_now)
{
    uint64_t check;
    const uint64_t digest = parsec_qpu_circuit_digest(circuit, &check);
    qrmi_circuit_t *slot = NULL;
    char why[256] = "";
    int rc;

    *compiled_now = 0;
    for( uint32_t i = 0; i < be->nb_circuits; i++ ) {
        if( (be->circuits[i].digest != digest) || (be->circuits[i].check != check) ) continue;
        be->circuits[i].used = be->submissions;
        *compiled = &be->circuits[i].compiled;
        QRMI_COUNT(cache_hits, 1);
        return PARSEC_SUCCESS;
    }
    if( NULL == be->circuits ) {
        if( NULL == (be->circuits = (qrmi_circuit_t*)calloc(QRMI_CACHE_MAX, sizeof(qrmi_circuit_t))) ) return PARSEC_ERR_OUT_OF_RESOURCE;
    }
    if( be->nb_circuits < QRMI_CACHE_MAX ) {
        slot = &be->circuits[be->nb_circuits];
    } else {
        /* Full: the one used least recently goes. No job needs it any more:
         * a job keeps its input and what it expects, not its circuits. */
        slot = &be->circuits[0];
        for( uint32_t i = 1; i < be->nb_circuits; i++ ) {
            if( be->circuits[i].used < slot->used ) slot = &be->circuits[i];
        }
        parsec_qpu_qk_compiled_fini(&slot->compiled);
    }
    rc = parsec_qpu_qk_compile(circuit, be->target, be->optimization, be->seed, NULL, &slot->compiled, why, sizeof(why));
    if( PARSEC_SUCCESS != rc ) {
        QRMI_COUNT(compile_failures, 1);
        parsec_debug_verbose(3, parsec_qpu_output_stream, "QPU %d: a circuit of %u qubits is not compiled for %s: %s",
                             be->number, circuit->nb_qubits, be->info.name, why);
        if( slot != &be->circuits[be->nb_circuits] ) {
            /* The slot that was emptied for it stays empty: move the last one there. */
            *slot = be->circuits[--be->nb_circuits];
        }
        return (PARSEC_ERR_OUT_OF_RESOURCE == rc) ? rc : PARSEC_ERR_NOT_SUPPORTED;
    }
    if( slot == &be->circuits[be->nb_circuits] ) be->nb_circuits++;
    slot->digest = digest;
    slot->check  = check;
    slot->used   = be->submissions;
    be->compiles++;
    be->compile_ns += (uint64_t)slot->compiled.compile_ns;
    QRMI_COUNT(compiles, 1);
    QRMI_COUNT(compile_ns, slot->compiled.compile_ns);
    *compiled = &slot->compiled;
    *compiled_now = 1;
    return PARSEC_SUCCESS;
}

static qrmi_job_t *qrmi_find(qrmi_backend_t *be, parsec_qpu_job_id_t id)
{
    for( qrmi_job_t *job = be->jobs; NULL != job; job = job->next ) {
        if( job->id == id ) return job;
    }
    return NULL;
}

static void qrmi_forget(qrmi_backend_t *be, qrmi_job_t *job)
{
    for( qrmi_job_t **at = &be->jobs; NULL != *at; at = &(*at)->next ) {
        if( *at != job ) continue;
        *at = job->next;
        break;
    }
    if( NULL != job->task ) be->calls->release(job->task);
    if( NULL != job->result ) be->calls->release(job->result);
    free(job->expect);
    free(job);
}

/* Ask QRMI to stop a task that may still run; what it answers changes nothing here. */
static void qrmi_stop(qrmi_backend_t *be, qrmi_job_t *job)
{
    if( (NULL == job->task) || (NULL != job->result) || (QRMI_NO_EVENT != job->pending) || job->reported ) return;
    QRMI_COUNT(stops, 1);
    (void)be->calls->stop(be->handle, job->task);
}

static int qrmi_submit(parsec_qpu_backend_t *backend, const parsec_qpu_request_t *requests, int nb,
                       uint64_t tag, parsec_qpu_job_id_t *id)
{
    qrmi_backend_t *be = (qrmi_backend_t*)backend;
    const parsec_qpu_qk_compiled_t **compiled = NULL;
    parsec_qpu_qk_pub_t *pubs = NULL;
    const double **sets = NULL;
    uint32_t *pub_of = NULL, *set_in = NULL, *first_set = NULL, nb_pubs = 0;
    int *now = NULL, rc = PARSEC_SUCCESS;
    qrmi_job_t *job = NULL;
    char *task = NULL;

    (void)tag;                                      /* QRMI has no use for it: see above */
    if( nb < 1 ) return PARSEC_ERR_BAD_PARAM;
    for( int i = 1; i < nb; i++ ) {
        if( requests[i].shots != requests[0].shots ) return PARSEC_ERR_BAD_PARAM;
    }
    be->submissions++;
    compiled  = (const parsec_qpu_qk_compiled_t**)calloc((size_t)nb, sizeof(*compiled));
    pubs      = (parsec_qpu_qk_pub_t*)calloc((size_t)nb, sizeof(*pubs));
    sets      = (const double**)calloc((size_t)nb, sizeof(*sets));
    pub_of    = (uint32_t*)calloc((size_t)nb, sizeof(uint32_t));
    set_in    = (uint32_t*)calloc((size_t)nb, sizeof(uint32_t));
    first_set = (uint32_t*)calloc((size_t)nb + 1, sizeof(uint32_t));
    now       = (int*)calloc((size_t)nb, sizeof(int));
    job       = (qrmi_job_t*)calloc(1, sizeof(qrmi_job_t) + (size_t)nb * sizeof(qrmi_entry_t));
    if( (NULL == compiled) || (NULL == pubs) || (NULL == sets) || (NULL == pub_of) || (NULL == set_in) ||
        (NULL == first_set) || (NULL == now) || (NULL == job) ) {
        rc = PARSEC_ERR_OUT_OF_RESOURCE;
        goto done;
    }

    /* The circuits, compiled; then the pubs: the requests of one circuit
     * that has inputs share one, in the order they come. */
    for( int i = 0; i < nb; i++ ) {
        uint32_t p = nb_pubs;
        if( PARSEC_SUCCESS != (rc = qrmi_compiled(be, requests[i].circuit, &compiled[i], &now[i])) ) goto done;
        if( compiled[i]->nb_inputs > 0 ) {
            for( p = 0; (p < nb_pubs) && (pubs[p].compiled != compiled[i]); p++ ) ;
        }
        if( p == nb_pubs ) {
            pubs[nb_pubs].compiled = compiled[i];
            nb_pubs++;
        }
        pub_of[i] = p;
        set_in[i] = pubs[p].nb_sets++;
    }
    for( uint32_t p = 0; p < nb_pubs; p++ ) first_set[p + 1] = first_set[p] + pubs[p].nb_sets;
    for( int i = 0; i < nb; i++ ) sets[first_set[pub_of[i]] + set_in[i]] = requests[i].params;
    for( uint32_t p = 0; p < nb_pubs; p++ ) pubs[p].values = &sets[first_set[p]];

    if( NULL == (job->expect = (parsec_qpu_qk_expect_t*)calloc(nb_pubs, sizeof(parsec_qpu_qk_expect_t))) ) {
        rc = PARSEC_ERR_OUT_OF_RESOURCE;
        goto done;
    }
    for( uint32_t p = 0; p < nb_pubs; p++ ) {
        job->expect[p].nb_sets   = pubs[p].nb_sets;
        job->expect[p].shots     = requests[0].shots;
        job->expect[p].nb_qubits = pubs[p].compiled->nb_qubits;
        job->expect[p].measured  = pubs[p].compiled->measured;
    }
    for( int i = 0; i < nb; i++ ) {
        job->entries[i].set         = first_set[pub_of[i]] + set_in[i];
        job->entries[i].shots       = requests[i].shots;
        job->entries[i].max_entries = requests[i].max_entries;
        job->entries[i].nb_qubits   = requests[i].circuit->nb_qubits;
        job->entries[i].first       = now[i] && (0 == set_in[i]);
    }

    parsec_qpu_text_reset(&be->input);
    rc = parsec_qpu_qk_sampler_input(&be->input, pubs, (int)nb_pubs, requests[0].shots);
    if( PARSEC_SUCCESS != rc ) {
        /* A value that is not finite: no such number in JSON. */
        rc = (PARSEC_ERR_OUT_OF_RESOURCE == rc) ? rc : PARSEC_ERR_NOT_SUPPORTED;
        goto done;
    }

    switch( be->calls->start(be->handle, be->input.text, &task) ) {
    case PARSEC_QPU_QRMI_OK:
        break;
    case PARSEC_QPU_QRMI_UNKNOWN:
        QRMI_COUNT(start_unknown, 1);
        if( !be->warned_unknown ) {
            parsec_warning("QPU %d: QRMI could not say whether the provider took a job of %d circuit(s): one may run, and be "
                           "paid for, that nobody reads; its tasks are retried as new jobs (said once; device_qpu_verbose "
                           "3 says each)", be->number, nb);
            be->warned_unknown = 1;
        } else {
            parsec_debug_verbose(3, parsec_qpu_output_stream, "QPU %d: QRMI could not say whether the provider took a job "
                                 "of %d circuit(s)", be->number, nb);
        }
        rc = PARSEC_ERR_NOT_SUPPORTED;
        goto done;
    case PARSEC_QPU_QRMI_DENIED:
        /* No task was created, and none will be while the credentials are
         * refused: the provider is out of reach, not this job wrong. The
         * runtime asks again later with the same job, and gives the QPU up
         * after device_qpu_unavailable_timeout. */
        QRMI_COUNT(start_denied, 1);
        parsec_debug_verbose(3, parsec_qpu_output_stream, "QPU %d: QRMI's credentials were refused; a job of %d "
                             "circuit(s) waits", be->number, nb);
        rc = PARSEC_ERR_OUT_OF_RESOURCE;
        goto done;
    default:
        QRMI_COUNT(start_refused, 1);
        parsec_debug_verbose(3, parsec_qpu_output_stream, "QPU %d: QRMI refused a job of %d circuit(s)", be->number, nb);
        rc = PARSEC_ERR_NOT_SUPPORTED;
        goto done;
    }
    if( NULL == task ) {
        /* Started, and no name to find it by. */
        QRMI_COUNT(start_unknown, 1);
        rc = PARSEC_ERR_NOT_SUPPORTED;
        goto done;
    }

    job->id      = be->next_id++;
    job->task    = task;
    job->pending = QRMI_NO_EVENT;
    job->nb      = (uint32_t)nb;
    job->nb_pubs = nb_pubs;
    job->nb_sets = first_set[nb_pubs];
    job->poll_ns = be->poll_min_ns;
    job->t_poll  = parsec_qpu_now_ns() + job->poll_ns;
    job->next    = be->jobs;
    be->jobs     = job;
    job          = NULL;
    *id          = be->jobs->id;
    QRMI_COUNT(starts, 1);
    QRMI_COUNT(circuits, nb);
    QRMI_COUNT(pubs, nb_pubs);

  done:
    if( NULL != job ) {
        free(job->expect);
        free(job);
    }
    free(compiled);
    free(pubs);
    free(sets);
    free(pub_of);
    free(set_in);
    free(first_set);
    free(now);
    return rc;
}

/* Tell the caller the ends it has not heard. A job that failed or was
 * cancelled is forgotten then; one that is done waits for results(). */
static int qrmi_report(qrmi_backend_t *be, parsec_qpu_event_t *events, int max_events)
{
    int n = 0;

    for( qrmi_job_t *job = be->jobs, *next; (NULL != job) && (n < max_events); job = next ) {
        next = job->next;
        if( QRMI_NO_EVENT == job->pending ) continue;
        events[n].id    = job->id;
        events[n].state = job->pending;
        n++;
        if( PARSEC_QPU_JOB_DONE == job->pending ) {
            job->pending  = QRMI_NO_EVENT;
            job->reported = 1;
        } else {
            qrmi_forget(be, job);
        }
    }
    return n;
}

/* A call about a job got no answer: try again later, or give up on it. */
static void qrmi_no_answer(qrmi_backend_t *be, qrmi_job_t *job, int64_t now)
{
    QRMI_COUNT(status_errors, 1);
    if( 0 == job->t_errors ) job->t_errors = now;
    if( now - job->t_errors > be->unavailable_ns ) {
        QRMI_COUNT(lost, 1);
        parsec_debug_verbose(3, parsec_qpu_output_stream, "QPU %d: the state of a task could not be read for %lld ms: "
                             "its job failed", be->number, (long long)((now - job->t_errors) / 1000000));
        QRMI_COUNT(stops, 1);
        (void)be->calls->stop(be->handle, job->task);
        job->pending = PARSEC_QPU_JOB_FAILED;
    }
}

/* Ask about the jobs whose time has come. Returns when to ask next. */
static int64_t qrmi_poll(qrmi_backend_t *be)
{
    int64_t next = INT64_MAX;

    for( qrmi_job_t *job = be->jobs; NULL != job; job = job->next ) {
        int64_t now = parsec_qpu_now_ns();
        int state = PARSEC_QPU_QRMI_QUEUED, rc;

        if( job->reported || (QRMI_NO_EVENT != job->pending) ) continue;
        if( job->t_poll > now ) {
            if( job->t_poll < next ) next = job->t_poll;
            continue;
        }
        if( !job->completed ) {
            QRMI_COUNT(status_calls, 1);
            rc = be->calls->status(be->handle, job->task, &state);
            now = parsec_qpu_now_ns();
            if( PARSEC_QPU_QRMI_GONE == rc ) {
                /* QRMI does not know the task (any more). */
                QRMI_COUNT(lost, 1);
                job->pending = PARSEC_QPU_JOB_FAILED;
                continue;
            }
            if( PARSEC_QPU_QRMI_OK != rc ) {
                qrmi_no_answer(be, job, now);
            } else {
                job->t_errors = 0;
                if( (PARSEC_QPU_QRMI_RUNNING == state) && (0 == job->t_start) ) job->t_start = now;
                if( PARSEC_QPU_QRMI_COMPLETED == state ) {
                    job->completed = 1;
                    job->t_end = now;
                    if( 0 == job->t_start ) job->t_start = now;
                } else if( PARSEC_QPU_QRMI_FAILED == state ) {
                    job->pending = PARSEC_QPU_JOB_FAILED;
                } else if( PARSEC_QPU_QRMI_CANCELLED == state ) {
                    job->pending = PARSEC_QPU_JOB_CANCELLED;
                }
            }
        }
        if( job->completed && (QRMI_NO_EVENT == job->pending) ) {
            /* Done: the job is reported only once its result is in hand. */
            rc = be->calls->result(be->handle, job->task, &job->result);
            now = parsec_qpu_now_ns();
            if( (PARSEC_QPU_QRMI_OK == rc) && (NULL != job->result) ) {
                job->pending = PARSEC_QPU_JOB_DONE;
                continue;
            }
            if( NULL != job->result ) {
                be->calls->release(job->result);
                job->result = NULL;
            }
            if( PARSEC_QPU_QRMI_GONE == rc ) {
                QRMI_COUNT(lost, 1);
                job->pending = PARSEC_QPU_JOB_FAILED;
                continue;
            }
            qrmi_no_answer(be, job, now);
        }
        if( QRMI_NO_EVENT != job->pending ) continue;
        job->t_poll  = now + job->poll_ns;
        job->poll_ns = (2 * job->poll_ns < be->poll_max_ns) ? 2 * job->poll_ns : be->poll_max_ns;
        if( job->t_poll < next ) next = job->t_poll;
    }
    return next;
}

static int qrmi_drain(qrmi_backend_t *be)
{
    char bytes[64];
    int woken = 0;
    while( read(be->wake[0], bytes, sizeof(bytes)) > 0 ) woken = 1;
    return woken;
}

static int qrmi_wait(parsec_qpu_backend_t *backend, int64_t timeout_ns, parsec_qpu_event_t *events, int max_events)
{
    qrmi_backend_t *be = (qrmi_backend_t*)backend;
    const int64_t deadline = (timeout_ns < 0) ? INT64_MAX : parsec_qpu_now_ns() + timeout_ns;
    int woken, n;

    if( (n = qrmi_report(be, events, max_events)) > 0 ) return n;
    woken = qrmi_drain(be);
    for( ;; ) {
        struct pollfd pfd = { .fd = be->wake[0], .events = POLLIN };
        const int64_t next = qrmi_poll(be);
        const int64_t now = parsec_qpu_now_ns();
        int64_t until, ms;

        if( (n = qrmi_report(be, events, max_events)) > 0 ) return n;
        if( woken || (now >= deadline) ) return 0;
        until = (next < deadline) ? next : deadline;
        ms = (until <= now) ? 0 : (until - now + 999999) / 1000000;
        if( ms > 60000 ) ms = 60000;
        (void)poll(&pfd, 1, (int)ms);
        woken = qrmi_drain(be);
    }
}

static int qrmi_wakeup(parsec_qpu_backend_t *backend)
{
    qrmi_backend_t *be = (qrmi_backend_t*)backend;
    const char byte = 'w';
    /* A full pipe is a pipe that will wake the thread all the same. */
    if( write(be->wake[1], &byte, 1) < 0 ) { /* nothing to do about it */ }
    return PARSEC_SUCCESS;
}

static int qrmi_cmp_bits(const void *a, const void *b)
{
    const uint64_t x = *(const uint64_t*)a, y = *(const uint64_t*)b;
    return (x > y) - (x < y);
}

/* (bitstring, count) pairs: most frequent first, then by bitstring. */
static int qrmi_cmp_count(const void *a, const void *b)
{
    const uint64_t *x = (const uint64_t*)a, *y = (const uint64_t*)b;
    if( x[1] != y[1] ) return (x[1] < y[1]) - (x[1] > y[1]);
    return (x[0] > y[0]) - (x[0] < y[0]);
}

static void qrmi_fill(const qrmi_backend_t *be, const qrmi_job_t *job, const qrmi_entry_t *asked,
                      parsec_qpu_qk_counts_t *counts, parsec_qpu_result_t *result)
{
    uint32_t kept = counts->nb;

    result->status    = PARSEC_QPU_STATUS_OK;
    result->flags     = (uint8_t)((be->caps.is_physical ? 0 : PARSEC_QPU_RESULT_MOCK) | PARSEC_QPU_RESULT_FIRST_SAID |
                                  (asked->first ? PARSEC_QPU_RESULT_FIRST : 0));
    result->nb_qubits = (uint16_t)asked->nb_qubits;
    result->t_start   = job->t_start;
    result->t_end     = job->t_end;
    if( counts->nb > asked->max_entries ) {
        /* More outcomes than the buffer holds: the most frequent ones. */
        result->flags |= PARSEC_QPU_RESULT_TRUNCATED;
        kept = asked->max_entries;
        qsort(counts->pairs, counts->nb, 2 * sizeof(uint64_t), qrmi_cmp_count);
        qsort(counts->pairs, kept, 2 * sizeof(uint64_t), qrmi_cmp_bits);
    }
    result->nb_entries     = kept;
    result->shots_returned = 0;
    for( uint32_t i = 0; i < kept; i++ ) {
        parsec_qpu_result_set_entry(result, i, counts->pairs[2 * i], (uint32_t)counts->pairs[2 * i + 1]);
        result->shots_returned += (uint32_t)counts->pairs[2 * i + 1];
    }
}

static int qrmi_results(parsec_qpu_backend_t *backend, parsec_qpu_job_id_t id, parsec_qpu_result_t **results, int nb)
{
    qrmi_backend_t *be = (qrmi_backend_t*)backend;
    qrmi_job_t *job = qrmi_find(be, id);
    parsec_qpu_qk_counts_t *counts;
    char why[256] = "";
    int rc;

    if( (NULL == job) || !job->reported ) return PARSEC_ERR_NOT_FOUND;
    if( (uint32_t)nb != job->nb ) {
        qrmi_forget(be, job);
        return PARSEC_ERR_BAD_PARAM;
    }
    if( NULL == (counts = (parsec_qpu_qk_counts_t*)calloc(job->nb_sets, sizeof(parsec_qpu_qk_counts_t))) ) {
        qrmi_forget(be, job);
        return PARSEC_ERR_OUT_OF_RESOURCE;
    }
    rc = parsec_qpu_qk_decode(job->result, strlen(job->result), job->expect, job->nb_pubs, counts, why, sizeof(why));
    if( PARSEC_SUCCESS == rc ) {
        for( int i = 0; i < nb; i++ ) qrmi_fill(be, job, &job->entries[i], &counts[job->entries[i].set], results[i]);
        parsec_qpu_qk_counts_fini(counts, job->nb_sets);
        QRMI_COUNT(results, nb);
    } else {
        QRMI_COUNT(bad_results, 1);
        parsec_debug_verbose(3, parsec_qpu_output_stream, "QPU %d: the result of a job of %d circuit(s) cannot be read: %s",
                             be->number, nb, why);
        rc = PARSEC_ERROR;
    }
    free(counts);
    qrmi_forget(be, job);
    return rc;
}

static int qrmi_cancel(parsec_qpu_backend_t *backend, parsec_qpu_job_id_t id)
{
    qrmi_backend_t *be = (qrmi_backend_t*)backend;
    qrmi_job_t *job = qrmi_find(be, id);

    if( NULL == job ) return PARSEC_ERR_NOT_FOUND;
    qrmi_stop(be, job);
    qrmi_forget(be, job);
    return PARSEC_SUCCESS;
}

/* The circuits kept compiled, the most recently used first. */
static int qrmi_held(parsec_qpu_backend_t *backend, uint64_t *ids, int max, uint64_t *epoch, int64_t *first_ns)
{
    qrmi_backend_t *be = (qrmi_backend_t*)backend;
    uint64_t *order;
    int n = 0;

    *epoch = be->epoch;                             /* what is kept is never lost while the backend is open */
    if( (NULL == ids) || (max <= 0) ) return 0;
    *first_ns = (be->compiles > 0) ? (int64_t)(be->compile_ns / be->compiles) : -1;
    if( 0 == be->nb_circuits ) return 0;
    if( NULL == (order = (uint64_t*)malloc((size_t)be->nb_circuits * 2 * sizeof(uint64_t))) ) return PARSEC_ERR_OUT_OF_RESOURCE;
    for( uint32_t i = 0; i < be->nb_circuits; i++ ) {
        order[2 * i]     = be->circuits[i].digest;
        order[2 * i + 1] = be->circuits[i].used;
    }
    qsort(order, be->nb_circuits, 2 * sizeof(uint64_t), qrmi_cmp_count);    /* by use, the most recent first */
    for( uint32_t i = 0; (i < be->nb_circuits) && (n < max); i++ ) ids[n++] = order[2 * i];
    free(order);
    return n;
}

/* A submission answered PARSEC_ERR_OUT_OF_RESOURCE created no task (see
 * the top of this file): nothing to cancel, and nothing of it is kept. */
static int qrmi_abandon(parsec_qpu_backend_t *backend, uint64_t tag)
{
    (void)backend; (void)tag;
    return PARSEC_SUCCESS;
}

static int qrmi_close(parsec_qpu_backend_t *backend)
{
    qrmi_backend_t *be = (qrmi_backend_t*)backend;

    /* Nothing runs on for nobody. */
    while( NULL != be->jobs ) {
        qrmi_stop(be, be->jobs);
        qrmi_forget(be, be->jobs);
    }
    if( NULL != be->handle ) be->calls->close(be->handle);
    if( NULL != be->target ) parsec_qpu_qk_target_free(be->target);
    for( uint32_t i = 0; i < be->nb_circuits; i++ ) parsec_qpu_qk_compiled_fini(&be->circuits[i].compiled);
    free(be->circuits);
    parsec_qpu_text_fini(&be->input);
    if( be->wake[0] >= 0 ) close(be->wake[0]);
    if( be->wake[1] >= 0 ) close(be->wake[1]);
    free(be);
    return PARSEC_SUCCESS;
}

const parsec_qpu_backend_ops_t parsec_qpu_backend_qrmi_ops = {
    .name         = "qrmi",
    /* It sends jobs to a provider's device: never opened unless
     * device_qpu_allow_hardware is set. */
    .physical     = 1,
    .open         = qrmi_open,
    .capabilities = qrmi_capabilities,
    .submit       = qrmi_submit,
    .wait         = qrmi_wait,
    .wakeup       = qrmi_wakeup,
    .results      = qrmi_results,
    .cancel       = qrmi_cancel,
    .abandon      = qrmi_abandon,
    .close        = qrmi_close,
    .held         = qrmi_held
};

const parsec_qpu_backend_ops_t parsec_qpu_backend_qrmi_test_ops = {
    .name         = "qrmi_test",
    /* The same backend on a test's calls, which reach nothing. */
    .physical     = 0,
    .open         = qrmi_test_open,
    .capabilities = qrmi_capabilities,
    .submit       = qrmi_submit,
    .wait         = qrmi_wait,
    .wakeup       = qrmi_wakeup,
    .results      = qrmi_results,
    .cancel       = qrmi_cancel,
    .abandon      = qrmi_abandon,
    .close        = qrmi_close,
    .held         = qrmi_held
};

#else

/* ISO C wants something in a translation unit. */
typedef int parsec_qpu_backend_qrmi_is_not_built_t;

#endif  /* defined(PARSEC_HAVE_QPU_QRMI) */
