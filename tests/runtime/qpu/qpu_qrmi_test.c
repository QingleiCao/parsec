/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

/**
 * The qrmi backend in the runtime, on the calls of this test in place of
 * QRMI's: device_qpu_devices names qrmi_test, which makes no call but those
 * given to it with parsec_qpu_qrmi_test_calls(), and says it drives no
 * device. Nothing here reaches QRMI or a provider.
 *
 * The calls are a fake service. It takes the input of a Sampler task only as
 * the service would need it: the fields of the input, each pub of three
 * elements, an OpenQASM 3 text with its inputs declared, the register c,
 * a barrier and then nothing but measures, and as many values per set as the
 * text declares inputs. It answers each set with outcomes of its own making:
 * the value of input p0 times 1000, on the bits measured, in the even shots,
 * and the same with its lowest measured bit flipped in the odd shots; written
 * as qiskit-ibm-runtime's RuntimeEncoder writes a result (qpu_qrmi_fake.c).
 * A task is running at its first question, completed at its second.
 *
 * Task t has a circuit of 6 + t % 3 qubits (three circuits in all) and the
 * value (t + 1) / 1000 for both of its parameters, so its result says
 * whether it got the outcomes of its own values: a job whose sets or pubs
 * were put back in the wrong order gives a task the outcomes of another.
 *
 * Options, before "--":
 *   -n NT       tasks (default 24)
 *   -s SHOTS    shots per task (default 64)
 *   -T FILE     the target the service gives when asked for it, for a list
 *               entry without target=
 *   -F KIND:N   the service misbehaves N times in this way (several -F):
 *                 refuse        a start is refused: no task is created
 *                 unknown       a start fails without saying: a task is
 *                               created that nobody will read
 *                 start_denied  a start's credentials are refused: no task
 *                               is created, and the job is asked again
 *                 fail, cancel  a task ends failed, or cancelled at the provider
 *                 lost          the service no longer knows a task
 *                 mute          the service never says the state of a task
 *                 hang          a task never completes
 *                 flaky         a task never completes, and every 20th
 *                               question about its state gets no answer:
 *                               spaced so, the errors never add up to
 *                               device_qpu_unavailable_timeout (300 ms
 *                               with poll_max=20) and it ends as hung
 *                 denied        the first 3 questions about a task's state
 *                               are refused for their credentials: the
 *                               task runs on, and is not lost
 *                 status_error  a question about a state gets no answer, once
 *                               (never twice about one task)
 *                 result_error  a result is asked for and not given, once
 *                 corrupt       a result cannot be read
 *                 stall_start, stall_status, stall_result, stall_stop,
 *                 stall_close, stall_target
 *                               such a call (of the resource --aim names)
 *                               returns only after --stall-ms; a start
 *                               that stalls takes the faults of a start
 *                               after, start_denied among them
 *   -B          the run batches: some job carries several tasks, some pub
 *               several sets and some task several pubs
 *   -Z          the odd tasks have one circuit of 6 qubits with fixed angles,
 *               which keeps no parameter: its requests cannot share a pub,
 *               and the service answers them as if p0 were 0. With -B, some
 *               job must carry two of them
 *   -W          the service gives each set 60 outcomes, x ^ j for j < 60, j
 *               given 60 - j times (so -s 1830): more than a task's block
 *               holds, which keeps the most frequent, ordered by bitstring
 *   -v          verbose
 *
 * The deadline of the calls (device_qpu_qrmi_call_timeout, call_timeout=):
 *   --call-timeout MS  the deadline the list sets, for the checks (default
 *                      20000, the parameter's)
 *   --stall-ms MS      how long a stalled call takes (default 3000); 0: it
 *                      returns only once the runtime is gone, when the test
 *                      lets it go
 *   --aim NAME         the stalls hit only the resource of this name
 *   --slow-ms MS       every call takes that long
 *   --slow-start-ms MS every start of the resource --aim names takes that
 *                      long, as well
 *   --deny-ms MS       the starts of the resource --aim names are refused for
 *                      their credentials until that long after its first
 *                      start, without delay
 *   --jitter PCT       ... give or take that many percent, drawn per call
 *   --usable N         QPUs whose backend is expected to open (default: all)
 *   --down             a QPU is expected to be down at the end of the first
 *                      taskpool, and none in the others
 *   --back             a QPU is expected to be taken for down, and to come
 *                      back on a start that was pending, by the end of the
 *                      first taskpool
 *   --kept-wait-ms MS  a start kept, once returned with a task, is taken by
 *                      a submission within that long
 *   --opens N          handles the fake is expected to give in all
 *   --pools P          P taskpools one after the other, the service stopped
 *                      by hand between two, as testing_qaoa does
 *   --direct N         before the end of the context, open a backend of QPU
 *                      0 directly, start N jobs and close it with them in
 *                      flight
 *   --direct-wake      ... and before the close, with every call slow
 *                      (--slow-ms), check that wait() makes one call at most
 *                      once its own time is up, and one more at most once it
 *                      is woken while it asks about the jobs due
 *   --stop-in-flight N once every task is with the service and N jobs were
 *                      started, stop the service, with jobs in flight and
 *                      tasks waiting, and check that the stop took no longer
 *                      than (2 + QPUs) deadlines and 0.3 s. Its tasks never
 *                      complete: the test checks the backend and leaves
 *                      without parsec_fini()
 *   --stop-asked Q     ... and once the service was asked about a job's state
 *                      Q times: the progress thread is in wait() then
 * The test then lets every stalled call go, waits for every handle to be
 * freed, and checks that no caller of the backend waited for one call longer
 * than the deadline and a second, that the end of the context took no
 * longer than (2 + QPUs) deadlines and two seconds, that every task the fake
 * created was read or stopped, that no job had two tasks read, and that the
 * calls on each handle, after the one that made it, came from one thread and
 * never two at once.
 *
 * One context only: PaRSEC adds no device to a second context in a process
 * (parsec_mca_device_add refuses once the devices were frozen, and nothing
 * thaws them).
 */

#include "qpu_test_common.h"
#include "qpu_qrmi_fake.h"
#include "parsec/mca/device/qpu/device_qpu_qiskit.h"
#include "parsec/interfaces/dtd/insert_function_internal.h"
#include "parsec/sys/atomic.h"

#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <time.h>

#define NB_QUBITS(T)  (6 + (T) % 3)
#define WIDE_OUTCOMES 60
#define WIDE_SHOTS    (WIDE_OUTCOMES * (WIDE_OUTCOMES + 1) / 2)
_Static_assert(QPU_TEST_MAX_ENTRIES < WIDE_OUTCOMES, "-W must give more outcomes than a block holds");

static int verbose = 0;
static int shots = 64;
static int zero_params = 0, wide = 0;

/* The tasks with the circuit that keeps no parameter (-Z). */
static int task_free(int t) { return zero_params && (t % 2); }
static int task_qubits(int t) { return task_free(t) ? 6 : NB_QUBITS(t); }
static int32_t nb_errors = 0, nb_ok = 0, nb_cancelled = 0, nb_first = 0;
/* The bodies of qexec that have returned, and so left the runtime's
 * submission (its wakeup() included): --stop-in-flight stops the service
 * only once every one has, since a body must not be inside it then. Under
 * a lock, so that the stop comes after them (PaRSEC's atomics are relaxed). */
static pthread_mutex_t bodies_lock = PTHREAD_MUTEX_INITIALIZER;
static int nb_bodies = 0;

/* ------------------------------------------------------------------------
 * The fake service
 * --------------------------------------------------------------------- */

enum { F_REFUSE, F_UNKNOWN, F_START_DENIED, F_FAIL, F_CANCEL, F_LOST, F_MUTE, F_HANG, F_FLAKY, F_DENIED, F_STATUS_ERROR,
       F_RESULT_ERROR, F_CORRUPT, F_STALL_START, F_STALL_STATUS, F_STALL_RESULT, F_STALL_STOP, F_STALL_CLOSE,
       F_STALL_TARGET, F_KINDS };
static const char *const fault_names[F_KINDS] = {
    "refuse", "unknown", "start_denied", "fail", "cancel", "lost", "mute", "hang", "flaky", "denied", "status_error",
    "result_error", "corrupt", "stall_start", "stall_status", "stall_result", "stall_stop", "stall_close", "stall_target"
};
#define FLAKY_EVERY  20
#define DENIED_TIMES 3

#define FAKE_MAX_TASKS   4096
#define FAKE_MAX_PUBS    64
#define FAKE_MAX_HANDLES 32
#define FAKE_MAX_TS      8

typedef struct fake_task_s {
    char     id[24];
    int      handle;             /* of the resource that started it */
    int      fault;              /* F_FAIL ... F_DENIED, F_CORRUPT, or -1 */
    int      status_calls, questions, denials, erred;
    int      state;              /* the last state said */
    int      stopped, result_taken, ghost;
    uint32_t circuits;
    int      nb_ts, ts[FAKE_MAX_TS];   /* the test's tasks it carries, of those whose p0 says it */
    char    *result;
} fake_task_t;

/* A handle on a resource of the fake service. QRMI takes a handle for one
 * thread at a time: the calls on it are counted while they run, and the
 * thread of the first is its owner. */
typedef struct fake_handle_s {
    char      resource[64], type[64];
    int       open;
    int       busy, owned;
    pthread_t owner;
} fake_handle_t;

static struct {
    pthread_mutex_t lock;
    pthread_cond_t  go;                   /* for the calls that stall until the test lets them go */
    int         let_go, stalled_now;
    int         asked[F_KINDS], left[F_KINDS];
    char       *target;
    int         opens, closes, handles, target_calls;
    int         nb_handles;
    fake_handle_t h[FAKE_MAX_HANDLES];
    uint64_t    given, released;
    uint64_t    starts, refused, unknown, denied, status_calls, unanswered, result_calls, stops;
    uint64_t    circuits, pubs, cancelled_circuits;
    uint64_t    bad_inputs, bad_ids, early_results, results_twice, bad_handles;
    uint64_t    overlaps, other_threads;  /* two calls at once on a handle; a call from another thread than its owner */
    uint64_t    denied_late;              /* starts that stalled, then were denied */
    uint64_t    denied_window;            /* starts denied by --deny-ms */
    int64_t     t_deny0;                  /* the first start --deny-ms counts from */
    uint32_t    max_pubs, max_sets, max_free_pubs;
    int         nb_tasks;
    fake_task_t tasks[FAKE_MAX_TASKS];
} fake = { .lock = PTHREAD_MUTEX_INITIALIZER, .go = PTHREAD_COND_INITIALIZER };

/* How the fake takes its time (--stall-ms, --aim, --slow-ms, --jitter). */
#define MS_NS(X) ((int64_t)(X) * 1000000LL)

static int stall_ms = 3000, slow_ms = 0, jitter_pct = 0, deny_ms = 0, slow_start_ms = 0;
static const char *aim = NULL;
static uint64_t jitter_state = 0x9e3779b97f4a7c15ULL;

static int fake_take(int kind)
{
    if( fake.left[kind] <= 0 ) return 0;
    fake.left[kind]--;
    return 1;
}

static char *fake_give(const char *s)
{
    const size_t n = strlen(s);
    char *copy = (char*)malloc(n + 1);
    memcpy(copy, s, n + 1);
    fake.given++;
    return copy;
}

static fake_task_t *fake_find(const char *id)
{
    for( int i = 0; (NULL != id) && (i < fake.nb_tasks); i++ ) {
        if( !fake.tasks[i].ghost && (0 == strcmp(fake.tasks[i].id, id)) ) return &fake.tasks[i];
    }
    return NULL;
}

/* An OpenQASM 3 text as the service needs it. NULL, or what is wrong. */
static const char *fake_read_text(const char *text, uint32_t *num_bits, uint64_t *measured, int *nb_inputs, int *p0_at)
{
    static const char header[] = "OPENQASM 3.0;\ninclude \"stdgates.inc\";\n";
    int measuring = 0, barrier = 0;

    *num_bits = 0; *measured = 0; *nb_inputs = 0; *p0_at = -1;
    if( 0 != strncmp(text, header, sizeof(header) - 1) ) return "no OpenQASM 3 header";
    for( const char *line = text + sizeof(header) - 1; '\0' != *line; ) {
        const char *end = strchr(line, '\n');
        unsigned a, b;
        if( NULL == end ) end = line + strlen(line);
        if( 0 == strncmp(line, "input float[64] p", 17) ) {
            if( 0 != *num_bits ) return "an input after the register";
            if( 0 == strncmp(line + 17, "0;", 2) ) *p0_at = *nb_inputs;
            (*nb_inputs)++;
        } else if( 0 == strncmp(line, "bit[", 4) ) {
            if( (1 != sscanf(line, "bit[%u] c;", &a)) || (0 == a) || (a > 64) ) return "not the register c";
            *num_bits = a;
        } else if( 0 == strncmp(line, "c[", 2) ) {
            if( (2 != sscanf(line, "c[%u] = measure $%u;", &a, &b)) || (a >= *num_bits) ) return "a measure that is not into c";
            *measured |= (uint64_t)1 << a;
            measuring = 1;
        } else if( 0 == strncmp(line, "barrier ", 8) ) {
            if( measuring ) return "a barrier among the measures";
            barrier = 1;
        } else if( measuring ) {
            return "a gate after the measures";
        } else if( 0 == *num_bits ) {
            return "a gate before the register";
        }
        line = ('\0' == *end) ? end : end + 1;
    }
    if( 0 == *measured ) return "nothing measured";
    if( !barrier ) return "no barrier before the measures";
    return NULL;
}

/* Read the input of a Sampler task; fill one fake_pub_t per pub with the
 * outcomes the service gives. NULL, or what is wrong. */
static const char *fake_read_input(const char *input, fake_pub_t *pubs, int *nb_pubs, uint32_t *circuits, int *ts, int *nb_ts)
{
    parsec_qpu_json_t root, m, list, pub = { NULL, NULL };
    int64_t n, top_shots;
    int truth = 0;
    uint32_t free_pubs = 0;

    *nb_pubs = 0;
    *circuits = 0;
    *nb_ts = 0;
    if( PARSEC_SUCCESS != parsec_qpu_json_parse(input, strlen(input), &root) ) return "not JSON";
    if( (PARSEC_SUCCESS != parsec_qpu_json_member(&root, "version", &m)) || (PARSEC_SUCCESS != parsec_qpu_json_int(&m, &n)) || (2 != n) ) return "not version 2";
    if( (PARSEC_SUCCESS != parsec_qpu_json_member(&root, "support_qiskit", &m)) || (PARSEC_SUCCESS != parsec_qpu_json_bool(&m, &truth)) || !truth ) return "no support_qiskit";
    if( (PARSEC_SUCCESS != parsec_qpu_json_member(&root, "options", &m)) || ('o' != parsec_qpu_json_kind(&m)) ) return "no options";
    if( (PARSEC_SUCCESS != parsec_qpu_json_member(&root, "shots", &m)) || (PARSEC_SUCCESS != parsec_qpu_json_int(&m, &top_shots)) ||
        (top_shots < 1) ) return "no shots";
    if( (PARSEC_SUCCESS != parsec_qpu_json_member(&root, "pubs", &list)) || ('a' != parsec_qpu_json_kind(&list)) ) return "no pubs";
    while( parsec_qpu_json_next(&list, &pub) ) {
        parsec_qpu_json_t e[4];
        fake_pub_t *p = &pubs[*nb_pubs];
        uint32_t num_bits, nb_sets = 0;
        uint64_t measured, x;
        int nb_inputs, p0_at, k = 0;
        double *v0 = NULL;
        char *text;
        int64_t len;

        if( FAKE_MAX_PUBS == *nb_pubs ) return "too many pubs";
        e[0].at = e[0].end = NULL;
        while( (k < 4) && parsec_qpu_json_next(&pub, &e[k]) ) { if( k < 3 ) e[k + 1] = e[k]; k++; }
        if( 3 != k ) return "a pub that is not [text, values, shots]";
        if( (len = parsec_qpu_json_string(&e[0], NULL, 0)) <= 0 ) return "a pub without a text";
        text = (char*)malloc((size_t)len + 1);
        (void)parsec_qpu_json_string(&e[0], text, (size_t)len + 1);
        {
            const char *bad = fake_read_text(text, &num_bits, &measured, &nb_inputs, &p0_at);
            free(text);
            if( NULL != bad ) return bad;
        }
        if( (PARSEC_SUCCESS != parsec_qpu_json_int(&e[2], &n)) || (n != top_shots) ) return "a pub with other shots";
        if( 0 == nb_inputs ) {
            if( 'z' != parsec_qpu_json_kind(&e[1]) ) return "values for a text without inputs";
            nb_sets = 1;
            free_pubs++;
            v0 = (double*)calloc(1, sizeof(double));
        } else {
            parsec_qpu_json_t first = { NULL, NULL };
            int several;
            if( ('a' != parsec_qpu_json_kind(&e[1])) || !parsec_qpu_json_next(&e[1], &first) ) return "no values";
            several = ('a' == parsec_qpu_json_kind(&first));
            v0 = (double*)calloc(4096, sizeof(double));
            for( int more = 1; more && (nb_sets < 4096); ) {
                parsec_qpu_json_t one = several ? first : e[1], value = { NULL, NULL };
                int nv = 0;
                if( several && ('a' != parsec_qpu_json_kind(&one)) ) { free(v0); return "a set that is not an array"; }
                while( parsec_qpu_json_next(&one, &value) ) {
                    double d;
                    if( PARSEC_SUCCESS != parsec_qpu_json_double(&value, &d) ) { free(v0); return "a value that is not a number"; }
                    if( nv == p0_at ) v0[nb_sets] = d;
                    nv++;
                }
                if( nv != nb_inputs ) { free(v0); return "a set without one value per input"; }
                nb_sets++;
                more = several && parsec_qpu_json_next(&e[1], &first);
            }
            if( p0_at < 0 ) { free(v0); return "no input p0"; }
        }
        p->nb_sets  = nb_sets;
        p->shots    = (uint32_t)top_shots;
        p->num_bits = num_bits;
        p->outcomes = (uint64_t*)malloc((size_t)nb_sets * (size_t)top_shots * sizeof(uint64_t));
        if( wide && ((WIDE_SHOTS != top_shots) || (measured < WIDE_OUTCOMES - 1)) ) { free(v0); return "not the shots or the bits of -W"; }
        for( uint32_t s = 0; s < nb_sets; s++ ) {
            uint64_t *o = (uint64_t*)p->outcomes + s * (size_t)top_shots;
            if( (nb_inputs > 0) && (*nb_ts < FAKE_MAX_TS) ) ts[(*nb_ts)++] = (int)llround(v0[s] * 1000.0) - 1;
            x = (uint64_t)llround(v0[s] * 1000.0) & measured;
            if( wide ) {
                /* x ^ j, 60 - j times */
                for( int64_t j = 0, i = 0; j < WIDE_OUTCOMES; j++ ) {
                    for( int64_t k = 0; k < WIDE_OUTCOMES - j; k++ ) o[i++] = x ^ (uint64_t)j;
                }
                continue;
            }
            for( int64_t i = 0; i < top_shots; i++ ) {
                o[i] = (i % 2) ? x ^ (measured & (~measured + 1)) : x;
            }
        }
        free(v0);
        *circuits += nb_sets;
        if( nb_sets > fake.max_sets ) fake.max_sets = nb_sets;
        (*nb_pubs)++;
    }
    if( 0 == *nb_pubs ) return "no pub";
    if( (uint32_t)*nb_pubs > fake.max_pubs ) fake.max_pubs = (uint32_t)*nb_pubs;
    if( free_pubs > fake.max_free_pubs ) fake.max_free_pubs = free_pubs;
    return NULL;
}

/* A handle the fake gave and did not take back, or a count of one that is
 * not. Under the lock. */
static int fake_handle(void *handle)
{
    const fake_handle_t *h = (const fake_handle_t*)handle;
    if( (h < &fake.h[0]) || (h >= &fake.h[fake.nb_handles]) || !h->open ) {
        fake.bad_handles++;
        return -1;
    }
    return (int)(h - &fake.h[0]);
}

/* The task of this name, started on this handle. Under the lock. */
static fake_task_t *fake_task_of(int handle, const char *id)
{
    fake_task_t *task = fake_find(id);
    if( (NULL != task) && (task->handle != handle) ) fake.bad_handles++;   /* another resource's task */
    return task;
}

/* A call on a handle begins and ends: one at a time, always from the same
 * thread (the backend's caller). open() is the opening thread's, and so is a
 * close() with no call before it, when the backend could not start its
 * caller. */
static void fake_enter(void *handle)
{
    fake_handle_t *h = (fake_handle_t*)handle;

    pthread_mutex_lock(&fake.lock);
    if( (h >= &fake.h[0]) && (h < &fake.h[fake.nb_handles]) ) {
        if( h->busy++ > 0 ) fake.overlaps++;
        if( !h->owned ) {
            h->owner = pthread_self();
            h->owned = 1;
        } else if( !pthread_equal(h->owner, pthread_self()) ) {
            fake.other_threads++;
        }
    }
    pthread_mutex_unlock(&fake.lock);
}

static void fake_leave(void *handle)
{
    fake_handle_t *h = (fake_handle_t*)handle;

    pthread_mutex_lock(&fake.lock);
    if( (h >= &fake.h[0]) && (h < &fake.h[fake.nb_handles]) ) h->busy--;
    pthread_mutex_unlock(&fake.lock);
}

static void fake_sleep_ms(int ms)
{
    struct timespec ts = { ms / 1000, (long)(ms % 1000) * 1000000L };
    while( (0 != nanosleep(&ts, &ts)) && (EINTR == errno) ) ;
}

/* Every call takes its time here, outside the lock: --slow-ms, and a stall
 * of this kind of call on the resource --aim names. */
static int fake_delay(int stall_kind, void *handle)
{
    const fake_handle_t *h = (const fake_handle_t*)handle;
    int stall = 0, ms = slow_ms;

    pthread_mutex_lock(&fake.lock);
    if( (stall_kind >= 0) && ((NULL == aim) || (0 == strcmp(aim, h->resource))) ) stall = fake_take(stall_kind);
    if( (ms > 0) && (jitter_pct > 0) ) {
        /* xorshift: give or take jitter_pct percent */
        jitter_state ^= jitter_state << 13; jitter_state ^= jitter_state >> 7; jitter_state ^= jitter_state << 17;
        ms = (int)((double)ms * (1.0 + (double)jitter_pct / 100.0 * (2.0 * (double)(jitter_state % 10001) / 10000.0 - 1.0)));
    }
    pthread_mutex_unlock(&fake.lock);
    if( ms > 0 ) fake_sleep_ms(ms);
    if( !stall ) return 0;
    if( stall_ms > 0 ) {
        fake_sleep_ms(stall_ms);
        return 1;
    }
    pthread_mutex_lock(&fake.lock);
    fake.stalled_now++;
    while( !fake.let_go ) pthread_cond_wait(&fake.go, &fake.lock);
    fake.stalled_now--;
    pthread_mutex_unlock(&fake.lock);
    return 1;
}

static void *fake_open(const char *resource, const char *type, char *why, size_t room)
{
    fake_handle_t *h = NULL;

    pthread_mutex_lock(&fake.lock);
    fake.opens++;
    if( 0 == strcmp(resource, "none") ) {
        snprintf(why, room, "the fake service has no resource named none");
    } else if( FAKE_MAX_HANDLES == fake.nb_handles ) {
        snprintf(why, room, "the fake service gave %d handles already", FAKE_MAX_HANDLES);
    } else {
        h = &fake.h[fake.nb_handles++];
        snprintf(h->resource, sizeof(h->resource), "%s", resource);
        snprintf(h->type, sizeof(h->type), "%s", type);
        h->open = 1;
        fake.handles++;
    }
    pthread_mutex_unlock(&fake.lock);
    return h;
}

static void fake_close_in(void *handle)
{
    fake_delay(F_STALL_CLOSE, handle);
    pthread_mutex_lock(&fake.lock);
    if( fake_handle(handle) >= 0 ) {
        ((fake_handle_t*)handle)->open = 0;
        fake.closes++;
        fake.handles--;
    }
    pthread_mutex_unlock(&fake.lock);
}

static void fake_close(void *handle)
{
    fake_enter(handle);
    fake_close_in(handle);
    fake_leave(handle);
}

static int fake_target_in(void *handle, char **text)
{
    int rc = PARSEC_QPU_QRMI_OK;

    fake_delay(F_STALL_TARGET, handle);
    pthread_mutex_lock(&fake.lock);
    (void)fake_handle(handle);
    fake.target_calls++;
    *text = NULL;
    if( NULL == fake.target ) rc = PARSEC_QPU_QRMI_REFUSED;
    else *text = fake_give(fake.target);
    pthread_mutex_unlock(&fake.lock);
    return rc;
}

static int fake_target(void *handle, char **text)
{
    int rc;

    fake_enter(handle);
    rc = fake_target_in(handle, text);
    fake_leave(handle);
    return rc;
}

/* Is this resource the one --aim names (any, without it)? */
static int fake_aimed(void *handle)
{
    return (NULL == aim) || (0 == strcmp(aim, ((const fake_handle_t*)handle)->resource));
}

/* --deny-ms: the starts of the resource aimed at are refused for their
 * credentials until that long after its first start. */
static int fake_denying(void *handle)
{
    const int64_t now = parsec_qpu_now_ns();
    int deny = 0;

    if( (deny_ms <= 0) || !fake_aimed(handle) ) return 0;
    pthread_mutex_lock(&fake.lock);
    if( 0 == fake.t_deny0 ) fake.t_deny0 = now;
    if( now - fake.t_deny0 < MS_NS(deny_ms) ) {
        deny = 1;
        fake.denied++;
        fake.denied_window++;
    }
    pthread_mutex_unlock(&fake.lock);
    return deny;
}

static int fake_start_in(void *handle, const char *input, char **task_id)
{
    fake_pub_t pubs[FAKE_MAX_PUBS];
    parsec_qpu_text_t result = { 0 };
    const char *bad;
    fake_task_t *task;
    uint32_t circuits = 0;
    int nb_pubs = 0, rc = PARSEC_QPU_QRMI_OK, h, ts[FAKE_MAX_TS], nb_ts = 0, stalled;

    *task_id = NULL;
    if( fake_denying(handle) ) return PARSEC_QPU_QRMI_DENIED;
    if( (slow_start_ms > 0) && fake_aimed(handle) ) fake_sleep_ms(slow_start_ms);
    stalled = fake_delay(F_STALL_START, handle);

    pthread_mutex_lock(&fake.lock);
    *task_id = NULL;
    h = fake_handle(handle);
    if( fake_take(F_REFUSE) ) {
        fake.refused++;
        rc = PARSEC_QPU_QRMI_REFUSED;
        goto done;
    }
    if( fake_take(F_START_DENIED) ) {
        fake.denied++;
        if( stalled ) fake.denied_late++;
        rc = PARSEC_QPU_QRMI_DENIED;
        goto done;
    }
    memset(pubs, 0, sizeof(pubs));
    if( NULL != (bad = fake_read_input(input, pubs, &nb_pubs, &circuits, ts, &nb_ts)) ) {
        fprintf(stderr, "fake QRMI: an input the service would refuse: %s\n", bad);
        fake.bad_inputs++;
        fake.refused++;
        rc = PARSEC_QPU_QRMI_REFUSED;
        goto done;
    }
    if( FAKE_MAX_TASKS == fake.nb_tasks ) {
        fprintf(stderr, "fake QRMI: more than %d tasks\n", FAKE_MAX_TASKS);
        fake.refused++;
        rc = PARSEC_QPU_QRMI_REFUSED;
        goto done;
    }
    task = &fake.tasks[fake.nb_tasks];
    memset(task, 0, sizeof(*task));
    snprintf(task->id, sizeof(task->id), "fake-%d", fake.nb_tasks);
    fake.nb_tasks++;
    task->handle = h;
    task->fault = -1;
    task->circuits = circuits;
    task->nb_ts = nb_ts;
    memcpy(task->ts, ts, (size_t)nb_ts * sizeof(int));
    if( fake_take(F_UNKNOWN) ) {
        /* It runs, and nobody will hear of it. */
        task->ghost = 1;
        fake.unknown++;
        rc = PARSEC_QPU_QRMI_UNKNOWN;
        goto done;
    }
    for( int kind = F_FAIL; (kind <= F_DENIED) && (task->fault < 0); kind++ ) {
        if( fake_take(kind) ) task->fault = kind;
    }
    if( (task->fault < 0) && fake_take(F_CORRUPT) ) task->fault = F_CORRUPT;
    if( F_CANCEL == task->fault ) fake.cancelled_circuits += circuits;
    if( 0 != fake_sampler_result(&result, pubs, nb_pubs, (F_CORRUPT == task->fault) ? FAKE_RESULT_BAD_ZLIB : FAKE_RESULT_GOOD) ) {
        fprintf(stderr, "fake QRMI: no result written\n");
        fake.bad_inputs++;
    }
    task->result = result.text;
    fake.starts++;
    fake.circuits += circuits;
    fake.pubs += (uint64_t)nb_pubs;
    *task_id = fake_give(task->id);
  done:
    for( int p = 0; p < nb_pubs; p++ ) free((void*)pubs[p].outcomes);
    pthread_mutex_unlock(&fake.lock);
    return rc;
}

static int fake_start(void *handle, const char *input, char **task_id)
{
    int rc;

    fake_enter(handle);
    rc = fake_start_in(handle, input, task_id);
    fake_leave(handle);
    return rc;
}

static int fake_status_in(void *handle, const char *task_id, int *state)
{
    fake_task_t *task;
    int rc = PARSEC_QPU_QRMI_OK;

    fake_delay(F_STALL_STATUS, handle);
    pthread_mutex_lock(&fake.lock);
    fake.status_calls++;
    if( NULL == (task = fake_task_of(fake_handle(handle), task_id)) ) {
        fake.bad_ids++;
        rc = PARSEC_QPU_QRMI_GONE;
    } else if( F_LOST == task->fault ) {
        rc = PARSEC_QPU_QRMI_GONE;                    /* it no longer knows the task */
    } else if( (F_DENIED == task->fault) && (task->denials < DENIED_TIMES) ) {
        /* Credentials that expired, and are renewed: the task runs on. */
        task->denials++;
        fake.unanswered++;
        rc = PARSEC_QPU_QRMI_DENIED;
    } else if( (F_MUTE == task->fault) || ((F_FLAKY == task->fault) && (0 == ++task->questions % FLAKY_EVERY)) ||
               (!task->erred && (0 != (task->erred = fake_take(F_STATUS_ERROR)))) ) {
        /* An error about a state at most once per task: two about one task,
         * one poll apart, add up to device_qpu_unavailable_timeout when the
         * progress thread is held for its length between them. */
        fake.unanswered++;
        rc = PARSEC_QPU_QRMI_UNKNOWN;
    } else {
        const int k = ++task->status_calls;
        if( task->stopped )          task->state = PARSEC_QPU_QRMI_CANCELLED;
        else if( 1 == k )            task->state = PARSEC_QPU_QRMI_RUNNING;
        else if( (F_HANG == task->fault) || (F_FLAKY == task->fault) ) task->state = PARSEC_QPU_QRMI_RUNNING;
        else if( F_FAIL == task->fault )   task->state = PARSEC_QPU_QRMI_FAILED;
        else if( F_CANCEL == task->fault ) task->state = PARSEC_QPU_QRMI_CANCELLED;
        else                         task->state = PARSEC_QPU_QRMI_COMPLETED;
        *state = task->state;
    }
    pthread_mutex_unlock(&fake.lock);
    return rc;
}

static int fake_status(void *handle, const char *task_id, int *state)
{
    int rc;

    fake_enter(handle);
    rc = fake_status_in(handle, task_id, state);
    fake_leave(handle);
    return rc;
}

static int fake_result_in(void *handle, const char *task_id, char **text)
{
    fake_task_t *task;
    int rc = PARSEC_QPU_QRMI_OK;

    fake_delay(F_STALL_RESULT, handle);
    pthread_mutex_lock(&fake.lock);
    fake.result_calls++;
    *text = NULL;
    if( NULL == (task = fake_task_of(fake_handle(handle), task_id)) ) {
        fake.bad_ids++;
        rc = PARSEC_QPU_QRMI_GONE;
    } else if( PARSEC_QPU_QRMI_COMPLETED != task->state ) {
        fake.early_results++;
        rc = PARSEC_QPU_QRMI_NOT_READY;
    } else if( fake_take(F_RESULT_ERROR) ) {
        fake.unanswered++;
        rc = PARSEC_QPU_QRMI_UNKNOWN;
    } else {
        if( task->result_taken ) fake.results_twice++;
        task->result_taken = 1;
        *text = fake_give(task->result);
    }
    pthread_mutex_unlock(&fake.lock);
    return rc;
}

static int fake_result(void *handle, const char *task_id, char **text)
{
    int rc;

    fake_enter(handle);
    rc = fake_result_in(handle, task_id, text);
    fake_leave(handle);
    return rc;
}

static int fake_stop_in(void *handle, const char *task_id)
{
    fake_task_t *task;
    int rc = PARSEC_QPU_QRMI_OK;

    fake_delay(F_STALL_STOP, handle);
    pthread_mutex_lock(&fake.lock);
    fake.stops++;
    if( NULL == (task = fake_task_of(fake_handle(handle), task_id)) ) {
        fake.bad_ids++;
        rc = PARSEC_QPU_QRMI_REFUSED;
    } else {
        task->stopped = 1;
    }
    pthread_mutex_unlock(&fake.lock);
    return rc;
}

static int fake_stop(void *handle, const char *task_id)
{
    int rc;

    fake_enter(handle);
    rc = fake_stop_in(handle, task_id);
    fake_leave(handle);
    return rc;
}

static void fake_release(char *text)
{
    if( NULL == text ) return;
    pthread_mutex_lock(&fake.lock);
    fake.released++;
    pthread_mutex_unlock(&fake.lock);
    free(text);
}

static const parsec_qpu_qrmi_calls_t fake_calls = {
    .open = fake_open, .close = fake_close, .target = fake_target, .start = fake_start,
    .status = fake_status, .result = fake_result, .stop = fake_stop, .release = fake_release
};

/* ------------------------------------------------------------------------
 * The tasks
 * --------------------------------------------------------------------- */

static void make_circuit(void *buffer, int t)
{
    parsec_qpu_circuit_t *c = (parsec_qpu_circuit_t*)buffer;
    const int n = task_qubits(t), fixed = task_free(t);

    parsec_qpu_circuit_init(c, (uint32_t)n, 2);
    parsec_qpu_circuit_add(c, QPU_TEST_BLOCK, PARSEC_QPU_OP_H, 0, 0, PARSEC_QPU_NO_PARAM, 0.0);
    for( int q = 0; q + 1 < n; q++ ) {
        parsec_qpu_circuit_add(c, QPU_TEST_BLOCK, PARSEC_QPU_OP_RZZ, q, q + 1, fixed ? PARSEC_QPU_NO_PARAM : 0, fixed ? 0.3 : 1.0);
    }
    for( int q = 0; q < n; q++ ) {
        parsec_qpu_circuit_add(c, QPU_TEST_BLOCK, PARSEC_QPU_OP_RX, q, 0, fixed ? PARSEC_QPU_NO_PARAM : 1, fixed ? 0.2 : 2.0);
    }
    parsec_qpu_circuit_measure_all(c, QPU_TEST_BLOCK);
}

static int prep_body(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    void *circuit, *params;
    int t;

    (void)es;
    parsec_dtd_unpack_args(this_task, &circuit, &params, &t);
    make_circuit(circuit, t);
    ((double*)params)[0] = ((double*)params)[1] = (t + 1) / 1000.0;
    return PARSEC_HOOK_RETURN_DONE;
}

static int qexec_body(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    void *circuit, *params, *result;
    int t, rc;

    parsec_dtd_unpack_args(this_task, &circuit, &params, &result, &t);
    memset(result, 0xff, QPU_TEST_BLOCK);
    rc = parsec_qpu_submit_dtd(es, this_task, 0, 1, 2, shots, qpu_test_key(t, 0));
    pthread_mutex_lock(&bodies_lock);
    nb_bodies++;
    pthread_mutex_unlock(&bodies_lock);
    return rc;
}

#define TASK_FAIL(...) do { fprintf(stderr, "task %d: ", t); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); errors++; } while(0)

static int check_body(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    const parsec_qpu_result_t *r;
    void *result;
    int t, errors = 0;

    (void)es;
    parsec_dtd_unpack_args(this_task, &result, &t);
    r = (const parsec_qpu_result_t*)result;
    if( PARSEC_QPU_STATUS_CANCELLED == r->status ) {
        /* Cancelled at the provider: not retried, and no outcome. */
        if( (0 != r->nb_entries) || (0 != r->shots_returned) ) TASK_FAIL("cancelled, with %u entries", r->nb_entries);
        (void)parsec_atomic_fetch_inc_int32(&nb_cancelled);
    } else if( PARSEC_QPU_STATUS_OK != r->status ) {
        TASK_FAIL("status %d", r->status);
    } else if( wide ) {
        /* The QPU_TEST_MAX_ENTRIES most frequent of x ^ j (60 - j times
         * each), ordered by bitstring; shots_returned counts only those. */
        const int n = task_qubits(t);
        const uint64_t x = task_free(t) ? 0 : (uint64_t)(t + 1) & (((uint64_t)1 << n) - 1);
        const uint32_t kept = (uint32_t)QPU_TEST_MAX_ENTRIES;
        uint32_t sum = 0, count;
        uint64_t bits, last = 0;

        for( uint32_t j = 0; j < kept; j++ ) sum += WIDE_OUTCOMES - j;
        if( (r->nb_qubits != n) || (r->shots_requested != (uint32_t)shots) || (r->shots_returned != sum) ) {
            TASK_FAIL("%u qubits, %u shots asked, %u returned, want %u", r->nb_qubits, r->shots_requested, r->shots_returned, sum);
        }
        if( !(PARSEC_QPU_RESULT_MOCK & r->flags) || !(PARSEC_QPU_RESULT_FIRST_SAID & r->flags) ||
            !(PARSEC_QPU_RESULT_TRUNCATED & r->flags) || (r->nb_entries != kept) ) {
            TASK_FAIL("flags %#x, %u outcomes: want MOCK, FIRST_SAID, TRUNCATED and %u", r->flags, r->nb_entries, kept);
        }
        for( uint32_t i = 0; (i < r->nb_entries) && (i < kept); i++ ) {
            parsec_qpu_result_get_entry(r, i, &bits, &count);
            if( ((i > 0) && (bits <= last)) || ((bits ^ x) >= kept) || (count != WIDE_OUTCOMES - (uint32_t)(bits ^ x)) ) {
                TASK_FAIL("outcome %u is %llu x %u: not the next of the %u most frequent", i, (unsigned long long)bits, count, kept);
                break;
            }
            last = bits;
        }
        if( PARSEC_QPU_RESULT_FIRST & r->flags ) (void)parsec_atomic_fetch_inc_int32(&nb_first);
        (void)parsec_atomic_fetch_inc_int32(&nb_ok);
    } else {
        const int n = task_qubits(t);
        const uint64_t x = task_free(t) ? 0 : (uint64_t)(t + 1) & (((uint64_t)1 << n) - 1);
        const uint64_t want[2][2] = { { x & ~(uint64_t)1, 0 }, { x | 1, 0 } };
        uint64_t bits;
        uint32_t count;

        if( (r->nb_qubits != n) || (r->shots_requested != (uint32_t)shots) || (r->shots_returned != (uint32_t)shots) ) {
            TASK_FAIL("%u qubits, %u shots asked, %u returned", r->nb_qubits, r->shots_requested, r->shots_returned);
        }
        if( !(PARSEC_QPU_RESULT_MOCK & r->flags) || !(PARSEC_QPU_RESULT_FIRST_SAID & r->flags) || (PARSEC_QPU_RESULT_TRUNCATED & r->flags) ) {
            TASK_FAIL("flags %#x: want MOCK and FIRST_SAID, not TRUNCATED", r->flags);
        }
        if( (r->t_start <= 0) || (r->t_end < r->t_start) ) TASK_FAIL("started at %lld, ended at %lld", (long long)r->t_start, (long long)r->t_end);
        if( 2 != r->nb_entries ) {
            TASK_FAIL("%u outcomes, want 2", r->nb_entries);
        } else {
            /* x in the even shots, x with bit 0 flipped in the odd ones */
            for( uint32_t i = 0; i < 2; i++ ) {
                const uint32_t expect = (want[i][0] == x) ? (uint32_t)(shots + 1) / 2 : (uint32_t)shots / 2;
                parsec_qpu_result_get_entry(r, i, &bits, &count);
                if( (bits != want[i][0]) || (count != expect) ) {
                    TASK_FAIL("outcome %u is %llu x %u, want %llu x %u: the outcomes of another task?", i,
                              (unsigned long long)bits, count, (unsigned long long)want[i][0], expect);
                }
            }
        }
        if( PARSEC_QPU_RESULT_FIRST & r->flags ) (void)parsec_atomic_fetch_inc_int32(&nb_first);
        (void)parsec_atomic_fetch_inc_int32(&nb_ok);
    }
    if( errors > 0 ) (void)parsec_atomic_fetch_add_int32(&nb_errors, errors);
    return PARSEC_HOOK_RETURN_DONE;
}

/* ------------------------------------------------------------------------
 * The checks of the end
 * --------------------------------------------------------------------- */

/* The circuits of the run: 6 + t % 3 qubits, or the one of -Z. */
static int nb_circuits(int nt)
{
    int seen[4] = { 0, 0, 0, 0 }, n = 0;
    for( int t = 0; t < nt; t++ ) {
        const int k = task_free(t) ? 3 : t % 3;
        if( !seen[k] ) { seen[k] = 1; n++; }
    }
    return n;
}

#define EXPECT(COND, ...) do { if( !(COND) ) { fprintf(stderr, "qpu_qrmi_test: "); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); errors++; } } while(0)
#define ULL(X) ((unsigned long long)(X))

static int faults_asked(void)
{
    int n = 0;
    for( int k = 0; k < F_KINDS; k++ ) n += fake.asked[k];
    return n;
}

static int stalls_asked(void)
{
    int n = 0;
    for( int k = F_STALL_START; k <= F_STALL_TARGET; k++ ) n += fake.asked[k];
    return n;
}

/* The options of the deadline (see the top of this file). */
static int call_timeout_ms = 20000, usable = -1, expect_down = 0, expect_back = 0, kept_wait_ms = 0, opens_expected = -1;
static int pools = 1, direct = 0, direct_wake = 0, stop_after = 0, stop_asked = 0;


/* While the runtime is up: the service and the devices. single: one QPU,
 * one context, one taskpool, and the counts of the service can be compared
 * with the fake's. executed: what the devices together counted so far.
 * down: a QPU is expected to be down. */
static int check_service(int nt, int batching, int single, uint64_t executed, int down, int back)
{
    parsec_qpu_stats_t stats;
    int errors = 0, opened = 0;
    uint64_t done = 0;

    parsec_qpu_service_stats(&stats);
    if( verbose ) {
        printf("service: %llu tasks, %llu jobs (%llu carried %llu tasks, at most %u), %llu failed, %llu timed out, "
               "%llu retries, %llu tasks without a result, %llu asked again (%llu pending), %llu moved, %u QPU(s) down, "
               "%llu time(s) a QPU came back\n",
               ULL(stats.tasks_completed), ULL(stats.jobs_submitted), ULL(stats.jobs_coalesced), ULL(stats.tasks_coalesced),
               stats.max_job_tasks, ULL(stats.jobs_failed), ULL(stats.jobs_timed_out), ULL(stats.retries),
               ULL(stats.tasks_failed), ULL(stats.submit_deferred), ULL(stats.submit_pending), ULL(stats.tasks_moved),
               stats.down, ULL(stats.qpus_back));
    }
    EXPECT((uint64_t)nt == stats.tasks_submitted, "%llu tasks submitted, want %d", ULL(stats.tasks_submitted), nt);
    EXPECT((uint64_t)nt == stats.tasks_completed, "%llu tasks completed, want %d", ULL(stats.tasks_completed), nt);
    EXPECT((0 == stats.pending) && (0 == stats.in_flight), "%u pending, %u in flight", stats.pending, stats.in_flight);
    EXPECT(0 == stats.stray_events, "%llu stray events", ULL(stats.stray_events));
    /* A QPU taken for down gives its tasks back (tasks_moved); it may be
     * probed, and up for the moment, when this is read. */
    if( down ) EXPECT((stats.down >= 1) || (stats.tasks_moved >= 1), "no QPU was taken for down");
    else EXPECT(0 == stats.down, "%u QPU(s) down", stats.down);
    if( back ) {
        /* Taken for down, its tasks moved; tried again, its start pending,
         * and taken when it came. */
        EXPECT(stats.tasks_moved >= 1, "no QPU was taken for down");
        EXPECT(stats.submit_pending >= 1, "no submission was pending");
        EXPECT(stats.qpus_back >= 1, "no QPU came back");
    }
    if( single ) {
        EXPECT(stats.jobs_submitted == fake.starts, "the service counts %llu jobs, the service of the fake started %llu tasks",
               ULL(stats.jobs_submitted), ULL(fake.starts));
        EXPECT(stats.tasks_failed == (uint64_t)nb_cancelled, "%llu tasks without a result, %d cancelled", ULL(stats.tasks_failed), nb_cancelled);
        EXPECT(stats.jobs_timed_out == (uint64_t)(fake.asked[F_HANG] + fake.asked[F_FLAKY]), "%llu jobs timed out, %d hung",
               ULL(stats.jobs_timed_out), fake.asked[F_HANG] + fake.asked[F_FLAKY]);
        /* A start whose credentials were refused created nothing: the same job
         * is asked again, and is neither failed nor retried. So is a start
         * kept under its tag, or not made while a call was held. */
        if( (0 == stalls_asked()) && (0 == slow_ms) ) {
            EXPECT(stats.submit_deferred == (uint64_t)fake.asked[F_START_DENIED] + fake.denied_window,
                   "%llu submissions asked again, %d starts denied and %llu by --deny-ms", ULL(stats.submit_deferred),
                   fake.asked[F_START_DENIED], ULL(fake.denied_window));
        } else {
            EXPECT(stats.submit_deferred >= (uint64_t)(fake.asked[F_START_DENIED] + fake.asked[F_STALL_START]),
                   "%llu submissions asked again, %d starts denied and %d stalled", ULL(stats.submit_deferred),
                   fake.asked[F_START_DENIED], fake.asked[F_STALL_START]);
        }
        {
            /* Each of these fails the one job it hits. A state or a result that
             * goes unanswered once is asked again, and fails nothing. */
            const int failing = fake.asked[F_REFUSE] + fake.asked[F_UNKNOWN] + fake.asked[F_FAIL] + fake.asked[F_LOST] +
                                fake.asked[F_MUTE] + fake.asked[F_CORRUPT];
            EXPECT(stats.jobs_failed == (uint64_t)failing, "%llu jobs failed, want %d", ULL(stats.jobs_failed), failing);
            if( !batching ) {
                EXPECT(stats.retries == stats.jobs_failed + stats.jobs_timed_out, "%llu retries for %llu jobs failed and %llu timed out",
                       ULL(stats.retries), ULL(stats.jobs_failed), ULL(stats.jobs_timed_out));
            }
        }
        if( batching ) EXPECT(stats.max_job_tasks > 1, "no job carried more than one task");
    }
    for( int q = 0; q < parsec_qpu_count(); q++ ) {
        parsec_qpu_device_info_t info;

        if( PARSEC_SUCCESS != parsec_qpu_device_info(q, &info) ) continue;
        opened++;
        EXPECT(info.is_owner, "this process does not own QPU %d", q);
        EXPECT(14 == info.nb_qubits, "QPU %d takes %u qubits; the target has 15, one of which does not work", q, info.nb_qubits);
        EXPECT(0 == info.is_physical, "qrmi_test says it drives a device");
        EXPECT(0 == info.load_ns, "QPU %d holds a load of %lld ns", q, (long long)info.load_ns);
        done += info.executed_tasks;
    }
    EXPECT(opened == ((usable >= 0) ? usable : parsec_qpu_count()), "%d QPU(s) of %d opened, want %d", opened,
           parsec_qpu_count(), (usable >= 0) ? usable : parsec_qpu_count());
    EXPECT(executed == done, "the devices executed %llu tasks, want %llu", ULL(done), ULL(executed));
    return errors;
}

/* Once the runtime is gone, every stalled call let go and every handle
 * freed: what the backends did, against what the fake service saw. */
static int check_backend(int nt, int batching, int target_asked, int single)
{
    parsec_qpu_qrmi_stats_t q;
    int errors = 0, ghosts = 0, left = 0, unstopped = 0, twice = 0;
    const int kinds = nb_circuits(nt), rounds = pools;
    const int late_stalls = fake.asked[F_STALL_START] + fake.asked[F_STALL_STATUS] + fake.asked[F_STALL_RESULT] +
                            fake.asked[F_STALL_TARGET];
    int *read = (int*)calloc((size_t)nt + 1, sizeof(int));

    parsec_qpu_qrmi_stats(&q);
    if( verbose ) {
        printf("backend: %llu opens, %llu compiles (%.1f ms), %llu cache hits, %llu starts of %llu circuits in %llu pubs, "
               "%llu refused, %llu unknown, %llu denied, %llu questions (%llu unanswered), %llu lost, %llu results, %llu unreadable, "
               "%llu stops\n",
               ULL(q.opens), ULL(q.compiles), 1e-6 * (double)q.compile_ns, ULL(q.cache_hits), ULL(q.starts), ULL(q.circuits),
               ULL(q.pubs), ULL(q.start_refused), ULL(q.start_unknown), ULL(q.start_denied), ULL(q.status_calls),
               ULL(q.status_errors), ULL(q.lost),
               ULL(q.results), ULL(q.bad_results), ULL(q.stops));
        printf("calls: %llu late, %llu refused while held, %llu withdrawn, %llu late answers, %llu questions unanswered in time; "
               "%llu starts kept, %llu taken (after %.1f ms at most), %llu stopped; %llu stops owed; %llu closed held, "
               "%llu handles freed; longest wait %.1f ms\n",
               ULL(q.calls_late), ULL(q.calls_refused), ULL(q.calls_withdrawn), ULL(q.late_answers), ULL(q.poll_unanswered),
               ULL(q.starts_kept), ULL(q.starts_kept_taken), 1e-6 * (double)q.kept_wait_max_ns, ULL(q.starts_kept_stopped),
               ULL(q.stops_owed), ULL(q.closed_held), ULL(q.handles_freed), 1e-6 * (double)q.call_wait_max_ns);
        printf("hand-over: %llu calls, %.1f us to the start of a call; %llu answered in time, %.1f us each beside the call\n",
               ULL(q.handovers), (q.handovers > 0) ? 1e-3 * (double)q.handover_ns / (double)q.handovers : 0.0,
               ULL(q.answered), (q.answered > 0) ? 1e-3 * (double)(q.answer_ns - q.answer_call_ns) / (double)q.answered : 0.0);
        printf("fake service: %d tasks, at most %u pubs in one and %u sets in a pub; %llu strings given, %llu given back; "
               "%d handles given, %d freed\n", fake.nb_tasks, fake.max_pubs, fake.max_sets, ULL(fake.given), ULL(fake.released),
               fake.opens, fake.closes);
    }
    for( int k = 0; k < F_KINDS; k++ ) {
        EXPECT(0 == fake.left[k], "%d of the %d faults '%s' were not injected: the run did not test them", fake.left[k],
               fake.asked[k], fault_names[k]);
    }
    EXPECT(0 == fake.bad_inputs, "%llu inputs the service would have refused", ULL(fake.bad_inputs));
    EXPECT((0 == fake.bad_ids) && (0 == fake.bad_handles), "%llu calls about tasks never started, %llu with another handle",
           ULL(fake.bad_ids), ULL(fake.bad_handles));
    /* What M16 is for: every call on a handle made by its own thread, one
     * at a time. */
    EXPECT((0 == fake.overlaps) && (0 == fake.other_threads), "%llu calls made while another ran on the same handle, "
           "%llu from another thread than the handle's", ULL(fake.overlaps), ULL(fake.other_threads));
    /* A result fetched by a call past its deadline is fetched again. */
    EXPECT((0 == fake.early_results) && (fake.results_twice <= q.late_answers), "%llu results asked before the end, %llu asked twice",
           ULL(fake.early_results), ULL(fake.results_twice));
    EXPECT(fake.given == fake.released, "the fake gave %llu strings and got %llu back", ULL(fake.given), ULL(fake.released));
    EXPECT((fake.opens == fake.closes) && (0 == fake.handles), "%d opens, %d closes", fake.opens, fake.closes);
    if( opens_expected >= 0 ) EXPECT(fake.opens == opens_expected, "%d handles given, want %d", fake.opens, opens_expected);
    for( int i = 0; i < fake.nb_handles; i++ ) {
        EXPECT(!strncmp(fake.h[i].resource, "fake", 4) && !strcmp(fake.h[i].type, "ibm-quantum-compute-service"),
               "opened %s of type %s", fake.h[i].resource, fake.h[i].type);
    }
    if( single ) EXPECT(fake.target_calls == target_asked, "the target was asked for %d time(s), want %d", fake.target_calls, target_asked);
    for( int i = 0; i < fake.nb_tasks; i++ ) {
        const fake_task_t *task = &fake.tasks[i];
        const int final = task->result_taken || (PARSEC_QPU_QRMI_FAILED == task->state) || (PARSEC_QPU_QRMI_CANCELLED == task->state);
        if( task->ghost ) { ghosts++; continue; }
        if( !final && !task->stopped && (F_LOST != task->fault) ) left++;
        if( ((F_HANG == task->fault) || (F_FLAKY == task->fault) || (F_MUTE == task->fault)) && !task->stopped ) unstopped++;
        if( task->result_taken && (task->fault < 0) ) {
            for( int j = 0; j < task->nb_ts; j++ ) {
                if( (task->ts[j] >= 0) && (task->ts[j] < nt) && (++read[task->ts[j]] > rounds) ) twice++;
            }
        }
        free(task->result);
    }
    free(read);
    EXPECT(0 == left, "%d task(s) left running at the service, never stopped", left);
    EXPECT(0 == unstopped, "%d task(s) that hung or went mute were not stopped", unstopped);
    EXPECT(ghosts == fake.asked[F_UNKNOWN], "%d task(s) started without a word, want %d", ghosts, fake.asked[F_UNKNOWN]);
    EXPECT(0 == twice, "%d time(s) a task's outcomes were read from more fake tasks than it ran rounds", twice);

    if( single ) {
        /* The backend --direct opens is one more, and compiles its circuit
         * again. */
        EXPECT((uint64_t)(1 + (direct > 0)) == q.opens, "%llu opens, want %d", ULL(q.opens), 1 + (direct > 0));
        if( stop_after > 0 ) {
            /* Stopped once a few jobs were started: they may not carry
             * every circuit. */
            EXPECT((q.compiles >= 1) && (q.compiles <= (uint64_t)kinds), "%llu circuits compiled, want 1 to %d",
                   ULL(q.compiles), kinds);
        } else {
            EXPECT((uint64_t)(kinds + (direct > 0)) == q.compiles, "%llu circuits compiled, want %d", ULL(q.compiles),
                   kinds + (direct > 0));
        }
        EXPECT(q.lost == (uint64_t)(fake.asked[F_LOST] + fake.asked[F_MUTE]), "%llu tasks lost, want %d", ULL(q.lost),
               fake.asked[F_LOST] + fake.asked[F_MUTE]);
    }
    EXPECT(0 == q.compile_failures, "%llu circuits not compiled", ULL(q.compile_failures));
    EXPECT((q.starts == fake.starts) && (q.circuits == fake.circuits) && (q.pubs == fake.pubs),
           "the backend counts %llu starts of %llu circuits in %llu pubs, the fake %llu of %llu in %llu",
           ULL(q.starts), ULL(q.circuits), ULL(q.pubs), ULL(fake.starts), ULL(fake.circuits), ULL(fake.pubs));
    EXPECT((q.start_refused == fake.refused) && (q.start_unknown == fake.unknown) && (q.start_denied == fake.denied),
           "%llu starts refused, %llu unknown and %llu denied, the fake %llu, %llu and %llu", ULL(q.start_refused),
           ULL(q.start_unknown), ULL(q.start_denied), ULL(fake.refused), ULL(fake.unknown), ULL(fake.denied));
    EXPECT(q.status_calls == fake.status_calls, "%llu questions, the fake heard %llu", ULL(q.status_calls), ULL(fake.status_calls));
    EXPECT(q.status_errors == fake.unanswered, "%llu calls without an answer, the fake gave none to %llu",
           ULL(q.status_errors), ULL(fake.unanswered));
    /* Stopped in flight, a result may have been taken for a task that the
     * stop kept from completing. */
    if( 0 == stop_after ) EXPECT(q.results == (uint64_t)nb_ok, "%llu results taken, %d tasks have one", ULL(q.results), nb_ok);
    EXPECT(q.bad_results == (uint64_t)fake.asked[F_CORRUPT], "%llu results unreadable, %d corrupt", ULL(q.bad_results), fake.asked[F_CORRUPT]);
    EXPECT(q.stops == fake.stops, "%llu stops, the fake heard %llu", ULL(q.stops), ULL(fake.stops));
    EXPECT(fake.cancelled_circuits == (uint64_t)nb_cancelled, "%d tasks cancelled, the fake cancelled %llu circuits",
           nb_cancelled, ULL(fake.cancelled_circuits));
    if( batching ) {
        EXPECT((fake.max_pubs > 1) && (zero_params || (fake.max_sets > 1)), "at most %u pubs in a task and %u sets in a pub: nothing was batched",
               fake.max_pubs, fake.max_sets);
        /* Two requests of the circuit without parameters in one job: each in a pub of its own. */
        if( zero_params ) EXPECT(fake.max_free_pubs > 1, "no task carried two pubs without values");
    }

    /* The deadline. Every call came back in the end, and every stop owed was
     * sent; nobody waited for one call much longer than the deadline. */
    EXPECT(q.late_answers == q.calls_late, "%llu calls past their deadline, %llu of them came back", ULL(q.calls_late),
           ULL(q.late_answers));
    EXPECT(q.stops == q.stops_owed, "%llu stops owed, %llu sent", ULL(q.stops_owed), ULL(q.stops));
    EXPECT(q.handles_freed == (uint64_t)fake.closes, "%llu handles freed, the fake took back %d", ULL(q.handles_freed), fake.closes);
    EXPECT(q.call_wait_max_ns <= (uint64_t)MS_NS(call_timeout_ms + 1000), "a call was waited for %.1f ms, the deadline is %d ms",
           1e-6 * (double)q.call_wait_max_ns, call_timeout_ms);
    EXPECT(q.calls_late >= (uint64_t)late_stalls, "%llu calls past their deadline, %d stalled", ULL(q.calls_late), late_stalls);
    EXPECT(q.starts_kept >= (uint64_t)fake.asked[F_STALL_START], "%llu starts kept, %d stalled", ULL(q.starts_kept),
           fake.asked[F_STALL_START]);
    EXPECT(q.starts_kept_taken + q.starts_kept_stopped <= q.starts_kept, "%llu starts kept, %llu taken and %llu stopped",
           ULL(q.starts_kept), ULL(q.starts_kept_taken), ULL(q.starts_kept_stopped));
    if( kept_wait_ms > 0 ) {
        EXPECT(q.starts_kept_taken >= 1, "no start kept was taken");
        EXPECT(q.kept_wait_max_ns <= (uint64_t)MS_NS(kept_wait_ms), "a start kept waited %.1f ms to be taken once it "
               "had returned, want %d ms at most", 1e-6 * (double)q.kept_wait_max_ns, kept_wait_ms);
    }
    if( !expect_down ) {
        /* Each start kept is taken, but one denied after its deadline: no
         * task was created, and the job is started again. */
        EXPECT(q.starts_kept_taken + fake.denied_late == q.starts_kept, "%llu starts kept, %llu of them taken, %llu denied",
               ULL(q.starts_kept), ULL(q.starts_kept_taken), ULL(fake.denied_late));
    } else if( fake.asked[F_STALL_START] > 0 ) {
        /* The start that never came back was given up, and a probe of the QPU
         * later was not made, its caller held. */
        EXPECT(q.starts_kept_stopped >= 1, "no start kept was stopped");
        EXPECT(q.calls_refused >= 1, "no call was refused while the caller was held: the QPU was never tried again");
    }
    EXPECT(q.closed_held >= (uint64_t)fake.asked[F_STALL_CLOSE], "%llu backends closed held, %d closes stalled",
           ULL(q.closed_held), fake.asked[F_STALL_CLOSE]);
    return errors;
}

typedef struct {
    const parsec_qpu_backend_ops_t *ops;
    parsec_qpu_backend_t           *backend;
    int                             ms;
    int64_t                         t;
} waker_t;

/* Wakes the backend's wait() after a while, from another thread. */
static void *waker_main(void *arg)
{
    waker_t *w = (waker_t*)arg;

    fake_sleep_ms(w->ms);
    w->t = parsec_qpu_now_ns();
    (void)w->ops->wakeup(w->backend);
    return NULL;
}

/* --direct-wake: wait() on jobs due, every call slow. */
static int direct_waits(const parsec_qpu_backend_ops_t *ops, parsec_qpu_backend_t *backend)
{
    const int64_t slow = MS_NS(slow_ms + slow_ms * jitter_pct / 100);
    parsec_qpu_event_t events[8];
    waker_t w = { ops, backend, slow_ms / 2, 0 };
    pthread_t thread;
    int errors = 0;
    int64_t t;

    /* Past its own time, it makes no call but the first. */
    t = parsec_qpu_now_ns();
    (void)ops->wait(backend, MS_NS(1), events, 8);
    t = parsec_qpu_now_ns() - t;
    if( verbose ) printf("direct: wait() of 1 ms returned after %.1f ms\n", 1e-6 * (double)t);
    EXPECT(t <= slow + MS_NS(300), "wait() of 1 ms returned after %.1f ms; a call takes %d ms", 1e-6 * (double)t, slow_ms);
    /* Woken in a call, it makes one more at most. */
    if( 0 != pthread_create(&thread, NULL, waker_main, &w) ) {
        EXPECT(0, "could not start the thread that wakes wait()");
        return errors;
    }
    (void)ops->wait(backend, -1, events, 8);
    t = parsec_qpu_now_ns();
    pthread_join(thread, NULL);
    t -= w.t;
    if( verbose ) printf("direct: wait() returned %.1f ms after it was woken\n", 1e-6 * (double)t);
    EXPECT(t <= 2 * slow + MS_NS(300), "wait() returned %.1f ms after it was woken; a call takes %d ms", 1e-6 * (double)t,
           slow_ms);
    return errors;
}

/* --direct: a backend of QPU 0 opened by the test, n jobs started, and the
 * backend closed with them in flight. */
static int run_direct(int n)
{
    const parsec_qpu_backend_ops_t *ops = parsec_qpu_backend_find("qrmi_test");
    parsec_qpu_backend_t *backend = NULL;
    void *circuit = calloc(1, QPU_TEST_BLOCK);
    double params[2] = { 1.0 / 1000.0, 1.0 / 1000.0 };
    parsec_qpu_request_t r;
    int errors = 0, started = 0;
    int64_t t;

    if( (NULL == ops) || (NULL == circuit) || (PARSEC_SUCCESS != ops->open(&backend, 0)) || (NULL == backend) ) {
        EXPECT(0, "the backend of QPU 0 could not be opened by the test");
        free(circuit);
        return errors;
    }
    make_circuit(circuit, 0);
    memset(&r, 0, sizeof(r));
    r.circuit     = (const parsec_qpu_circuit_t*)circuit;
    r.params      = params;
    r.shots       = (uint32_t)shots;
    r.max_entries = (uint32_t)QPU_TEST_MAX_ENTRIES;
    r.key         = qpu_test_key(0, 1);
    r.attempt     = 1;
    for( int i = 0; i < n; i++ ) {
        parsec_qpu_job_id_t id;
        if( PARSEC_SUCCESS == ops->submit(backend, &r, 1, (uint64_t)(1000 + i) << 8, &id) ) started++;
    }
    if( direct_wake ) errors += direct_waits(ops, backend);
    t = parsec_qpu_now_ns();
    EXPECT(PARSEC_SUCCESS == ops->close(backend), "close");
    t = parsec_qpu_now_ns() - t;
    if( verbose ) printf("direct: %d of %d jobs started, closed in flight in %.1f ms\n", started, n, 1e-6 * (double)t);
    EXPECT(started == n, "%d of %d jobs started", started, n);
    EXPECT(t <= MS_NS(call_timeout_ms + 1000), "close() took %.1f ms, the deadline is %d ms", 1e-6 * (double)t, call_timeout_ms);
    free(circuit);
    return errors;
}

/* --stop-in-flight: the service stopped by hand while its progress thread
 * is at work, every call slow (--slow-ms). The thread ends the call it is
 * in, and makes one more at most (wait() woken); then each backend is
 * closed within a deadline. */
static int stop_in_flight(int nt)
{
    const int64_t give_up = parsec_qpu_now_ns() + MS_NS(60000);
    const int nb_qpus = parsec_qpu_count();
    parsec_qpu_stats_t stats;
    int errors = 0, started, asked, abandoned, bodies;
    int64_t t;

    do {
        fake_sleep_ms(1);
        parsec_qpu_service_stats(&stats);
        pthread_mutex_lock(&fake.lock);
        started = (int)fake.starts;
        asked   = (int)fake.status_calls;
        pthread_mutex_unlock(&fake.lock);
        pthread_mutex_lock(&bodies_lock);
        bodies = nb_bodies;
        pthread_mutex_unlock(&bodies_lock);
    } while( ((stats.tasks_submitted < (uint64_t)nt) || (bodies < nt) || (started < stop_after) || (asked < stop_asked)) &&
             (parsec_qpu_now_ns() < give_up) );
    EXPECT((stats.tasks_submitted == (uint64_t)nt) && (bodies == nt) && (started >= stop_after) && (asked >= stop_asked),
           "%llu tasks with the service (%d bodies returned), %d jobs started and %d questions, want %d, %d and %d before the stop",
           ULL(stats.tasks_submitted), bodies, started, asked, nt, stop_after, stop_asked);
    t = parsec_qpu_now_ns();
    abandoned = parsec_qpu_service_fini();
    t = parsec_qpu_now_ns() - t;
    if( verbose ) printf("stopped after %d job(s) started and %d question(s), %d task(s) outstanding, in %.1f ms\n", started, asked,
                         abandoned, 1e-6 * (double)t);
    EXPECT(abandoned > 0, "no task was outstanding at the stop: the stop was not tested");
    EXPECT(t <= MS_NS((2 + nb_qpus) * call_timeout_ms + 300), "the stop took %.1f ms, more than %d deadlines of %d ms and 0.3 s",
           1e-6 * (double)t, 2 + nb_qpus, call_timeout_ms);
    return errors;
}

/* One taskpool of nt tasks. */
static int run_pool(parsec_context_t *parsec, int nt)
{
    parsec_taskpool_t *dtd_tp;
    parsec_task_class_t *prep_tc, *qexec_tc, *check_tc;
    parsec_arena_datatype_t *adt;
    parsec_dtd_tile_t **tiles;
    int TILE, rc;

    dtd_tp = parsec_dtd_taskpool_new();
    adt = PARSEC_OBJ_NEW(parsec_arena_datatype_t);
    qpu_test_block_type_set(adt);
    parsec_dtd_attach_arena_datatype(parsec, adt, &TILE);
    rc = parsec_context_add_taskpool(parsec, dtd_tp);
    PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");
    rc = parsec_context_start(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_start");

    prep_tc = parsec_dtd_create_task_class(dtd_tp, "prep",
                                           PASSED_BY_REF, PARSEC_OUTPUT | TILE,
                                           PASSED_BY_REF, PARSEC_OUTPUT | TILE,
                                           sizeof(int), PARSEC_VALUE,
                                           PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(dtd_tp, prep_tc, PARSEC_DEV_CPU, prep_body);
    qexec_tc = parsec_dtd_create_task_class(dtd_tp, "qexec",
                                            PASSED_BY_REF, PARSEC_INPUT | TILE,
                                            PASSED_BY_REF, PARSEC_INPUT | TILE,
                                            PASSED_BY_REF, PARSEC_OUTPUT | TILE,
                                            sizeof(int), PARSEC_VALUE,
                                            PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(dtd_tp, qexec_tc, PARSEC_DEV_QPU, qexec_body);
    check_tc = parsec_dtd_create_task_class(dtd_tp, "check",
                                            PASSED_BY_REF, PARSEC_INPUT | TILE,
                                            sizeof(int), PARSEC_VALUE,
                                            PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(dtd_tp, check_tc, PARSEC_DEV_CPU, check_body);

    tiles = (parsec_dtd_tile_t**)calloc((size_t)3 * nt, sizeof(parsec_dtd_tile_t*));
    for( int t = 0; t < nt; t++ ) {
        parsec_dtd_tile_t *circuit = tiles[3 * t]     = parsec_dtd_tile_new(dtd_tp, 0);
        parsec_dtd_tile_t *params  = tiles[3 * t + 1] = parsec_dtd_tile_new(dtd_tp, 0);
        parsec_dtd_tile_t *result  = tiles[3 * t + 2] = parsec_dtd_tile_new(dtd_tp, 0);

        parsec_dtd_insert_task_with_task_class(dtd_tp, prep_tc, 0, PARSEC_DEV_CPU,
                                               PARSEC_DTD_EMPTY_FLAG, circuit, PARSEC_DTD_EMPTY_FLAG, params,
                                               PARSEC_DTD_EMPTY_FLAG, &t, PARSEC_DTD_ARG_END);
        parsec_dtd_insert_task_with_task_class(dtd_tp, qexec_tc, 0, PARSEC_DEV_QPU,
                                               PARSEC_DTD_EMPTY_FLAG, circuit, PARSEC_DTD_EMPTY_FLAG, params,
                                               PARSEC_DTD_EMPTY_FLAG, result, PARSEC_DTD_EMPTY_FLAG, &t,
                                               PARSEC_DTD_ARG_END);
        parsec_dtd_insert_task_with_task_class(dtd_tp, check_tc, 0, PARSEC_DEV_CPU,
                                               PARSEC_DTD_EMPTY_FLAG, result, PARSEC_DTD_EMPTY_FLAG, &t,
                                               PARSEC_DTD_ARG_END);
    }
    /* Never completed: nothing of it is freed. */
    if( stop_after > 0 ) return stop_in_flight(nt);
    for( int i = 0; i < 3 * nt; i++ ) parsec_dtd_data_flush(dtd_tp, tiles[i]);
    rc = parsec_taskpool_wait(dtd_tp);
    PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait");
    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");

    /* The tiles went away with their flush: none was kept past it. */
    free(tiles);
    parsec_dtd_task_class_release(dtd_tp, prep_tc);
    parsec_dtd_task_class_release(dtd_tp, qexec_tc);
    parsec_dtd_task_class_release(dtd_tp, check_tc);
    parsec_dtd_free_arena_datatype(parsec, TILE);
    parsec_taskpool_free(dtd_tp);
    return 0;
}

int main(int argc, char *argv[])
{
    parsec_context_t *parsec;
    const char *target_file = NULL;
    int nt = 24, batching = 0, rank, world, rc, test_argc, pargc, threads_set, single, nb_qpus = 1;
    long errors = 0;
    char **pargv;
    uint64_t executed = 0;

    qpu_test_split_args(argc, argv, &test_argc, &pargc, &pargv);
    for( int i = 1; i < test_argc; i++ ) {
        if( 0 == strcmp(argv[i], "-v") ) { verbose = 1; continue; }
        if( 0 == strcmp(argv[i], "-B") ) { batching = 1; continue; }
        if( 0 == strcmp(argv[i], "-Z") ) { zero_params = 1; continue; }
        if( 0 == strcmp(argv[i], "-W") ) { wide = 1; continue; }
        if( 0 == strcmp(argv[i], "--down") ) { expect_down = 1; continue; }
        if( 0 == strcmp(argv[i], "--direct-wake") ) { direct_wake = 1; continue; }
        if( 0 == strcmp(argv[i], "--back") ) { expect_back = 1; continue; }
        if( i + 1 >= test_argc ) {
            fprintf(stderr, "%s: not an option this test knows, or its value is missing\n", argv[i]);
            return 2;
        }
        if( 0 == strcmp(argv[i], "-n") ) nt = atoi(argv[++i]);
        else if( 0 == strcmp(argv[i], "-s") ) shots = atoi(argv[++i]);
        else if( 0 == strcmp(argv[i], "-T") ) target_file = argv[++i];
        else if( 0 == strcmp(argv[i], "--call-timeout") ) call_timeout_ms = atoi(argv[++i]);
        else if( 0 == strcmp(argv[i], "--stall-ms") ) stall_ms = atoi(argv[++i]);
        else if( 0 == strcmp(argv[i], "--aim") ) aim = argv[++i];
        else if( 0 == strcmp(argv[i], "--slow-ms") ) slow_ms = atoi(argv[++i]);
        else if( 0 == strcmp(argv[i], "--slow-start-ms") ) slow_start_ms = atoi(argv[++i]);
        else if( 0 == strcmp(argv[i], "--deny-ms") ) deny_ms = atoi(argv[++i]);
        else if( 0 == strcmp(argv[i], "--kept-wait-ms") ) kept_wait_ms = atoi(argv[++i]);
        else if( 0 == strcmp(argv[i], "--jitter") ) jitter_pct = atoi(argv[++i]);
        else if( 0 == strcmp(argv[i], "--usable") ) usable = atoi(argv[++i]);
        else if( 0 == strcmp(argv[i], "--opens") ) opens_expected = atoi(argv[++i]);
        else if( 0 == strcmp(argv[i], "--pools") ) pools = atoi(argv[++i]);
        else if( 0 == strcmp(argv[i], "--direct") ) direct = atoi(argv[++i]);
        else if( 0 == strcmp(argv[i], "--stop-in-flight") ) stop_after = atoi(argv[++i]);
        else if( 0 == strcmp(argv[i], "--stop-asked") ) stop_asked = atoi(argv[++i]);
        else if( 0 == strcmp(argv[i], "-F") ) {
            const char *spec = argv[++i], *colon = strchr(spec, ':');
            int k;
            for( k = 0; k < F_KINDS; k++ ) {
                if( (NULL != colon) && ((size_t)(colon - spec) == strlen(fault_names[k])) && !strncmp(spec, fault_names[k], (size_t)(colon - spec)) ) break;
            }
            if( F_KINDS == k ) { fprintf(stderr, "-F %s: not a fault this test knows\n", spec); return 2; }
            fake.asked[k] += atoi(colon + 1);
            fake.left[k] = fake.asked[k];
        } else {
            fprintf(stderr, "%s: not an option this test knows\n", argv[i]);
            return 2;
        }
    }
    if( (shots < 2) || (nt < 1) || (pools < 1) || (call_timeout_ms < 1) ) {
        fprintf(stderr, "at least one task, two shots, one taskpool and a deadline\n");
        return 2;
    }
    if( (stop_asked > 0) && (0 == stop_after) ) stop_after = 1;
    if( direct_wake && ((0 == direct) || (slow_ms < 100)) ) {
        fprintf(stderr, "--direct-wake takes --direct and --slow-ms of 100 or more\n");
        return 1;
    }
    if( (stop_after > 0) && ((pools > 1) || (direct > 0) || (0 == slow_ms)) ) {
        fprintf(stderr, "--stop-in-flight takes one taskpool, no --direct, and --slow-ms\n");
        return 2;
    }
    if( wide && (WIDE_SHOTS != shots) ) { fprintf(stderr, "-W needs -s %d\n", WIDE_SHOTS); return 2; }
    if( NULL != target_file ) {
        FILE *f = fopen(target_file, "rb");
        long n;
        if( (NULL == f) || (0 != fseek(f, 0, SEEK_END)) || ((n = ftell(f)) < 0) || (0 != fseek(f, 0, SEEK_SET)) ) {
            fprintf(stderr, "%s cannot be read\n", target_file);
            return 2;
        }
        fake.target = (char*)calloc((size_t)n + 1, 1);
        if( fread(fake.target, 1, (size_t)n, f) != (size_t)n ) { fprintf(stderr, "%s cannot be read\n", target_file); return 2; }
        fclose(f);
    }

    /* Before the runtime starts: the calls the backend makes. */
    parsec_qpu_qrmi_test_calls(&fake_calls);
    threads_set = (NULL != getenv("RAYON_NUM_THREADS")) || (NULL != getenv("TOKIO_WORKER_THREADS"));

    {
        int64_t t;

        rc = parsec_tests_context_init(-1, PARSEC_TEST_THREAD_MULTIPLE, &pargc, &pargv, &parsec, &rank, &world);
        PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");
        if( world > 1 ) {
            if( 0 == rank ) fprintf(stderr, "qpu_qrmi_test runs on one process\n");
            parsec_tests_context_fini(&parsec);
            return 2;
        }
        nb_qpus = parsec_qpu_count();
        single  = (1 == nb_qpus) && (1 == pools);
        /* The list names a qrmi backend: the component set both libraries'
         * threads in parsec_init, before the runtime started its own (2 by
         * default), unless the environment set them already. */
        if( !threads_set ) {
            const char *rayon = getenv("RAYON_NUM_THREADS"), *tokio = getenv("TOKIO_WORKER_THREADS");
            if( (NULL == rayon) || (NULL == tokio) || strcmp(rayon, "2") || strcmp(tokio, "2") ) {
                fprintf(stderr, "qpu_qrmi_test: the threads of the libraries are %s and %s after parsec_init, want 2 and 2\n",
                        (NULL != rayon) ? rayon : "(not set)", (NULL != tokio) ? tokio : "(not set)");
                errors++;
            }
        }
        for( int p = 0; (0 == stop_after) && (p < pools); p++ ) {
            const int before = nb_ok + nb_cancelled;

            run_pool(parsec, nt);
            if( nb_ok + nb_cancelled - before != nt ) {
                fprintf(stderr, "%d tasks checked, want %d\n", nb_ok + nb_cancelled - before, nt);
                errors++;
            }
            /* Not with --deny-ms either: a job refused at its first asking
             * compiled its circuit then, and the asking that is taken finds
             * it compiled. */
            if( single && (0 == faults_asked()) && (0 == slow_ms) && (0 == deny_ms) && (nb_first != nb_circuits(nt)) ) {
                fprintf(stderr, "%d results say their job compiled the circuit, want one per circuit\n", nb_first);
                errors++;
            }
            /* The devices count from the start of the context. */
            executed += (uint64_t)nt;
            errors += check_service(nt, batching, single, executed, expect_down && (0 == p), expect_back && (0 == p));
            if( p + 1 < pools ) {
                /* Stopped by hand: the next taskpool brings the service up
                 * again, from a worker, and the backends are opened again. */
                const int abandoned = parsec_qpu_service_fini();
                if( 0 != abandoned ) {
                    fprintf(stderr, "qpu_qrmi_test: %d task(s) were still with the QPU service\n", abandoned);
                    errors++;
                }
            }
        }
        if( stop_after > 0 ) {
            errors += run_pool(parsec, nt);
            goto stopped;
        }
        if( (slow_ms > 0) && (0 == stalls_asked()) && (slow_ms + slow_ms * jitter_pct / 100 < call_timeout_ms * 9 / 10) ) {
            /* Every call well within its deadline: none was late, refused
             * or withdrawn. */
            parsec_qpu_qrmi_stats_t q;

            parsec_qpu_qrmi_stats(&q);
            if( (0 != q.calls_late) || (0 != q.calls_refused) || (0 != q.calls_withdrawn) ) {
                fprintf(stderr, "qpu_qrmi_test: calls of %d ms with a deadline of %d ms: %llu late, %llu refused, %llu withdrawn\n",
                        slow_ms, call_timeout_ms, ULL(q.calls_late), ULL(q.calls_refused), ULL(q.calls_withdrawn));
                errors++;
            }
        }
        if( direct > 0 ) errors += run_direct(direct);
        /* The end of the context: at most two deadlines for the progress
         * threads, all at once, and one per QPU to close its backend. */
        t = parsec_qpu_now_ns();
        rc = parsec_tests_context_fini(&parsec);
        PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
        t = parsec_qpu_now_ns() - t;
        if( verbose ) printf("the context ended in %.1f ms\n", 1e-6 * (double)t);
        if( t > MS_NS((2 + nb_qpus) * call_timeout_ms + 2000) ) {
            fprintf(stderr, "qpu_qrmi_test: the end of the context took %.1f ms, more than %d deadlines of %d ms and 2 s\n",
                    1e-6 * (double)t, 2 + nb_qpus, call_timeout_ms);
            errors++;
        }
    }

  stopped:
    /* Every stalled call goes, and every backend thread left to itself
     * frees its handle. */
    pthread_mutex_lock(&fake.lock);
    fake.let_go = 1;
    pthread_cond_broadcast(&fake.go);
    pthread_mutex_unlock(&fake.lock);
    {
        const int64_t give_up = parsec_qpu_now_ns() + MS_NS(30000 + stall_ms);
        parsec_qpu_qrmi_stats_t q;
        int open, closes;
        do {
            fake_sleep_ms(10);
            pthread_mutex_lock(&fake.lock);
            open   = fake.handles + fake.stalled_now;
            closes = fake.closes;
            pthread_mutex_unlock(&fake.lock);
            /* The thread that freed a handle counts it just after. */
            parsec_qpu_qrmi_stats(&q);
            if( q.handles_freed < (uint64_t)closes ) open++;
        } while( (open > 0) && (parsec_qpu_now_ns() < give_up) );
    }

    /* Read as the workers write them: after --stop-in-flight they still run. */
    errors += parsec_atomic_fetch_add_int32(&nb_errors, 0);
    errors += check_backend(nt, batching, (NULL != target_file) ? 1 : 0, single);
    free(fake.target);

    printf("qpu_qrmi_test: %d tasks, %d with outcomes, %d cancelled: %s\n", nt * pools,
           parsec_atomic_fetch_add_int32(&nb_ok, 0), parsec_atomic_fetch_add_int32(&nb_cancelled, 0),
           errors ? "FAILED" : "passed");
    if( stop_after > 0 ) {
        /* The taskpool was never completed, so the runtime cannot end. */
        fflush(NULL);
        _exit(errors ? 1 : 0);
    }
    return errors ? 1 : 0;
}
