/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

#include "parsec/parsec_config.h"
#include "parsec/parsec_internal.h"
#include "parsec/constants.h"
#include "parsec/utils/mca_param.h"
#include "parsec/utils/debug.h"
#include "parsec/utils/output.h"
#include "parsec/mca/device/device.h"
#include "parsec/mca/device/qpu/device_qpu_internal.h"
#include "parsec/mca/device/qpu/device_qpu_qiskit.h"

#include <stdlib.h>
#include <string.h>

/**
 * The QPU component.
 *
 * It registers the parameters of the QPU layer and, when device_qpu_enabled
 * is set, reads the list of the QPUs of the run (device_qpu_list.c), offers
 * the device layer one module of type PARSEC_DEV_QPU for each of them
 * (device_qpu_module.c) and lets task bodies use the QPU service
 * (device_qpu_progress.c) in the context being initialized.
 *
 * The life of the service does not follow open and close here. The backend
 * of a QPU is opened when its module is attached, on the rank that owns it;
 * the progress threads start with the first submission; and all of it is
 * stopped from a parsec_context_at_fini() callback, which runs before the
 * workers are joined and long before the device layer closes its
 * components. What close has left to do is take the modules out of the
 * runtime.
 */

static int device_qpu_component_open(void);
static int device_qpu_component_close(void);
static int device_qpu_component_query(mca_base_module_2_0_0_t **module, int *priority);
static int device_qpu_component_register(void);

parsec_qpu_params_t parsec_qpu_params = {
    .enabled                = 0,
    .devices                = NULL,
    .backend                = NULL,
    .allow_hardware         = 0,
    .owner_rank             = 0,
    .max_outstanding        = 8,
    .max_batch              = 1,
    .poll_max_ms            = 1000,
    .verbose                = -1,
    .submit_interval_ms     = 0,
    .max_retries            = 2,
    .job_timeout_ms         = 0,
    .unavailable_timeout_ms = 60000,
    .retry_backoff_ms       = 100,
    .mock_seed              = 1,
    .mock_delay_seed        = 0,
    .mock_slots             = 4,
    .mock_delay             = NULL,
    .mock_queue_delay       = NULL,
    .mock_job_delay         = NULL,
    .mock_max_circuits      = 64,
    .mock_submit_delay      = 0,
    .mock_faults            = NULL,
    .mock_threads           = 2,
    .mock_max_qubits        = 24,
    .adapter_address        = NULL,
    .adapter_timeout_ms     = 60000,
    .bind                   = NULL,
    .bind_first_weight      = NULL,
    .bind_job_us            = 0,
    .bind_first_us          = 0,
    .circuits_kept          = 4096,
    .mock_first_delay       = NULL,
    .mock_keep_circuits     = 0,
    .qrmi_threads           = 2,
    .qrmi_call_timeout_ms   = 20000
};

int parsec_qpu_output_stream = -1;

parsec_device_base_component_t parsec_device_qpu_component = {
    {
        PARSEC_DEVICE_BASE_VERSION_2_0_0,

        /* Component name and version */
        "qpu",
        "",
        PARSEC_VERSION_MAJOR,
        PARSEC_VERSION_MINOR,

        /* Component open and close functions */
        device_qpu_component_open,
        device_qpu_component_close,
        device_qpu_component_query,
        device_qpu_component_register,
        "", /*< no reserve */
    },
    {
        /* The component has no metadata */
        MCA_BASE_METADATA_PARAM_NONE,
        "", /*< no reserve */
    },
    NULL
};

mca_base_component_t *device_qpu_static_component(void)
{
    return (mca_base_component_t*)&parsec_device_qpu_component;
}

void parsec_qpu_register_params(void)
{
    (void)parsec_mca_param_reg_int_name("device_qpu", "enabled",
                                        "Number of QPUs to use in the next PaRSEC context (0 disables QPU "
                                        "support). With device_qpu_devices, that list says how many there "
                                        "are, and this only has to be set",
                                        false, false, 0, &parsec_qpu_params.enabled);
    (void)parsec_mca_param_reg_string_name("device_qpu", "devices",
                                           "The QPUs of the run, when they are not all alike: entries separated "
                                           "by ';' or '|', each <backend>[@<rank>] [<key>=<value> ...]. The position of "
                                           "an entry is the number of its QPU, so the list has to be the same on "
                                           "every rank. A rank of -1 is the last one; without a rank the QPU is "
                                           "on device_qpu_owner_rank. Keys: max_outstanding, max_batch, "
                                           "submit_interval, job_timeout, max_retries, unavailable_timeout, which "
                                           "default to the parameters of those names; job and first, which default "
                                           "to device_qpu_bind_<key>; and for the mock: slots, "
                                           "delay, queue_delay, job_delay, first_delay, submit_delay, max_circuits, faults, "
                                           "threads, max_qubits, which default to device_qpu_mock_<key>; for the "
                                           "adapter: address, timeout, which default to device_qpu_adapter_<key>. Without a list "
                                           "there are device_qpu_enabled QPUs of device_qpu_backend",
                                           false, false, "", &parsec_qpu_params.devices);
    (void)parsec_mca_param_reg_string_name("device_qpu", "backend",
                                           "Backend that runs the quantum jobs of the QPUs that "
                                           "device_qpu_devices does not describe: mock, which runs in the "
                                           "process, samples the circuits exactly and reaches no quantum device; "
                                           "or adapter, the client of a separate program that runs the jobs "
                                           "(device_qpu_adapter_address)",
                                           false, false, "mock", &parsec_qpu_params.backend);
    (void)parsec_mca_param_reg_int_name("device_qpu", "allow_hardware",
                                        "Allow a backend that drives a physical quantum device. Without it such "
                                        "a backend refuses to open, so nothing reaches hardware by accident",
                                        false, false, 0, &parsec_qpu_params.allow_hardware);
    (void)parsec_mca_param_reg_int_name("device_qpu", "owner_rank",
                                        "Rank that owns the QPUs for which device_qpu_devices names none: it "
                                        "opens their backends and runs their jobs, and the quantum tasks that "
                                        "use them have to be placed there (-1: the last rank)",
                                        false, false, 0, &parsec_qpu_params.owner_rank);
    (void)parsec_mca_param_reg_int_name("device_qpu", "max_outstanding",
                                        "Most jobs kept at the backend of a QPU at the same time; further "
                                        "ones wait in the runtime, by task priority and then by arrival",
                                        false, false, 8, &parsec_qpu_params.max_outstanding);
    (void)parsec_mca_param_reg_string_name("device_qpu", "bind",
                                           "Which of the tasks that wait a QPU with a free place takes, among "
                                           "those that named no QPU: free, the first one it may run, by priority "
                                           "and then by arrival; or finish, where a task that costs more on this "
                                           "QPU than on another of the rank (the first job of its circuit here, "
                                           "or jobs that take longer here, jobs its backend holds ahead of it, or "
                                           "a submission interval) "
                                           "waits for the other one first, for as long as it costs more, and a QPU "
                                           "may stand idle beside it for as long; and a task that costs more on a "
                                           "QPU counts there as if it had come that much later; or width, as free "
                                           "but for a QPU whose last task had a circuit of another number of qubits: "
                                           "it takes the first task of that width and of the same priority among the "
                                           "first 64 that wait, when there is one, and a task passed over 16 times "
                                           "is taken next (tools/qpu/README.md)",
                                           false, false, "free", &parsec_qpu_params.bind);
    (void)parsec_mca_param_reg_string_name("device_qpu", "bind_first_weight",
                                           "With device_qpu_bind = finish: how much of what the first job of a "
                                           "circuit on a QPU is expected to add counts when QPUs are compared "
                                           "(1: all of it; 0: QPUs are compared as if no circuit were new to any)",
                                           false, false, "1", &parsec_qpu_params.bind_first_weight);
    (void)parsec_mca_param_reg_int_name("device_qpu", "bind_job",
                                        "With device_qpu_bind = finish: what a job is taken to need on a QPU, in "
                                        "microseconds, before that QPU has timed one of its own; it then counts "
                                        "as one job among those the QPU times (0: nothing is assumed, and until "
                                        "then the QPU is taken to be as fast as the fastest one that is known)",
                                        false, false, 0, &parsec_qpu_params.bind_job_us);
    (void)parsec_mca_param_reg_int_name("device_qpu", "bind_first",
                                        "With device_qpu_bind = finish: what the first job of a circuit on a "
                                        "QPU is taken to add, in microseconds, until that QPU has timed a first "
                                        "job (0: nothing is assumed, and it is taken to add what it adds on the "
                                        "other QPUs)",
                                        false, false, 0, &parsec_qpu_params.bind_first_us);
    (void)parsec_mca_param_reg_int_name("device_qpu", "circuits_kept",
                                        "With device_qpu_bind = finish: of how many circuits a QPU remembers "
                                        "that it ran them; the oldest is forgotten first. A circuit that is "
                                        "forgotten is a new one at its next job, and with more circuits in use "
                                        "than this the rule knows nothing of first jobs (0: none is kept)",
                                        false, false, 4096, &parsec_qpu_params.circuits_kept);
    (void)parsec_mca_param_reg_int_name("device_qpu", "max_batch",
                                        "Most tasks whose circuits go to the backend as one job (1: every task "
                                        "is its own job). Tasks share a job only when more of them wait than "
                                        "jobs can be submitted at that moment, and never beyond what the "
                                        "backend takes per job; no task is held back to fill one",
                                        false, false, 1, &parsec_qpu_params.max_batch);
    (void)parsec_mca_param_reg_int_name("device_qpu", "poll_max",
                                        "Longest time in milliseconds the progress thread sleeps without "
                                        "looking at its jobs again",
                                        false, false, 1000, &parsec_qpu_params.poll_max_ms);
    (void)parsec_mca_param_reg_int_name("device_qpu", "verbose",
                                        "Verbosity of the QPU layer (negative: use the verbosity of the devices)",
                                        false, false, -1, &parsec_qpu_params.verbose);
    (void)parsec_mca_param_reg_int_name("device_qpu", "submit_interval",
                                        "Shortest time in milliseconds between two submissions to the backend, "
                                        "whatever it answers (0: none), for providers that limit their rate",
                                        false, false, 0, &parsec_qpu_params.submit_interval_ms);
    (void)parsec_mca_param_reg_int_name("device_qpu", "max_retries",
                                        "Times the job of a task is submitted again after it failed or timed "
                                        "out, before the task completes with that status",
                                        false, false, 2, &parsec_qpu_params.max_retries);
    (void)parsec_mca_param_reg_int_name("device_qpu", "job_timeout",
                                        "Longest time in milliseconds a job of one task may stay at the backend, "
                                        "its time in the provider's queue included, before it is cancelled (0: no "
                                        "limit); a job that carries several tasks may stay that long for each",
                                        false, false, 0, &parsec_qpu_params.job_timeout_ms);
    (void)parsec_mca_param_reg_int_name("device_qpu", "unavailable_timeout",
                                        "Longest time in milliseconds the backend may take no job before the "
                                        "pending tasks complete as unavailable (0: no limit, they wait)",
                                        false, false, 60000, &parsec_qpu_params.unavailable_timeout_ms);
    (void)parsec_mca_param_reg_int_name("device_qpu", "retry_backoff",
                                        "Time in milliseconds before a submission the backend could not take "
                                        "is asked again; it doubles each time, up to 30 seconds",
                                        false, false, 100, &parsec_qpu_params.retry_backoff_ms);

    /* The mock backend */
    (void)parsec_mca_param_reg_int_name("device_qpu", "mock_seed",
                                        "Seed of everything the mock backend draws",
                                        false, false, 1, &parsec_qpu_params.mock_seed);
    (void)parsec_mca_param_reg_int_name("device_qpu", "mock_delay_seed",
                                        "Seed of the times the mock backend draws, apart from its samples, so "
                                        "that a run can be repeated with other times and the same answers "
                                        "(0: device_qpu_mock_seed)",
                                        false, false, 0, &parsec_qpu_params.mock_delay_seed);
    (void)parsec_mca_param_reg_int_name("device_qpu", "mock_slots",
                                        "Jobs the mock backend runs at the same time; further ones queue "
                                        "inside it, as they would at a provider",
                                        false, false, 4, &parsec_qpu_params.mock_slots);
    (void)parsec_mca_param_reg_string_name("device_qpu", "mock_delay",
                                           "Time one circuit of a job runs on the mock backend: const:<us>, "
                                           "uniform:<min us>:<max us>, exp:<mean us>, "
                                           "lognormal:<median us>:<sigma>, or replay:<file of delays in us, one "
                                           "per line>; drawn per circuit from the seed, the key of the "
                                           "evaluation and the attempt. A job runs for the sum over its "
                                           "circuits, plus device_qpu_mock_job_delay",
                                           false, false, "const:1000", &parsec_qpu_params.mock_delay);
    (void)parsec_mca_param_reg_string_name("device_qpu", "mock_first_delay",
                                           "Mock backend: time a circuit adds to its job when this mock had not "
                                           "taken that circuit before, as a simulator that compiles a circuit at "
                                           "its first job; it takes what device_qpu_mock_delay takes. Not set: "
                                           "nothing, and the mock does not keep track of circuits",
                                           false, false, "", &parsec_qpu_params.mock_first_delay);
    (void)parsec_mca_param_reg_int_name("device_qpu", "mock_keep_circuits",
                                        "Mock backend: keep the circuits a mock took for the life of the "
                                        "process, across starts of the service, for the next mock of the same "
                                        "QPU, as an adapter that outlives its client; and say which they are "
                                        "(device_qpu_bind = finish fills its table from them) and whether a job "
                                        "was the first of its circuit. 0: a mock starts with none",
                                        false, false, 0, &parsec_qpu_params.mock_keep_circuits);
    (void)parsec_mca_param_reg_string_name("device_qpu", "mock_job_delay",
                                           "Time every job runs on the mock backend whatever it carries, on top "
                                           "of the time of its circuits: what a provider spends per job. It "
                                           "takes what device_qpu_mock_delay takes, and is drawn per job",
                                           false, false, "const:0", &parsec_qpu_params.mock_job_delay);
    (void)parsec_mca_param_reg_int_name("device_qpu", "mock_max_circuits",
                                        "Circuits the mock backend takes in one job",
                                        false, false, 64, &parsec_qpu_params.mock_max_circuits);
    (void)parsec_mca_param_reg_int_name("device_qpu", "mock_submit_delay",
                                        "Time in microseconds the mock backend takes to answer a submission, "
                                        "as a provider takes a round trip to; the thread that submits is held "
                                        "that long",
                                        false, false, 0, &parsec_qpu_params.mock_submit_delay);
    (void)parsec_mca_param_reg_string_name("device_qpu", "mock_queue_delay",
                                           "Time a job waits on the mock backend, once it has a slot, before it "
                                           "runs; it models the queue of the provider and takes what "
                                           "device_qpu_mock_delay takes",
                                           false, false, "const:0", &parsec_qpu_params.mock_queue_delay);
    (void)parsec_mca_param_reg_string_name("device_qpu", "mock_faults",
                                           "Faults the mock backend injects: none, or a comma-separated list of "
                                           "<fault>:<rule>=<value>, with fault one of fail, hang, unavailable, "
                                           "lost, reject, noresult, duplicate, late, cancelled and rule one of p "
                                           "(probability), first (attempts), every (submissions), key, for "
                                           "(milliseconds since the backend was opened)",
                                           false, false, "none", &parsec_qpu_params.mock_faults);
    (void)parsec_mca_param_reg_int_name("device_qpu", "mock_threads",
                                        "Helper threads of the mock backend, which compute the samples of "
                                        "the jobs it holds",
                                        false, false, 2, &parsec_qpu_params.mock_threads);
    (void)parsec_mca_param_reg_int_name("device_qpu", "mock_max_qubits",
                                        "Widest circuit the mock backend takes, at most 30; sampling n qubits "
                                        "takes 2^(n+4) bytes per helper thread",
                                        false, false, 24, &parsec_qpu_params.mock_max_qubits);
    (void)parsec_mca_param_reg_string_name("device_qpu", "adapter_address",
                                           "Where the adapter backend finds its adapter, the separate program that "
                                           "runs the jobs: the path of the Unix-domain socket it listens on "
                                           "(tools/qpu/README.md). A QPU of device_qpu_devices may name its own "
                                           "with address=",
                                           false, false, "", &parsec_qpu_params.adapter_address);
    (void)parsec_mca_param_reg_int_name("device_qpu", "adapter_timeout",
                                        "Longest the adapter backend waits for the answer to one request, in "
                                        "milliseconds, before it takes the adapter for out of reach and connects "
                                        "again. Preparing a circuit is one request, and may take the adapter the "
                                        "time of a transpilation",
                                        false, false, 60000, &parsec_qpu_params.adapter_timeout_ms);
#if defined(PARSEC_HAVE_QPU_QRMI)
    (void)parsec_mca_param_reg_int_name("device_qpu", "qrmi_threads",
                                        "qrmi backend: threads of Qiskit's transpiler (RAYON_NUM_THREADS) and "
                                        "of QRMI's runtime (TOKIO_WORKER_THREADS), each set in parsec_init when the "
                                        "list of QPUs names a qrmi backend, unless the environment sets it already. Both "
                                        "libraries take as many threads as the node has cores otherwise",
                                        false, false, 2, &parsec_qpu_params.qrmi_threads);
    (void)parsec_mca_param_reg_int_name("device_qpu", "qrmi_call_timeout",
                                        "qrmi backend: longest time in milliseconds the runtime waits for one call "
                                        "to QRMI (a start, a question about a task, the target) before it takes "
                                        "it for unanswered; QRMI sets no limit of its own. A QPU of "
                                        "device_qpu_devices may set its own with call_timeout=",
                                        false, false, 20000, &parsec_qpu_params.qrmi_call_timeout_ms);
#endif  /* defined(PARSEC_HAVE_QPU_QRMI) */
}

static int device_qpu_component_register(void)
{
    parsec_qpu_register_params();
    /* Not requested: leave the component out, as the other devices do. */
    return (0 == parsec_qpu_params.enabled) ? MCA_ERROR : MCA_SUCCESS;
}

static int device_qpu_component_open(void)
{
    const char *why = NULL;

    if( 0 == parsec_qpu_params.enabled ) {
        return MCA_ERROR;
    }
    if( PARSEC_SUCCESS != parsec_qpu_list_set(parsec_qpu_params.devices, parsec_qpu_params.enabled,
                                              parsec_qpu_params.backend, &why) ) {
        /* Not a part of it: a list that is half understood would give a run
         * other QPUs than the ones that were asked for. */
        parsec_warning("QPU: device_qpu_devices cannot be read (%s); quantum tasks cannot run in this context", why);
        parsec_qpu_service_refuse("device_qpu_devices cannot be read");
        return MCA_ERROR;
    }
#if defined(PARSEC_HAVE_QPU_QRMI)
    /* Qiskit's transpiler and QRMI's runtime size their thread pools from the
     * environment. It is set here, in parsec_init and before the runtime
     * starts its threads, as setenv() is not safe beside a getenv() of
     * another thread; and only when a QPU of the list is a qrmi one. */
    for( int q = 0; q < parsec_qpu_list_size(); q++ ) {
        const char *name = parsec_qpu_list_backend(q);
        if( (NULL != name) && ((0 == strcmp(name, "qrmi")) || (0 == strcmp(name, "qrmi_test"))) ) {
            parsec_qpu_qk_threads(parsec_qpu_params.qrmi_threads);
            break;
        }
    }
#endif  /* defined(PARSEC_HAVE_QPU_QRMI) */
    parsec_qpu_output_stream = parsec_device_output;
    if( parsec_qpu_params.verbose >= 0 ) {
        parsec_qpu_output_stream = parsec_output_open(NULL);
        parsec_output_set_verbosity(parsec_qpu_output_stream, parsec_qpu_params.verbose);
    }
    if( PARSEC_SUCCESS != parsec_qpu_service_enable() ) {
        /* The backend that was asked for may not be used. A task that
         * submits a quantum job in this context is told so. */
        if( parsec_qpu_output_stream != parsec_device_output ) {
            parsec_output_close(parsec_qpu_output_stream);
        }
        parsec_qpu_output_stream = -1;
        parsec_qpu_list_free();
        return MCA_ERROR;
    }
    return MCA_SUCCESS;
}

/* One module per QPU of the list, on every rank: see device_qpu_module.c for
 * which of them a rank attaches. */
static int device_qpu_component_query(mca_base_module_t **module, int *priority)
{
    void *modules;

    *module   = NULL;
    *priority = 0;
    parsec_device_qpu_component.modules = parsec_qpu_module_new(&parsec_device_qpu_component);
    if( NULL == parsec_device_qpu_component.modules ) {
        return MCA_ERROR;
    }
    /* As the other device components do: the module type should be
     * const mca_base_module_t **. */
    modules   = parsec_device_qpu_component.modules;
    *module   = (mca_base_module_t*)modules;
    *priority = 10;
    return MCA_SUCCESS;
}

/* Called when the device layer is finalized, after the workers are gone, or
 * right after the query when it gave no module. The service was stopped
 * before (see the top of this file). */
static int device_qpu_component_close(void)
{
    if( NULL != parsec_device_qpu_component.modules ) {
        parsec_qpu_module_free(parsec_device_qpu_component.modules);
        parsec_device_qpu_component.modules = NULL;
    }
    parsec_qpu_list_free();
    return MCA_SUCCESS;
}
