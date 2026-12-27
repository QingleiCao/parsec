/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

#ifndef PARSEC_DEVICE_QPU_QISKIT_H_HAS_BEEN_INCLUDED
#define PARSEC_DEVICE_QPU_QISKIT_H_HAS_BEEN_INCLUDED

/**
 * @file
 * What the qrmi backend does with Qiskit's C library before and after QRMI
 * (device_qpu_qiskit.c): a target from what QRMI says of an IBM backend, a
 * native circuit compiled for it and written as OpenQASM 3, the input of a
 * Sampler job, and the counts in its result. Nothing here calls QRMI or
 * reaches a provider, so a test can drive all of it alone.
 *
 * Built with PARSEC_QPU_WITH_QRMI only. Not installed.
 */

#include "parsec/parsec_config.h"

#if defined(PARSEC_HAVE_QPU_QRMI)

#include "parsec/mca/device/qpu/device_qpu_internal.h"

BEGIN_C_DECLS

/** The name of the classical register every compiled circuit measures into:
 *  qubit i into its bit i. */
#define PARSEC_QPU_QK_REGISTER  "c"

/* ------------------------------------------------------------------------
 * The target
 * --------------------------------------------------------------------- */

typedef struct parsec_qpu_qk_target_s parsec_qpu_qk_target_t;

/** A target from the text qrmi_resource_target() gives for an IBM backend:
 *  {"configuration": ..., "properties": ...}, as qiskit-ibm-runtime's
 *  convert_to_target reads them, restricted to what a native circuit can
 *  need. See device_qpu_qiskit.c for what is kept. Returns PARSEC_SUCCESS,
 *  or an error with *why filled. */
PARSEC_DECLSPEC int parsec_qpu_qk_target_read(const char *text, size_t length, parsec_qpu_qk_target_t **target,
                                              char *why, size_t room);
PARSEC_DECLSPEC void parsec_qpu_qk_target_free(parsec_qpu_qk_target_t *target);

typedef struct parsec_qpu_qk_target_info_s {
    uint32_t nb_qubits;           /**< of the device */
    uint32_t nb_faulty;           /**< qubits left out: not operational */
    uint32_t nb_gate_entries;     /**< (gate, qubits) entries kept */
    uint32_t nb_gates_faulty;     /**< entries left out: a faulty qubit, or not operational */
    uint32_t nb_two_qubit;        /**< two-qubit entries kept */
    uint32_t nb_units_unknown;    /**< values whose unit is not a prefix that is known: not used */
    uint32_t max_shots;           /**< the configuration's max_shots, 0 when it does not say */
    char     name[64];            /**< backend_name */
    char     date[64];            /**< the properties' last_update_date, "" without properties */
    char     gates[96];           /**< the gates kept, by name */
} parsec_qpu_qk_target_info_t;

PARSEC_DECLSPEC void parsec_qpu_qk_target_info(const parsec_qpu_qk_target_t *target, parsec_qpu_qk_target_info_t *info);

/* ------------------------------------------------------------------------
 * A circuit compiled for a target
 * --------------------------------------------------------------------- */

typedef struct parsec_qpu_qk_compiled_s {
    char     *text;               /**< OpenQASM 3, with the device's qubits as $n */
    size_t    length;
    uint32_t  nb_params;          /**< slots of the native circuit */
    uint32_t  nb_inputs;          /**< inputs the text declares */
    uint32_t *inputs;             /**< their slots, increasing: the order of the values */
    uint32_t  nb_qubits;          /**< of the native circuit, and bits of the register */
    uint64_t  measured;           /**< parsec_qpu_circuit_measured() */
    int64_t   compile_ns;         /**< what lowering, transpiling and writing took */
} parsec_qpu_qk_compiled_t;

/** Lower a native circuit to Qiskit, transpile it for the target and write
 *  it. Every gate goes first, then a barrier on every qubit, then the
 *  measures. A slot becomes the input p<slot>, zero-padded to the width of
 *  the largest slot so that the order of the names is that of the slots.
 *  Only the slots the transpiled circuit still uses are inputs.
 *  qpy_path, when not NULL, receives the transpiled circuit as QPY (tests).
 *  Returns PARSEC_SUCCESS, PARSEC_ERR_NOT_SUPPORTED with *why when the
 *  circuit cannot be compiled for the target, or another error. */
PARSEC_DECLSPEC int parsec_qpu_qk_compile(const parsec_qpu_circuit_t *circuit, const parsec_qpu_qk_target_t *target,
                                          int optimization_level, int64_t seed, const char *qpy_path,
                                          parsec_qpu_qk_compiled_t *compiled, char *why, size_t room);
PARSEC_DECLSPEC void parsec_qpu_qk_compiled_fini(parsec_qpu_qk_compiled_t *compiled);

/* ------------------------------------------------------------------------
 * The Sampler's input and result
 * --------------------------------------------------------------------- */

/** One pub: a compiled circuit and nb_sets sets of values, each of the
 *  native circuit's nb_params values (the slots that are inputs are taken).
 *  A circuit with no input has one set, and values may be NULL. */
typedef struct parsec_qpu_qk_pub_s {
    const parsec_qpu_qk_compiled_t *compiled;
    const double *const            *values;
    uint32_t                        nb_sets;
} parsec_qpu_qk_pub_t;

/** The input of a Sampler job, as QRMI's own client writes it:
 *  {"pubs": [[text, values or null, shots], ...], "shots": n, "options": {},
 *  "version": 2, "support_qiskit": true}. One set is written as an array of
 *  values, several as an array of such arrays. Appended to *out.
 *  PARSEC_ERR_BAD_PARAM for a value that is not finite or a pub of no set
 *  or of several sets without inputs, PARSEC_ERR_OUT_OF_RESOURCE when
 *  memory ran out. */
PARSEC_DECLSPEC int parsec_qpu_qk_sampler_input(parsec_qpu_text_t *out, const parsec_qpu_qk_pub_t *pubs, int nb_pubs,
                                                uint32_t shots);

/** What a pub of a job is to give back. */
typedef struct parsec_qpu_qk_expect_s {
    uint32_t nb_sets;
    uint32_t shots;
    uint32_t nb_qubits;           /**< bits of the register */
    uint64_t measured;            /**< the bits that may be set */
} parsec_qpu_qk_expect_t;

/** The counts of one set of values of one pub. */
typedef struct parsec_qpu_qk_counts_s {
    uint32_t  nb;                 /**< distinct outcomes */
    uint64_t *pairs;              /**< nb (bits, count) pairs, by increasing bits */
} parsec_qpu_qk_counts_t;

/** Read the result of a Sampler job, as qiskit-ibm-runtime's RuntimeEncoder
 *  writes it (PrimitiveResult, SamplerPubResult, DataBin, BitArray, then
 *  base64 of zlib of a .npy of uint8), into the counts of every set of every
 *  pub, pub after pub: counts holds the sum of expect[].nb_sets. Nothing that
 *  is not exactly what was asked for is taken: the number of pubs, of sets
 *  and of shots, the width of the register, and no bit of a qubit that is
 *  not measured. Returns PARSEC_SUCCESS, or PARSEC_ERROR with *why and
 *  nothing to free. */
PARSEC_DECLSPEC int parsec_qpu_qk_decode(const char *text, size_t length, const parsec_qpu_qk_expect_t *expect,
                                         uint32_t nb_pubs, parsec_qpu_qk_counts_t *counts, char *why, size_t room);
PARSEC_DECLSPEC void parsec_qpu_qk_counts_fini(parsec_qpu_qk_counts_t *counts, uint32_t nb);

/* ------------------------------------------------------------------------
 * The QRMI calls of the backends (device_qpu_backend_qrmi.c)
 *
 * The qrmi backend makes them on QRMI itself. The qrmi_test backend makes
 * them on the calls a test program gives it with parsec_qpu_qrmi_test_calls,
 * and on nothing else: it never calls QRMI, it says it drives no device,
 * and it is not opened while no test has given it calls.
 * --------------------------------------------------------------------- */

/** What a call says. */
enum {
    PARSEC_QPU_QRMI_OK        = 0,
    PARSEC_QPU_QRMI_UNKNOWN   = 1,   /**< failed, and whether it had an effect is not known */
    PARSEC_QPU_QRMI_REFUSED   = 2,   /**< failed, and had no effect; of a question about a task,
                                      *   it says nothing of the task */
    PARSEC_QPU_QRMI_NOT_READY = 3,   /**< a result asked for before the task completed */
    PARSEC_QPU_QRMI_GONE      = 4,   /**< the task is not known (any more) */
    PARSEC_QPU_QRMI_DENIED    = 5    /**< the credentials were missing or rejected: no effect */
};

/** The state of a task, as QRMI says it. */
enum {
    PARSEC_QPU_QRMI_QUEUED    = 0,
    PARSEC_QPU_QRMI_RUNNING   = 1,
    PARSEC_QPU_QRMI_COMPLETED = 2,
    PARSEC_QPU_QRMI_FAILED    = 3,
    PARSEC_QPU_QRMI_CANCELLED = 4
};

typedef struct parsec_qpu_qrmi_calls_s {
    /** A handle on a resource: an IBM backend's name, and QRMI's name of its
     *  type ("ibm-quantum-compute-service", "ibm-quantum-system"). NULL on
     *  failure, with *why filled. */
    void *(*open)(const char *resource, const char *type, char *why, size_t room);
    void  (*close)(void *handle);
    /** {"configuration", "properties"} of the resource. */
    int   (*target)(void *handle, char **text);
    /** Start a Sampler task with this input; its name in *task_id. */
    int   (*start)(void *handle, const char *input, char **task_id);
    int   (*status)(void *handle, const char *task_id, int *state);
    /** The result of a completed task, as the service gives it. */
    int   (*result)(void *handle, const char *task_id, char **text);
    int   (*stop)(void *handle, const char *task_id);
    /** Free a string one of the calls above gave. */
    void  (*release)(char *text);
} parsec_qpu_qrmi_calls_t;

/* The two backends, for the table of device_qpu_progress.c. */
extern const parsec_qpu_backend_ops_t parsec_qpu_backend_qrmi_ops;
extern const parsec_qpu_backend_ops_t parsec_qpu_backend_qrmi_test_ops;

/** Give the qrmi_test backend its calls (NULL: none). To be called before
 *  parsec_init(), from the thread that will call it. Tests only. */
PARSEC_DECLSPEC void parsec_qpu_qrmi_test_calls(const parsec_qpu_qrmi_calls_t *calls);

/** What the qrmi backends did, all of them since the process started. */
typedef struct parsec_qpu_qrmi_stats_s {
    uint64_t opens;            /**< backends opened */
    uint64_t compiles;         /**< circuits compiled */
    uint64_t compile_failures; /**< circuits that could not be compiled: their jobs were refused */
    uint64_t compile_ns;       /**< time the compilations took */
    uint64_t cache_hits;       /**< circuits of jobs that were compiled already */
    uint64_t starts;           /**< tasks QRMI started */
    uint64_t circuits;         /**< circuit instances those tasks carried */
    uint64_t pubs;             /**< pubs they carried */
    uint64_t start_refused;    /**< starts refused: no task was created */
    uint64_t start_denied;     /**< starts whose credentials were refused: no task was created, and
                                *   the job is asked again later */
    uint64_t start_unknown;    /**< starts that failed without saying whether a task was created: one may
                                *   run, and be paid for, that nobody reads */
    uint64_t status_calls;     /**< questions about the state of a task */
    uint64_t status_errors;    /**< of them, those that got no answer */
    uint64_t lost;             /**< tasks whose state could not be read for too long: reported as failed */
    uint64_t results;          /**< results taken, one per circuit instance */
    uint64_t bad_results;      /**< results that could not be read: the job failed */
    uint64_t stops;            /**< tasks QRMI was asked to stop */
    /* The calls are made by a thread of each backend, and waited for until
     * device_qpu_qrmi_call_timeout (device_qpu_backend_qrmi.c, Threads). */
    uint64_t calls_late;       /**< calls not answered by their deadline: a state or a result taken for no
                                *   answer, a start kept under its tag, a target that did not come */
    uint64_t calls_refused;    /**< calls not made: the backend's thread was in a call past its deadline */
    uint64_t calls_withdrawn;  /**< calls not made: that thread had not taken them by their deadline */
    uint64_t late_answers;     /**< calls that returned after their deadline, to nobody but a start kept */
    uint64_t poll_unanswered;  /**< of the questions about a task (state or result), those late or not made */
    uint64_t starts_kept;      /**< starts past their deadline, kept under their job's tag */
    uint64_t starts_kept_taken;   /**< of them, the jobs taken by a submission asked again, with their task */
    uint64_t starts_kept_stopped; /**< of them, those that created a task after their job was given up:
                                   *   the task was stopped */
    uint64_t kept_wait_max_ns; /**< the longest a start kept waited, once returned with a task, for the
                                *   submission that took it */
    uint64_t stops_owed;       /**< stops put on the list of the backend's thread; stops counts those sent */
    uint64_t closed_held;      /**< backends closed while a call was inside QRMI: their thread was left to
                                *   send the stops and free the handle when the call returns */
    uint64_t handles_freed;    /**< QRMI handles freed */
    uint64_t call_wait_max_ns; /**< the longest a thread of the runtime waited for one call */
    uint64_t handovers;        /**< calls the backend's thread took */
    uint64_t handover_ns;      /**< from their hand-over to the start of the call, in all */
    uint64_t answered;         /**< calls answered by their deadline */
    uint64_t answer_ns;        /**< from their hand-over to their answer in the hands of who called, in all */
    uint64_t answer_call_ns;   /**< of that, the time inside QRMI */
} parsec_qpu_qrmi_stats_t;
PARSEC_DECLSPEC void parsec_qpu_qrmi_stats(parsec_qpu_qrmi_stats_t *stats);

/** Set RAYON_NUM_THREADS (Qiskit's transpiler) and TOKIO_WORKER_THREADS
 *  (QRMI's runtime) to `threads`, each unless the environment already sets
 *  it. Call before the first transpilation and the first QRMI handle, and
 *  before other threads may read the environment: setenv() is not safe
 *  beside a getenv() of another thread. */
PARSEC_DECLSPEC void parsec_qpu_qk_threads(int threads);

END_C_DECLS

#endif  /* defined(PARSEC_HAVE_QPU_QRMI) */

#endif  /* PARSEC_DEVICE_QPU_QISKIT_H_HAS_BEEN_INCLUDED */
