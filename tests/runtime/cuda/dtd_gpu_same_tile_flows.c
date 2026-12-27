/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

/**
 * A DTD task that runs on a GPU and names the same tile in several of its flows.
 *
 * The task is one user of that tile: the tile is loaded once, every flow gets
 * the same memory on the device, and what one flow writes is the next version
 * of the tile. dsl/dtd/dtd_test_same_tile_flows checks this on the host.
 *
 * For each way of naming the tiles (see patterns[]) and on many tiles, a task
 * on the host sets the tiles, then come on the GPUs
 *
 *     [a writer [, a reader]]   the task under test   [a writer]
 *
 * and a task on the host that reads the tiles. In half of the runs that task is
 * inserted at once, and in the others only when everything before it is done.
 * Every write adds one to the tile, so each task knows the value it has to find.
 */

#include "parsec/runtime.h"
#include "tests/tests_data.h"
#include "parsec/mca/device/device.h"
#include "parsec/interfaces/dtd/insert_function.h"
#include "parsec/utils/debug.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(PARSEC_HAVE_MPI)
#include <mpi.h>
#endif  /* defined(PARSEC_HAVE_MPI) */

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
#include <cuda_runtime.h>
#include "parsec/mca/device/device_gpu.h"
#endif  /* defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) */

#define ARRAY_LEN    8
#define MAX_FLOWS    3
#define NB_SEQUENCES 24
#define MAX_TASKS    (4 * NB_SEQUENCES)

/* One letter per flow. On its first tile, r reads, w reads and writes, o only
 * writes; R and W read, and read and write, its second tile. The first two are
 * the tasks around the one under test. */
static const char *patterns[] = {
    "r", "w",
    "rr", "rw", "wr", "ww", "ro", "or",
    "rwr", "rww", "orr", "rWr", "WrW"
};
#define NB_PATTERNS ((int)(sizeof(patterns) / sizeof(patterns[0])))

static int flow_tile(char flow)   { return isupper((unsigned char)flow) ? 1 : 0; }
static int flow_writes(char flow) { return 'r' != tolower((unsigned char)flow); }

/* What a task on a GPU has to find, and what was wrong with it. */
typedef struct {
    const char *pattern;
    double      expected[2];
    int         nb_runs, wrong_pointers, wrong_values;
} gpu_task_record_t;

static gpu_task_record_t records[MAX_TASKS];
static int TILE_FULL;
static volatile int32_t nb_wrong_on_host;

static int init_on_host(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    double *host_array;
    (void)es;
    parsec_dtd_unpack_args(this_task, &host_array);
    for( int elem = 0; elem < ARRAY_LEN; elem++ ) host_array[elem] = 0;
    return PARSEC_HOOK_RETURN_DONE;
}

static int check_on_host(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    double *host_array, expected;
    (void)es;
    parsec_dtd_unpack_args(this_task, &expected, &host_array);
    for( int elem = 0; elem < ARRAY_LEN; elem++ ) {
        if( host_array[elem] != expected ) {
            parsec_atomic_fetch_inc_int32(&nb_wrong_on_host);
            break;
        }
    }
    return PARSEC_HOOK_RETURN_DONE;
}

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
/* Look at every flow first, then write each tile it writes, once, through the
 * first flow that may. */
static int body_on_cuda(parsec_device_gpu_module_t *gpu_device,
                        parsec_gpu_task_t *gpu_task,
                        parsec_gpu_exec_stream_t *gpu_stream)
{
    parsec_task_t *this_task = gpu_task->ec;
    double *dev_array[MAX_FLOWS], *memory_of_tile[2] = {NULL, NULL}, staging[ARRAY_LEN];
    int record_index, written[2] = {0, 0};
    (void)gpu_device; (void)gpu_stream;

    parsec_dtd_unpack_args(this_task, &record_index);
    gpu_task_record_t *record = &records[record_index];

    record->nb_runs++;
    for( int flow = 0; '\0' != record->pattern[flow]; flow++ ) {
        const int which = flow_tile(record->pattern[flow]);
        dev_array[flow] = parsec_dtd_get_dev_ptr(this_task, flow);
        if( NULL == memory_of_tile[which] ) memory_of_tile[which] = dev_array[flow];
        if( (NULL == dev_array[flow]) || (memory_of_tile[which] != dev_array[flow]) ) {
            record->wrong_pointers++;
            return PARSEC_HOOK_RETURN_DONE;
        }
        cudaMemcpy(staging, dev_array[flow], sizeof(staging), cudaMemcpyDeviceToHost);
        if( (staging[0] != record->expected[which]) || (staging[ARRAY_LEN - 1] != record->expected[which]) ) {
            record->wrong_values++;
        }
    }
    for( int flow = 0; '\0' != record->pattern[flow]; flow++ ) {
        const int which = flow_tile(record->pattern[flow]);
        if( !flow_writes(record->pattern[flow]) || written[which] ) continue;
        written[which] = 1;
        for( int elem = 0; elem < ARRAY_LEN; elem++ ) staging[elem] = record->expected[which] + 1;
        cudaMemcpy(dev_array[flow], staging, sizeof(staging), cudaMemcpyHostToDevice);
    }
    return PARSEC_HOOK_RETURN_DONE;
}

static int flow_access(const char *pattern, int flow, int pushout)
{
    const char access = tolower((unsigned char)pattern[flow]);
    return TILE_FULL | (0 == flow ? PARSEC_AFFINITY : 0) |
           (('r' == access) ? PARSEC_INPUT : ('w' == access) ? PARSEC_INOUT : PARSEC_OUTPUT) |
           ((pushout && ('r' != access)) ? PARSEC_PUSHOUT : 0);
}

static parsec_task_class_t *new_gpu_task_class(parsec_taskpool_t *dtd_tp, const char *pattern, int pushout)
{
    parsec_task_class_t *tc;
#define FLOW(flow) PASSED_BY_REF, flow_access(pattern, (flow), pushout)
    switch( strlen(pattern) ) {
    case 1:
        tc = parsec_dtd_create_task_class(dtd_tp, pattern, sizeof(int), PARSEC_VALUE,
                                          FLOW(0), PARSEC_DTD_ARG_END);
        break;
    case 2:
        tc = parsec_dtd_create_task_class(dtd_tp, pattern, sizeof(int), PARSEC_VALUE,
                                          FLOW(0), FLOW(1), PARSEC_DTD_ARG_END);
        break;
    default:
        tc = parsec_dtd_create_task_class(dtd_tp, pattern, sizeof(int), PARSEC_VALUE,
                                          FLOW(0), FLOW(1), FLOW(2), PARSEC_DTD_ARG_END);
        break;
    }
#undef FLOW
    parsec_dtd_task_class_add_chore(dtd_tp, tc, PARSEC_DEV_CUDA, body_on_cuda);
    return tc;
}

/* Insert a task on tiles[], which hold value[], and update value[] with what it does. */
static void insert_gpu_task(parsec_taskpool_t *dtd_tp, parsec_task_class_t *tc, const char *pattern,
                            parsec_dtd_tile_t **tiles, double *value, int *nb_records)
{
    const int index = (*nb_records)++;
    int written[2] = {0, 0};

    memset(&records[index], 0, sizeof(records[index]));
    records[index].pattern = pattern;
    records[index].expected[0] = value[0];
    records[index].expected[1] = value[1];
#define FLOW(flow) PARSEC_DTD_EMPTY_FLAG, tiles[flow_tile(pattern[flow])]
    switch( strlen(pattern) ) {
    case 1:
        parsec_dtd_insert_task_with_task_class(dtd_tp, tc, 0, PARSEC_DEV_CUDA, PARSEC_DTD_EMPTY_FLAG, &index,
                                               FLOW(0), PARSEC_DTD_ARG_END);
        break;
    case 2:
        parsec_dtd_insert_task_with_task_class(dtd_tp, tc, 0, PARSEC_DEV_CUDA, PARSEC_DTD_EMPTY_FLAG, &index,
                                               FLOW(0), FLOW(1), PARSEC_DTD_ARG_END);
        break;
    default:
        parsec_dtd_insert_task_with_task_class(dtd_tp, tc, 0, PARSEC_DEV_CUDA, PARSEC_DTD_EMPTY_FLAG, &index,
                                               FLOW(0), FLOW(1), FLOW(2), PARSEC_DTD_ARG_END);
        break;
    }
#undef FLOW
    for( int flow = 0; '\0' != pattern[flow]; flow++ ) {
        const int which = flow_tile(pattern[flow]);
        if( flow_writes(pattern[flow]) && !written[which] ) {
            value[which] += 1;
            written[which] = 1;
        }
    }
}

/* Returns the number of tasks that did not find what they had to. */
static int run_pattern(parsec_context_t *parsec, const char *pattern, int late_host_reader, int pushout)
{
    parsec_dtd_tile_t *tiles[NB_SEQUENCES][2];
    double value[NB_SEQUENCES][2];
    int nb_records = 0, nb_wrong = 0;

    parsec_taskpool_t *dtd_tp = parsec_dtd_taskpool_new();
    parsec_context_add_taskpool(parsec, dtd_tp);
    parsec_context_start(parsec);

    parsec_task_class_t *init_tc = parsec_dtd_create_task_class(dtd_tp, "init",
            PASSED_BY_REF, PARSEC_OUTPUT | TILE_FULL | PARSEC_AFFINITY,
            PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(dtd_tp, init_tc, PARSEC_DEV_CPU, init_on_host);
    parsec_task_class_t *check_tc = parsec_dtd_create_task_class(dtd_tp, "check",
            sizeof(double), PARSEC_VALUE,
            PASSED_BY_REF, PARSEC_INPUT | TILE_FULL | PARSEC_AFFINITY,
            PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(dtd_tp, check_tc, PARSEC_DEV_CPU, check_on_host);
    parsec_task_class_t *reader_tc = new_gpu_task_class(dtd_tp, "r", 0);
    parsec_task_class_t *writer_tc = new_gpu_task_class(dtd_tp, "w", 0);
    parsec_task_class_t *tested_tc = new_gpu_task_class(dtd_tp, pattern, pushout);

    nb_wrong_on_host = 0;
    for( int sequence = 0; sequence < NB_SEQUENCES; sequence++ ) {
        const int before = sequence % 3, after = (sequence / 3) % 2;

        for( int which = 0; which < 2; which++ ) {
            tiles[sequence][which] = parsec_dtd_tile_new(dtd_tp, 0);
            value[sequence][which] = 0;
            parsec_dtd_insert_task_with_task_class(dtd_tp, init_tc, 0, PARSEC_DEV_CPU,
                    PARSEC_DTD_EMPTY_FLAG, tiles[sequence][which], PARSEC_DTD_ARG_END);
        }
        if( before >= 1 ) insert_gpu_task(dtd_tp, writer_tc, "w", tiles[sequence], value[sequence], &nb_records);
        if( before == 2 ) insert_gpu_task(dtd_tp, reader_tc, "r", tiles[sequence], value[sequence], &nb_records);
        insert_gpu_task(dtd_tp, tested_tc, pattern, tiles[sequence], value[sequence], &nb_records);
        if( after )       insert_gpu_task(dtd_tp, writer_tc, "w", tiles[sequence], value[sequence], &nb_records);
    }
    if( late_host_reader ) parsec_taskpool_wait(dtd_tp);
    for( int sequence = 0; sequence < NB_SEQUENCES; sequence++ ) {
        for( int which = 0; which < 2; which++ ) {
            parsec_dtd_insert_task_with_task_class(dtd_tp, check_tc, 0, PARSEC_DEV_CPU,
                    PARSEC_DTD_EMPTY_FLAG, &value[sequence][which],
                    PARSEC_DTD_EMPTY_FLAG, tiles[sequence][which], PARSEC_DTD_ARG_END);
            parsec_dtd_data_flush(dtd_tp, tiles[sequence][which]);
        }
    }
    parsec_taskpool_wait(dtd_tp);
    parsec_context_wait(parsec);
    parsec_dtd_task_class_release(dtd_tp, init_tc);
    parsec_dtd_task_class_release(dtd_tp, check_tc);
    parsec_dtd_task_class_release(dtd_tp, reader_tc);
    parsec_dtd_task_class_release(dtd_tp, writer_tc);
    parsec_dtd_task_class_release(dtd_tp, tested_tc);
    parsec_taskpool_free(dtd_tp);

    for( int index = 0; index < nb_records; index++ ) {
        if( (1 == records[index].nb_runs) && (0 == records[index].wrong_pointers) &&
            (0 == records[index].wrong_values) ) continue;
        if( 0 == nb_wrong++ ) {
            printf("pattern %s%s%s: task %s ran %d time(s), with %d wrong pointer(s) and %d wrong value(s)\n",
                   pattern, late_host_reader ? ", late host reader" : "", pushout ? ", pushout" : "",
                   records[index].pattern, records[index].nb_runs, records[index].wrong_pointers,
                   records[index].wrong_values);
        }
    }
    if( 0 != nb_wrong_on_host ) {
        printf("pattern %s%s%s: %d tiles do not hold their final value on the host\n",
               pattern, late_host_reader ? ", late host reader" : "", pushout ? ", pushout" : "", nb_wrong_on_host);
    }
    return nb_wrong + nb_wrong_on_host;
}
#endif  /* defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) */

int main(int argc, char **argv)
{
    int rank = 0, provided, nb_gpus = 0, nb_trials = 5, nb_wrong = 0;
    parsec_context_t *parsec;

#if defined(PARSEC_HAVE_MPI)
    MPI_Init_thread(&argc, &argv, MPI_THREAD_SERIALIZED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif  /* defined(PARSEC_HAVE_MPI) */
    (void)provided;

    parsec = parsec_init(-1, &argc, &argv);
    if( NULL == parsec ) exit(-1);
    /* -- -n <trials>: after the options of the runtime, which would not know it. */
    for( int arg_index = 1; arg_index + 1 < argc; arg_index++ ) {
        if( 0 == strcmp(argv[arg_index], "-n") ) nb_trials = atoi(argv[arg_index + 1]);
    }

    for( unsigned int dev_index = 0; dev_index < parsec_nb_devices; dev_index++ ) {
        if( PARSEC_DEV_CUDA == parsec_mca_device_get(dev_index)->type ) nb_gpus++;
    }
    if( nb_gpus < 1 ) {
        if( 0 == rank ) fprintf(stderr, "Warning: test disabled because it needs a CUDA device\n");
        parsec_fini(&parsec);
#if defined(PARSEC_HAVE_MPI)
        MPI_Finalize();
#endif  /* defined(PARSEC_HAVE_MPI) */
        /* A skip, not a pass: nothing was exercised (see SKIP_RETURN_CODE in tests/CMakeLists.txt). */
        return -PARSEC_ERR_DEVICE;
    }

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
    parsec_arena_datatype_t *array_adt = parsec_matrix_adt_new_rect(parsec_datatype_double_t, ARRAY_LEN, 1, ARRAY_LEN);
    parsec_dtd_attach_arena_datatype(parsec, array_adt, &TILE_FULL);
    for( int trial = 0; (trial < nb_trials) && (0 == nb_wrong); trial++ ) {
        for( int index = 0; index < NB_PATTERNS; index++ ) {
            for( int variant = 0; variant < 4; variant++ ) {
                nb_wrong += run_pattern(parsec, patterns[index], variant & 1, variant >> 1);
            }
        }
    }
    parsec_dtd_free_arena_datatype(parsec, TILE_FULL);
    printf("%d wrong observations for %d patterns\n", nb_wrong, NB_PATTERNS);
#endif  /* defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) */

    parsec_fini(&parsec);
#if defined(PARSEC_HAVE_MPI)
    MPI_Finalize();
#endif  /* defined(PARSEC_HAVE_MPI) */
    return (0 == nb_wrong) ? EXIT_SUCCESS : EXIT_FAILURE;
}
