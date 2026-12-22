/*
 * gpu_noop.c: what PaRSEC spends on a GPU task, without a kernel. DTD tasks whose GPU body
 * returns at once (as py-parsec's NOOP_CHORE does), on tiles that are already on the device.
 *
 *   gpu_noop <cores> <tasks> <tiles> <flows: 1 or 3> <tile bytes>
 *
 * One warm-up pass brings every tile to the device; then each repetition inserts <tasks> tasks
 * and waits. Prints one CSV line per repetition: cores,tasks,tiles,flows,rep,us_per_task,on_gpu
 * -DUSE_HIP builds it for AMD GPUs.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "parsec.h"
#include "parsec/data_dist/matrix/two_dim_rectangle_cyclic.h"
#include "parsec/interfaces/dtd/insert_function.h"
#include "parsec/mca/device/device.h"
#include "parsec/mca/device/device_gpu.h"

#if defined(USE_HIP)
#define GPU PARSEC_DEV_HIP
#else
#define GPU PARSEC_DEV_CUDA
#endif

static volatile long ran = 0;   /* bodies run; one GPU has one manager at a time */

static int gpu_noop(parsec_device_gpu_module_t *d, parsec_gpu_task_t *t, parsec_gpu_exec_stream_t *s)
{
    (void)d; (void)t; (void)s;
    ran++;
    return PARSEC_HOOK_RETURN_DONE;
}

static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

#define TILE(M, n) \
    parsec_dtd_tile_of(&(M).super.super, (M).super.super.data_key(&(M).super.super, 0, (n)))

int main(int argc, char *argv[])
{
    if( argc < 6 ) { fprintf(stderr, "usage: gpu_noop cores tasks tiles flows bytes\n"); return 1; }
    int cores = atoi(argv[1]), tiles = atoi(argv[3]), flows = atoi(argv[4]);
    long ntasks = atol(argv[2]);
    int nb = atoi(argv[5]) / (int)sizeof(double), adt_id, reps = 6;
    parsec_matrix_block_cyclic_t M;
    parsec_datatype_t dtt;

    parsec_context_t *ctx = parsec_init(cores, NULL, NULL);
    int ngpu = 0;
    for( uint32_t i = 0; i < parsec_nb_devices; i++ )
        if( parsec_mca_device_get(i)->type & GPU ) ngpu++;
    if( 1 != ngpu ) { fprintf(stderr, "expected 1 GPU, found %d\n", ngpu); return 1; }

    parsec_matrix_block_cyclic_init(&M, PARSEC_MATRIX_DOUBLE, PARSEC_MATRIX_TILE, 0,
                                    nb, 1, nb, tiles, 0, 0, nb, tiles, 1, 1, 1, 1, 0, 0);
    M.mat = parsec_data_allocate((size_t)M.super.nb_local_tiles * M.super.bsiz * sizeof(double));
    memset(M.mat, 0, (size_t)M.super.nb_local_tiles * M.super.bsiz * sizeof(double));
    parsec_data_collection_set_key(&M.super.super, "M");
#if defined(REGISTER_MEMORY)   /* PaRSEC since ICLDisco/parsec#950: the application registers the memory */
    if( PARSEC_SUCCESS != parsec_data_collection_register_memory(&M.super.super,
            (size_t)M.super.nb_local_tiles * M.super.bsiz * sizeof(double), PARSEC_DEVICES_ALL) ) {
        fprintf(stderr, "parsec_data_collection_register_memory failed\n"); return 1;
    }
#endif
    parsec_dtd_data_collection_init(&M.super.super);
    parsec_translate_matrix_type(PARSEC_MATRIX_DOUBLE, &dtt);
    parsec_arena_datatype_t *adt = parsec_matrix_adt_new_rect(dtt, nb, 1, nb);
    parsec_dtd_attach_arena_datatype(ctx, adt, &adt_id);

    parsec_taskpool_t *tp = parsec_dtd_taskpool_new();
    parsec_context_add_taskpool(ctx, tp);
    parsec_context_start(ctx);
    parsec_task_class_t *tc;
    if( 3 == flows )
        tc = parsec_dtd_create_task_class(tp, "noop3",
                                          PASSED_BY_REF, PARSEC_INPUT | adt_id,
                                          PASSED_BY_REF, PARSEC_INPUT | adt_id,
                                          PASSED_BY_REF, PARSEC_INOUT | PARSEC_AFFINITY | adt_id,
                                          PARSEC_DTD_ARG_END);
    else
        tc = parsec_dtd_create_task_class(tp, "noop1",
                                          PASSED_BY_REF, PARSEC_INOUT | PARSEC_AFFINITY | adt_id,
                                          PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(tp, tc, GPU, gpu_noop);

    /* C goes over the first half of the tiles, the inputs over the second half */
    int half = tiles / 2;
    for( int r = -1; r < reps; r++ ) {
        long n = (r < 0) ? 2L * tiles : ntasks;
        ran = 0;
        double t0 = now();
        for( long i = 0; i < n; i++ ) {
            int c = (int)(i % half);
            if( 3 == flows )
                parsec_dtd_insert_task_with_task_class(tp, tc, 0, GPU,
                    PARSEC_INPUT, TILE(M, half + c),
                    PARSEC_INPUT, TILE(M, half + (c + 1) % half),
                    PARSEC_INOUT | PARSEC_AFFINITY, TILE(M, c),
                    PARSEC_DTD_ARG_END);
            else
                parsec_dtd_insert_task_with_task_class(tp, tc, 0, GPU,
                    PARSEC_INOUT | PARSEC_AFFINITY, TILE(M, c),
                    PARSEC_DTD_ARG_END);
        }
        parsec_taskpool_wait(tp);
        double t = now() - t0;
        if( ran != n ) { fprintf(stderr, "%ld of %ld bodies ran on the GPU\n", ran, n); return 1; }
        if( r >= 0 ) printf("%d,%ld,%d,%d,%d,%.4f,%ld\n", cores, ntasks, tiles, flows, r, 1e6 * t / n, ran);
    }
    fflush(stdout);

    parsec_dtd_data_flush_all(tp, &M.super.super);
    parsec_taskpool_wait(tp);
    parsec_dtd_task_class_release(tp, tc);
    parsec_taskpool_free(tp);
    parsec_context_wait(ctx);
    parsec_dtd_free_arena_datatype(ctx, adt_id);
    parsec_dtd_data_collection_fini(&M.super.super);
#if defined(REGISTER_MEMORY)
    parsec_data_collection_unregister_memory(&M.super.super, PARSEC_DEVICES_ALL);
#endif
    parsec_data_free(M.mat);
    parsec_tiled_matrix_destroy(&M.super);
    parsec_fini(&ctx);
    return 0;
}
