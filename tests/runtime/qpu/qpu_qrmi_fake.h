/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

#ifndef QPU_QRMI_FAKE_H
#define QPU_QRMI_FAKE_H

/* What the tests of the qrmi backends share: the result of a Sampler job,
 * written as qiskit-ibm-runtime's RuntimeEncoder writes it (typed objects
 * down to a BitArray whose array is base64 of zlib of a .npy of uint8), from
 * outcomes the test chooses. Nothing here reaches a provider: it is what a
 * fake service answers, and what the decoder is given to refuse. */

#include "parsec/mca/device/qpu/device_qpu_internal.h"

#include <stdint.h>

typedef struct fake_pub_s {
    uint32_t        nb_sets;     /* > 1: the array has a first axis of this length */
    uint32_t        shots;
    uint32_t        num_bits;
    const uint64_t *outcomes;    /* nb_sets * shots, set after set: bit i is bit i of the register */
} fake_pub_t;

enum {
    FAKE_RESULT_GOOD = 0,
    FAKE_RESULT_BAD_BASE64,      /* a character that is not of base64 */
    FAKE_RESULT_BAD_ZLIB,        /* a byte of the stream changed */
    FAKE_RESULT_SHORT_ZLIB,      /* the stream cut short */
    FAKE_RESULT_BAD_DTYPE,       /* the array is not of uint8 */
    FAKE_RESULT_FORTRAN,         /* the array is in Fortran order */
    FAKE_RESULT_BAD_SHAPE,       /* one shot fewer in the shape and the data */
    FAKE_RESULT_NO_REGISTER,     /* the BitArray is named otherwise */
    FAKE_RESULT_WIDE,            /* num_bits 65 */
    FAKE_RESULT_EXTRA_PUB,       /* the last pub twice */
    FAKE_RESULT_NOT_TYPED        /* a plain object where the PrimitiveResult is */
};

/* Append the result to *out. Returns 0, or -1 when memory or zlib failed. */
int fake_sampler_result(parsec_qpu_text_t *out, const fake_pub_t *pubs, int nb_pubs, int how);

#endif  /* QPU_QRMI_FAKE_H */
