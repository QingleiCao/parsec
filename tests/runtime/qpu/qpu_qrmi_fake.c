/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

#include "parsec/parsec_config.h"
#include "qpu_qrmi_fake.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zlib.h>

static void fake_base64(parsec_qpu_text_t *out, const unsigned char *b, size_t n)
{
    static const char digits[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for( size_t i = 0; i < n; i += 3 ) {
        const uint32_t v = ((uint32_t)b[i] << 16) | ((i + 1 < n) ? (uint32_t)b[i + 1] << 8 : 0) | ((i + 2 < n) ? b[i + 2] : 0);
        parsec_qpu_text_add(out, "%c%c%c%c", digits[(v >> 18) & 63], digits[(v >> 12) & 63],
                            (i + 1 < n) ? digits[(v >> 6) & 63] : '=', (i + 2 < n) ? digits[v & 63] : '=');
    }
}

/* What np.save writes for a C-ordered array of uint8 (format 1.0): the magic,
 * the version, the length of the header, the header padded with blanks and
 * ended by a line feed so that the data starts at a multiple of 64. */
static size_t fake_npy(unsigned char *buffer, uint32_t nb_sets, uint32_t shots, uint32_t nbytes, int how)
{
    char header[256];
    int n;
    size_t total;

    if( nb_sets > 1 ) {
        n = snprintf(header, sizeof(header), "{'descr': '%s', 'fortran_order': %s, 'shape': (%u, %u, %u), }",
                     (FAKE_RESULT_BAD_DTYPE == how) ? "<u2" : "|u1", (FAKE_RESULT_FORTRAN == how) ? "True" : "False",
                     nb_sets, shots, nbytes);
    } else {
        n = snprintf(header, sizeof(header), "{'descr': '%s', 'fortran_order': %s, 'shape': (%u, %u), }",
                     (FAKE_RESULT_BAD_DTYPE == how) ? "<u2" : "|u1", (FAKE_RESULT_FORTRAN == how) ? "True" : "False",
                     shots, nbytes);
    }
    total = 10 + (size_t)n + 1;
    while( 0 != (total % 64) ) total++;
    memcpy(buffer, "\x93NUMPY\x01\x00", 8);
    buffer[8] = (unsigned char)((total - 10) & 0xff);
    buffer[9] = (unsigned char)((total - 10) >> 8);
    memset(buffer + 10, ' ', total - 10);
    memcpy(buffer + 10, header, (size_t)n);
    buffer[total - 1] = '\n';
    return total;
}

static int fake_pub(parsec_qpu_text_t *out, const fake_pub_t *pub, int how)
{
    const uint32_t nbytes = (pub->num_bits + 7) / 8;
    const uint32_t shots = (FAKE_RESULT_BAD_SHAPE == how) ? pub->shots - 1 : pub->shots;
    const size_t data = (size_t)pub->nb_sets * shots * nbytes;
    unsigned char *raw = (unsigned char*)malloc(256 + data), *z;
    uLongf zn;
    size_t at;

    if( NULL == raw ) return -1;
    at = fake_npy(raw, pub->nb_sets, shots, nbytes, how);
    for( uint32_t s = 0; s < pub->nb_sets; s++ ) {
        for( uint32_t k = 0; k < shots; k++ ) {
            const uint64_t v = pub->outcomes[(size_t)s * pub->shots + k];
            /* most significant byte first */
            for( uint32_t j = 0; j < nbytes; j++ ) raw[at++] = (unsigned char)(v >> (8 * (nbytes - 1 - j)));
        }
    }
    zn = compressBound((uLong)at);
    if( NULL == (z = (unsigned char*)malloc(zn)) ) { free(raw); return -1; }
    if( Z_OK != compress2(z, &zn, raw, (uLong)at, 6) ) { free(raw); free(z); return -1; }
    free(raw);
    if( FAKE_RESULT_BAD_ZLIB == how ) z[zn / 2] ^= 0x55;
    if( FAKE_RESULT_SHORT_ZLIB == how ) zn -= 6;

    parsec_qpu_text_add(out, "{\"__type__\": \"SamplerPubResult\", \"__value__\": {\"data\": {\"__type__\": \"DataBin\", "
                             "\"__value__\": {\"field_names\": [\"%s\"], \"shape\": [", (FAKE_RESULT_NO_REGISTER == how) ? "meas" : "c");
    if( pub->nb_sets > 1 ) parsec_qpu_text_add(out, "%u", pub->nb_sets);
    parsec_qpu_text_add(out, "], \"fields\": {\"%s\": {\"__type__\": \"BitArray\", \"__value__\": {\"array\": "
                             "{\"__type__\": \"ndarray\", \"__value__\": \"", (FAKE_RESULT_NO_REGISTER == how) ? "meas" : "c");
    if( FAKE_RESULT_BAD_BASE64 == how ) parsec_qpu_text_add(out, "*");
    fake_base64(out, z, zn);
    if( FAKE_RESULT_BAD_BASE64 == how ) out->length--, out->text[out->length] = '\0';   /* the same length */
    parsec_qpu_text_add(out, "\"}, \"num_bits\": %u}}}}}, \"metadata\": {\"circuit_metadata\": {}}}}",
                        (FAKE_RESULT_WIDE == how) ? 65u : pub->num_bits);
    free(z);
    return 0;
}

int fake_sampler_result(parsec_qpu_text_t *out, const fake_pub_t *pubs, int nb_pubs, int how)
{
    int rc = 0;

    if( FAKE_RESULT_NOT_TYPED == how ) {
        parsec_qpu_text_add(out, "{\"pub_results\": []}");
        return 0;
    }
    parsec_qpu_text_add(out, "{\"__type__\": \"PrimitiveResult\", \"__value__\": {\"pub_results\": [");
    for( int p = 0; (0 == rc) && (p < nb_pubs); p++ ) {
        if( p > 0 ) parsec_qpu_text_add(out, ", ");
        rc = fake_pub(out, &pubs[p], how);
    }
    if( (0 == rc) && (FAKE_RESULT_EXTRA_PUB == how) && (nb_pubs > 0) ) {
        parsec_qpu_text_add(out, ", ");
        rc = fake_pub(out, &pubs[nb_pubs - 1], FAKE_RESULT_GOOD);
    }
    parsec_qpu_text_add(out, "], \"metadata\": {\"version\": 2}}}");
    return (0 == rc) && !out->failed ? 0 : -1;
}
