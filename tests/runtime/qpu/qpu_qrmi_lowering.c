/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

/* What the qrmi backends do with Qiskit's C library (device_qpu_qiskit.c),
 * alone: no QRMI, no provider, no PaRSEC context.
 *
 *   qpu_qrmi_lowering TARGET
 *       The target read from TARGET (qrmi_target_made_up.json: the
 *       configuration of no device) and from texts written here. The native
 *       circuits below compiled for it, each text checked line by line: only
 *       gates of the target, on qubits that work and pairs that are coupled,
 *       nothing on a qubit after its measure, the inputs declared and used.
 *       The Sampler's input, read back. The decoder on results written here
 *       (qpu_qrmi_fake.c), good and broken.
 *   qpu_qrmi_lowering TARGET --write DIR [--shots N]
 *       Per circuit, the files qpu_qrmi_check.py reads: .qasm, .sampler.json,
 *       .native.json and .transpiled.qpy.
 *   qpu_qrmi_lowering TARGET --decode DIR [--shots N]
 *       Decode DIR/<circuit>.result.json, which qpu_qrmi_check.py writes from
 *       Aer's Sampler, and compare with DIR/<circuit>.expected.txt.
 */

#include "parsec/parsec_config.h"
#include "parsec/constants.h"
#include "parsec/mca/device/qpu/device_qpu_internal.h"
#include "parsec/mca/device/qpu/device_qpu_backend.h"
#include "parsec/mca/device/qpu/device_qpu_qiskit.h"
#include "qpu_qrmi_fake.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static int nb_failed = 0;

#define FAIL(...) do { printf("   FAIL "); printf(__VA_ARGS__); printf("\n"); nb_failed++; } while(0)

/* ------------------------------------------------------------------------
 * The circuits
 * --------------------------------------------------------------------- */

#define ROOM 4096

typedef struct case_s {
    const char *name;
    int         fits;            /* compiles for the made-up target */
    uint32_t    nb_sets;
    double      values[2][16];
    union {                      /* the header, then the operations */
        parsec_qpu_circuit_t header;
        double               room[ROOM / sizeof(double)];
    }           storage;
} case_t;

#define CIRCUIT(C)  (&(C)->storage.header)

static void op(case_t *c, int opcode, int q0, int q1, int param, double angle)
{
    if( 0 != parsec_qpu_circuit_add(CIRCUIT(c), sizeof(c->storage), opcode, q0, q1, param, angle) ) {
        fprintf(stderr, "%s: no room for another operation\n", c->name);
        exit(2);
    }
}

static case_t *start(case_t *c, const char *name, uint32_t nb_qubits, uint32_t nb_params, uint32_t nb_sets, int fits)
{
    memset(c, 0, sizeof(*c));
    c->name = name;
    c->fits = fits;
    c->nb_sets = nb_sets;
    parsec_qpu_circuit_init(CIRCUIT(c), nb_qubits, nb_params);
    return c;
}

#define NP PARSEC_QPU_NO_PARAM

static int make_cases(case_t *cs)
{
    static const int e[7][2] = { {0,1}, {1,2}, {2,3}, {3,4}, {4,5}, {5,0}, {0,3} };
    static const double w[7] = { 1.0, 0.5, 1.5, 1.0, 0.75, 1.25, 2.0 };
    int n = 0;
    case_t *c;

    /* Every operation, fixed angles and parameters. */
    c = start(&cs[n++], "allops", 4, 3, 1, 1);
    op(c, PARSEC_QPU_OP_H, 0, 0, NP, 0); op(c, PARSEC_QPU_OP_X, 1, 0, NP, 0);
    op(c, PARSEC_QPU_OP_Y, 2, 0, NP, 0); op(c, PARSEC_QPU_OP_Z, 3, 0, NP, 0);
    op(c, PARSEC_QPU_OP_RX, 0, 0, NP, 0.7); op(c, PARSEC_QPU_OP_RY, 1, 0, 0, 1.3); op(c, PARSEC_QPU_OP_RZ, 2, 0, 1, -0.4);
    op(c, PARSEC_QPU_OP_H, 2, 0, NP, 0); op(c, PARSEC_QPU_OP_H, 3, 0, NP, 0);
    op(c, PARSEC_QPU_OP_CX, 0, 1, NP, 0); op(c, PARSEC_QPU_OP_CX, 3, 2, NP, 0); op(c, PARSEC_QPU_OP_CZ, 1, 2, NP, 0);
    op(c, PARSEC_QPU_OP_RXX, 0, 3, 2, 0.9); op(c, PARSEC_QPU_OP_RYY, 1, 3, NP, 0.35); op(c, PARSEC_QPU_OP_RZZ, 0, 2, 0, -0.6);
    op(c, PARSEC_QPU_OP_H, 2, 0, NP, 0); op(c, PARSEC_QPU_OP_RX, 3, 0, 1, 2.0); op(c, PARSEC_QPU_OP_RY, 0, 0, 2, -1.1);
    parsec_qpu_circuit_measure_all(CIRCUIT(c), sizeof(c->storage));
    c->values[0][0] = 0.83; c->values[0][1] = -0.47; c->values[0][2] = 1.91;

    /* QAOA on a weighted ring of six with a chord, six layers: twelve slots,
     * so the names have two digits. Once with one set of values, once with two. */
    for( int two = 0; two < 2; two++ ) {
        c = start(&cs[n++], two ? "qaoa12x2" : "qaoa12", 6, 12, two ? 2 : 1, 1);
        for( int q = 0; q < 6; q++ ) op(c, PARSEC_QPU_OP_H, q, 0, NP, 0);
        for( int l = 0; l < 6; l++ ) {
            for( int k = 0; k < 7; k++ ) op(c, PARSEC_QPU_OP_RZZ, e[k][0], e[k][1], 2 * l, -w[k]);
            for( int q = 0; q < 6; q++ ) op(c, PARSEC_QPU_OP_RX, q, 0, 2 * l + 1, 2.0);
        }
        parsec_qpu_circuit_measure_all(CIRCUIT(c), sizeof(c->storage));
        for( uint32_t b = 0; b < c->nb_sets; b++ ) {
            for( int l = 0; l < 6; l++ ) {
                c->values[b][2 * l]     = 0.1 + 0.07 * l + 0.05 * b;   /* gamma */
                c->values[b][2 * l + 1] = 0.6 - 0.08 * l - 0.03 * b;   /* beta */
            }
        }
    }

    /* Qubit 1 not measured; a diagonal gate right before a measure, which
     * the transpiler may drop with its parameter; slot 3 never used; slot 4
     * used with the coefficient 0. */
    c = start(&cs[n++], "partial", 3, 5, 1, 1);
    op(c, PARSEC_QPU_OP_H, 0, 0, NP, 0); op(c, PARSEC_QPU_OP_H, 1, 0, NP, 0); op(c, PARSEC_QPU_OP_H, 2, 0, NP, 0);
    op(c, PARSEC_QPU_OP_RX, 0, 0, 0, 1.0); op(c, PARSEC_QPU_OP_CZ, 0, 1, NP, 0); op(c, PARSEC_QPU_OP_RY, 1, 0, 1, 0.8);
    op(c, PARSEC_QPU_OP_CX, 1, 2, NP, 0); op(c, PARSEC_QPU_OP_RX, 1, 0, 4, 0.0);
    op(c, PARSEC_QPU_OP_RZ, 2, 0, 2, 1.0);
    op(c, PARSEC_QPU_OP_MEASURE, 0, 0, NP, 0); op(c, PARSEC_QPU_OP_MEASURE, 2, 0, NP, 0);
    c->values[0][0] = 0.4; c->values[0][1] = 1.2; c->values[0][2] = 0.9; c->values[0][3] = 5.0; c->values[0][4] = 0.25;

    /* Ten qubits measured, each with a bias of its own: two bytes a shot. */
    c = start(&cs[n++], "wide10", 10, 1, 1, 1);
    for( int q = 0; q < 10; q++ ) op(c, PARSEC_QPU_OP_RY, q, 0, NP, 0.2 + 0.25 * q);
    op(c, PARSEC_QPU_OP_CX, 0, 9, NP, 0); op(c, PARSEC_QPU_OP_RZ, 9, 0, 0, 1.0); op(c, PARSEC_QPU_OP_RX, 9, 0, 0, 0.5);
    parsec_qpu_circuit_measure_all(CIRCUIT(c), sizeof(c->storage));
    c->values[0][0] = 0.7;

    /* No parameter. */
    c = start(&cs[n++], "bell", 2, 0, 1, 1);
    op(c, PARSEC_QPU_OP_H, 0, 0, NP, 0); op(c, PARSEC_QPU_OP_CX, 0, 1, NP, 0); op(c, PARSEC_QPU_OP_RY, 1, 0, NP, 0.3);
    op(c, PARSEC_QPU_OP_MEASURE, 0, 0, NP, 0); op(c, PARSEC_QPU_OP_MEASURE, 1, 0, NP, 0);

    /* As wide as the device, whose qubit 14 does not work. */
    c = start(&cs[n++], "wide15", 15, 0, 1, 0);
    for( int q = 0; q < 15; q++ ) op(c, PARSEC_QPU_OP_H, q, 0, NP, 0);
    parsec_qpu_circuit_measure_all(CIRCUIT(c), sizeof(c->storage));

    /* Wider than the device: QAOA on a 3-regular graph of 16, two layers. */
    c = start(&cs[n++], "qaoa16", 16, 4, 1, 0);
    for( int q = 0; q < 16; q++ ) op(c, PARSEC_QPU_OP_H, q, 0, NP, 0);
    for( int l = 0; l < 2; l++ ) {
        for( int q = 0; q < 16; q++ ) op(c, PARSEC_QPU_OP_RZZ, q, (q + 1) % 16, 2 * l, -(1.0 + 0.25 * (q % 3)));
        for( int q = 0; q < 8; q++ ) op(c, PARSEC_QPU_OP_RZZ, q, q + 8, 2 * l, -0.5);
        for( int q = 0; q < 16; q++ ) op(c, PARSEC_QPU_OP_RX, q, 0, 2 * l + 1, 2.0);
    }
    parsec_qpu_circuit_measure_all(CIRCUIT(c), sizeof(c->storage));
    c->values[0][0] = 0.31; c->values[0][1] = 0.52; c->values[0][2] = 0.44; c->values[0][3] = 0.27;
    return n;
}

static int name_width(uint32_t nb_params)
{
    int w = 1;
    for( uint32_t n = (nb_params > 0) ? nb_params - 1 : 0; n >= 10; n /= 10 ) w++;
    return w;
}

/* ------------------------------------------------------------------------
 * Files
 * --------------------------------------------------------------------- */

static char *read_file(const char *path, size_t *length)
{
    FILE *f = fopen(path, "rb");
    char *s = NULL;
    long n;

    if( NULL == f ) return NULL;
    if( (0 == fseek(f, 0, SEEK_END)) && ((n = ftell(f)) >= 0) && (0 == fseek(f, 0, SEEK_SET)) &&
        (NULL != (s = (char*)malloc((size_t)n + 1))) ) {
        if( fread(s, 1, (size_t)n, f) != (size_t)n ) { free(s); s = NULL; }
        else { s[n] = '\0'; *length = (size_t)n; }
    }
    fclose(f);
    return s;
}

static int write_file(const char *dir, const char *name, const char *ext, const char *s, size_t n)
{
    char path[1024];
    FILE *f;
    int ok;

    snprintf(path, sizeof(path), "%s/%s%s", dir, name, ext);
    if( NULL == (f = fopen(path, "w")) ) { FAIL("%s: cannot be written", path); return -1; }
    ok = (fwrite(s, 1, n, f) == n);
    ok = (0 == fclose(f)) && ok;
    if( !ok ) FAIL("%s: cannot be written", path);
    return ok ? 0 : -1;
}

/* ------------------------------------------------------------------------
 * The target
 * --------------------------------------------------------------------- */

/* What a text compiled for a target may hold. */
typedef struct shape_s {
    uint32_t    usable;                           /* qubits below this one work */
    const char *two;                              /* the two-qubit gate */
    int       (*coupled)(uint32_t a, uint32_t b); /* the pairs it may act on */
} shape_t;

/* qrmi_target_made_up.json: a ring 0..11, 0-12 and 6-13; cz 3-4 does not
 * work, nor qubit 14 (and so neither does 13-14). */
static int made_up_coupled(uint32_t a, uint32_t b)
{
    if( a > b ) { uint32_t t = a; a = b; b = t; }
    if( (3 == a) && (4 == b) ) return 0;
    if( (b < 12) && ((b == a + 1) || ((0 == a) && (11 == b))) ) return 1;
    return ((0 == a) && (12 == b)) || ((6 == a) && (13 == b));
}
static const shape_t made_up = { 14, "cz", made_up_coupled };

/* LINE3 below: cx in both directions on 0-1 and 1-2. */
static int line3_coupled(uint32_t a, uint32_t b)
{
    return ((0 == a) && (1 == b)) || ((1 == a) && (0 == b)) || ((1 == a) && (2 == b)) || ((2 == a) && (1 == b));
}
static const shape_t line3 = { 3, "cx", line3_coupled };

static const char *const LINE3 =
    "{\"configuration\": {\"backend_name\": \"made_up_line3\", \"n_qubits\": 3, \"max_shots\": 4000,"
    " \"basis_gates\": [\"cx\", \"id\", \"rz\", \"sx\", \"x\"], \"coupling_map\": [[0, 1], [1, 0], [1, 2], [2, 1]]}}";
static const char *const ECR3 =
    "{\"configuration\": {\"backend_name\": \"made_up_ecr3\", \"n_qubits\": 3,"
    " \"basis_gates\": [\"ecr\", \"id\", \"rz\", \"sx\", \"x\"], \"coupling_map\": [[0, 1], [1, 2]]}, \"properties\": null}";

static void check_info(const parsec_qpu_qk_target_t *t, const char *name, uint32_t qubits, uint32_t faulty,
                       uint32_t entries, uint32_t gates_faulty, uint32_t two, uint32_t units, uint32_t shots,
                       const char *gates, const char *date)
{
    parsec_qpu_qk_target_info_t info;
    parsec_qpu_qk_target_info(t, &info);
    printf("target %s: %u qubits (%u faulty), gates \"%s\", %u entries (%u two-qubit, %u left out), %u unknown unit(s), max_shots %u, date \"%s\"\n",
           info.name, info.nb_qubits, info.nb_faulty, info.gates, info.nb_gate_entries, info.nb_two_qubit,
           info.nb_gates_faulty, info.nb_units_unknown, info.max_shots, info.date);
    if( strcmp(info.name, name) || (info.nb_qubits != qubits) || (info.nb_faulty != faulty) || (info.nb_gate_entries != entries) ||
        (info.nb_gates_faulty != gates_faulty) || (info.nb_two_qubit != two) || (info.nb_units_unknown != units) ||
        (info.max_shots != shots) || strcmp(info.gates, gates) || strcmp(info.date, date) ) {
        FAIL("target %s: want %u qubits (%u faulty), gates \"%s\", %u entries (%u two-qubit, %u left out), %u unknown unit(s), max_shots %u, date \"%s\"",
             name, qubits, faulty, gates, entries, two, gates_faulty, units, shots, date);
    }
}

static void check_target_refused(const char *what, const char *text, int want)
{
    parsec_qpu_qk_target_t *t = (parsec_qpu_qk_target_t*)&t;   /* not NULL: it must be set to NULL */
    char why[256] = "";
    const int rc = parsec_qpu_qk_target_read(text, strlen(text), &t, why, sizeof(why));
    printf("target %s: %d, %s\n", what, rc, why);
    if( (want != rc) || (NULL != t) || ('\0' == why[0]) ) {
        FAIL("target %s: %d, want %d, with a reason and no target", what, rc, want);
        if( (PARSEC_SUCCESS == rc) && (NULL != t) ) parsec_qpu_qk_target_free(t);
    }
}

/* ------------------------------------------------------------------------
 * A compiled text, line by line
 * --------------------------------------------------------------------- */

#define IS_WORD(C)  ((((C) | 32) >= 'a' && ((C) | 32) <= 'z') || ((C) >= '0' && (C) <= '9') || ('_' == (C)))

static void check_text(const case_t *cs, const parsec_qpu_qk_compiled_t *k, const shape_t *shape)
{
    const parsec_qpu_circuit_t *c = CIRCUIT(cs);
    const int width = name_width(c->nb_params);
    const uint64_t measured = parsec_qpu_circuit_measured(c);
    unsigned char declared[64] = { 0 }, used[64] = { 0 }, done[64] = { 0 };
    uint64_t bits = 0;
    uint32_t nb_declared = 0;
    int last = -1, part = 0;    /* 0 the header, 1 the inputs, 2 the register, 3 the body */
    char *copy, *line, *save = NULL;

    if( (NULL == k->text) || (strlen(k->text) != k->length) ) { FAIL("%s: the text is not of its length", cs->name); return; }
    if( (k->nb_qubits != c->nb_qubits) || (k->nb_params != c->nb_params) || (k->measured != measured) || (k->compile_ns <= 0) ) {
        FAIL("%s: compiled %u qubits, %u slots, measured %#llx, %lld ns", cs->name, k->nb_qubits, k->nb_params,
             (unsigned long long)k->measured, (long long)k->compile_ns);
    }
    if( 0 != strncmp(k->text, "OPENQASM 3.0;\ninclude \"stdgates.inc\";\n", 38) ) { FAIL("%s: not the header of OpenQASM 3", cs->name); return; }
    copy = strdup(k->text + 38);
    for( line = strtok_r(copy, "\n", &save); NULL != line; line = strtok_r(NULL, "\n", &save) ) {
        unsigned slot, bit, q;
        int end = 0;
        if( 0 == strncmp(line, "input float[64] p", 17) ) {
            const char *d = line + 17;
            int nd = 0;
            for( slot = 0; (d[nd] >= '0') && (d[nd] <= '9'); nd++ ) slot = slot * 10 + (unsigned)(d[nd] - '0');
            if( (part > 1) || (nd != width) || strcmp(d + nd, ";") || (slot >= c->nb_params) || ((int)slot <= last) ) {
                FAIL("%s: input \"%s\" (names of %d digits, increasing, before the register)", cs->name, line, width);
                continue;
            }
            if( (nb_declared >= k->nb_inputs) || (k->inputs[nb_declared] != slot) ) FAIL("%s: input p%u is not input %u", cs->name, slot, nb_declared);
            declared[slot] = 1;
            last = (int)slot;
            nb_declared++;
            part = 1;
        } else if( 0 == strncmp(line, "bit[", 4) ) {
            if( (1 != sscanf(line, "bit[%u] c;%n", &bit, &end)) || ('\0' != line[end]) || (bit != c->nb_qubits) || (part > 1) ) {
                FAIL("%s: register \"%s\", want bit[%u] c;", cs->name, line, c->nb_qubits);
            }
            part = 2;
        } else if( 0 == strncmp(line, "c[", 2) ) {
            if( (2 != sscanf(line, "c[%u] = measure $%u;%n", &bit, &q, &end)) || ('\0' != line[end]) || (part < 2) ) {
                FAIL("%s: \"%s\" is not a measure", cs->name, line);
                continue;
            }
            if( (bit >= 64) || !((measured >> bit) & 1) || ((bits >> bit) & 1) ) FAIL("%s: \"%s\": a bit not measured, or twice", cs->name, line);
            if( (q >= shape->usable) || done[q] ) FAIL("%s: \"%s\": a qubit that does not work, or measured twice", cs->name, line);
            if( bit < 64 ) bits |= (uint64_t)1 << bit;
            if( q < 64 ) done[q] = 1;
            part = 3;
        } else if( 0 == strncmp(line, "barrier ", 8) ) {
            if( part < 2 ) FAIL("%s: a barrier before the register", cs->name);
            for( const char *s = strchr(line, '$'); NULL != s; s = strchr(s + 1, '$') ) {
                if( (unsigned)atoi(s + 1) >= shape->usable ) FAIL("%s: \"%s\": a qubit that does not work", cs->name, line);
            }
            part = 3;
        } else {
            char name[16] = "";
            unsigned qs[3];
            int nq = 0, n = 0;
            const char *open, *dollar = strchr(line, '$');
            while( (n < 15) && IS_WORD(line[n]) ) { name[n] = line[n]; n++; }
            name[n] = '\0';
            if( (part < 2) || (NULL == dollar) || ('\0' == name[0]) || (';' != line[strlen(line) - 1]) ) {
                FAIL("%s: \"%s\" is not a gate", cs->name, line);
                continue;
            }
            for( const char *s = dollar; (NULL != s) && (nq < 3); s = strchr(s + 1, '$') ) qs[nq++] = (unsigned)atoi(s + 1);
            if( !strcmp(name, "rz") ) {
                if( (1 != nq) || ('(' != line[n]) ) FAIL("%s: \"%s\": rz takes an angle and a qubit", cs->name, line);
            } else if( !strcmp(name, "sx") || !strcmp(name, "x") || !strcmp(name, "id") ) {
                if( (1 != nq) || (' ' != line[n]) ) FAIL("%s: \"%s\": %s takes a qubit", cs->name, line, name);
            } else if( !strcmp(name, shape->two) ) {
                if( (2 != nq) || (' ' != line[n]) || !shape->coupled(qs[0], qs[1]) ) FAIL("%s: \"%s\": not on a coupled pair", cs->name, line);
            } else {
                FAIL("%s: \"%s\": %s is not a gate of the target", cs->name, line, name);
            }
            for( int i = 0; i < nq; i++ ) {
                if( (qs[i] >= shape->usable) || ((qs[i] < 64) && done[qs[i]]) ) {
                    FAIL("%s: \"%s\": a qubit that does not work, or already measured", cs->name, line);
                }
            }
            /* the slots named in the angle */
            if( NULL != (open = strchr(line, '(')) ) {
                for( const char *s = open; s < dollar; s++ ) {
                    unsigned v = 0;
                    int nd = 0;
                    if( ('p' != *s) || IS_WORD(s[-1]) || ('.' == s[-1]) ) continue;
                    while( (s[1 + nd] >= '0') && (s[1 + nd] <= '9') ) v = v * 10 + (unsigned)(s[1 + nd++] - '0');
                    if( (nd != width) || IS_WORD(s[1 + nd]) || (v >= c->nb_params) || !declared[v] ) {
                        FAIL("%s: \"%s\": a name that is not an input", cs->name, line);
                    } else {
                        used[v] = 1;
                    }
                }
            }
            part = 3;
        }
    }
    free(copy);
    if( nb_declared != k->nb_inputs ) FAIL("%s: %u inputs declared, %u compiled", cs->name, nb_declared, k->nb_inputs);
    for( uint32_t p = 0; p < c->nb_params; p++ ) {
        if( declared[p] && !used[p] ) FAIL("%s: input p%u is used by no gate", cs->name, p);
    }
    if( bits != measured ) FAIL("%s: bits %#llx measured, want %#llx", cs->name, (unsigned long long)bits, (unsigned long long)measured);
    if( part < 3 ) FAIL("%s: no body", cs->name);
}

static int has_input(const parsec_qpu_qk_compiled_t *k, uint32_t slot)
{
    for( uint32_t i = 0; i < k->nb_inputs; i++ ) if( k->inputs[i] == slot ) return 1;
    return 0;
}

/* ------------------------------------------------------------------------
 * The Sampler's input, read back
 * --------------------------------------------------------------------- */

static int json_int_is(const parsec_qpu_json_t *v, int64_t want)
{
    int64_t x;
    return (PARSEC_SUCCESS == parsec_qpu_json_int(v, &x)) && (x == want);
}

/* One set: an array of the values of the inputs, in their order. */
static int check_set(const parsec_qpu_json_t *set, const parsec_qpu_qk_compiled_t *k, const double *values)
{
    parsec_qpu_json_t v = { NULL, NULL };
    uint32_t i = 0;
    if( 'a' != parsec_qpu_json_kind(set) ) return -1;
    while( parsec_qpu_json_next(set, &v) ) {
        double x;
        if( (i >= k->nb_inputs) || (PARSEC_SUCCESS != parsec_qpu_json_double(&v, &x)) || (x != values[k->inputs[i]]) ) return -1;
        i++;
    }
    return (i == k->nb_inputs) ? 0 : -1;
}

static void check_pub(const char *what, const parsec_qpu_json_t *pub, const parsec_qpu_qk_pub_t *want, uint32_t shots)
{
    const parsec_qpu_qk_compiled_t *k = want->compiled;
    parsec_qpu_json_t e[5], v = { NULL, NULL };
    int n = 0, ok = 1;
    char *text;

    e[0].at = e[0].end = NULL;
    while( (n < 4) && parsec_qpu_json_next(pub, &e[n]) ) { e[n + 1] = e[n]; n++; }
    if( 3 != n ) { FAIL("%s: a pub of %d elements", what, n); return; }
    text = (char*)malloc(k->length + 2);
    ok = (parsec_qpu_json_string(&e[0], text, k->length + 2) == (int64_t)k->length) && (0 == memcmp(text, k->text, k->length));
    free(text);
    if( !ok ) FAIL("%s: the pub does not hold the text", what);
    if( 0 == k->nb_inputs ) {
        if( 'z' != parsec_qpu_json_kind(&e[1]) ) FAIL("%s: values where there is no input", what);
    } else if( 1 == want->nb_sets ) {
        if( 0 != check_set(&e[1], k, want->values[0]) ) FAIL("%s: the values are not those of the inputs", what);
    } else {
        uint32_t s = 0;
        while( parsec_qpu_json_next(&e[1], &v) ) {
            if( (s >= want->nb_sets) || (0 != check_set(&v, k, want->values[s])) ) { FAIL("%s: set %u is not right", what, s); break; }
            s++;
        }
        if( s != want->nb_sets ) FAIL("%s: %u sets, want %u", what, s, want->nb_sets);
    }
    if( !json_int_is(&e[2], shots) ) FAIL("%s: the pub does not say %u shots", what, shots);
}

static void check_input(const char *what, const parsec_qpu_qk_pub_t *pubs, int nb_pubs, uint32_t shots)
{
    parsec_qpu_text_t t = { 0 };
    parsec_qpu_json_t root, member, list, pub = { NULL, NULL };
    int truth = 0, n = 0, rc;

    if( PARSEC_SUCCESS != (rc = parsec_qpu_qk_sampler_input(&t, pubs, nb_pubs, shots)) ) { FAIL("%s: input refused, %d", what, rc); goto done; }
    if( PARSEC_SUCCESS != parsec_qpu_json_parse(t.text, t.length, &root) ) { FAIL("%s: the input is not JSON", what); goto done; }
    if( (PARSEC_SUCCESS != parsec_qpu_json_member(&root, "shots", &member)) || !json_int_is(&member, shots) ||
        (PARSEC_SUCCESS != parsec_qpu_json_member(&root, "version", &member)) || !json_int_is(&member, 2) ||
        (PARSEC_SUCCESS != parsec_qpu_json_member(&root, "support_qiskit", &member)) ||
        (PARSEC_SUCCESS != parsec_qpu_json_bool(&member, &truth)) || !truth ||
        (PARSEC_SUCCESS != parsec_qpu_json_member(&root, "options", &member)) || ('o' != parsec_qpu_json_kind(&member)) ||
        (PARSEC_SUCCESS != parsec_qpu_json_member(&root, "pubs", &list)) || ('a' != parsec_qpu_json_kind(&list)) ) {
        FAIL("%s: the fields of the input are not those of a Sampler job", what);
        goto done;
    }
    while( parsec_qpu_json_next(&list, &pub) ) {
        if( n < nb_pubs ) check_pub(what, &pub, &pubs[n], shots);
        n++;
    }
    if( n != nb_pubs ) FAIL("%s: %d pubs, want %d", what, n, nb_pubs);
    printf("input %s: %d pub(s), %zu bytes\n", what, nb_pubs, t.length);
  done:
    parsec_qpu_text_fini(&t);
}

static void check_input_refused(const char *what, const parsec_qpu_qk_pub_t *pubs, int nb_pubs, uint32_t shots)
{
    parsec_qpu_text_t t = { 0 };
    const int rc = parsec_qpu_qk_sampler_input(&t, pubs, nb_pubs, shots);
    printf("input %s: %d\n", what, rc);
    if( (PARSEC_ERR_BAD_PARAM != rc) || (0 != t.length) ) FAIL("%s: %d, want PARSEC_ERR_BAD_PARAM and nothing written", what, rc);
    parsec_qpu_text_fini(&t);
}

/* ------------------------------------------------------------------------
 * The decoder
 * --------------------------------------------------------------------- */

static int cmp_u64(const void *a, const void *b)
{
    const uint64_t x = *(const uint64_t*)a, y = *(const uint64_t*)b;
    return (x > y) - (x < y);
}

static int same_counts(const parsec_qpu_qk_counts_t *got, const uint64_t *outcomes, uint32_t shots)
{
    uint64_t *s = (uint64_t*)malloc(shots * sizeof(uint64_t));
    uint32_t nb = 0;
    int same = 1;

    memcpy(s, outcomes, shots * sizeof(uint64_t));
    qsort(s, shots, sizeof(uint64_t), cmp_u64);
    for( uint32_t k = 0; same && (k < shots); ) {
        uint32_t end = k;
        while( (end < shots) && (s[end] == s[k]) ) end++;
        same = (nb < got->nb) && (got->pairs[2 * nb] == s[k]) && (got->pairs[2 * nb + 1] == end - k);
        nb++;
        k = end;
    }
    free(s);
    return same && (nb == got->nb);
}

static void check_decode(const char *what, const fake_pub_t *pubs, int nb_pubs, int how,
                         const parsec_qpu_qk_expect_t *expect, uint32_t nb_expect, int good)
{
    parsec_qpu_text_t t = { 0 };
    parsec_qpu_qk_counts_t counts[8];
    char why[256] = "";
    uint32_t total = 0;
    int rc;

    for( uint32_t i = 0; i < nb_expect; i++ ) total += expect[i].nb_sets;
    memset(counts, 0x5a, sizeof(counts));
    if( 0 != fake_sampler_result(&t, pubs, nb_pubs, how) ) { FAIL("%s: the result could not be written", what); goto done; }
    rc = parsec_qpu_qk_decode(t.text, t.length, expect, nb_expect, counts, why, sizeof(why));
    printf("decode %s: %d%s%s\n", what, rc, ('\0' != why[0]) ? ", " : "", why);
    if( !good ) {
        if( PARSEC_ERROR != rc ) FAIL("%s: %d, want PARSEC_ERROR", what, rc);
        else if( '\0' == why[0] ) FAIL("%s: refused without a reason", what);
        for( uint32_t i = 0; i < total; i++ ) {
            if( (NULL != counts[i].pairs) || (0 != counts[i].nb) ) FAIL("%s: counts left after a refusal", what);
        }
        goto done;
    }
    if( PARSEC_SUCCESS != rc ) { FAIL("%s: %d, want PARSEC_SUCCESS", what, rc); goto done; }
    for( int p = 0, i = 0; p < nb_pubs; p++ ) {
        for( uint32_t s = 0; s < pubs[p].nb_sets; s++, i++ ) {
            if( !same_counts(&counts[i], pubs[p].outcomes + (size_t)s * pubs[p].shots, pubs[p].shots) ) {
                FAIL("%s: pub %d, set %u: not the counts of the shots", what, p, s);
            }
        }
    }
    parsec_qpu_qk_counts_fini(counts, total);
  done:
    parsec_qpu_text_fini(&t);
}

static void decoder_checks(void)
{
    enum { SH = 16 };
    uint64_t six[2 * SH], ten[SH], wide[SH], three[SH];
    fake_pub_t two_sets = { 2, SH, 6, six }, one_set = { 1, SH, 10, ten }, all64 = { 1, SH, 64, wide }, part = { 1, SH, 3, three };
    const fake_pub_t both[2] = { two_sets, one_set };
    parsec_qpu_qk_expect_t e_two = { 2, SH, 6, 0x3f }, e_one = { 1, SH, 10, 0x3ff }, e_both[2], e_wide = { 1, SH, 64, ~(uint64_t)0 };
    parsec_qpu_qk_expect_t e_part = { 1, SH, 3, 0x5 }, e;
    static const char *const kinds[] = { "good", "bad base64", "bad zlib", "short zlib", "uint16", "Fortran order", "one shot fewer",
                                         "register named meas", "65 bits", "an extra pub", "not typed" };

    for( int k = 0; k < 2 * SH; k++ ) six[k] = (uint64_t)((k * 7 + k / SH) % 64);
    for( int k = 0; k < SH; k++ ) ten[k] = (k % 3) ? 0x3ffu - (uint64_t)k : 0x200u | (uint64_t)k;
    for( int k = 0; k < SH; k++ ) wide[k] = (k % 2) ? ~(uint64_t)0 - (uint64_t)k : ((uint64_t)1 << 63) | (uint64_t)(k % 4);
    for( int k = 0; k < SH; k++ ) three[k] = (k % 2) ? 0x5 : 0x1;
    e_both[0] = e_two; e_both[1] = e_one;

    check_decode("two sets of six bits", &two_sets, 1, FAKE_RESULT_GOOD, &e_two, 1, 1);
    check_decode("one set of ten bits", &one_set, 1, FAKE_RESULT_GOOD, &e_one, 1, 1);
    check_decode("sixty-four bits", &all64, 1, FAKE_RESULT_GOOD, &e_wide, 1, 1);
    check_decode("two of three bits measured", &part, 1, FAKE_RESULT_GOOD, &e_part, 1, 1);
    check_decode("two pubs", both, 2, FAKE_RESULT_GOOD, e_both, 2, 1);
    for( int how = FAKE_RESULT_BAD_BASE64; how <= FAKE_RESULT_NOT_TYPED; how++ ) {
        char what[64];
        snprintf(what, sizeof(what), "two pubs, %s", kinds[how]);
        check_decode(what, both, 2, how, e_both, 2, 0);
    }
    /* What was asked for differs from what came. */
    e = e_two; e.nb_qubits = 7; e.measured = 0x7f;
    check_decode("seven bits asked, six came", &two_sets, 1, FAKE_RESULT_GOOD, &e, 1, 0);
    e = e_two; e.shots = SH - 1;
    check_decode("fewer shots asked", &two_sets, 1, FAKE_RESULT_GOOD, &e, 1, 0);
    e = e_two; e.nb_sets = 1;
    check_decode("one set asked, two came", &two_sets, 1, FAKE_RESULT_GOOD, &e, 1, 0);
    e = e_one; e.nb_sets = 2;
    check_decode("two sets asked, one came", &one_set, 1, FAKE_RESULT_GOOD, &e, 1, 0);
    check_decode("two pubs asked, one came", &two_sets, 1, FAKE_RESULT_GOOD, e_both, 2, 0);
    e = e_part; e.measured = 0x1;
    check_decode("a bit of a qubit not measured", &part, 1, FAKE_RESULT_GOOD, &e, 1, 0);
    {
        /* Not JSON: the good text cut in half. */
        parsec_qpu_text_t t = { 0 };
        parsec_qpu_qk_counts_t counts[2];
        char why[256] = "";
        int rc;
        fake_sampler_result(&t, &two_sets, 1, FAKE_RESULT_GOOD);
        rc = parsec_qpu_qk_decode(t.text, t.length / 2, &e_two, 1, counts, why, sizeof(why));
        printf("decode half a result: %d, %s\n", rc, why);
        if( PARSEC_ERROR != rc ) FAIL("half a result: %d, want PARSEC_ERROR", rc);
        parsec_qpu_text_fini(&t);
    }
}

/* ------------------------------------------------------------------------
 * The modes
 * --------------------------------------------------------------------- */

static void write_native(const char *dir, const case_t *cs)
{
    const parsec_qpu_circuit_t *c = CIRCUIT(cs);
    const parsec_qpu_op_t *ops = parsec_qpu_circuit_ops(c);
    parsec_qpu_text_t t = { 0 };

    parsec_qpu_text_add(&t, "{\"name\": \"%s\", \"nb_qubits\": %u, \"nb_params\": %u, \"width\": %d, \"ops\": [",
                        cs->name, c->nb_qubits, c->nb_params, name_width(c->nb_params));
    for( uint32_t i = 0; i < c->nb_ops; i++ ) {
        parsec_qpu_text_add(&t, "%s[%u, %u, %u, %d, %.17g]", i ? ", " : "", ops[i].opcode, ops[i].q0, ops[i].q1, ops[i].param, ops[i].angle);
    }
    parsec_qpu_text_add(&t, "], \"values\": [");
    for( uint32_t b = 0; b < cs->nb_sets; b++ ) {
        parsec_qpu_text_add(&t, "%s[", b ? ", " : "");
        for( uint32_t p = 0; p < c->nb_params; p++ ) parsec_qpu_text_add(&t, "%s%.17g", p ? ", " : "", cs->values[b][p]);
        parsec_qpu_text_add(&t, "]");
    }
    parsec_qpu_text_add(&t, "]}\n");
    write_file(dir, cs->name, ".native.json", t.text, t.length);
    parsec_qpu_text_fini(&t);
}

/* Decode DIR/<case>.result.json, compare with DIR/<case>.expected.txt:
 * lines "set bits count", by set then increasing bits. */
static void decode_stored(const char *dir, const case_t *cs, uint32_t shots)
{
    const parsec_qpu_circuit_t *c = CIRCUIT(cs);
    const parsec_qpu_qk_expect_t e = { cs->nb_sets, shots, c->nb_qubits, parsec_qpu_circuit_measured(c) };
    parsec_qpu_qk_counts_t counts[2];
    char path[1024], why[256] = "";
    size_t n = 0;
    char *text;
    FILE *f;
    unsigned set;
    unsigned long long bits, count;
    uint32_t at[2] = { 0, 0 }, lines = 0;
    int rc;

    snprintf(path, sizeof(path), "%s/%s.result.json", dir, cs->name);
    if( NULL == (text = read_file(path, &n)) ) { FAIL("%s: cannot be read", path); return; }
    rc = parsec_qpu_qk_decode(text, n, &e, 1, counts, why, sizeof(why));
    free(text);
    if( PARSEC_SUCCESS != rc ) { FAIL("%s: %d, %s", path, rc, why); return; }
    snprintf(path, sizeof(path), "%s/%s.expected.txt", dir, cs->name);
    if( NULL == (f = fopen(path, "r")) ) { FAIL("%s: cannot be read", path); parsec_qpu_qk_counts_fini(counts, cs->nb_sets); return; }
    while( 3 == fscanf(f, "%u %llu %llu", &set, &bits, &count) ) {
        lines++;
        if( (set >= cs->nb_sets) || (at[set] >= counts[set].nb) || (counts[set].pairs[2 * at[set]] != bits) ||
            (counts[set].pairs[2 * at[set] + 1] != count) ) {
            FAIL("%s: line %u (%u %llu %llu) is not what was decoded", path, lines, set, bits, count);
            break;
        }
        at[set]++;
    }
    fclose(f);
    for( uint32_t s = 0; s < cs->nb_sets; s++ ) {
        if( at[s] != counts[s].nb ) FAIL("%s: set %u, %u outcomes expected, %u decoded", path, s, at[s], counts[s].nb);
    }
    printf("%-9s %u set(s) of %u shots decoded, %u outcomes as expected\n", cs->name, cs->nb_sets, shots, lines);
    parsec_qpu_qk_counts_fini(counts, cs->nb_sets);
}

static void compile_case(const case_t *cs, const parsec_qpu_qk_target_t *target, const char *dir, uint32_t shots)
{
    parsec_qpu_qk_compiled_t k, again;
    char why[256] = "", qpy[1024];
    int rc;

    if( NULL != dir ) snprintf(qpy, sizeof(qpy), "%s/%s.transpiled.qpy", dir, cs->name);
    rc = parsec_qpu_qk_compile(CIRCUIT(cs), target, 2, 12345, (NULL != dir) ? qpy : NULL, &k, why, sizeof(why));
    if( !cs->fits ) {
        printf("%-9s %d, %s\n", cs->name, rc, why);
        if( (PARSEC_ERR_NOT_SUPPORTED != rc) || ('\0' == why[0]) ) FAIL("%s: %d, want PARSEC_ERR_NOT_SUPPORTED with a reason", cs->name, rc);
        if( (PARSEC_SUCCESS == rc) ) parsec_qpu_qk_compiled_fini(&k);
        return;
    }
    if( PARSEC_SUCCESS != rc ) { FAIL("%s: %d, %s", cs->name, rc, why); return; }
    printf("%-9s %u qubits, %u slots, %u input(s), %zu bytes of text, %.1f ms\n", cs->name, k.nb_qubits, k.nb_params,
           k.nb_inputs, k.length, 1e-6 * (double)k.compile_ns);
    check_text(cs, &k, &made_up);
    if( NULL != dir ) {
        const double *sets[2] = { cs->values[0], cs->values[1] };
        const parsec_qpu_qk_pub_t pub = { &k, sets, cs->nb_sets };
        parsec_qpu_text_t input = { 0 };
        write_file(dir, cs->name, ".qasm", k.text, k.length);
        if( PARSEC_SUCCESS != parsec_qpu_qk_sampler_input(&input, &pub, 1, shots) ) FAIL("%s: no input", cs->name);
        else write_file(dir, cs->name, ".sampler.json", input.text, input.length);
        parsec_qpu_text_fini(&input);
        write_native(dir, cs);
    } else {
        /* The same seed gives the same text. */
        if( PARSEC_SUCCESS != parsec_qpu_qk_compile(CIRCUIT(cs), target, 2, 12345, NULL, &again, why, sizeof(why)) ) {
            FAIL("%s: compiled once, not twice: %s", cs->name, why);
        } else {
            if( (again.length != k.length) || memcmp(again.text, k.text, k.length) ) FAIL("%s: two texts from one seed", cs->name);
            parsec_qpu_qk_compiled_fini(&again);
        }
    }
    /* What each circuit is to keep. */
    if( !strcmp(cs->name, "partial") ) {
        if( !has_input(&k, 0) || !has_input(&k, 1) || has_input(&k, 3) || has_input(&k, 4) ) {
            FAIL("partial: inputs must hold slots 0 and 1, and neither 3 (never used) nor 4 (coefficient 0)");
        }
    } else if( k.nb_inputs != k.nb_params ) {
        FAIL("%s: %u inputs, want every one of the %u slots", cs->name, k.nb_inputs, k.nb_params);
    }
    parsec_qpu_qk_compiled_fini(&k);
}

static void other_checks(case_t *cs, int nb, const parsec_qpu_qk_target_t *target)
{
    parsec_qpu_qk_compiled_t k[3];
    parsec_qpu_qk_target_t *t = NULL;
    char why[256] = "";
    const case_t *allops = &cs[0], *qaoa = &cs[2], *partial = &cs[3], *bell = &cs[5];
    const parsec_qpu_backend_ops_t *ops;
    case_t *broken = &cs[nb];
    int rc;

    /* Every optimization level gives a text that holds. */
    for( int level = 0; level <= 3; level++ ) {
        if( PARSEC_SUCCESS != (rc = parsec_qpu_qk_compile(CIRCUIT(allops), target, level, 7, NULL, &k[0], why, sizeof(why))) ) {
            FAIL("allops at level %d: %d, %s", level, rc, why);
            continue;
        }
        printf("allops at level %d: %zu bytes of text\n", level, k[0].length);
        check_text(allops, &k[0], &made_up);
        parsec_qpu_qk_compiled_fini(&k[0]);
    }

    /* Circuits that are not to be compiled. */
    start(broken, "gate_after_measure", 2, 0, 1, 0);
    op(broken, PARSEC_QPU_OP_H, 0, 0, NP, 0); op(broken, PARSEC_QPU_OP_MEASURE, 0, 0, NP, 0); op(broken, PARSEC_QPU_OP_X, 0, 0, NP, 0);
    rc = parsec_qpu_qk_compile(CIRCUIT(broken), target, 2, 1, NULL, &k[0], why, sizeof(why));
    printf("gate after a measure: %d, %s\n", rc, why);
    if( PARSEC_ERR_BAD_PARAM != rc ) FAIL("a gate after a measure: %d, want PARSEC_ERR_BAD_PARAM", rc);
    start(broken, "empty", 2, 0, 1, 0);
    CIRCUIT(broken)->flags |= PARSEC_QPU_CIRCUIT_EMPTY;
    rc = parsec_qpu_qk_compile(CIRCUIT(broken), target, 2, 1, NULL, &k[0], why, sizeof(why));
    printf("an empty job: %d, %s\n", rc, why);
    if( PARSEC_ERR_BAD_PARAM != rc ) FAIL("an empty job: %d, want PARSEC_ERR_BAD_PARAM", rc);

    /* The Sampler's input. */
    if( (PARSEC_SUCCESS == parsec_qpu_qk_compile(CIRCUIT(allops), target, 2, 12345, NULL, &k[0], why, sizeof(why))) &&
        (PARSEC_SUCCESS == parsec_qpu_qk_compile(CIRCUIT(qaoa), target, 2, 12345, NULL, &k[1], why, sizeof(why))) &&
        (PARSEC_SUCCESS == parsec_qpu_qk_compile(CIRCUIT(bell), target, 2, 12345, NULL, &k[2], why, sizeof(why))) ) {
        const double *a[1] = { allops->values[0] }, *q2[2] = { qaoa->values[0], qaoa->values[1] };
        double nan_set[16];
        const double *nan_sets[2] = { nan_set, nan_set };
        parsec_qpu_qk_pub_t pubs[3] = { { &k[0], a, 1 }, { &k[1], q2, 2 }, { &k[2], NULL, 1 } }, p;
        parsec_qpu_qk_compiled_t kp;

        check_input("allops, one set", &pubs[0], 1, 1024);
        check_input("qaoa12x2, two sets", &pubs[1], 1, 4000);
        check_input("bell, no input", &pubs[2], 1, 1);
        check_input("three pubs", pubs, 3, 100);
        check_input_refused("no pub", pubs, 0, 100);
        check_input_refused("no shot", pubs, 1, 0);
        p = pubs[0]; p.nb_sets = 0;
        check_input_refused("a pub of no set", &p, 1, 100);
        p = pubs[2]; p.nb_sets = 2;
        check_input_refused("two sets without input", &p, 1, 100);
        p = pubs[0]; p.values = NULL;
        check_input_refused("no values", &p, 1, 100);
        memcpy(nan_set, allops->values[0], sizeof(nan_set));
        nan_set[2] = NAN;
        p = pubs[0]; p.values = nan_sets;
        check_input_refused("a value not a number", &p, 1, 100);
        nan_set[2] = INFINITY;
        check_input_refused("an infinite value", &p, 1, 100);
        /* A slot that is no input may hold anything. */
        if( PARSEC_SUCCESS == parsec_qpu_qk_compile(CIRCUIT(partial), target, 2, 12345, NULL, &kp, why, sizeof(why)) ) {
            memcpy(nan_set, partial->values[0], sizeof(nan_set));
            nan_set[3] = NAN;
            nan_set[4] = INFINITY;
            p.compiled = &kp; p.values = nan_sets; p.nb_sets = 1;
            check_input("partial, slots 3 and 4 not numbers", &p, 1, 10);
            parsec_qpu_qk_compiled_fini(&kp);
        } else {
            FAIL("partial: %s", why);
        }
        /* Inputs that do not start at slot 0 (its coefficient is 0): each
         * value is that of its slot, not of its place among the inputs. */
        start(broken, "gap", 2, 3, 1, 1);
        op(broken, PARSEC_QPU_OP_H, 0, 0, NP, 0); op(broken, PARSEC_QPU_OP_H, 1, 0, NP, 0);
        op(broken, PARSEC_QPU_OP_RX, 0, 0, 0, 0.0); op(broken, PARSEC_QPU_OP_RY, 0, 0, 1, 1.0);
        op(broken, PARSEC_QPU_OP_CZ, 0, 1, NP, 0); op(broken, PARSEC_QPU_OP_RX, 1, 0, 2, 1.0);
        op(broken, PARSEC_QPU_OP_MEASURE, 0, 0, NP, 0); op(broken, PARSEC_QPU_OP_MEASURE, 1, 0, NP, 0);
        broken->values[0][0] = 9.0; broken->values[0][1] = 0.3; broken->values[0][2] = 0.7;
        if( PARSEC_SUCCESS == parsec_qpu_qk_compile(CIRCUIT(broken), target, 2, 12345, NULL, &kp, why, sizeof(why)) ) {
            const double *g[1] = { broken->values[0] };
            if( (2 != kp.nb_inputs) || !has_input(&kp, 1) || !has_input(&kp, 2) ) {
                FAIL("gap: %u inputs, want slots 1 and 2", kp.nb_inputs);
            }
            p.compiled = &kp; p.values = g; p.nb_sets = 1;
            check_input("gap, inputs from slot 1", &p, 1, 10);
            parsec_qpu_qk_compiled_fini(&kp);
        } else {
            FAIL("gap: %s", why);
        }
        for( int i = 0; i < 3; i++ ) parsec_qpu_qk_compiled_fini(&k[i]);
    } else {
        FAIL("the circuits of the input checks: %s", why);
    }

    /* Other targets. */
    if( PARSEC_SUCCESS != (rc = parsec_qpu_qk_target_read(LINE3, strlen(LINE3), &t, why, sizeof(why))) ) {
        FAIL("target line3: %d, %s", rc, why);
    } else {
        check_info(t, "made_up_line3", 3, 0, 16, 0, 4, 0, 4000, "id rz sx x cx", "");
        if( PARSEC_SUCCESS != (rc = parsec_qpu_qk_compile(CIRCUIT(partial), t, 2, 3, NULL, &k[0], why, sizeof(why))) ) {
            FAIL("partial on line3: %d, %s", rc, why);
        } else {
            check_text(partial, &k[0], &line3);
            parsec_qpu_qk_compiled_fini(&k[0]);
        }
        parsec_qpu_qk_target_free(t);
    }
    if( PARSEC_SUCCESS != (rc = parsec_qpu_qk_target_read(ECR3, strlen(ECR3), &t, why, sizeof(why))) ) {
        FAIL("target ecr3: %d, %s", rc, why);
    } else {
        /* ecr is not in stdgates.inc: such a device keeps its one-qubit gates only */
        check_info(t, "made_up_ecr3", 3, 0, 12, 0, 0, 0, 0, "id rz sx x", "");
        rc = parsec_qpu_qk_compile(CIRCUIT(bell), t, 2, 3, NULL, &k[0], why, sizeof(why));
        printf("bell on ecr3: %d, %s\n", rc, why);
        if( PARSEC_ERR_NOT_SUPPORTED != rc ) FAIL("bell on ecr3: %d, want PARSEC_ERR_NOT_SUPPORTED", rc);
        if( PARSEC_SUCCESS == rc ) parsec_qpu_qk_compiled_fini(&k[0]);
        start(broken, "one_qubit", 2, 1, 1, 1);
        op(broken, PARSEC_QPU_OP_H, 0, 0, NP, 0); op(broken, PARSEC_QPU_OP_RY, 1, 0, 0, 0.5);
        parsec_qpu_circuit_measure_all(CIRCUIT(broken), sizeof(broken->storage));
        if( PARSEC_SUCCESS != (rc = parsec_qpu_qk_compile(CIRCUIT(broken), t, 2, 3, NULL, &k[0], why, sizeof(why))) ) {
            FAIL("one-qubit gates on ecr3: %d, %s", rc, why);
        } else {
            check_text(broken, &k[0], &line3);
            parsec_qpu_qk_compiled_fini(&k[0]);
        }
        parsec_qpu_qk_target_free(t);
    }
    check_target_refused("not JSON", "{\"configuration\": ", PARSEC_ERR_BAD_PARAM);
    check_target_refused("no configuration", "{\"properties\": {}}", PARSEC_ERR_NOT_SUPPORTED);
    check_target_refused("no number of qubits", "{\"configuration\": {\"basis_gates\": [\"x\"]}}", PARSEC_ERR_NOT_SUPPORTED);
    check_target_refused("no basis gates", "{\"configuration\": {\"n_qubits\": 2}}", PARSEC_ERR_NOT_SUPPORTED);
    check_target_refused("only ecr", "{\"configuration\": {\"backend_name\": \"e\", \"n_qubits\": 2, \"basis_gates\": [\"ecr\"],"
                         " \"coupling_map\": [[0, 1]]}}", PARSEC_ERR_NOT_SUPPORTED);
    check_target_refused("no qubit that works",
                         "{\"configuration\": {\"n_qubits\": 2, \"basis_gates\": [\"rz\", \"sx\"]}, \"properties\": {\"qubits\":"
                         " [[{\"name\": \"operational\", \"value\": 0}], [{\"name\": \"operational\", \"value\": 0}]], \"gates\": []}}",
                         PARSEC_ERR_NOT_SUPPORTED);

    /* The backends: qrmi drives a device, qrmi_test does not. A submission
     * answered PARSEC_ERR_OUT_OF_RESOURCE created no task: abandon() has
     * nothing to do, and says so. */
    ops = parsec_qpu_backend_find("qrmi");
    if( (NULL == ops) || (1 != ops->physical) ) FAIL("the qrmi backend is not there, or says it drives no device");
    else if( (NULL == ops->abandon) || (PARSEC_SUCCESS != ops->abandon(NULL, 0)) ) FAIL("the qrmi backend cannot abandon a submission");
    ops = parsec_qpu_backend_find("qrmi_test");
    if( (NULL == ops) || (0 != ops->physical) ) FAIL("the qrmi_test backend is not there, or says it drives a device");
}

int main(int argc, char **argv)
{
    static case_t cs[16];
    const char *write_dir = NULL, *decode_dir = NULL;
    parsec_qpu_qk_target_t *target = NULL;
    char why[256] = "", *text;
    uint32_t shots = 1024;
    size_t length = 0;
    int nb, rc;

    if( argc < 2 ) {
        fprintf(stderr, "usage: %s TARGET [--write DIR | --decode DIR] [--shots N]\n", argv[0]);
        return 2;
    }
    for( int i = 2; i < argc; i++ ) {
        if( !strcmp(argv[i], "--write") && (i + 1 < argc) ) write_dir = argv[++i];
        else if( !strcmp(argv[i], "--decode") && (i + 1 < argc) ) decode_dir = argv[++i];
        else if( !strcmp(argv[i], "--shots") && (i + 1 < argc) ) shots = (uint32_t)strtoul(argv[++i], NULL, 10);
        else { fprintf(stderr, "%s: what is %s?\n", argv[0], argv[i]); return 2; }
    }
    /* Two threads for Qiskit's transpiler, as the backend sets them. */
    parsec_qpu_qk_threads(2);
    if( (NULL == getenv("RAYON_NUM_THREADS")) || (NULL == getenv("TOKIO_WORKER_THREADS")) ) FAIL("the threads are not set");

    nb = make_cases(cs);
    if( NULL != decode_dir ) {
        for( int i = 0; i < nb; i++ ) {
            if( cs[i].fits ) decode_stored(decode_dir, &cs[i], shots);
        }
        printf("%d failed\n", nb_failed);
        return nb_failed ? 1 : 0;
    }

    if( NULL == (text = read_file(argv[1], &length)) ) { fprintf(stderr, "%s cannot be read\n", argv[1]); return 2; }
    if( (NULL != write_dir) && (0 != mkdir(write_dir, 0777)) && (EEXIST != errno) ) {
        fprintf(stderr, "%s cannot be made\n", write_dir);
        free(text);
        return 2;
    }
    rc = parsec_qpu_qk_target_read(text, length, &target, why, sizeof(why));
    free(text);
    if( PARSEC_SUCCESS != rc ) { FAIL("target %s: %d, %s", argv[1], rc, why); return 1; }
    if( NULL == write_dir ) {
        check_info(target, "made_up_15q_no_device", 15, 1, 82, 8, 26, 1, 100000, "id rz sx x cz", "2026-01-01T00:00:00+00:00");
    }
    for( int i = 0; i < nb; i++ ) compile_case(&cs[i], target, write_dir, shots);
    if( NULL == write_dir ) {
        other_checks(cs, nb, target);
        decoder_checks();
    }
    parsec_qpu_qk_target_free(target);
    printf("%d failed\n", nb_failed);
    return nb_failed ? 1 : 0;
}
