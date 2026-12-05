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

#include <qiskit.h>
#include <zlib.h>

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/**
 * Qiskit's C library and zlib for the qrmi backend; see device_qpu_qiskit.h.
 *
 * Every rule below was checked against Qiskit 2.6.2 (C library and Python)
 * before it was written here, and the tests check them again:
 *
 *  - The measures go last, behind a barrier on every qubit. The format lets
 *    nothing follow a measure on its qubit, so a measure commutes with what
 *    comes after it. Without the barrier, qk_transpile measures a qubit
 *    early and routes other qubits through it, which a device runs as a
 *    mid-circuit measurement; Python's preset pass managers guard final
 *    measures the same way (BarrierBeforeFinalMeasurements).
 *  - Qiskit orders the parameters of a circuit by name, and the Sampler binds
 *    values in that order: p10 would come before p2. The names are padded
 *    with zeros to the width of the largest slot, so their order is that of
 *    the slots.
 *  - The transpiler removes parameters (an rz just before a measure goes,
 *    with its parameter): only those left are inputs, and only their values
 *    are sent, as QRMI's client does.
 *  - 0 * p prints as 0 and still holds p, and no call of the C library lists
 *    the symbols of an expression: a coefficient of 0 is lowered as the
 *    angle 0, and the writer counts the inputs it found against
 *    qk_circuit_num_param_symbols(), refusing the circuit when they differ.
 *  - The text is the one Qiskit's own writer gives for the same transpiled
 *    circuit, qasm3.dumps(circuit, disable_constants=True,
 *    allow_aliasing=True, experimental=SWITCH_CASE_V1), the options of
 *    QRMI's client: byte for byte, for the gates written here.
 */

typedef parsec_qpu_json_t js_t;

static void qk_say(char *why, size_t room, const char *format, ...) __attribute__((format(printf, 3, 4)));
static void qk_say(char *why, size_t room, const char *format, ...)
{
    va_list ap;
    if( (NULL == why) || (0 == room) ) return;
    va_start(ap, format);
    vsnprintf(why, room, format, ap);
    va_end(ap);
}

/* ------------------------------------------------------------------------
 * The target
 *
 * What qiskit-ibm-runtime's convert_to_target makes of the configuration
 * and the properties of an IBM backend, for the gates a native circuit can
 * need once compiled:
 *   - Gates: those of basis_gates that the writer below takes (id, rz, sx,
 *     x, cz, cx), and measure. Not reset, delay or control flow, which a
 *     native circuit never needs, and no fractional gate (rx, rzz with
 *     angle bounds), which convert_to_target leaves out too unless asked.
 *     Another two-qubit basis gate (ecr) is not written: such a device has
 *     no two-qubit gate here, and a circuit that needs one is not compiled.
 *   - Where a gate applies: the coupling map of its entry in the
 *     configuration's gates, else the entries of the properties' gates,
 *     else the configuration's coupling map (two qubits) or every qubit
 *     (one). As given: no two-qubit gate is reversed.
 *   - Faulty parts: a qubit whose properties hold a value "operational"
 *     that is false, and a gate entry of such a qubit or whose own
 *     "operational" is false, are left out.
 *   - Errors and durations: gate_error and gate_length of a gate entry,
 *     readout_error and readout_length of a qubit, each with its unit read
 *     as qiskit.utils.units.apply_prefix does. A value that is not there, or
 *     whose unit is not one apply_prefix takes, is not known (NaN), where
 *     convert_to_target would raise.
 * --------------------------------------------------------------------- */

struct parsec_qpu_qk_target_s {
    QkTarget                    *target;
    parsec_qpu_qk_target_info_t  info;
};

static const struct {
    const char *name;
    QkGate      gate;
    uint32_t    nb_qubits;
} qk_gates[] = {
    { "id", QkGate_I,  1 },
    { "rz", QkGate_RZ, 1 },
    { "sx", QkGate_SX, 1 },
    { "x",  QkGate_X,  1 },
    { "cz", QkGate_CZ, 2 },
    { "cx", QkGate_CX, 2 },
};
#define QK_NB_GATES  (sizeof(qk_gates) / sizeof(qk_gates[0]))

/* The name of a gate an instruction of a transpiled circuit may have, and
 * that the writer writes as it is: those of the table above. */
static int qk_gate_written(const char *name)
{
    for( size_t g = 0; g < QK_NB_GATES; g++ ) {
        if( 0 == strcmp(name, qk_gates[g].name) ) return 1;
    }
    return 0;
}

/* qiskit.utils.units.apply_prefix: a unit of no character or of one is no
 * prefix; otherwise its first character is one. 0, or -1 for a unit it
 * would refuse. */
static int qk_apply_prefix(double value, const char *unit, double *out)
{
    static const struct { char c; int exp; } prefixes[] = {
        { 'f', -15 }, { 'p', -12 }, { 'n', -9 }, { 'u', -6 }, { 'm', -3 },
        { 'k', 3 }, { 'M', 6 }, { 'G', 9 }, { 'T', 12 }, { 'P', 15 }
    };
    size_t chars = 0;
    int exp = 0, found = 0;

    for( const unsigned char *c = (const unsigned char*)unit; '\0' != *c; c++ ) {
        if( 0x80 != (*c & 0xc0) ) chars++;                 /* characters, not bytes */
    }
    if( chars <= 1 ) { *out = value; return 0; }
    if( (0 == strncmp(unit, "\xc2\xb5", 2)) ) { exp = -6; found = 1; }   /* the micro sign */
    for( size_t k = 0; !found && (k < sizeof(prefixes) / sizeof(prefixes[0])); k++ ) {
        if( unit[0] == prefixes[k].c ) { exp = prefixes[k].exp; found = 1; }
    }
    if( !found ) return -1;
    /* As Python does it, to keep the round-off of the factor out. */
    *out = (exp < 0) ? value / pow(10.0, (double)-exp) : value * pow(10.0, (double)exp);
    return 0;
}

/* The value named `name` in a list of {"name", "unit", "value", ...}: 1 and
 * *value (converted by its unit), 0 when there is none, -1 when its value is
 * not a number or its unit is not known. A boolean is 1 or 0. */
static int qk_nduv(const js_t *list, const char *name, double *value)
{
    js_t item = { NULL, NULL }, member;

    if( 'a' != parsec_qpu_json_kind(list) ) return 0;
    while( parsec_qpu_json_next(list, &item) ) {
        char unit[16] = "";
        int truth;
        if( (PARSEC_SUCCESS != parsec_qpu_json_member(&item, "name", &member)) || !parsec_qpu_json_is(&member, name) ) continue;
        if( PARSEC_SUCCESS != parsec_qpu_json_member(&item, "value", &member) ) return -1;
        if( PARSEC_SUCCESS == parsec_qpu_json_bool(&member, &truth) ) {
            *value = truth ? 1.0 : 0.0;
            return 1;
        }
        if( PARSEC_SUCCESS != parsec_qpu_json_double(&member, value) ) return -1;
        if( PARSEC_SUCCESS == parsec_qpu_json_member(&item, "unit", &member) ) {
            const int64_t n = parsec_qpu_json_string(&member, unit, sizeof(unit));
            if( (n < 0) || (n >= (int64_t)sizeof(unit)) ) return -1;
        }
        return (0 == qk_apply_prefix(*value, unit, value)) ? 1 : -1;
    }
    return 0;
}

/* A list of qubits, [q0] or [q0, q1], of a device of n qubits. */
static int qk_qargs(const js_t *list, uint32_t n, uint32_t arity, uint32_t *qargs)
{
    js_t item = { NULL, NULL };
    uint32_t k = 0;

    if( 'a' != parsec_qpu_json_kind(list) ) return -1;
    while( parsec_qpu_json_next(list, &item) ) {
        int64_t q;
        if( (k == arity) || (PARSEC_SUCCESS != parsec_qpu_json_int(&item, &q)) || (q < 0) || (q >= (int64_t)n) ) return -1;
        qargs[k++] = (uint32_t)q;
    }
    if( (k != arity) || ((2 == arity) && (qargs[0] == qargs[1])) ) return -1;
    return 0;
}

/* The entry of the properties' gates for a gate on these qubits. */
static int qk_gate_props(const js_t *pgates, const char *name, uint32_t n, uint32_t arity, const uint32_t *qargs, js_t *params)
{
    js_t item = { NULL, NULL }, member;

    if( 'a' != parsec_qpu_json_kind(pgates) ) return 0;
    while( parsec_qpu_json_next(pgates, &item) ) {
        uint32_t q[2];
        if( (PARSEC_SUCCESS != parsec_qpu_json_member(&item, "gate", &member)) || !parsec_qpu_json_is(&member, name) ) continue;
        if( (PARSEC_SUCCESS != parsec_qpu_json_member(&item, "qubits", &member)) || (0 != qk_qargs(&member, n, arity, q)) ) continue;
        if( (q[0] != qargs[0]) || ((2 == arity) && (q[1] != qargs[1])) ) continue;
        if( PARSEC_SUCCESS != parsec_qpu_json_member(&item, "parameters", params) ) params->at = params->end = NULL;
        return 1;
    }
    return 0;
}

static int qk_cmp_pair(const void *a, const void *b)
{
    const uint32_t *x = (const uint32_t*)a, *y = (const uint32_t*)b;
    if( x[0] != y[0] ) return (x[0] > y[0]) - (x[0] < y[0]);
    return (x[1] > y[1]) - (x[1] < y[1]);
}

/* Where a gate applies, before faulty parts are left out: pairs (q0, q1),
 * q1 unused for a gate of one qubit. Sorted, each once. */
static int qk_gate_where(const js_t *config, const js_t *pgates, const char *name, uint32_t n, uint32_t arity,
                         uint32_t **where, uint32_t *nb)
{
    js_t cgates, item = { NULL, NULL }, member, list = { NULL, NULL };
    uint32_t room = 64, k = 0, *at;

    *where = NULL;
    *nb = 0;
    /* 1. The coupling map of the gate's entry in the configuration. */
    if( PARSEC_SUCCESS == parsec_qpu_json_member(config, "gates", &cgates) ) {
        while( (NULL == list.at) && parsec_qpu_json_next(&cgates, &item) ) {
            if( (PARSEC_SUCCESS == parsec_qpu_json_member(&item, "name", &member)) && parsec_qpu_json_is(&member, name) &&
                (PARSEC_SUCCESS == parsec_qpu_json_member(&item, "coupling_map", &member)) && ('a' == parsec_qpu_json_kind(&member)) ) {
                list = member;
            }
        }
    }
    if( NULL == (at = (uint32_t*)malloc(2 * room * sizeof(uint32_t))) ) return PARSEC_ERR_OUT_OF_RESOURCE;
#define QK_ADD(Q0, Q1) do {                                                             \
        if( k == room ) {                                                               \
            uint32_t *grown = (uint32_t*)realloc(at, 4 * room * sizeof(uint32_t));      \
            if( NULL == grown ) { free(at); return PARSEC_ERR_OUT_OF_RESOURCE; }        \
            at = grown; room *= 2;                                                      \
        }                                                                               \
        at[2 * k] = (Q0); at[2 * k + 1] = (Q1); k++;                                    \
    } while(0)
    if( NULL != list.at ) {
        item.at = NULL;
        while( parsec_qpu_json_next(&list, &item) ) {
            uint32_t q[2] = { 0, 0 };
            if( 0 == qk_qargs(&item, n, arity, q) ) QK_ADD(q[0], q[1]);
        }
    }
    /* 2. The entries of the gate in the properties. */
    if( (0 == k) && ('a' == parsec_qpu_json_kind(pgates)) ) {
        item.at = NULL;
        while( parsec_qpu_json_next(pgates, &item) ) {
            uint32_t q[2] = { 0, 0 };
            if( (PARSEC_SUCCESS != parsec_qpu_json_member(&item, "gate", &member)) || !parsec_qpu_json_is(&member, name) ) continue;
            if( (PARSEC_SUCCESS == parsec_qpu_json_member(&item, "qubits", &member)) && (0 == qk_qargs(&member, n, arity, q)) ) QK_ADD(q[0], q[1]);
        }
    }
    /* 3. The configuration's coupling map, or every qubit. */
    if( 0 == k ) {
        if( 1 == arity ) {
            for( uint32_t q = 0; q < n; q++ ) QK_ADD(q, 0);
        } else if( (PARSEC_SUCCESS == parsec_qpu_json_member(config, "coupling_map", &list)) && ('a' == parsec_qpu_json_kind(&list)) ) {
            item.at = NULL;
            while( parsec_qpu_json_next(&list, &item) ) {
                uint32_t q[2];
                if( 0 == qk_qargs(&item, n, 2, q) ) QK_ADD(q[0], q[1]);
            }
        }
    }
#undef QK_ADD
    qsort(at, k, 2 * sizeof(uint32_t), qk_cmp_pair);
    *nb = 0;
    for( uint32_t i = 0; i < k; i++ ) {
        if( (*nb > 0) && (0 == qk_cmp_pair(&at[2 * i], &at[2 * (*nb - 1)])) ) continue;
        at[2 * *nb] = at[2 * i];
        at[2 * *nb + 1] = at[2 * i + 1];
        (*nb)++;
    }
    *where = at;
    return PARSEC_SUCCESS;
}

int parsec_qpu_qk_target_read(const char *text, size_t length, parsec_qpu_qk_target_t **target, char *why, size_t room)
{
    parsec_qpu_qk_target_t *t;
    js_t root, config, props, member, basis, pqubits = { NULL, NULL }, pgates = { NULL, NULL };
    int64_t n64;
    uint32_t n;
    unsigned char *faulty = NULL;
    int rc = PARSEC_ERR_NOT_SUPPORTED;

    *target = NULL;
    if( PARSEC_SUCCESS != parsec_qpu_json_parse(text, length, &root) ) {
        qk_say(why, room, "the target is not one JSON value");
        return PARSEC_ERR_BAD_PARAM;
    }
    if( (PARSEC_SUCCESS != parsec_qpu_json_member(&root, "configuration", &config)) || ('o' != parsec_qpu_json_kind(&config)) ) {
        qk_say(why, room, "the target has no configuration");
        return PARSEC_ERR_NOT_SUPPORTED;
    }
    if( (PARSEC_SUCCESS == parsec_qpu_json_member(&root, "properties", &props)) && ('o' == parsec_qpu_json_kind(&props)) ) {
        if( PARSEC_SUCCESS != parsec_qpu_json_member(&props, "qubits", &pqubits) ) pqubits.at = pqubits.end = NULL;
        if( PARSEC_SUCCESS != parsec_qpu_json_member(&props, "gates", &pgates) ) pgates.at = pgates.end = NULL;
    } else {
        props.at = props.end = NULL;
    }
    if( (PARSEC_SUCCESS != parsec_qpu_json_member(&config, "n_qubits", &member)) || (PARSEC_SUCCESS != parsec_qpu_json_int(&member, &n64)) ||
        (n64 < 1) || (n64 > 1000000) ) {
        qk_say(why, room, "the configuration gives no number of qubits");
        return PARSEC_ERR_NOT_SUPPORTED;
    }
    n = (uint32_t)n64;
    if( (PARSEC_SUCCESS != parsec_qpu_json_member(&config, "basis_gates", &basis)) || ('a' != parsec_qpu_json_kind(&basis)) ) {
        qk_say(why, room, "the configuration has no basis gates");
        return PARSEC_ERR_NOT_SUPPORTED;
    }
    if( (NULL == (t = (parsec_qpu_qk_target_t*)calloc(1, sizeof(*t)))) || (NULL == (faulty = (unsigned char*)calloc(n, 1))) ) {
        free(t);
        return PARSEC_ERR_OUT_OF_RESOURCE;
    }
    t->info.nb_qubits = n;
    if( PARSEC_SUCCESS == parsec_qpu_json_member(&config, "backend_name", &member) ) {
        (void)parsec_qpu_json_string(&member, t->info.name, sizeof(t->info.name));
    }
    if( (PARSEC_SUCCESS == parsec_qpu_json_member(&config, "max_shots", &member)) && (PARSEC_SUCCESS == parsec_qpu_json_int(&member, &n64)) &&
        (n64 > 0) ) {
        t->info.max_shots = (n64 > (int64_t)UINT32_MAX) ? UINT32_MAX : (uint32_t)n64;
    }
    if( (NULL != props.at) && (PARSEC_SUCCESS == parsec_qpu_json_member(&props, "last_update_date", &member)) ) {
        (void)parsec_qpu_json_string(&member, t->info.date, sizeof(t->info.date));
    }

    /* The qubits that are not operational. */
    if( 'a' == parsec_qpu_json_kind(&pqubits) ) {
        js_t list = { NULL, NULL };
        for( uint32_t q = 0; (q < n) && parsec_qpu_json_next(&pqubits, &list); q++ ) {
            double operational;
            if( (1 == qk_nduv(&list, "operational", &operational)) && (0.0 == operational) ) {
                faulty[q] = 1;
                t->info.nb_faulty++;
            }
        }
    }

    t->target = qk_target_new(n);
    if( NULL == t->target ) { rc = PARSEC_ERR_OUT_OF_RESOURCE; goto fail; }
    for( size_t g = 0; g < QK_NB_GATES; g++ ) {
        js_t item = { NULL, NULL };
        QkTargetEntry *entry;
        uint32_t *where = NULL, nb_where = 0, kept = 0;
        int in_basis = 0;

        while( !in_basis && parsec_qpu_json_next(&basis, &item) ) in_basis = parsec_qpu_json_is(&item, qk_gates[g].name);
        if( !in_basis ) continue;
        if( PARSEC_SUCCESS != (rc = qk_gate_where(&config, &pgates, qk_gates[g].name, n, qk_gates[g].nb_qubits, &where, &nb_where)) ) goto fail;
        if( NULL == (entry = qk_target_entry_new(qk_gates[g].gate)) ) { free(where); rc = PARSEC_ERR_OUT_OF_RESOURCE; goto fail; }
        for( uint32_t w = 0; w < nb_where; w++ ) {
            const uint32_t *qargs = &where[2 * w];
            double error = NAN, duration = NAN, value;
            js_t params;
            if( faulty[qargs[0]] || ((2 == qk_gates[g].nb_qubits) && faulty[qargs[1]]) ) { t->info.nb_gates_faulty++; continue; }
            if( qk_gate_props(&pgates, qk_gates[g].name, n, qk_gates[g].nb_qubits, qargs, &params) && (NULL != params.at) ) {
                int r;
                if( (1 == qk_nduv(&params, "operational", &value)) && (0.0 == value) ) { t->info.nb_gates_faulty++; continue; }
                if( 1 == (r = qk_nduv(&params, "gate_error", &value)) ) error = value;
                else if( r < 0 ) t->info.nb_units_unknown++;
                if( 1 == (r = qk_nduv(&params, "gate_length", &value)) ) duration = value;
                else if( r < 0 ) t->info.nb_units_unknown++;
            }
            if( QkExitCode_Success != qk_target_entry_add_property(entry, qargs, qk_gates[g].nb_qubits, duration, error) ) continue;
            kept++;
        }
        free(where);
        if( 0 == kept ) {
            qk_target_entry_free(entry);
            continue;
        }
        if( QkExitCode_Success != qk_target_add_instruction(t->target, entry) ) {      /* it frees the entry */
            qk_say(why, room, "the target does not take gate %s", qk_gates[g].name);
            rc = PARSEC_ERROR;
            goto fail;
        }
        t->info.nb_gate_entries += kept;
        if( 2 == qk_gates[g].nb_qubits ) t->info.nb_two_qubit += kept;
        snprintf(t->info.gates + strlen(t->info.gates), sizeof(t->info.gates) - strlen(t->info.gates),
                 "%s%s", ('\0' == t->info.gates[0]) ? "" : " ", qk_gates[g].name);
    }
    {
        /* measure, on every qubit that is operational */
        QkTargetEntry *entry = qk_target_entry_new_measure();
        js_t list = { NULL, NULL };
        uint32_t kept = 0;
        if( NULL == entry ) { rc = PARSEC_ERR_OUT_OF_RESOURCE; goto fail; }
        for( uint32_t q = 0; q < n; q++ ) {
            double error = NAN, duration = NAN, value;
            int has = ('a' == parsec_qpu_json_kind(&pqubits)) && parsec_qpu_json_next(&pqubits, &list), r;
            if( faulty[q] ) continue;
            if( has ) {
                if( 1 == (r = qk_nduv(&list, "readout_error", &value)) ) error = value;
                else if( r < 0 ) t->info.nb_units_unknown++;
                if( 1 == (r = qk_nduv(&list, "readout_length", &value)) ) duration = value;
                else if( r < 0 ) t->info.nb_units_unknown++;
            }
            if( QkExitCode_Success == qk_target_entry_add_property(entry, &q, 1, duration, error) ) kept++;
        }
        if( (0 == kept) || (QkExitCode_Success != qk_target_add_instruction(t->target, entry)) ) {
            if( 0 == kept ) qk_target_entry_free(entry);
            qk_say(why, room, "the target has no qubit that can be measured");
            rc = PARSEC_ERR_NOT_SUPPORTED;
            goto fail;
        }
    }
    if( '\0' == t->info.gates[0] ) {
        qk_say(why, room, "none of the basis gates of %s is one this backend writes (id, rz, sx, x, cz, cx)", t->info.name);
        rc = PARSEC_ERR_NOT_SUPPORTED;
        goto fail;
    }
    free(faulty);
    *target = t;
    return PARSEC_SUCCESS;

  fail:
    free(faulty);
    parsec_qpu_qk_target_free(t);
    return rc;
}

void parsec_qpu_qk_target_free(parsec_qpu_qk_target_t *target)
{
    if( NULL == target ) return;
    if( NULL != target->target ) qk_target_free(target->target);
    free(target);
}

void parsec_qpu_qk_target_info(const parsec_qpu_qk_target_t *target, parsec_qpu_qk_target_info_t *info)
{
    *info = target->info;
}

/* ------------------------------------------------------------------------
 * Lowering
 * --------------------------------------------------------------------- */

/* Digits of the input names: p0..p9, p00..p11, ... */
static int qk_name_width(uint32_t nb_params)
{
    int w = 1;
    for( uint32_t n = (nb_params > 0) ? nb_params - 1 : 0; n >= 10; n /= 10 ) w++;
    return w;
}

static int qk_rotation(int opcode)
{
    return ((opcode >= PARSEC_QPU_OP_RX) && (opcode <= PARSEC_QPU_OP_RZ)) ||
           ((opcode >= PARSEC_QPU_OP_RXX) && (opcode <= PARSEC_QPU_OP_RZZ));
}

/* A native circuit, already checked (parsec_qpu_circuit_check), as a Qiskit
 * circuit with one register of nb_qubits bits. */
static QkCircuit *qk_lower(const parsec_qpu_circuit_t *c, char *why, size_t room)
{
    QkGate gate_of[PARSEC_QPU_OP_MAX];
    const parsec_qpu_op_t *ops = parsec_qpu_circuit_ops(c);
    const int width = qk_name_width(c->nb_params);
    QkCircuit *qc;
    QkClassicalRegister *creg;
    QkParam **sym;
    uint32_t *all;
    int failed = 0, nb_measures = 0;

    memset(gate_of, 0, sizeof(gate_of));
    gate_of[PARSEC_QPU_OP_H]   = QkGate_H;   gate_of[PARSEC_QPU_OP_X]   = QkGate_X;
    gate_of[PARSEC_QPU_OP_Y]   = QkGate_Y;   gate_of[PARSEC_QPU_OP_Z]   = QkGate_Z;
    gate_of[PARSEC_QPU_OP_RX]  = QkGate_RX;  gate_of[PARSEC_QPU_OP_RY]  = QkGate_RY;
    gate_of[PARSEC_QPU_OP_RZ]  = QkGate_RZ;  gate_of[PARSEC_QPU_OP_CX]  = QkGate_CX;
    gate_of[PARSEC_QPU_OP_CZ]  = QkGate_CZ;  gate_of[PARSEC_QPU_OP_RXX] = QkGate_RXX;
    gate_of[PARSEC_QPU_OP_RYY] = QkGate_RYY; gate_of[PARSEC_QPU_OP_RZZ] = QkGate_RZZ;

    if( NULL == (qc = qk_circuit_new(c->nb_qubits, 0)) ) return NULL;
    if( NULL == (creg = qk_classical_register_new(c->nb_qubits, PARSEC_QPU_QK_REGISTER)) ) {
        qk_circuit_free(qc);
        return NULL;
    }
    qk_circuit_add_classical_register(qc, creg);
    qk_classical_register_free(creg);
    sym = (QkParam**)calloc((size_t)c->nb_params + 1, sizeof(QkParam*));
    all = (uint32_t*)malloc((size_t)c->nb_qubits * sizeof(uint32_t));
    if( (NULL == sym) || (NULL == all) ) failed = 1;
    for( uint32_t p = 0; !failed && (p < c->nb_params); p++ ) {
        char name[16];
        snprintf(name, sizeof(name), "p%0*u", width, p);
        if( NULL == (sym[p] = qk_param_new_symbol(name)) ) failed = 1;
    }
    for( uint32_t i = 0; !failed && (i < c->nb_ops); i++ ) {
        const parsec_qpu_op_t *op = &ops[i];
        const uint32_t qs[2] = { op->q0, op->q1 };
        if( PARSEC_QPU_OP_MEASURE == op->opcode ) {
            nb_measures++;                          /* behind the barrier, below */
            continue;
        }
        if( !qk_rotation(op->opcode) ) {
            failed = (QkExitCode_Success != qk_circuit_gate(qc, gate_of[op->opcode], qs, NULL));
            continue;
        }
        if( (PARSEC_QPU_NO_PARAM == op->param) || (0.0 == op->angle) ) {
            /* A fixed angle; or a coefficient of 0, which is the angle 0. */
            const double angle = (PARSEC_QPU_NO_PARAM == op->param) ? op->angle : 0.0;
            failed = (QkExitCode_Success != qk_circuit_gate(qc, gate_of[op->opcode], qs, &angle));
            continue;
        }
        {
            /* coefficient * parameter, a symbolic product */
            QkParam *coef = qk_param_from_double(op->angle);
            QkParam *prod = qk_param_zero();
            const QkParam *ps[1];
            if( (NULL == coef) || (NULL == prod) || (QkExitCode_Success != qk_param_mul(prod, coef, sym[op->param])) ) {
                failed = 1;
            } else {
                ps[0] = prod;
                failed = (QkExitCode_Success != qk_circuit_parameterized_gate(qc, gate_of[op->opcode], qs, ps));
            }
            if( NULL != coef ) qk_param_free(coef);
            if( NULL != prod ) qk_param_free(prod);
        }
    }
    if( !failed && (nb_measures > 0) ) {
        for( uint32_t q = 0; q < c->nb_qubits; q++ ) all[q] = q;
        failed = (QkExitCode_Success != qk_circuit_barrier(qc, all, c->nb_qubits));
        for( uint32_t i = 0; !failed && (i < c->nb_ops); i++ ) {
            if( PARSEC_QPU_OP_MEASURE != ops[i].opcode ) continue;
            failed = (QkExitCode_Success != qk_circuit_measure(qc, ops[i].q0, ops[i].q0));
        }
    }
    for( uint32_t p = 0; (NULL != sym) && (p < c->nb_params); p++ ) {
        if( NULL != sym[p] ) qk_param_free(sym[p]);
    }
    free(sym);
    free(all);
    if( failed ) {
        qk_say(why, room, "a call of Qiskit's C library failed while lowering the circuit");
        qk_circuit_free(qc);
        return NULL;
    }
    return qc;
}

/* ------------------------------------------------------------------------
 * The writer: OpenQASM 3 of a transpiled circuit
 * --------------------------------------------------------------------- */

/* Mark the slots named in an expression. The names are 'p' and exactly
 * `width` digits, so they are found without a parser. */
static void qk_mark_slots(const char *expr, int width, uint32_t nb_params, unsigned char *used)
{
#define QK_WORD(C)  ((((C) | 32) >= 'a' && ((C) | 32) <= 'z') || ((C) >= '0' && (C) <= '9') || ('_' == (C)))
    for( const char *s = expr; '\0' != *s; s++ ) {
        uint32_t v = 0;
        int k = 0;
        if( ('p' != *s) || ((s > expr) && (QK_WORD(s[-1]) || ('.' == s[-1]))) ) continue;
        while( (k < width) && (s[1 + k] >= '0') && (s[1 + k] <= '9') ) {
            v = v * 10 + (uint32_t)(s[1 + k] - '0');
            k++;
        }
        if( (k == width) && !QK_WORD(s[1 + k]) && (v < nb_params) ) used[v] = 1;
    }
#undef QK_WORD
}

static int qk_write(const QkCircuit *tq, uint32_t nb_params, parsec_qpu_text_t *out, unsigned char *used, char *why, size_t room)
{
    const int width = qk_name_width(nb_params);
    const size_t n = qk_circuit_num_instructions(tq);
    parsec_qpu_text_t body = { 0 };
    size_t nb_used = 0;

    memset(used, 0, nb_params);
    for( size_t i = 0; i < n; i++ ) {
        QkCircuitInstruction in;
        int bad = 0;
        qk_circuit_get_instruction(tq, i, &in);
        if( 0 == strcmp(in.name, "measure") ) {
            if( (1 != in.num_qubits) || (1 != in.num_clbits) ) bad = 1;
            else parsec_qpu_text_add(&body, PARSEC_QPU_QK_REGISTER "[%u] = measure $%u;\n", in.clbits[0], in.qubits[0]);
        } else if( 0 == strcmp(in.name, "barrier") ) {
            parsec_qpu_text_add(&body, "barrier");
            for( uint32_t k = 0; k < in.num_qubits; k++ ) parsec_qpu_text_add(&body, "%s$%u", (k > 0) ? ", " : " ", in.qubits[k]);
            parsec_qpu_text_add(&body, ";\n");
        } else if( qk_gate_written(in.name) && (0 == in.num_clbits) ) {
            parsec_qpu_text_add(&body, "%s", in.name);
            if( in.num_params > 0 ) {
                parsec_qpu_text_add(&body, "(");
                for( uint32_t k = 0; k < in.num_params; k++ ) {
                    char *e = qk_param_str(in.params[k]);
                    if( NULL == e ) { bad = 1; break; }
                    qk_mark_slots(e, width, nb_params, used);
                    parsec_qpu_text_add(&body, "%s%s", (k > 0) ? ", " : "", e);
                    qk_str_free(e);
                }
                parsec_qpu_text_add(&body, ")");
            }
            for( uint32_t k = 0; k < in.num_qubits; k++ ) parsec_qpu_text_add(&body, "%s$%u", (k > 0) ? ", " : " ", in.qubits[k]);
            parsec_qpu_text_add(&body, ";\n");
        } else {
            bad = 1;
        }
        if( bad ) {
            qk_say(why, room, "instruction %zu of the compiled circuit, %s on %u qubit(s) and %u bit(s), is not one this backend writes",
                   i, in.name, in.num_qubits, in.num_clbits);
        }
        qk_circuit_instruction_clear(&in);
        if( bad ) {
            parsec_qpu_text_fini(&body);
            return PARSEC_ERR_NOT_SUPPORTED;
        }
    }
    /* The global phase is not written, as Qiskit's writer does not write it;
     * a symbol there alone would still be a parameter, and is caught here. */
    for( uint32_t p = 0; p < nb_params; p++ ) nb_used += used[p];
    if( nb_used != qk_circuit_num_param_symbols(tq) ) {
        qk_say(why, room, "%zu parameter(s) found in the gates of the compiled circuit, which has %zu",
               nb_used, qk_circuit_num_param_symbols(tq));
        parsec_qpu_text_fini(&body);
        return PARSEC_ERR_NOT_SUPPORTED;
    }
    parsec_qpu_text_add(out, "OPENQASM 3.0;\ninclude \"stdgates.inc\";\n");
    for( uint32_t p = 0; p < nb_params; p++ ) {
        if( used[p] ) parsec_qpu_text_add(out, "input float[64] p%0*u;\n", width, p);
    }
    parsec_qpu_text_add(out, "bit[%u] " PARSEC_QPU_QK_REGISTER ";\n", qk_circuit_num_clbits(tq));
    if( NULL != body.text ) parsec_qpu_text_add(out, "%s", body.text);
    nb_used = (size_t)body.failed;                  /* fini forgets it */
    parsec_qpu_text_fini(&body);
    return (nb_used || out->failed) ? PARSEC_ERR_OUT_OF_RESOURCE : PARSEC_SUCCESS;
}

int parsec_qpu_qk_compile(const parsec_qpu_circuit_t *circuit, const parsec_qpu_qk_target_t *target,
                          int optimization_level, int64_t seed, const char *qpy_path,
                          parsec_qpu_qk_compiled_t *compiled, char *why, size_t room)
{
    const int64_t t0 = parsec_qpu_now_ns();
    QkTranspileOptions options = qk_transpiler_default_options();
    QkTranspileResult result = { 0 };
    parsec_qpu_text_t text = { 0 };
    unsigned char *used = NULL;
    const char *bad = NULL;
    char *error = NULL;
    QkCircuit *qc;
    int rc;

    memset(compiled, 0, sizeof(*compiled));
    if( (PARSEC_SUCCESS != parsec_qpu_circuit_check(circuit, 0, &bad)) || (circuit->flags & PARSEC_QPU_CIRCUIT_EMPTY) ) {
        qk_say(why, room, "the circuit is not one that is compiled: %s", (NULL != bad) ? bad : "an empty job");
        return PARSEC_ERR_BAD_PARAM;
    }
    if( circuit->nb_qubits > target->info.nb_qubits ) {
        qk_say(why, room, "the circuit has %u qubits, the device %u", circuit->nb_qubits, target->info.nb_qubits);
        return PARSEC_ERR_NOT_SUPPORTED;
    }
    if( NULL == (qc = qk_lower(circuit, why, room)) ) return PARSEC_ERROR;

    if( (optimization_level >= 0) && (optimization_level <= 3) ) options.optimization_level = (uint8_t)optimization_level;
    options.seed = seed;
    if( QkExitCode_Success != qk_transpile(qc, target->target, &options, &result, &error) ) {
        qk_say(why, room, "Qiskit's transpiler refused the circuit: %s", (NULL != error) ? error : "no reason given");
        if( NULL != error ) qk_str_free(error);
        qk_circuit_free(qc);
        return PARSEC_ERR_NOT_SUPPORTED;
    }
    qk_circuit_free(qc);
    if( NULL != qpy_path ) {
        const QkCircuit *one[1] = { result.circuit };
        if( QkExitCode_Success != qk_qpy_dump_file(one, 1, qpy_path, &error) ) {
            qk_say(why, room, "the compiled circuit could not be written as QPY: %s", (NULL != error) ? error : "no reason given");
            if( NULL != error ) qk_str_free(error);
            rc = PARSEC_ERROR;
            goto done;
        }
    }
    if( NULL == (used = (unsigned char*)calloc((size_t)circuit->nb_params + 1, 1)) ) { rc = PARSEC_ERR_OUT_OF_RESOURCE; goto done; }
    if( PARSEC_SUCCESS != (rc = qk_write(result.circuit, circuit->nb_params, &text, used, why, room)) ) goto done;

    compiled->nb_params = circuit->nb_params;
    compiled->nb_qubits = circuit->nb_qubits;
    compiled->measured  = parsec_qpu_circuit_measured(circuit);
    for( uint32_t p = 0; p < circuit->nb_params; p++ ) compiled->nb_inputs += used[p];
    compiled->inputs = (uint32_t*)malloc(((size_t)compiled->nb_inputs + 1) * sizeof(uint32_t));
    if( NULL == compiled->inputs ) { rc = PARSEC_ERR_OUT_OF_RESOURCE; goto done; }
    for( uint32_t p = 0, k = 0; p < circuit->nb_params; p++ ) {
        if( used[p] ) compiled->inputs[k++] = p;
    }
    compiled->text   = text.text;
    compiled->length = text.length;
    text.text = NULL;
    compiled->compile_ns = parsec_qpu_now_ns() - t0;
    rc = PARSEC_SUCCESS;

  done:
    free(used);
    parsec_qpu_text_fini(&text);
    if( NULL != result.circuit ) qk_circuit_free(result.circuit);
    if( NULL != result.layout ) qk_transpile_layout_free(result.layout);
    if( PARSEC_SUCCESS != rc ) parsec_qpu_qk_compiled_fini(compiled);
    return rc;
}

void parsec_qpu_qk_compiled_fini(parsec_qpu_qk_compiled_t *compiled)
{
    free(compiled->text);
    free(compiled->inputs);
    memset(compiled, 0, sizeof(*compiled));
}

/* ------------------------------------------------------------------------
 * The Sampler's input
 * --------------------------------------------------------------------- */

static void qk_add_set(parsec_qpu_text_t *out, const parsec_qpu_qk_compiled_t *c, const double *values)
{
    parsec_qpu_text_add(out, "[");
    for( uint32_t k = 0; k < c->nb_inputs; k++ ) {
        char number[40];
        parsec_qpu_text_add(out, "%s%s", (k > 0) ? ", " : "", parsec_qpu_number_format(number, values[c->inputs[k]]));
    }
    parsec_qpu_text_add(out, "]");
}

int parsec_qpu_qk_sampler_input(parsec_qpu_text_t *out, const parsec_qpu_qk_pub_t *pubs, int nb_pubs, uint32_t shots)
{
    if( (nb_pubs < 1) || (0 == shots) ) return PARSEC_ERR_BAD_PARAM;
    for( int i = 0; i < nb_pubs; i++ ) {
        const parsec_qpu_qk_compiled_t *c = pubs[i].compiled;
        if( (0 == pubs[i].nb_sets) || ((0 == c->nb_inputs) && (1 != pubs[i].nb_sets)) ) return PARSEC_ERR_BAD_PARAM;
        for( uint32_t s = 0; (c->nb_inputs > 0) && (s < pubs[i].nb_sets); s++ ) {
            if( (NULL == pubs[i].values) || (NULL == pubs[i].values[s]) ) return PARSEC_ERR_BAD_PARAM;
            for( uint32_t k = 0; k < c->nb_inputs; k++ ) {
                if( !isfinite(pubs[i].values[s][c->inputs[k]]) ) return PARSEC_ERR_BAD_PARAM;
            }
        }
    }
    parsec_qpu_text_add(out, "{\"pubs\": [");
    for( int i = 0; i < nb_pubs; i++ ) {
        const parsec_qpu_qk_compiled_t *c = pubs[i].compiled;
        parsec_qpu_text_add(out, "%s[", (i > 0) ? ", " : "");
        parsec_qpu_text_add_string(out, c->text, c->length);
        parsec_qpu_text_add(out, ", ");
        if( 0 == c->nb_inputs ) {
            parsec_qpu_text_add(out, "null");
        } else if( 1 == pubs[i].nb_sets ) {
            qk_add_set(out, c, pubs[i].values[0]);
        } else {
            parsec_qpu_text_add(out, "[");
            for( uint32_t s = 0; s < pubs[i].nb_sets; s++ ) {
                if( s > 0 ) parsec_qpu_text_add(out, ", ");
                qk_add_set(out, c, pubs[i].values[s]);
            }
            parsec_qpu_text_add(out, "]");
        }
        parsec_qpu_text_add(out, ", %u]", shots);
    }
    parsec_qpu_text_add(out, "], \"shots\": %u, \"options\": {}, \"version\": 2, \"support_qiskit\": true}", shots);
    return out->failed ? PARSEC_ERR_OUT_OF_RESOURCE : PARSEC_SUCCESS;
}

/* ------------------------------------------------------------------------
 * The Sampler's result
 * --------------------------------------------------------------------- */

/* The value of a typed object {"__type__": type, "__value__": value}. */
static int qk_typed(const js_t *v, const char *type, const char *other, js_t *out)
{
    js_t t;
    if( (PARSEC_SUCCESS != parsec_qpu_json_member(v, "__type__", &t)) ||
        !(parsec_qpu_json_is(&t, type) || ((NULL != other) && parsec_qpu_json_is(&t, other))) ) return -1;
    return (PARSEC_SUCCESS == parsec_qpu_json_member(v, "__value__", out)) ? 0 : -1;
}

static int qk_b64(int ch)
{
    if( (ch >= 'A') && (ch <= 'Z') ) return ch - 'A';
    if( (ch >= 'a') && (ch <= 'z') ) return ch - 'a' + 26;
    if( (ch >= '0') && (ch <= '9') ) return ch - '0' + 52;
    if( '+' == ch ) return 62;
    if( '/' == ch ) return 63;
    return -1;
}

/* Standard base64, padded, nothing else in it. Decoded in place. */
static int qk_base64(unsigned char *s, size_t n, size_t *out_n)
{
    size_t o = 0, pad = 0;
    uint32_t acc = 0;
    int bits = 0;

    if( 0 != (n % 4) ) return -1;
    for( size_t i = 0; i < n; i++ ) {
        int v;
        if( '=' == s[i] ) {
            if( i + 2 < n ) return -1;                  /* only at the end */
            pad++;
            continue;
        }
        if( (pad > 0) || ((v = qk_b64(s[i])) < 0) ) return -1;
        acc = (acc << 6) | (uint32_t)v;
        bits += 6;
        if( bits >= 8 ) {
            bits -= 8;
            s[o++] = (unsigned char)(acc >> bits);
        }
    }
    if( pad > 2 ) return -1;
    *out_n = o;
    return 0;
}

/* Inflate one whole zlib stream, and nothing after it, into at most `room`
 * bytes: a stream that would give more is refused, not followed. */
static int qk_inflate(const unsigned char *in, size_t n, unsigned char *out, size_t room, size_t *got)
{
    z_stream z;
    int rc;

    *got = 0;
    if( (n > (size_t)UINT32_MAX) || (room > (size_t)UINT32_MAX) ) return -1;
    memset(&z, 0, sizeof(z));
    if( Z_OK != inflateInit(&z) ) return -1;
    z.next_in   = (Bytef*)(uintptr_t)in;
    z.avail_in  = (uInt)n;
    z.next_out  = out;
    z.avail_out = (uInt)room;
    rc = inflate(&z, Z_FINISH);                     /* Z_BUF_ERROR when it does not fit */
    *got = (size_t)z.total_out;
    inflateEnd(&z);
    return ((Z_STREAM_END == rc) && (0 == z.avail_in)) ? 0 : -1;
}

/* An .npy file of a C-ordered array of uint8 whose shape is `want`; where its data starts. */
static int qk_npy(const unsigned char *b, size_t n, const size_t *want, int ndim, size_t *data)
{
    char header[4096];
    size_t hl, off;
    const char *s;
    int k = 0;

    if( (n < 10) || (0 != memcmp(b, "\x93NUMPY", 6)) ) return -1;
    if( 1 == b[6] ) {
        hl = (size_t)b[8] | ((size_t)b[9] << 8);
        off = 10;
    } else if( ((2 == b[6]) || (3 == b[6])) && (n >= 12) ) {
        hl = (size_t)b[8] | ((size_t)b[9] << 8) | ((size_t)b[10] << 16) | ((size_t)b[11] << 24);
        off = 12;
    } else {
        return -1;
    }
    if( (hl >= sizeof(header)) || (off + hl > n) ) return -1;
    memcpy(header, b + off, hl);
    header[hl] = '\0';
    if( (NULL == strstr(header, "'descr': '|u1'")) || (NULL == strstr(header, "'fortran_order': False")) ) return -1;
    if( NULL == (s = strstr(header, "'shape': (")) ) return -1;
    s += strlen("'shape': (");
    while( ')' != *s ) {
        char *end;
        const unsigned long long v = strtoull(s, &end, 10);
        if( (end == s) || (k == ndim) || ((size_t)v != want[k]) ) return -1;
        k++;
        s = end;
        while( (',' == *s) || (' ' == *s) ) s++;
        if( '\0' == *s ) return -1;
    }
    if( k != ndim ) return -1;
    *data = off + hl;
    return 0;
}

static int qk_cmp_u64(const void *a, const void *b)
{
    const uint64_t x = *(const uint64_t*)a, y = *(const uint64_t*)b;
    return (x > y) - (x < y);
}

int parsec_qpu_qk_decode(const char *text, size_t length, const parsec_qpu_qk_expect_t *expect,
                         uint32_t nb_pubs, parsec_qpu_qk_counts_t *counts, char *why, size_t room)
{
    js_t root, value, pubs, pub = { NULL, NULL };
    uint32_t p = 0, first = 0, total = 0;
    unsigned char *raw = NULL, *data = NULL;
    uint64_t *shots = NULL;
    int rc = PARSEC_ERROR;

    for( uint32_t i = 0; i < nb_pubs; i++ ) total += expect[i].nb_sets;
    memset(counts, 0, (size_t)total * sizeof(*counts));
    if( (PARSEC_SUCCESS != parsec_qpu_json_parse(text, length, &root)) || (0 != qk_typed(&root, "PrimitiveResult", NULL, &value)) ||
        (PARSEC_SUCCESS != parsec_qpu_json_member(&value, "pub_results", &pubs)) || ('a' != parsec_qpu_json_kind(&pubs)) ) {
        qk_say(why, room, "the result is not a PrimitiveResult");
        return PARSEC_ERROR;
    }
    while( parsec_qpu_json_next(&pubs, &pub) ) {
        js_t pr, data_bin, db, fields, reg, ba, member, nd;
        const parsec_qpu_qk_expect_t *e = &expect[p];
        int64_t num_bits, slen;
        size_t nbytes, want_dims[3], ndim = 0, zn, got, start, size;
        uint64_t mask;

        if( p == nb_pubs ) { qk_say(why, room, "the result has more than the %u pub(s) of the job", nb_pubs); goto fail; }
        if( (0 != qk_typed(&pub, "SamplerPubResult", "PubResult", &pr)) ||
            (PARSEC_SUCCESS != parsec_qpu_json_member(&pr, "data", &data_bin)) || (0 != qk_typed(&data_bin, "DataBin", NULL, &db)) ||
            (PARSEC_SUCCESS != parsec_qpu_json_member(&db, "fields", &fields)) ||
            (PARSEC_SUCCESS != parsec_qpu_json_member(&fields, PARSEC_QPU_QK_REGISTER, &reg)) || (0 != qk_typed(&reg, "BitArray", NULL, &ba)) ||
            (PARSEC_SUCCESS != parsec_qpu_json_member(&ba, "num_bits", &member)) || (PARSEC_SUCCESS != parsec_qpu_json_int(&member, &num_bits)) ||
            (PARSEC_SUCCESS != parsec_qpu_json_member(&ba, "array", &member)) || (0 != qk_typed(&member, "ndarray", NULL, &nd)) ) {
            qk_say(why, room, "pub %u of the result is not a SamplerPubResult with a BitArray named " PARSEC_QPU_QK_REGISTER, p);
            goto fail;
        }
        if( (num_bits != (int64_t)e->nb_qubits) || (num_bits < 1) || (num_bits > 64) ) {
            qk_say(why, room, "pub %u of the result has %lld bits, %u were asked for", p, (long long)num_bits, e->nb_qubits);
            goto fail;
        }
        nbytes = ((size_t)num_bits + 7) / 8;
        if( e->nb_sets > 1 ) want_dims[ndim++] = e->nb_sets;
        want_dims[ndim++] = e->shots;
        want_dims[ndim++] = nbytes;
        size = (size_t)e->nb_sets * e->shots * nbytes;
        if( (slen = parsec_qpu_json_string(&nd, NULL, 0)) <= 0 ) { qk_say(why, room, "pub %u: the array is not base64 text", p); goto fail; }
        if( (NULL == (raw = (unsigned char*)malloc((size_t)slen + 1))) ||
            (NULL == (data = (unsigned char*)malloc(size + 4096 + 12))) ||
            (NULL == (shots = (uint64_t*)malloc((size_t)e->shots * sizeof(uint64_t)))) ) {
            rc = PARSEC_ERR_OUT_OF_RESOURCE;
            goto fail;
        }
        (void)parsec_qpu_json_string(&nd, (char*)raw, (size_t)slen + 1);
        if( 0 != qk_base64(raw, (size_t)slen, &zn) ) { qk_say(why, room, "pub %u: the array is not base64", p); goto fail; }
        if( 0 != qk_inflate(raw, zn, data, size + 4096 + 12, &got) ) { qk_say(why, room, "pub %u: the array is not a zlib stream of the size asked for", p); goto fail; }
        if( (0 != qk_npy(data, got, want_dims, (int)ndim, &start)) || (start + size != got) ) {
            qk_say(why, room, "pub %u: the array is not uint8 of the shape asked for", p);
            goto fail;
        }
        mask = (64 == num_bits) ? ~(uint64_t)0 : (((uint64_t)1 << num_bits) - 1);
        for( uint32_t s = 0; s < e->nb_sets; s++ ) {
            parsec_qpu_qk_counts_t *out = &counts[first + s];
            uint32_t nb = 0;
            for( uint32_t k = 0; k < e->shots; k++ ) {
                const unsigned char *b = data + start + ((size_t)s * e->shots + k) * nbytes;
                uint64_t x = 0;
                for( size_t j = 0; j < nbytes; j++ ) x = (x << 8) | b[j];
                if( (0 != (x & ~mask)) || (0 != (x & ~e->measured)) ) {
                    qk_say(why, room, "pub %u, set %u, shot %u: a bit of a qubit that is not measured is set", p, s, k);
                    goto fail;
                }
                shots[k] = x;
            }
            qsort(shots, e->shots, sizeof(uint64_t), qk_cmp_u64);
            for( uint32_t k = 0; k < e->shots; k++ ) nb += ((0 == k) || (shots[k] != shots[k - 1]));
            if( NULL == (out->pairs = (uint64_t*)malloc((size_t)nb * 2 * sizeof(uint64_t))) ) { rc = PARSEC_ERR_OUT_OF_RESOURCE; goto fail; }
            out->nb = 0;
            for( uint32_t k = 0; k < e->shots; ) {
                uint32_t end = k;
                while( (end < e->shots) && (shots[end] == shots[k]) ) end++;
                out->pairs[2 * out->nb]     = shots[k];
                out->pairs[2 * out->nb + 1] = end - k;
                out->nb++;
                k = end;
            }
        }
        first += e->nb_sets;
        free(raw); raw = NULL;
        free(data); data = NULL;
        free(shots); shots = NULL;
        p++;
    }
    if( p != nb_pubs ) { qk_say(why, room, "the result has %u pub(s), the job %u", p, nb_pubs); goto fail; }
    return PARSEC_SUCCESS;

  fail:
    free(raw);
    free(data);
    free(shots);
    parsec_qpu_qk_counts_fini(counts, total);
    return rc;
}

void parsec_qpu_qk_counts_fini(parsec_qpu_qk_counts_t *counts, uint32_t nb)
{
    for( uint32_t i = 0; i < nb; i++ ) {
        free(counts[i].pairs);
        counts[i].pairs = NULL;
        counts[i].nb = 0;
    }
}

void parsec_qpu_qk_threads(int threads)
{
    char number[16];
    if( threads < 1 ) return;
    snprintf(number, sizeof(number), "%d", threads);
    (void)setenv("RAYON_NUM_THREADS", number, 0);       /* 0: what the environment says stays */
    (void)setenv("TOKIO_WORKER_THREADS", number, 0);
}

#else

/* ISO C wants something in a translation unit. */
typedef int parsec_qpu_qiskit_is_not_built_t;

#endif  /* defined(PARSEC_HAVE_QPU_QRMI) */
