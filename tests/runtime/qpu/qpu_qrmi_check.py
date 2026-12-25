#!/usr/bin/env python3
#
# Copyright (c) 2026      The University of Tennessee and The University
#                         of Tennessee Research Foundation.  All rights
#                         reserved.
#
"""What the qrmi backends write, checked with Qiskit and Qiskit Aer, on the
files `qpu_qrmi_lowering TARGET --write DIR` leaves in DIR. Nothing here
reaches a provider: the circuits run on Aer, on this machine.

For each circuit of DIR:
  1. Qiskit reads the text (qasm3.loads).
  2. The text against Qiskit's own writer on the same compiled circuit (the
     QPY the C program wrote), with the options of QRMI's client.
  3. The Sampler input: it holds the text; its values follow the parameters
     Qiskit finds, which are the slots still in the circuit, in their order.
  4. The exact distribution of the text, bound by position with the values of
     the input, against one built here from the native operations.
  5. Aer's SamplerV2 on the text, bound the same way. Its result is written as
     qiskit-ibm-runtime's RuntimeEncoder writes it (transcribed below, see
     encode()) to <circuit>.result.json, and the counts in it to
     <circuit>.expected.txt, for `qpu_qrmi_lowering TARGET --decode DIR`.

  usage: qpu_qrmi_check.py DIR [--shots N] [--seed S]
"""
import argparse
import base64
import difflib
import glob
import io
import json
import os
import sys
import zlib

import numpy as np
import qiskit
from qiskit import qasm3, qpy
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit.transpiler import Layout, TranspileLayout
from qiskit_aer.primitives import SamplerV2

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument('dir')
parser.add_argument('--shots', type=int, default=64)
parser.add_argument('--seed', type=int, default=4242)
args = parser.parse_args()
D = args.dir
SHOTS = args.shots
bad = 0


def fail(msg):
    global bad
    bad += 1
    print('   FAIL', msg)


# --- The distribution of the native circuit -----------------------------------------------
# Opcodes of parsec_qpu_opcode_t (parsec/mca/device/qpu/device_qpu.h).
def reference(nat, vals):
    n = nat['nb_qubits']
    qc = QuantumCircuit(n)
    measured = []
    for opc, q0, q1, p, a in nat['ops']:
        t = a if p < 0 else a * vals[p]
        if opc == 1: qc.h(q0)
        elif opc == 2: qc.x(q0)
        elif opc == 3: qc.y(q0)
        elif opc == 4: qc.z(q0)
        elif opc == 5: qc.rx(t, q0)
        elif opc == 6: qc.ry(t, q0)
        elif opc == 7: qc.rz(t, q0)
        elif opc == 8: qc.cx(q0, q1)
        elif opc == 9: qc.cz(q0, q1)
        elif opc == 10: qc.rxx(t, q0, q1)
        elif opc == 11: qc.ryy(t, q0, q1)
        elif opc == 12: qc.rzz(t, q0, q1)
        elif opc == 13: measured.append(q0)
        else: raise ValueError(opc)
    probs = Statevector(qc).probabilities()
    out = {}
    for idx, pr in enumerate(probs):
        if pr < 1e-15: continue
        bits = 0
        for q in measured:            # bit q is qubit q; a bit not measured stays 0
            bits |= ((idx >> q) & 1) << q
        out[bits] = out.get(bits, 0.0) + pr
    return out


MID = {}


def exact_of_text(circ):
    """The exact distribution over the bits of a circuit with measures. A
    measure becomes a CX onto an ancilla of its own, read at the end
    (deferred measurement), so that a gate after a measure on its qubit is
    computed right too; MID[id] counts such gates (there must be none)."""
    # the qubits something acts on, renumbered from 0: a text for a device of
    # many qubits touches few of them
    touched = sorted({circ.find_bit(q).index for i in circ.data if i.operation.name != 'barrier' for q in i.qubits})
    ren = {q: k for k, q in enumerate(touched)}
    done, mid = set(), 0
    for i in circ.data:
        qs = [circ.find_bit(q).index for q in i.qubits]
        if i.operation.name == 'measure': done.add(qs[0])
        elif i.operation.name != 'barrier' and done.intersection(qs): mid += 1
    nm = sum(1 for i in circ.data if i.operation.name == 'measure') if mid else 0
    n = len(touched)
    pairs = []
    body = QuantumCircuit(n + nm)
    for i in circ.data:
        if i.operation.name == 'barrier':
            continue
        qs = [ren[circ.find_bit(q).index] for q in i.qubits]
        if i.operation.name == 'measure':
            if mid:
                a = n + len(pairs)
                body.cx(qs[0], a)
            else:
                a = qs[0]
            pairs.append((a, circ.find_bit(i.clbits[0]).index))
            continue
        body.append(i.operation, qs)
    MID[id(circ)] = mid
    if body.num_qubits > 24:
        return None
    probs = Statevector(body).probabilities()
    out = {}
    for idx, pr in enumerate(probs):
        if pr < 1e-15: continue
        bits = 0
        for q, c in pairs:
            bits |= ((idx >> q) & 1) << c
        out[bits] = out.get(bits, 0.0) + pr
    return out


def tvd(a, b):
    return 0.5 * sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in set(a) | set(b))


# --- RuntimeEncoder, as far as a Sampler result needs it ----------------------------------
# Transcribed from qiskit-ibm-runtime's RuntimeEncoder (its json module, main
# branch, read 2026-12-04): typed values are {"__type__": T, "__value__": V};
# an ndarray that is not of object dtype is base64 of zlib of np.save's bytes
# (allow_pickle=False). Not run against the real class, which these tests do
# not need installed.
def enc_ndarray(a):
    buf = io.BytesIO()
    np.save(buf, a, allow_pickle=False)
    return {'__type__': 'ndarray',
            '__value__': base64.standard_b64encode(zlib.compress(buf.getvalue())).decode('ascii')}


def encode(res):
    pubs = []
    for pr in res:
        fields = {}
        for name in pr.data:
            ba = pr.data[name]
            fields[name] = {'__type__': 'BitArray', '__value__': {'array': enc_ndarray(ba.array), 'num_bits': ba.num_bits}}
        db = {'__type__': 'DataBin', '__value__': {'field_names': list(pr.data), 'shape': list(pr.data.shape), 'fields': fields}}
        pubs.append({'__type__': 'SamplerPubResult', '__value__': {'data': db, 'metadata': {'circuit_metadata': {}}}})
    return {'__type__': 'PrimitiveResult', '__value__': {'pub_results': pubs, 'metadata': {'version': 2}}}


print('Qiskit %s, Aer SamplerV2, %d shots, seed %d' % (qiskit.__version__, SHOTS, args.seed))
CASES = sorted(os.path.basename(p)[:-len('.native.json')] for p in glob.glob(os.path.join(D, '*.native.json')))
if not CASES:
    fail('no circuit in %s' % D)

for name in CASES:
    print(name)
    text = open(f'{D}/{name}.qasm').read()
    nat = json.load(open(f'{D}/{name}.native.json'))
    inp = json.load(open(f'{D}/{name}.sampler.json'))
    # 1. Qiskit reads it
    L = qasm3.loads(text)
    print('   read: %d qubits, %d bits, registers %s, %d parameters %s' % (
        L.num_qubits, L.num_clbits, [r.name for r in L.cregs], len(L.parameters), [p.name for p in L.parameters]))
    if [r.name for r in L.cregs] != ['c'] or L.num_clbits != nat['nb_qubits']:
        fail('the register is not c of %d bits' % nat['nb_qubits'])
    # 2. Qiskit's own writer on the same compiled circuit
    T = qpy.load(open(f'{D}/{name}.transpiled.qpy', 'rb'))[0]
    T._layout = TranspileLayout(initial_layout=Layout({q: i for i, q in enumerate(T.qubits)}),
                                input_qubit_mapping={q: i for i, q in enumerate(T.qubits)})
    P = qasm3.dumps(T, disable_constants=True, allow_aliasing=True,
                    experimental=qasm3.ExperimentalFeatures.SWITCH_CASE_V1)
    if P == text:
        print('   the text is the one Qiskit\'s writer gives (%d lines)' % text.count('\n'))
    else:
        d = list(difflib.unified_diff(P.splitlines(), text.splitlines(), 'qiskit', 'c', lineterm='', n=0))
        fail('the text differs from the one Qiskit\'s writer gives: %d lines of diff' % len(d))
        for line in d[:16]: print('     ', line)
    # 3. the input
    if len(inp['pubs']) != 1:
        fail('%d pubs in the input' % len(inp['pubs']))
    pub = inp['pubs'][0]
    if pub[0] != text: fail('the input does not hold the text')
    if pub[2] != SHOTS: fail('the pub says %s shots' % pub[2])
    if (inp.get('shots'), inp.get('version'), inp.get('support_qiskit'), inp.get('options')) != (SHOTS, 2, True, {}):
        fail('fields of the input: %s' % {k: inp.get(k) for k in ('shots', 'version', 'support_qiskit', 'options')})
    names = [p.name for p in L.parameters]
    width = nat['width']
    slots = [int(s[1:]) for s in names]
    if names != sorted(names) or slots != sorted(slots) or any(len(s) != 1 + width for s in names):
        fail('the names of the parameters are not in the order of the slots: %s' % names)
    if pub[1] is None:
        sets = [[]]
        if names: fail('no values for %d parameters' % len(names))
    else:
        sets = pub[1] if isinstance(pub[1][0], list) else [pub[1]]
    if len(sets) != len(nat['values']): fail('%d sets of values, want %d' % (len(sets), len(nat['values'])))
    for b, vals in enumerate(sets):
        want = [nat['values'][b][s] for s in slots]
        if vals != want: fail('set %d: values %s, want %s' % (b, vals, want))
    dropped = [s for s in range(nat['nb_params']) if s not in slots]
    print('   input: %d set(s) of %d values; slots not in the text: %s' % (len(sets), len(names), dropped or 'none'))
    # 4. exact distributions
    for b, vals in enumerate(sets):
        ref = reference(nat, nat['values'][b])
        Lb = L.assign_parameters(dict(zip(L.parameters, vals))) if names else L
        Tb = T.assign_parameters({p: nat['values'][b][int(p.name[1:])] for p in T.parameters}) if T.parameters else T
        el, et = exact_of_text(Lb), exact_of_text(Tb)
        if el is None or et is None:
            fail('set %d: not computed exactly (too many qubits)' % b)
            continue
        dl, dt = tvd(ref, el), tvd(ref, et)
        print('   set %d: distance to the native circuit, text %.2e, compiled circuit %.2e (%d outcomes); '
              'gates after a measure on its qubit: %d' % (b, dl, dt, len(ref), MID[id(Lb)]))
        if dl > 1e-9 or dt > 1e-9: fail('the distribution differs')
        if MID[id(Lb)]: fail('a gate after a measure on its qubit')
    # 5. Aer's SamplerV2, values by position as the service binds them, on the
    #    qubits the text touches, renumbered (the parameters keep their names
    #    and so their order)
    touched = sorted({L.find_bit(q).index for i in L.data for q in i.qubits})
    ren = {q: k for k, q in enumerate(touched)}
    C = QuantumCircuit(len(touched))
    for r in L.cregs: C.add_register(r)
    for i in L.data:
        C.append(i.operation, [ren[L.find_bit(q).index] for q in i.qubits], [C.clbits[L.find_bit(c).index] for c in i.clbits])
    assert [p.name for p in C.parameters] == names
    arr = np.array(sets if len(sets) > 1 else sets[0]) if names else None
    res = SamplerV2(seed=args.seed).run([(C, arr, SHOTS)]).result()
    ba = res[0].data.c
    with open(f'{D}/{name}.result.json', 'w') as f:
        json.dump(encode(res), f)
        f.write('\n')
    with open(f'{D}/{name}.expected.txt', 'w') as f:
        for b in range(len(sets)):
            counts = ba.get_counts(loc=b) if ba.shape else ba.get_counts()
            for s in sorted(counts, key=lambda s: int(s, 2)):
                f.write('%d %d %d\n' % (b, int(s, 2), counts[s]))
            ref = reference(nat, nat['values'][b])
            emp = {int(s, 2): c / SHOTS for s, c in counts.items()}
            print('   set %d: Aer, %d shots, distance to the native circuit %.3f' % (b, SHOTS, tvd(ref, emp)))
    print('   BitArray: shape %s, num_bits %d, array %s %s' % (ba.shape, ba.num_bits, ba.array.dtype, ba.array.shape))

print('\n%d failed' % bad)
sys.exit(1 if bad else 0)
