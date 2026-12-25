#!/usr/bin/env python3
#
# Copyright (c) 2026      The University of Tennessee and The University
#                         of Tennessee Research Foundation.  All rights
#                         reserved.
#
"""What an adapter holds, through the protocol and nothing else: for the
adapter of the tests and for the two adapter programs of tools/qpu, which
share the protocol half. A client, not an adapter: it starts nothing and
talks to the adapter qpu_adapter_run started, which the test definition
names (and check_no_hardware.cmake reads):

  qpu_held_check.py --socket PATH --texts DIR [--max-prepared 2] [--first-ns NS | --first-costs] [--no-bad-requests]

DIR holds circuits as OpenQASM 3 (the texts runtime/qpu/qasm writes). Checked:
`held` is empty before any job, and says no first cost; a circuit's first
job says `first`, its second does not; `held` names the circuits that ran,
the most recently used first, at most `max`, and refuses a `max` that is not
a count (not with --no-bad-requests: the adapter of the tests takes such a
request for a client that breaks the protocol, and fails the test); another
session sees them too; with --max-prepared 2 (the adapter
started with it), a circuit that is dropped is not held any more; and what
a first job takes beyond a job: exactly NS (--first-ns), or more than
nothing (--first-costs, an adapter that compiles at the first run). No
quantum device is involved: the adapter is the test's or a simulator.
"""
import argparse, json, os, socket, sys, time

errors = []


def expect(cond, what):
    if not cond:
        errors.append(what)
        sys.stderr.write("qpu_held_check: %s\n" % what)


class Client:
    def __init__(self, path, session):
        self.s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.s.settimeout(120)
        self.s.connect(path)
        self.f = self.s.makefile("rwb")
        self.seq = 0
        r = self.ask(op="hello", protocol=1, session=session)
        expect(r.get("ok") and r.get("physical") is False, "hello: %s" % r)

    def ask(self, **req):
        self.seq += 1
        req["seq"] = self.seq
        self.f.write((json.dumps(req) + "\n").encode())
        self.f.flush()
        line = self.f.readline()
        if not line:
            raise SystemExit("qpu_held_check: the adapter closed the connection")
        return json.loads(line)

    def job(self, tag, name, inputs):
        r = self.ask(op="submit", tag=tag, entries=[dict(circuit=name, shots=16, key="0x%x" % (0x100 + int(tag, 16)), attempt=1,
                                                         params=[0.25] * inputs)])
        expect(r.get("ok"), "submit of %s: %s" % (name, r))
        job = r.get("job")
        deadline = time.time() + 600
        while time.time() < deadline:
            w = self.ask(op="wait", timeout_ms=5000, max=8)
            done = [j for j in w.get("jobs", []) if j.get("job") == job]
            if done:
                expect(done[0].get("state") == "done", "the job of %s ended %s" % (name, done[0].get("state")))
                break
        r = self.ask(op="results", job=job)
        expect(r.get("ok") and len(r.get("entries", [])) == 1, "results of %s: %s" % (name, str(r)[:200]))
        e = r["entries"][0] if r.get("entries") else {}
        expect(isinstance(e.get("first"), bool), "the result of %s does not say first: %s" % (name, sorted(e)))
        return e.get("first")

    def held(self, most):
        r = self.ask(op="held", max=most)
        expect(r.get("ok") and isinstance(r.get("circuits"), list), "held %d: %s" % (most, r))
        return r.get("circuits", []), r.get("first_ns")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--socket", required=True)
    ap.add_argument("--texts", required=True)
    ap.add_argument("--max-prepared", type=int, default=0)
    ap.add_argument("--first-ns", type=int, default=None)
    ap.add_argument("--first-costs", action="store_true")
    ap.add_argument("--no-bad-requests", action="store_true")
    a = ap.parse_args()

    texts = {}
    for i, name in enumerate(("0xa1", "0xb2", "0xc3")):
        with open(os.path.join(a.texts, "c%03d.qasm" % i)) as f:
            texts[name] = f.read()
    inputs = {n: t.count("input float") for n, t in texts.items()}
    A, B, C = "0xa1", "0xb2", "0xc3"

    c = Client(a.socket, "0x7e57")
    names, first_ns = c.held(8)
    expect(names == [], "held before any job: %s" % names)
    expect(first_ns is None, "a first cost said before any first job: %s" % first_ns)
    for n in (A, B):
        r = c.ask(op="prepare", circuit=n, qasm=texts[n])
        expect(r.get("ok"), "prepare %s: %s" % (n, r))
    expect(c.job("0x1", A, inputs[A]) is True, "the first job of a circuit does not say first")
    expect(c.job("0x2", A, inputs[A]) is False, "the second job of a circuit says first")
    expect(c.job("0x3", B, inputs[B]) is True, "the first job of another circuit does not say first")
    names, first_ns = c.held(8)
    expect(names == [B, A], "held: %s, not the two, the most recently used first" % names)
    expect(c.held(1)[0] == [B], "held at most one: not the last one used")
    expect(c.held(0)[0] == [], "held at most none: not none")
    if not a.no_bad_requests:
        for bad in (-1, True, "2"):
            r = c.ask(op="held", max=bad)
            expect(not r.get("ok") and r.get("error") == "bad_request", "held with max %r: %s" % (bad, r))
        r = c.ask(op="held")
        expect(not r.get("ok") and r.get("error") == "bad_request", "held without max: %s" % r)
    if a.first_ns is not None:
        expect(first_ns == a.first_ns, "a first job is said to take %s ns more, expected %d" % (first_ns, a.first_ns))
    elif a.first_costs:
        expect(isinstance(first_ns, int) and 0 < first_ns < 3600 * 10 ** 9,
               "an adapter that compiles at the first run says a first job takes %s ns more" % first_ns)
    else:
        expect(first_ns is None or (isinstance(first_ns, int) and 0 <= first_ns < 3600 * 10 ** 9), "first_ns %s" % first_ns)

    # Another client of the same adapter finds them there.
    other = Client(a.socket, "0x07e4")
    expect(other.held(8)[0] == [B, A], "held for another session: not the two")
    other.ask(op="bye")

    if a.max_prepared == 2:
        # A third circuit: the one prepared first is dropped, and is not held any more.
        r = c.ask(op="prepare", circuit=C, qasm=texts[C])
        expect(r.get("ok"), "prepare %s: %s" % (C, r))
        expect(c.held(8)[0] == [B], "held after the oldest circuit was dropped: %s" % c.held(8)[0])
        expect(c.job("0x4", C, inputs[C]) is True, "the first job of a third circuit does not say first")
        expect(c.held(8)[0] == [C, B], "held: %s, not the two that are left" % c.held(8)[0])
    c.ask(op="bye")
    print("qpu_held_check: %s" % ("FAILED (%d)" % len(errors) if errors else "passed"))
    return 1 if errors else 0


sys.exit(main())
