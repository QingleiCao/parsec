#!/usr/bin/env python3
"""Tables, macros and the embedded CSV of the report of ICLDisco/parsec#953, revision 2, from ../results.
Builds: up3-debug = the PR at its head 1bef44225; up3-nompi = the same without MPI; up32-debug = the head and
ICLDisco/parsec#954 together; up3stub-debug = the head with parsec_data_mark_modified() made to do nothing (a check
of the tests, not part of the PR). Kept from revision 1: up2base-debug and up2base-nompi = upstream master e4db313f1 with
the tests of e193e40cc (the tests of the head but for what needs the new function); up1x-debug = the library change of
#954 alone with the tests of both PRs at that time.
Timing labels: e4db313f1 = master, 1bef44225 = the PR, 97efbd4db = the PR before the maintainer's commit (control; the
library of e193e40cc)."""
import csv, collections, os, re, statistics as st, sys
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, "..", "results"); sys.path.insert(0, os.path.join(H, "..", "scripts"))
import gpu_rates as g
BASE, HEAD, CTL = "e4db313f1", "1bef44225", "97efbd4db"
data = []   # rows of the embedded CSV: table, item, configuration, build, quantity, value

# --- the new tests: failed checks by kind
cnt = collections.defaultdict(set); nrun = collections.Counter()
for x in csv.DictReader(open(os.path.join(R, "count.csv"))):
    k = (x["test"], x["build"], x["device"], x["ranks_or_mode"]); nrun[k] += 1
    cnt[k].add((int(x["exit"] != "0"), int(x["wrong_values"]), int(x["versions"]), int(x["loads"])))
    cfg = f'{x["device"]}, {x["ranks_or_mode"]}' + (" copy" if x["test"] == "ptg" else " ranks") + f', job {x["job"]}, run {x["run"]}'
    data.append(("new-tests", {"remote": "dtd_test_tile_remote_writer", "ptg": "gpu_writeback_version", "version": "dtd_test_tile_version (the test of ICLDisco/parsec PR 954)"}[x["test"]], cfg, x["build"], "old values / version checks / load checks", f'{x["wrong_values"]} / {x["versions"]} / {x["loads"]}'))
def cell(test, build, dev, n):
    s = cnt.get((test, build, dev, n))
    if not s: return "not run"
    assert len(s) == 1, (test, build, dev, n, s)      # every run gave the same counts
    f, w, v, l = next(iter(s))
    if not f: return "passes"
    return " + ".join(p for p in ((f"{w} values" if w else ""), (f"{v} versions" if v else ""), (f"{l} loads" if l else "")) if p)
B4 = ("up2base-debug", "up3-debug", "up1x-debug", "up32-debug")
rows = []
for n, name in (("default", "PTG, 1 process, copy by the completing thread"), ("queued", "PTG, 1 process, copy queued")):
    rows.append(f"{name} & " + " & ".join(cell("ptg", b, "gpu", n) for b in B4) + " \\\\")
rows.append(f"PTG, 1 process, build without MPI & {cell('ptg', 'up2base-nompi', 'gpu', 'default')} & {cell('ptg', 'up3-nompi', 'gpu', 'default')} & not run & not run \\\\")
rows.append("\\midrule")
for dev, n, name in (("gpu", "2", "DTD, 2 ranks, one GPU"), ("gpu", "3", "DTD, 3 ranks, one GPU"), ("gpu", "2q", "DTD, 2 ranks, one GPU, copy queued"), ("gpu", "1", "DTD, 1 rank, one GPU"), ("cpu", "2", "DTD, 2 ranks, CPU"), ("cpu", "3", "DTD, 3 ranks, CPU")):
    rows.append(f"{name} & " + " & ".join(cell("remote", b, dev, n) for b in B4) + " \\\\")
open(os.path.join(H, "res_test.tex"), "w").write("\n".join(rows) + "\n")
for b in B4:   # 3 ranks with the queued copy: as 3 ranks
    assert cnt.get(("remote", b, "gpu", "3")) == cnt.get(("remote", b, "gpu", "3q")), b
for n in ("1", "2", "3", "2q", "3q"):
    for dev in ("cpu", "gpu"): assert cell("version", "up32-debug", dev, n) == "passes", (dev, n)
nver = nrun["version", "up32-debug", "gpu", "2"]
ncount = min(nrun["remote", "up3-debug", "gpu", "2"], nrun["ptg", "up3-debug", "gpu", "default"])

# --- can the tests added by the maintainer's commit fail? The head with parsec_data_mark_modified() doing nothing
stub = collections.defaultdict(set)
for x in csv.DictReader(open(os.path.join(R, "stub.csv"))):
    stub[x["test"], x["mode"]].add((x["exit"] != "0", x["failed_checks"], x["messages"]))
    data.append(("tests-with-the-function-disabled", "api/data_mark_modified" if x["test"] == "api" else "gpu_writeback_version", f'{x["device"]}, {x["mode"]}, run {x["run"]}', x["build"], "exit code / failed checks (api) or old values (ptg) / messages", f'{x["exit"]} / {x["failed_checks"]} / {x["messages"]}'))
for k, v in stub.items(): assert len(v) == 1 and next(iter(v))[0], (k, v)      # the same in every run, and failing
stubapi = next(iter(stub["api", "1"]))[1]; stubptg = {next(iter(stub["ptg", a]))[1:] for a in ("default", "queued")}
assert len(stubptg) == 1; stubval, stubmsg = next(iter(stubptg)); stubloads = len([t for t in stubmsg.split("|") if t])

# --- the suites
def suite(f):
    t = open(os.path.join(R, f)).read(); m = re.search(r"(\d+) tests failed out of (\d+)", t)
    failed = re.findall(r"^\s+\d+ - (\S+) \((Failed|SEGFAULT|Timeout|Not Run|Subprocess aborted)\)", t.split("The following tests FAILED")[1], re.M) if "The following tests FAILED" in t else []
    skipped = len(re.findall(r"\*\*\*Skipped", t)); total = int(m.group(2)); nf = int(m.group(1))
    return total, total - nf - skipped, skipped, failed
S = {}
for b, ts in (("up2base-debug", ("cpu8", "gpu8")), ("up2base-nompi", ("cpu8", "gpu8")), ("up3-debug", ("cpu9", "gpu9")), ("up3-nompi", ("cpu9", "gpu9")), ("up32-debug", ("cpu9", "gpu9"))):
    for t in ts:
        S[b, t] = suite(f"{b}.{t}.ctest.txt"); tot, ok, sk, fl = S[b, t]
        data.append(("suite", "CPU suite" if t.startswith("cpu") else "GPU tests, one V100", "debug, paranoid, CUDA, " + ("no MPI" if "nompi" in b else "MPI"), b, "tests / pass / skipped / failed or not run", f"{tot} / {ok} / {sk} / {len(fl)}" + (": " + "; ".join(f"{n} ({w})" for n, w in fl) if fl else "")))
for k, v in S.items(): print(k, v)

OWN = "up3-debug"
# --- the test that fails now and then. Master: the two builds of the same library (with the tests of one PR or the other)
late = {(x["build"], x["variant"]): x for x in csv.DictReader(open(os.path.join(R, "late-successor.csv")))}
lrows = []; VAR = ("gpu", "small", "nopeer")
for bs, name in ((("up1base-debug", "up2base-debug"), "master"), ((OWN,), "this PR"), (("up32-debug",), "both PRs")):
    tot = lambda v, f: sum(int(late[b, v][f]) for b in bs)
    lrows.append(f"{name} & " + " & ".join(f"{tot(v, 'segfaults')} of {tot(v, 'runs')}" for v in VAR) + f" & {sum(tot(v, 'aborts') for v in VAR)} & {sum(tot(v, 'other_failures') for v in VAR)} \\\\")
    for b in bs:
        for v in VAR: data.append(("late-successor", "runtime/cuda/dtd_gpu_late_successor:gpu" + ("" if v == "gpu" else ":" + v), "one V100, debug build", b, "segfaults / aborts / other failures of runs", f"{late[b, v]['segfaults']} / {late[b, v]['aborts']} / {late[b, v]['other_failures']} of {late[b, v]['runs']}"))
open(os.path.join(H, "res_late.tex"), "w").write("\n".join(lrows) + "\n")

# --- which routine makes the copy (gdb breakpoint hits)
w = open(os.path.join(R, "which.txt")).read()
for blk in w.split("== ")[1:]:
    head = blk.split("\n")[0]
    for n, what in re.findall(r"^\s+(\d+) HIT (.*)$", blk, re.M): data.append(("copy-path", "gpu_writeback_version under gdb", head, head.split()[0], "breakpoint hits: " + what, n))

# --- do the GPU benchmarks call the new functions? (gdb breakpoint hits in the optimized build of the head)
wb = open(os.path.join(R, "which-benchmarks.txt")).read(); nbench = 0
for blk in wb.split("== ")[1:]:
    head = blk.split("\n")[0]; hits = dict((what, int(n)) for n, what in re.findall(r"^\s+(\d+) HIT (\S+)", blk, re.M)); nbench += 1
    assert "exited normally" in blk and hits.get("parsec_dtd_data_flush_all", 0) > 0, head      # the breakpoints work
    for fn in ("parsec_data_mark_modified_from_copy", "parsec_data_mark_modified", "parsec_dtd_data_flush_all"):
        data.append(("benchmark-calls", head, "optimized build under gdb", HEAD, "calls of " + fn, hits.get(fn, 0)))
        if fn != "parsec_dtd_data_flush_all": assert hits.get(fn, 0) == 0, (head, fn)
assert nbench == 2

# --- bytes sent to the GPU
sent = {}
for block in open(os.path.join(R, "stats.txt")).read().split("=== ")[1:]:
    c, n = re.match(r"(\w+), (\d+) passes", block).groups()
    sent[c, int(n)] = float(re.findall(r"([\d.]+)GB", block.split("Dev  1")[1].split("\n")[0])[1])
    if c in (BASE, HEAD): data.append(("bytes", "dtd_test_simple_gemm, n = 8192, tile 1024", f"{n} pass(es)", c, "GB sent from the host to the GPU", sent[c, int(n)]))

# --- GEMM rates and empty GPU tasks: master, the PR, and the PR before the maintainer's commit (control) in every run
r, run, nf = g.load(os.path.join(R, "gpu-up3-*.csv")); f = lambda v: "{:.0f} [{:.0f}, {:.0f}]".format(*g.q(v)); P = {}; C = {}; X = {}; out = []
def cmp(b, num, den, better):
    v = g.pairs(run, b, num, den); m, lo, hi = g.q(v); return (m, lo, hi, sum(better(x) for x in v), len(v))
def chg(t): return f"${g.pc(t[0], 1)}\\,\\%$ [${g.pc(t[1], 1)}$, ${g.pc(t[2], 1)}$]"
for b, n, t in g.BENCH:
    P[t] = cmp(b, HEAD, BASE, lambda x: x > 0); C[t] = cmp(b, CTL, BASE, lambda x: x > 0); X[t] = cmp(b, HEAD, CTL, lambda x: x > 0)
    out.append(f"GEMM, tile {t} (GFlop/s) & {f(r[b, BASE])} & {f(r[b, HEAD])} & {chg(P[t])} & {P[t][3]} of {P[t][4]} & ${g.pc(C[t][0], 1)}\\,\\%$ & {C[t][3]} of {C[t][4]} \\\\")
    for c in (BASE, HEAD, CTL): data.append(("gemm-rate-all-runs", f"n = {n}, tile {t}", "passes 3 to 6 of all runs", c, "GFlop/s: median [quartiles]", f(r[b, c])))
    for num, den, T in ((HEAD, BASE, P[t]), (CTL, BASE, C[t]), (HEAD, CTL, X[t])):
        data.append(("gemm-rate-run-by-run", f"n = {n}, tile {t}", f"{T[4]} runs", f"{num} / {den}", "change in percent: median [quartiles], runs in which the first is faster", f"{T[0]:+.1f} [{T[1]:+.1f}, {T[2]:+.1f}], {T[3]}"))
    for c in (BASE, HEAD, CTL):
        for k in sorted(k[2] for k in run if k[0] == b and k[1] == c):
            data.append(("gemm-rate", f"n = {n}, tile {t}", f"file {k[0] + 1}, round {k[1]}", c, "GFlop/s, median of passes 3 to 6", round(st.median(run[b, c, k]), 1)))
fq = lambda x: "{:.2f} [{:.2f}, {:.2f}]".format(*g.q(x))
for b, name in (("noop1-us", "Empty GPU task, 1 tile (\\textmu s)"), ("noop3-us", "Empty GPU task, 3 tiles (\\textmu s)")):
    P[b] = cmp(b, HEAD, BASE, lambda x: x < 0); C[b] = cmp(b, CTL, BASE, lambda x: x < 0); X[b] = cmp(b, HEAD, CTL, lambda x: x < 0)
    out.append(f"{name} & {fq(r[b, BASE])} & {fq(r[b, HEAD])} & {chg(P[b])} & {P[b][3]} of {P[b][4]} & ${g.pc(C[b][0], 1)}\\,\\%$ & {C[b][3]} of {C[b][4]} \\\\")
    for num, den, T in ((HEAD, BASE, P[b]), (CTL, BASE, C[b]), (HEAD, CTL, X[b])):
        data.append(("empty-gpu-task-run-by-run", b, f"{T[4]} runs", f"{num} / {den}", "change of the time per task in percent: median [quartiles], runs in which the first is faster", f"{T[0]:+.1f} [{T[1]:+.1f}, {T[2]:+.1f}], {T[3]}"))
    for c in (BASE, HEAD, CTL):
        data.append(("empty-gpu-task", b, "all runs", c, "microseconds per task: median [quartiles]", fq(r[b, c])))
        for k in sorted(k[2] for k in run if k[0] == b and k[1] == c):
            data.append(("empty-gpu-task", b, f"file {k[0] + 1}, round {k[1]}", c, "microseconds per task", round(st.median(run[b, c, k]), 3)))
open(os.path.join(H, "res_gpu.tex"), "w").write("\n".join(out) + "\n")
m = [f"\\newcommand{{\\NREG}}{{{P[512][4]}}}", f"\\newcommand{{\\NCOUNT}}{{{ncount}}}", f"\\newcommand{{\\SENTBASE}}{{{sent[BASE, 6]:.1f}}}", f"\\newcommand{{\\SENTHEAD}}{{{sent[HEAD, 6]:.1f}}}",
     f"\\newcommand{{\\NVER}}{{{nver}}}", f"\\newcommand{{\\STUBAPI}}{{{stubapi}}}", f"\\newcommand{{\\STUBVAL}}{{{stubval}}}", f"\\newcommand{{\\STUBLOADS}}{{{stubloads}}}"]
for key, tag in ((512, "GA"), (1024, "GB"), (2048, "GC"), ("noop1-us", "NA"), ("noop3-us", "NB")):
    for T, pre in ((P, "P"), (C, "C"), (X, "X")):
        m += [f"\\newcommand{{\\{pre}{tag}}}{{{g.pc(T[key][0], 1)}}}", f"\\newcommand{{\\{pre}{tag}W}}{{{T[key][3]}}}", f"\\newcommand{{\\{pre}{tag}L}}{{{T[key][4] - T[key][3]}}}"]
for k in P: print(k, "PR/master", P[k], "control/master", C[k], "PR/control", X[k])
for k in P: assert P[k][1] <= 0 <= P[k][2], (k, P[k])     # gpu_text.tex says so

# --- CPU: empty DTD tasks, one core (phase3.c)
import cpu_phases as cp
CPUHOW = open(os.path.join(H, "cpu_how.txt")).read().strip()
SER = tuple((tag, "b04", f"\\texttt{{b04}}, series {i + 1}") for i, tag in enumerate(("up3", "up3b")))
ctext, cstatus, csum, crows = cp.summary(R, BASE, HEAD, "PR", data, other="4faba33c0", other_name="\\upr{954}", touches=False, series=SER, how=CPUHOW)
open(os.path.join(H, "res_cpu.tex"), "w").write("\n".join(crows) + "\n")
m += [f"\\newcommand{{\\CPUSTATUS}}{{{cstatus}}}", f"\\newcommand{{\\CPUSUMMARY}}{{{csum}}}", f"\\newcommand{{\\CPUTEXT}}{{{ctext}}}", f"\\newcommand{{\\DATAROWS}}{{{len(data)}}}"]
open(os.path.join(H, "res_macros.tex"), "w").write("\n".join(m) + "\n")
with open(os.path.join(H, "icl-pr953-data.csv"), "w", newline="") as fh:
    wr = csv.writer(fh); wr.writerow(("table", "item", "configuration", "build", "quantity", "value")); wr.writerows(data)
print("\n".join(rows)); print("\n".join(lrows)); print("\n".join(out)); print("\n".join(m)); print("\n".join(crows)); print(len(data), "data rows;", nf, "timing files")
