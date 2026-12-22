#!/usr/bin/env python3
"""Tables, macros and the embedded CSV of the report of ICLDisco/parsec#954, from ../results.
Builds: up1-debug = the PR (4faba33c0); up1base-debug = upstream master e4db313f1 with the test of the PR;
up12-debug = this PR and ICLDisco/parsec#953 together; up1x-debug = the library change of this PR with the tests of both PRs.
Timing labels: e4db313f1 = master, 4faba33c0 = the PR, each also with a u (benchmark that does not register its memory),
8bd668a17 = the commit before ICLDisco/parsec#931 (never registers)."""
import csv, collections, glob, os, re, statistics as st, sys
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, "..", "results"); sys.path.insert(0, os.path.join(H, "..", "scripts"))
import gpu_rates as g
BASE, HEAD, OLD = "e4db313f1", "4faba33c0", "8bd668a17"
data = []   # rows of the embedded CSV: table, item, configuration, build, quantity, value

# --- the new test: failed checks by kind
cnt = collections.defaultdict(set)
for x in csv.DictReader(open(os.path.join(R, "count.csv"))):
    cnt[x["test"], x["build"], x["device"], x["ranks_or_mode"]].add((int(x["exit"] != "0"), int(x["wrong_values"]), int(x["versions"]), int(x["loads"]), ))
    data.append(("new-test", x["test"], f'{x["device"]}, {x["ranks_or_mode"]} ranks, job {x["job"]}, run {x["run"]}', x["build"], "wrong values / version checks / load checks", f'{x["wrong_values"]} / {x["versions"]} / {x["loads"]}'))
def cell(build, dev, n):
    s = cnt.get(("version", build, dev, n))
    if not s: return "not run"
    assert len(s) == 1, (build, dev, n, s)      # every run gave the same counts
    f, w, v, l = next(iter(s))
    if not f: return "passes"
    return " + ".join(p for p in ((f"{w} values" if w else ""), (f"{v} versions" if v else ""), (f"{l} loads" if l else "")) if p)
rows = []
for dev, n, name in (("cpu", "1", "CPU, 1 rank"), ("cpu", "2", "CPU, 2 ranks"), ("cpu", "3", "CPU, 3 ranks"), ("gpu", "1", "one GPU, 1 rank")):
    rows.append(f"{name} & {cell('up1base-debug', dev, n)} & {cell('up1-debug', dev, n)} & {cell('up12-debug', dev, n)} \\\\")
rows.append("\\midrule")
for dev, n, name in (("gpu", "2", "one GPU, 2 ranks (not registered)"), ("gpu", "3", "one GPU, 3 ranks (not registered)")):
    rows.append(f"{name} & {cell('up1base-debug', dev, n)} & {cell('up1-debug', dev, n)} & {cell('up12-debug', dev, n)} \\\\")
open(os.path.join(H, "res_test.tex"), "w").write("\n".join(rows) + "\n")
nruns = len({(x["job"], x["run"]) for x in csv.DictReader(open(os.path.join(R, "count.csv"))) if x["build"] == "up1-debug" and x["device"] == "gpu"})
# the queued copy (2q, 3q) gives the same counts as the default
for b in ("up1base-debug", "up1-debug", "up12-debug"):
    for dev in ("cpu", "gpu"):
        for n in ("2", "3"): assert cnt.get(("version", b, dev, n)) == cnt.get(("version", b, dev, n + "q")), (b, dev, n)

# --- the suites
def suite(f):
    t = open(os.path.join(R, f)).read(); m = re.search(r"(\d+) tests failed out of (\d+)", t)
    failed = re.findall(r"^\s+\d+ - (\S+) \((Failed|SEGFAULT|Timeout|Not Run|Subprocess aborted)\)", t.split("The following tests FAILED")[1], re.M) if "The following tests FAILED" in t else []
    skipped = len(re.findall(r"\*\*\*Skipped", t)); total = int(m.group(2)); nf = int(m.group(1))
    return total, total - nf - skipped, skipped, failed
S = {}
for b in ("up1base-debug", "up1-debug", "up12-debug"):
    for t in ("cpu8", "gpu8"):
        S[b, t] = suite(f"{b}.{t}.ctest.txt"); tot, ok, sk, fl = S[b, t]
        data.append(("suite", "CPU suite" if t == "cpu8" else "GPU tests, one V100", "debug, paranoid, MPI, CUDA", b, "tests / pass / skipped / failed", f"{tot} / {ok} / {sk} / {len(fl)}" + (": " + "; ".join(f"{n} ({w})" for n, w in fl) if fl else "")))
print({k: v for k, v in S.items()})

OWN = "up1-debug"
# --- the test that fails now and then. Master: the two builds of the same library (with the tests of one PR or the other)
late = {(x["build"], x["variant"]): x for x in csv.DictReader(open(os.path.join(R, "late-successor.csv")))}
lrows = []; VAR = ("gpu", "small", "nopeer")
for bs, name in ((("up1base-debug", "up2base-debug"), "master"), ((OWN,), "this PR"), (("up12-debug",), "both PRs")):
    tot = lambda v, f: sum(int(late[b, v][f]) for b in bs)
    lrows.append(f"{name} & " + " & ".join(f"{tot(v, 'segfaults')} of {tot(v, 'runs')}" for v in VAR) + f" & {sum(tot(v, 'aborts') for v in VAR)} & {sum(tot(v, 'other_failures') for v in VAR)} \\\\")
    for b in bs:
        for v in VAR: data.append(("late-successor", "runtime/cuda/dtd_gpu_late_successor:gpu" + ("" if v == "gpu" else ":" + v), "one V100, debug build", b, "segfaults / aborts / other failures of runs", f"{late[b, v]['segfaults']} / {late[b, v]['aborts']} / {late[b, v]['other_failures']} of {late[b, v]['runs']}"))
open(os.path.join(H, "res_late.tex"), "w").write("\n".join(lrows) + "\n")

# --- bytes sent to the GPU
sent = {}
for block in open(os.path.join(R, "stats.txt")).read().split("=== ")[1:]:
    c, n = re.match(r"(\w+), (\d+) passes", block).groups()
    sent[c, int(n)] = float(re.findall(r"([\d.]+)GB", block.split("Dev  1")[1].split("\n")[0])[1])
    data.append(("bytes", "dtd_test_simple_gemm, n = 8192, tile 1024", f"{n} pass(es)", c, "GB sent from the host to the GPU", sent[c, int(n)]))
print(sent)

# --- GEMM rates
r, run, nf = g.load(os.path.join(R, "gpu-up-*.csv")); f = lambda v: "{:.0f} [{:.0f}, {:.0f}]".format(*g.q(v)); P = {}
out = []; out2 = []
for b, n, t in g.BENCH:
    out.append(f"{n} & {t} & " + " & ".join(f(r[b, c]) for c in (BASE, HEAD, BASE + "u", HEAD + "u", OLD)) + r" \\")
    for c in (BASE, HEAD, BASE + "u", HEAD + "u", OLD): data.append(("gemm-rate-all-runs", f"n = {n}, tile {t}", "passes 3 to 6 of all runs", c, "GFlop/s: median [quartiles]", f(r[b, c])))
    cells = []
    for num, den in ((HEAD, BASE), (HEAD + "u", BASE + "u"), (BASE + "u", OLD), (HEAD + "u", OLD)):
        v = g.pairs(run, b, num, den); m, lo, hi = g.q(v); P[t, num, den] = (m, lo, hi, sum(x > 0 for x in v), len(v))
        cells.append(f"${g.pc(m)}\\,\\%$ [${g.pc(lo)}$, ${g.pc(hi)}$] & {sum(x > 0 for x in v)}/{len(v)}")
        data.append(("gemm-rate-run-by-run", f"n = {n}, tile {t}", f"{len(v)} runs", f"{num} / {den}", "change in percent: median [quartiles], runs in which the first is faster", f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}], {sum(x > 0 for x in v)}"))
    out2.append(f"{t} & " + " & ".join(cells) + r" \\")
    for c in (BASE, HEAD, BASE + "u", HEAD + "u", OLD):
        for k in sorted(k[2] for k in run if k[0] == b and k[1] == c):
            data.append(("gemm-rate", f"n = {n}, tile {t}", f"file {k[0] + 1}, round {k[1]}", c, "GFlop/s, median of passes 3 to 6", round(st.median(run[b, c, k]), 1)))
for b in ("noop1-us", "noop3-us"):
    for c in (BASE, HEAD, BASE + "u", HEAD + "u", OLD):
        data.append(("empty-gpu-task", b, "all runs", c, "microseconds per task: median [quartiles]", "{:.2f} [{:.2f}, {:.2f}]".format(*g.q(r[b, c]))))
open(os.path.join(H, "res_gpu.tex"), "w").write("\n".join(out) + "\n"); open(os.path.join(H, "res_gpu_pair.tex"), "w").write("\n".join(out2) + "\n")
nreg = P[512, HEAD, BASE][4]; nun = P[512, HEAD + "u", BASE + "u"][4]
noop = {b: {c: g.q(r[b, c]) for c in (BASE, HEAD)} for b in ("noop1-us", "noop3-us")}
m = [f"\\newcommand{{\\NREG}}{{{nreg}}}", f"\\newcommand{{\\NUNREG}}{{{nun}}}", f"\\newcommand{{\\NCOUNT}}{{{nruns}}}",
     f"\\newcommand{{\\SENTBASE}}{{{sent[BASE, 6]:.1f}}}", f"\\newcommand{{\\SENTHEAD}}{{{sent[HEAD, 6]:.1f}}}", f"\\newcommand{{\\SENTONE}}{{{sent[HEAD, 1]:.1f}}}"]
for t, tag in ((512, "A"), (1024, "B"), (2048, "C")):
    for (num, den), nm in (((HEAD, BASE), "REG"), ((HEAD + "u", BASE + "u"), "UNREG"), ((BASE + "u", OLD), "LOSS"), ((HEAD + "u", OLD), "BACK")):
        p = P[t, num, den]; m.append(f"\\newcommand{{\\{nm}{tag}}}{{{g.pc(p[0])}}}"); m.append(f"\\newcommand{{\\{nm}{tag}WIN}}{{{p[3]}}}")
CTL = "97efbd4db"; nt = []
for b, nm in (("noop1-us", "one tile"), ("noop3-us", "three tiles")):
    cell = {}
    for (num, den), key in (((HEAD, BASE), "pr"), ((CTL, BASE), "ctl"), ((HEAD + "u", BASE + "u"), "u")):
        v = g.pairs(run, b, num, den); mm, lo, hi = g.q(v); cell[key] = (mm, lo, hi, sum(x > 0 for x in v), len(v))
        data.append(("empty-gpu-task-run-by-run", b, f"{len(v)} runs", f"{num} / {den}", "change of the time per task in percent: median [quartiles], runs in which the first is slower", f"{mm:+.1f} [{lo:+.1f}, {hi:+.1f}], {sum(x > 0 for x in v)}"))
    pr, ctl, u = cell["pr"], cell["ctl"], cell["u"]; tag = "A" if b == "noop1-us" else "B"
    m.append(f"\\newcommand{{\\NOOP{tag}}}{{{g.pc(pr[0], 1)}}}"); m.append(f"\\newcommand{{\\NOOPCTL{tag}}}{{{g.pc(ctl[0], 1)}}}")
    nt.append(f"with {nm}, {noop[b][BASE][0]:.2f} and {noop[b][HEAD][0]:.2f}\\,\\textmu s per task on master and with the PR, ${g.pc(pr[0], 1)}\\,\\%$ [${g.pc(pr[1], 1)}$, ${g.pc(pr[2], 1)}$] run by run (slower in {pr[3]} of {pr[4]} runs), "
              f"against ${g.pc(ctl[0], 1)}\\,\\%$ ({ctl[3]} of {ctl[4]}) for the control and ${g.pc(u[0], 1)}\\,\\%$ ({u[3]} of {u[4]}) for the same two libraries with the benchmark that does not register its memory")
m.append("\\newcommand{\\NOOPTEXT}{" + "; ".join(nt) + "}")
# --- CPU: empty DTD tasks, one core (phase3.c)
import cpu_phases as cp
ctext, cstatus, csum, crows = cp.summary(R, BASE, HEAD, "PR", data, other="97efbd4db", other_name="\\upr{953}", touches=True)
open(os.path.join(H, "res_cpu.tex"), "w").write("\n".join(crows) + "\n")
m += [f"\\newcommand{{\\CPUSTATUS}}{{{cstatus}}}", f"\\newcommand{{\\CPUSUMMARY}}{{{csum}}}", f"\\newcommand{{\\CPUTEXT}}{{{ctext}}}", f"\\newcommand{{\\DATAROWS}}{{{len(data)}}}"]
open(os.path.join(H, "res_macros.tex"), "w").write("\n".join(m) + "\n")
with open(os.path.join(H, "icl-pr954-data.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(("table", "item", "configuration", "build", "quantity", "value")); w.writerows(data)
print("\n".join(out)); print("\n".join(out2)); print("\n".join(rows)); print("\n".join(lrows)); print("\n".join(m)); print(len(data), "data rows;", nf, "timing files")
