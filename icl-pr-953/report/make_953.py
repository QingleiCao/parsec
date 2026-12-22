#!/usr/bin/env python3
"""Tables, macros and the embedded CSV of the report of ICLDisco/parsec#953, from ../results.
Builds: up2-debug = the PR (e193e40cc); up2base-debug = upstream master e4db313f1 with the tests of the PR; up2-nompi and
up2base-nompi = the same without MPI; up12-debug = this PR and ICLDisco/parsec#954 together; up1x-debug = the library
change of #954 alone with the tests of both PRs.
Timing labels: e4db313f1 = master, 97efbd4db = the PR (the head e193e40cc differs from it by one space in a test)."""
import csv, collections, os, re, statistics as st, sys
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, "..", "results"); sys.path.insert(0, os.path.join(H, "..", "scripts"))
import gpu_rates as g
BASE, HEAD = "e4db313f1", "97efbd4db"
data = []   # rows of the embedded CSV: table, item, configuration, build, quantity, value

# --- the new tests: failed checks by kind
cnt = collections.defaultdict(set); nrun = collections.Counter()
for x in csv.DictReader(open(os.path.join(R, "count.csv"))):
    k = (x["test"], x["build"], x["device"], x["ranks_or_mode"]); nrun[k] += 1
    cnt[k].add((int(x["exit"] != "0"), int(x["wrong_values"]), int(x["versions"]), int(x["loads"])))
    cfg = f'{x["device"]}, {x["ranks_or_mode"]}' + (" ranks" if x["test"] == "remote" else " copy") + f', job {x["job"]}, run {x["run"]}'
    data.append(("new-tests", "dtd_test_tile_remote_writer" if x["test"] == "remote" else "gpu_writeback_version", cfg, x["build"], "old values / version checks / load checks", f'{x["wrong_values"]} / {x["versions"]} / {x["loads"]}'))
def cell(test, build, dev, n):
    s = cnt.get((test, build, dev, n))
    if not s: return "not run"
    assert len(s) == 1, (test, build, dev, n, s)      # every run gave the same counts
    f, w, v, l = next(iter(s))
    if not f: return "passes"
    return " + ".join(p for p in ((f"{w} values" if w else ""), (f"{v} versions" if v else ""), (f"{l} loads" if l else "")) if p)
B4 = ("up2base-debug", "up2-debug", "up1x-debug", "up12-debug")
rows = []
for n, name in (("default", "PTG, 1 process, copy by the completing thread"), ("queued", "PTG, 1 process, copy queued")):
    rows.append(f"{name} & " + " & ".join(cell("ptg", b, "gpu", n) for b in B4) + " \\\\")
rows.append(f"PTG, 1 process, build without MPI & {cell('ptg', 'up2base-nompi', 'gpu', 'default')} & {cell('ptg', 'up2-nompi', 'gpu', 'default')} & not run & not run \\\\")
rows.append("\\midrule")
for dev, n, name in (("gpu", "2", "DTD, 2 ranks, one GPU"), ("gpu", "3", "DTD, 3 ranks, one GPU"), ("gpu", "2q", "DTD, 2 ranks, one GPU, copy queued"), ("gpu", "1", "DTD, 1 rank, one GPU"), ("cpu", "2", "DTD, 2 ranks, CPU"), ("cpu", "3", "DTD, 3 ranks, CPU")):
    rows.append(f"{name} & " + " & ".join(cell("remote", b, dev, n) for b in B4) + " \\\\")
open(os.path.join(H, "res_test.tex"), "w").write("\n".join(rows) + "\n")
for b in B4:   # 3 ranks with the queued copy: as 3 ranks
    assert cnt.get(("remote", b, "gpu", "3")) == cnt.get(("remote", b, "gpu", "3q")), b
ncount = min(nrun["remote", "up2-debug", "gpu", "2"], nrun["ptg", "up2-debug", "gpu", "default"])

# --- the suites
def suite(f):
    t = open(os.path.join(R, f)).read(); m = re.search(r"(\d+) tests failed out of (\d+)", t)
    failed = re.findall(r"^\s+\d+ - (\S+) \((Failed|SEGFAULT|Timeout|Not Run|Subprocess aborted)\)", t.split("The following tests FAILED")[1], re.M) if "The following tests FAILED" in t else []
    skipped = len(re.findall(r"\*\*\*Skipped", t)); total = int(m.group(2)); nf = int(m.group(1))
    return total, total - nf - skipped, skipped, failed
S = {}
for b in ("up2base-debug", "up2-debug", "up2base-nompi", "up2-nompi", "up12-debug"):
    for t in ("cpu8", "gpu8"):
        S[b, t] = suite(f"{b}.{t}.ctest.txt"); tot, ok, sk, fl = S[b, t]
        data.append(("suite", "CPU suite" if t == "cpu8" else "GPU tests, one V100", "debug, paranoid, CUDA, " + ("no MPI" if "nompi" in b else "MPI"), b, "tests / pass / skipped / failed or not run", f"{tot} / {ok} / {sk} / {len(fl)}" + (": " + "; ".join(f"{n} ({w})" for n, w in fl) if fl else "")))
for k, v in S.items(): print(k, v)

OWN = "up2-debug"
# --- the test that fails now and then. Master: the two builds of the same library (with the tests of one PR or the other)
late = {(x["build"], x["variant"]): x for x in csv.DictReader(open(os.path.join(R, "late-successor.csv")))}
lrows = []; VAR = ("gpu", "small", "nopeer")
for bs, name in ((("up1base-debug", "up2base-debug"), "master"), ((OWN,), "this PR"), (("up12-debug",), "both PRs")):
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

# --- bytes sent to the GPU
sent = {}
for block in open(os.path.join(R, "stats.txt")).read().split("=== ")[1:]:
    c, n = re.match(r"(\w+), (\d+) passes", block).groups()
    sent[c, int(n)] = float(re.findall(r"([\d.]+)GB", block.split("Dev  1")[1].split("\n")[0])[1])
    if c in (BASE, HEAD): data.append(("bytes", "dtd_test_simple_gemm, n = 8192, tile 1024", f"{n} pass(es)", c, "GB sent from the host to the GPU", sent[c, int(n)]))

# --- GEMM rates and empty GPU tasks
r, run, nf = g.load(os.path.join(R, "gpu-up-*.csv")); f = lambda v: "{:.0f} [{:.0f}, {:.0f}]".format(*g.q(v)); P = {}; out = []
for b, n, t in g.BENCH:
    v = g.pairs(run, b, HEAD, BASE); m, lo, hi = g.q(v); P[t] = (m, lo, hi, sum(x > 0 for x in v), len(v))
    out.append(f"GEMM, $n = {n}$, tile {t} (GFlop/s) & {f(r[b, BASE])} & {f(r[b, HEAD])} & ${g.pc(m, 1)}\\,\\%$ [${g.pc(lo, 1)}$, ${g.pc(hi, 1)}$] & {P[t][3]} of {P[t][4]} \\\\")
    for c in (BASE, HEAD): data.append(("gemm-rate-all-runs", f"n = {n}, tile {t}", "passes 3 to 6 of all runs", c, "GFlop/s: median [quartiles]", f(r[b, c])))
    data.append(("gemm-rate-run-by-run", f"n = {n}, tile {t}", f"{len(v)} runs", f"{HEAD} / {BASE}", "change in percent: median [quartiles], runs in which the PR is faster", f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}], {P[t][3]}"))
    for c in (BASE, HEAD):
        for k in sorted(k[2] for k in run if k[0] == b and k[1] == c):
            data.append(("gemm-rate", f"n = {n}, tile {t}", f"file {k[0] + 1}, round {k[1]}", c, "GFlop/s, median of passes 3 to 6", round(st.median(run[b, c, k]), 1)))
for b, name in (("noop1-us", "Empty GPU task, 1 tile (\\textmu s)"), ("noop3-us", "Empty GPU task, 3 tiles (\\textmu s)")):
    v = g.pairs(run, b, HEAD, BASE); m, lo, hi = g.q(v); fq = lambda x: "{:.2f} [{:.2f}, {:.2f}]".format(*g.q(x))
    out.append(f"{name} & {fq(r[b, BASE])} & {fq(r[b, HEAD])} & ${g.pc(m, 1)}\\,\\%$ [${g.pc(lo, 1)}$, ${g.pc(hi, 1)}$] & {sum(x < 0 for x in v)} of {len(v)} \\\\")
    data.append(("empty-gpu-task-run-by-run", b, f"{len(v)} runs", f"{HEAD} / {BASE}", "change of the time per task in percent: median [quartiles], runs in which the PR is faster", f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}], {sum(x < 0 for x in v)}"))
    for c in (BASE, HEAD): data.append(("empty-gpu-task", b, "all runs", c, "microseconds per task: median [quartiles]", fq(r[b, c])))
open(os.path.join(H, "res_gpu.tex"), "w").write("\n".join(out) + "\n")
worst = max((abs(P[t][0]) for t in P)); nworst = max(abs(g.q(g.pairs(run, b, HEAD, BASE))[0]) for b in ("noop1-us", "noop3-us"))
m = [f"\\newcommand{{\\NREG}}{{{P[512][4]}}}", f"\\newcommand{{\\NCOUNT}}{{{ncount}}}", f"\\newcommand{{\\SENTBASE}}{{{sent[BASE, 6]:.1f}}}", f"\\newcommand{{\\SENTHEAD}}{{{sent[HEAD, 6]:.1f}}}",
     f"\\newcommand{{\\GEMMWORST}}{{{worst:.1f}}}", f"\\newcommand{{\\NOOPWORST}}{{{nworst:.1f}}}"]

# --- CPU: empty DTD tasks, one core (phase3.c)
import cpu_phases as cp
ctext, cstatus, csum, crows = cp.summary(R, BASE, HEAD, "PR", data, other="4faba33c0", other_name="\\upr{954}", touches=False)
open(os.path.join(H, "res_cpu.tex"), "w").write("\n".join(crows) + "\n")
m += [f"\\newcommand{{\\CPUSTATUS}}{{{cstatus}}}", f"\\newcommand{{\\CPUSUMMARY}}{{{csum}}}", f"\\newcommand{{\\CPUTEXT}}{{{ctext}}}", f"\\newcommand{{\\DATAROWS}}{{{len(data)}}}"]
open(os.path.join(H, "res_macros.tex"), "w").write("\n".join(m) + "\n")
with open(os.path.join(H, "icl-pr953-data.csv"), "w", newline="") as fh:
    wr = csv.writer(fh); wr.writerow(("table", "item", "configuration", "build", "quantity", "value")); wr.writerows(data)
print("\n".join(rows)); print("\n".join(lrows)); print("\n".join(out)); print("\n".join(m)); print("\n".join(crows)); print(len(data), "data rows;", nf, "timing files")
