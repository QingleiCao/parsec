#!/usr/bin/env python3
"""Tables and macros of revision 3 of the report of ICLDisco/parsec PR 953, from the data files next to it.

Writes res_macros.tex (numbers used in the text), res_perf.tex (performance table of the main body),
res_perf_app.tex (the same with quartiles, appendix), res_tests.tex and res_direct.tex (test tables).

Timings: in every round the builds follow each other, so a round gives one paired comparison. Per round,
the value of a build over the value of the baseline, as a change in percent; then the median and the
quartiles of these changes. Quartiles are s[n//4] and s[3n//4] of the sorted values, as in revisions 1
and 2. GEMM: the first rate that the test prints in a run is left out, as in revisions 1 and 2.
The label e4db313f1ctl is a second, separate build of the baseline.
"""
import collections
import csv
import os
import re
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
A = HERE
BASE, HEAD, CTL = "e4db313f1", "6de5922f1", "e4db313f1ctl"


def q(v):
    s = sorted(v)
    return st.median(s), s[len(s) // 4], s[3 * len(s) // 4]


def pc(x, d=1):
    """signed number for math mode; a value that rounds to zero has no sign"""
    r = round(x, d)
    return f"{0:.{d}f}" if r == 0 else f"{r:+.{d}f}"


def rows(path):
    return list(csv.DictReader(open(os.path.join(A, path))))


run = {}                                   # (bench, label, round) -> value of the round
allv = collections.defaultdict(list)       # (bench, label) -> every value

# GPU: GEMM rates and empty GPU tasks
g = collections.defaultdict(list)
for x in rows("gpu-timing.csv"):
    if x["bench"].startswith("gemm") and x["rep"] == "1":
        continue
    g[x["bench"], x["commit"], int(x["round"])].append(float(x["value"]))
for (b, c, r), v in g.items():
    run[b, c, r] = st.median(v)
    allv[b, c].extend(v)

# DTD: ns per task, the three phases of a run added
d = collections.defaultdict(float)
for x in rows("dtd-timing.csv"):
    w = "w" if x["window"] == "8000" else "nw"
    d[f"dtd-{w}-{x['mode']}", x["commit"], int(x["round"])] += float(x["ns"])
for (b, c, r), v in d.items():
    run[b, c, r] = v
    allv[b, c].append(v)

# PTG: microseconds per tile; a run has two passes (1 and 2 targets) and one exit code
codes = collections.Counter()
for x in rows("ptg-timing.csv"):
    b = f"ptg-{x['mode']}-{x['targets']}"
    run[b, x["commit"], int(x["round"])] = float(x["us_per_tile"])
    allv[b, x["commit"]].append(float(x["us_per_tile"]))
    if x["targets"] == "1":
        codes[x["commit"], x["mode"], x["exit_code"]] += 1


def rounds(b):
    return sorted({k[2] for k in run if k[0] == b})


def change(b, num, den=BASE):
    v = [100 * (run[b, num, r] / run[b, den, r] - 1) for r in rounds(b)]
    m, lo, hi = q(v)
    return m, lo, hi, sum(x > 0 for x in v), len(v)


# (key, label, digits of the values)
BENCH = [
    ("gemm-n8192-b512", r"GEMM, tile 512, $N=8192$ (Gflop/s)", 0),
    ("gemm-n8192-b1024", r"GEMM, tile 1024, $N=8192$ (Gflop/s)", 0),
    ("gemm-n16384-b2048", r"GEMM, tile 2048, $N=16384$ (Gflop/s)", 0),
    ("noop1-us", r"Empty GPU task, 1 tile (\textmu s)", 2),
    ("noop3-us", r"Empty GPU task, 3 tiles (\textmu s)", 2),
    ("dtd-w-c-1tile", r"Empty DTD task, 1 tile, default window (ns)", 0),
    ("dtd-w-c-3tiles", r"Empty DTD task, 3 tiles, default window (ns)", 0),
    ("dtd-nw-c-1tile", r"Empty DTD task, 1 tile, no window (ns)", 0),
    ("dtd-nw-c-3tiles", r"Empty DTD task, 3 tiles, no window (ns)", 0),
    ("ptg-default-1", r"PTG write-back, 1 target, default (\textmu s per tile)", 2),
    ("ptg-default-2", r"PTG write-back, 2 targets, default (\textmu s per tile)", 2),
    ("ptg-queued-1", r"PTG write-back, 1 target, queued (\textmu s per tile)", 2),
    ("ptg-queued-2", r"PTG write-back, 2 targets, queued (\textmu s per tile)", 2),
]
DTD = [b for b, _, _ in BENCH if b.startswith("dtd")]


def med(b, c, dg):
    return f"{q(allv[b, c])[0]:.{dg}f}"


def mq(b, c, dg):
    m, lo, hi = q(allv[b, c])
    return f"{m:.{dg}f} [{lo:.{dg}f}, {hi:.{dg}f}]"


def chg(b, c):
    m, lo, hi, k, n = change(b, c)
    return f"${pc(m)}\\,\\%$ [${pc(lo)}$, ${pc(hi)}$]", f"{k} of {n}"


# main table: the benchmarks in groups, the four DTD cases in one row
GROUPS = [
    ("GEMM on one V100, rate in Gflop/s", [("gemm-n8192-b512", "tile 512, $N=8192$", 0),
                                           ("gemm-n8192-b1024", "tile 1024, $N=8192$", 0),
                                           ("gemm-n16384-b2048", "tile 2048, $N=16384$", 0)]),
    (r"Empty GPU task, \textmu s per task", [("noop1-us", "1 tile per task", 2), ("noop3-us", "3 tiles per task", 2)]),
    ("Empty DTD task on one core, ns per task", None),
    (r"PTG final write, \textmu s per tile", [("ptg-default-1", "1 target, at once", 2),
                                              ("ptg-default-2", "2 targets, at once", 2),
                                              ("ptg-queued-1", "1 target, queued", 2),
                                              ("ptg-queued-2", "2 targets, queued", 2)]),
]
out = []
for title, members in GROUPS:
    if out:
        out.append("\\addlinespace[3pt]")
    out.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\")
    if members is None:
        hm = [change(x, HEAD)[0] for x in DTD]
        cm = [change(x, CTL)[0] for x in DTD]
        bm = [q(allv[x, BASE])[0] for x in DTD]
        hd = [q(allv[x, HEAD])[0] for x in DTD]
        hk = [change(x, HEAD)[3] for x in DTD]
        out.append(f"\\quad the 4 cases of Table~\\ref{{tab:perfapp}} & {min(bm):.0f} to {max(bm):.0f} & {min(hd):.0f} to {max(hd):.0f} & "
                   f"${pc(min(hm))}$ to ${pc(max(hm))}\\,\\%$ & {min(hk)} to {max(hk)} of {change(DTD[0], HEAD)[4]} & ${pc(min(cm))}$ to ${pc(max(cm))}\\,\\%$ \\\\")
        continue
    for b, label, dg in members:
        c, kn = chg(b, HEAD)
        out.append(f"\\quad {label} & {med(b, BASE, dg)} & {med(b, HEAD, dg)} & {c} & {kn} & ${pc(change(b, CTL)[0])}\\,\\%$ \\\\")
open(os.path.join(HERE, "res_perf.tex"), "w").write("\n".join(out) + "\n")

# appendix table: every benchmark, with quartiles
out = []
for b, label, dg in BENCH:
    c, kn = chg(b, HEAD)
    cc, ckn = chg(b, CTL)
    short = re.sub(r" \((Gflop/s|ns|\\textmu s|\\textmu s per tile)\)$", "", label)
    short = short.replace("Empty ", "").replace(", default window", ", window").replace("PTG write-back", "PTG").replace(", default", ", at once")
    short = re.sub(r", \$N=[0-9]+\$", "", short).replace(" task,", ",")
    out.append(f"{short[0].upper() + short[1:]} & {mq(b, BASE, dg)} & {mq(b, HEAD, dg)} & {c} & {kn.replace(' of ', '/')} & {cc} & {ckn.replace(' of ', '/')} \\\\")
    if b in ("gemm-n16384-b2048", "noop3-us", "dtd-nw-c-3tiles"):
        out.append("\\midrule")
open(os.path.join(HERE, "res_perf_app.tex"), "w").write("\n".join(out) + "\n")

# tests
out = []
for x in rows("tests.csv"):
    build = x["build"].replace("PARSEC_DEBUG_PARANOID=ON", "paranoid").replace(", no MPI", ", without MPI").replace(", MPI", "")
    build = build.replace(", no CUDA", ", without CUDA").replace(", CUDA", "")
    out.append(f"{x['suite']} & \\texttt{{{x['node']}}} & {build} & {x['tests']} & {x['passed']} & {x['skipped']} & {x['failed']} & {float(x['time_s']):.0f} & {x['slurm_job']} \\\\")
open(os.path.join(HERE, "res_tests.tex"), "w").write("\n".join(out) + "\n")
out = []
for x in rows("direct-runs.csv"):
    build = x["build"].replace("PARSEC_DEBUG_PARANOID=ON", "paranoid")
    mask = "masked" if "nvlink_mask 0" in x["arguments"] else "default"
    out.append(f"{build} & {mask} & {x['failures']} of {x['runs']} & {x['same_runs_at_98659b367_jobs_84124_84135']} \\\\")
open(os.path.join(HERE, "res_direct.tex"), "w").write("\n".join(out) + "\n")

# macros
M = {}


def name(i):
    return "abcdefghijklmnop"[i]


for i, b in enumerate(["gemm-n8192-b512", "gemm-n8192-b1024", "gemm-n16384-b2048"]):
    m, lo, hi, k, n = change(b, HEAD)
    M["GEMM" + name(i)] = f"${pc(m)}\\,\\%$"
    M["GEMMn" + name(i)] = f"{k} of {n}"
    M["GEMMctl" + name(i)] = f"${pc(change(b, CTL)[0])}\\,\\%$"
M["GEMMctlmax"] = f"{max(abs(change(b, CTL)[0]) for b in ('gemm-n8192-b512', 'gemm-n8192-b1024', 'gemm-n16384-b2048')):.1f}"
for i, b in enumerate(["noop1-us", "noop3-us"]):
    M["NOOP" + name(i)] = f"${pc(change(b, HEAD)[0])}\\,\\%$"
    M["NOOPctl" + name(i)] = f"${pc(change(b, CTL)[0])}\\,\\%$"
hm = [change(x, HEAD)[0] for x in DTD]
cm = [change(x, CTL)[0] for x in DTD]
M["DTDlo"], M["DTDhi"] = f"${pc(min(hm))}$", f"${pc(max(hm))}\\,\\%$"
M["DTDctllo"], M["DTDctlhi"] = f"${pc(min(cm))}$", f"${pc(max(cm))}\\,\\%$"
for i, t in enumerate(["1", "2"]):
    M["PTGD" + name(i)] = f"${pc(change('ptg-default-' + t, HEAD)[0])}\\,\\%$"
    M["PTGDctl" + name(i)] = f"${pc(change('ptg-default-' + t, CTL)[0])}\\,\\%$"
    M["PTGQ" + name(i)] = f"${pc(change('ptg-queued-' + t, HEAD)[0], 0)}\\,\\%$"
    M["PTGQctl" + name(i)] = f"${pc(change('ptg-queued-' + t, CTL)[0])}\\,\\%$"
    b = "ptg-queued-" + t
    diff = [run[b, HEAD, r] - run[b, BASE, r] for r in rounds(b)]
    M["PTGQus" + name(i)] = f"{q(diff)[0]:.1f}"
    M["PTGQbase" + name(i)] = med(b, BASE, 2)
    M["PTGQhead" + name(i)] = med(b, HEAD, 2)
    M["PTGDhead" + name(i)] = med("ptg-default-" + t, HEAD, 2)
bad = codes[BASE, "queued", "1"] + codes[CTL, "queued", "1"]
tot = sum(v for (c, m, e), v in codes.items() if m == "queued" and c in (BASE, CTL))
M["PTGbadbase"] = f"{bad} of {tot}"
M["PTGbadhead"] = f"{codes[HEAD, 'queued', '1']} of {sum(v for (c, m, e), v in codes.items() if m == 'queued' and c == HEAD)}"
M["PTGbaddefault"] = f"{sum(v for (c, m, e), v in codes.items() if m == 'default' and e != '0')} of {sum(v for (c, m, e), v in codes.items() if m == 'default')}"
M["GPUrounds"] = str(len(rounds("gemm-n8192-b512")))
M["CPUrounds"] = str(len(rounds("ptg-queued-1")))
# bytes sent to the GPU, one run per build with the device statistics
label = None
for line in open(os.path.join(A, "device-stats.txt")):
    if line.startswith("==="):
        label = line.split()[1]
    elif "cuda(0)" in line and label:
        cells = [c.strip() for c in line.split("|")]
        h2d = re.match(r"([0-9.]+)\s*([GM]B)", cells[5])
        M["HTD" + {BASE: "base", HEAD: "head", CTL: "ctl"}[label]] = f"{h2d.group(1)}\\,{h2d.group(2)}"
t = rows("tests.csv")
M["TESTSall"] = str(sum(int(x["tests"]) for x in t))
M["TESTSfailed"] = str(sum(int(x["failed"]) for x in t))
open(os.path.join(HERE, "res_macros.tex"), "w").write("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in M.items()))
for k, v in M.items():
    print(f"{k:14s} {v}")

# The test that fails now and then: late.csv (round,build,test,result) exists once job_late.sh has run.
LATE = os.path.join(A, "late.csv")
NAME = r"\texttt{runtime/cuda/dtd\_gpu\_late\_successor}"
if os.path.exists(LATE):
    n = collections.Counter()
    bad = collections.Counter()
    tests = collections.defaultdict(set)
    for x in csv.DictReader(open(LATE)):
        if "dtd_gpu_late_successor" not in x["test"]:
            continue                       # the fixture that ctest runs first
        n[x["build"]] += 1
        tests[x["build"]].add(x["test"])
        if x["result"] != "Passed":
            bad[x["build"]] += 1
    rnd = len({x["round"] for x in csv.DictReader(open(LATE))})
    kinds = {x["result"] for x in csv.DictReader(open(LATE)) if x["build"] == "base" and x["result"] != "Passed"}
    # the sentence below describes this data set: one segmentation fault on the baseline, none at the head
    assert (bad["head"], bad["base"], kinds, len(tests["head"]), len(tests["base"])) == (0, 1, {"Exception: SegFault"}, 5, 5)
    text = (f"{NAME} fails now and then on the baseline (Table~\\ref{{tab:old}}). In {rnd} rounds of its five variants on one V100, "
            f"each round on the head and then on the baseline (job 84874), {bad['head']} of {n['head']} runs failed at the head and "
            f"{bad['base']} of {n['base']} at the baseline: a segmentation fault in \\texttt{{parsec\\_task\\_snprintf()}}, called by "
            f"\\texttt{{\\_\\_parsec\\_schedule()}}. The test does not fail more often with the PR; one failure is too few to say that it fails less often.")
    opn = ""
    files = r"\att{late.csv}, \att{job_late.sh} & Repeat runs of \texttt{dtd\_gpu\_late\_successor}: one line per round, build and variant; and their job \\"
else:
    text = (f"{NAME} fails now and then on the baseline (Table~\\ref{{tab:old}}). Its five variants passed in each of the three "
            f"GPU suites above, once each; it was not run repeatedly at the head.")
    opn = (f"Repeat runs of {NAME}, a test that fails now and then on the baseline, were not made at the head: "
           f"the GPU nodes were busy (Table~\\ref{{tab:old}} has the counts for the earlier head). ")
    files = r"\att{job_late.sh} & The job for the repeat runs of \texttt{dtd\_gpu\_late\_successor}, which was not run \\"
open(os.path.join(HERE, "late_text.tex"), "w").write(
    f"\\newcommand{{\\LATETEXT}}{{{text}}}\n\\newcommand{{\\LATEOPEN}}{{{opn}}}\n\\newcommand{{\\LATEFILES}}{{{files}}}\n")
print("late.csv:", "present" if os.path.exists(LATE) else "absent")
