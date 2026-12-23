#!/usr/bin/env python3
"""Timing of ICLDisco/parsec PR 953, head 6de5922f1 against its base e4db313f1.

Reads gpu-timing.csv, dtd-timing.csv and ptg-timing.csv of this folder (any that exist), or the files given
as arguments (a file of the earlier study, round,commit,bench,rep,value, is read as a GPU file).

In every round the builds follow each other, so a round gives one paired comparison. For each benchmark:
  - the median, and the first and third quartile, of all values of a build;
  - per round, the value of a build over the value of the base, as a change in percent; then the median and
    the quartiles of these changes over the rounds, and in how many rounds the build is above the base.
Quartiles are s[n//4] and s[3n//4] of the sorted values, as in the earlier report (gpu_rates.py).
The label e4db313f1ctl is a second build of the base: its change against the base is the noise of the method.
GEMM: the first rate that the test prints is left out, as in the earlier report (it is the first timed pass).
"""
import collections
import csv
import os
import statistics as st
import sys

BASE, HEAD, CTL = "e4db313f1", "6de5922f1", "e4db313f1ctl"
SUMMARY = []   # one row per benchmark, printed as a table at the end
HERE = os.path.dirname(os.path.abspath(__file__))


def q(v):
    s = sorted(v)
    return st.median(s), s[len(s) // 4], s[3 * len(s) // 4]


def paired(run, bench, num, den):
    """change in percent of num against den, one value per round that has both"""
    rounds = sorted(k[2] for k in run if k[0] == bench and k[1] == num and (bench, den, k[2]) in run)
    return [100 * (run[bench, num, r] / run[bench, den, r] - 1) for r in rounds]


def report(title, unit, better, run, allv, benches, labels):
    print(f"\n## {title} ({unit}; {better} is better)")
    for b in benches:
        if not any(k[0] == b for k in allv):
            continue
        print(f"{b}")
        for c in labels:
            v = allv.get((b, c))
            if v:
                m, lo, hi = q(v)
                print(f"    {c:13s} median {m:10.3f}  quartiles [{lo:.3f}, {hi:.3f}]  n={len(v)}")
        row = {"bench": b, "unit": unit, "better": better}
        for c in (BASE, HEAD):
            if allv.get((b, c)):
                row[c] = q(allv[b, c])[0]
        for num in labels:
            if num == BASE:
                continue
            v = paired(run, b, num, BASE)
            if v:
                m, lo, hi = q(v)
                row["d" + num] = (m, lo, hi, sum(x > 0 for x in v), len(v))
                print(f"    {num:13s} against {BASE}: {m:+.2f} % [{lo:+.2f}, {hi:+.2f}], "
                      f"above the base in {sum(x > 0 for x in v)} of {len(v)} rounds, min {min(v):+.2f}, max {max(v):+.2f}")
        if HEAD in row and "d" + HEAD in row and not title.startswith("The same"):
            SUMMARY.append(row)


def gpu(path):
    vals = collections.defaultdict(list)       # (bench, commit, round) -> values of the run
    for x in csv.DictReader(open(path)):
        if x["bench"].startswith("gemm") and x["rep"] == "1":
            continue
        vals[x["bench"], x["commit"], int(x["round"])].append(float(x["value"]))
    run = {k: st.median(v) for k, v in vals.items()}
    allv = collections.defaultdict(list)
    for (b, c, r), v in vals.items():
        allv[b, c].extend(v)
    labels = [c for c in (BASE, HEAD, CTL) if any(k[1] == c for k in allv)]
    labels += sorted({k[1] for k in allv} - set(labels))
    rounds = sorted({k[2] for k in vals})
    print(f"\n# {path}: {len(rounds)} rounds, labels {labels}")
    report("GEMM on one GPU", "Gflop/s", "higher", run, allv,
           ("gemm-n8192-b512", "gemm-n8192-b1024", "gemm-n16384-b2048"), labels)
    report("Empty GPU tasks", "microseconds per task", "lower", run, allv, ("noop1-us", "noop3-us"), labels)


def dtd(path):
    tot = collections.defaultdict(float)       # (bench, commit, round) -> ns per task, all phases
    ph = collections.defaultdict(float)
    for x in csv.DictReader(open(path)):
        w = "window" if x["window"] == "8000" else "nowindow"
        tot[f"{w}-{x['mode']}-total", x["commit"], int(x["round"])] += float(x["ns"])
        ph[f"{w}-{x['mode']}-{x['phase']}", x["commit"], int(x["round"])] += float(x["ns"])
    allv = collections.defaultdict(list)
    for (b, c, r), v in list(tot.items()) + list(ph.items()):
        allv[b, c].append(v)
    labels = [c for c in (BASE, HEAD, CTL) if any(k[1] == c for k in allv)]
    rounds = sorted({k[2] for k in tot})
    print(f"\n# {path}: {len(rounds)} rounds, labels {labels}")
    benches = sorted({k[0] for k in tot})
    report("Empty DTD tasks on one core, insertion + execution + flush", "ns per task", "lower", tot, allv, benches, labels)
    report("The same, by phase", "ns per task", "lower", ph, allv, sorted({k[0] for k in ph}), labels)


def ptg(path):
    run, allv, codes = {}, collections.defaultdict(list), collections.Counter()
    for x in csv.DictReader(open(path)):
        b = f"{x['mode']}-{x['targets']}target"
        run[b, x["commit"], int(x["round"])] = float(x["us_per_tile"])
        allv[b, x["commit"]].append(float(x["us_per_tile"]))
        codes[x["commit"], x["mode"], x["exit_code"]] += 1
    labels = [c for c in (BASE, HEAD, CTL) if any(k[1] == c for k in allv)]
    rounds = sorted({k[2] for k in run})
    print(f"\n# {path}: {len(rounds)} rounds, labels {labels}")
    print("exit codes (commit, mode, code): runs  [1 = the test found wrong values]")
    for k in sorted(codes):
        print(f"    {k}: {codes[k]}")
    report("PTG write-back into 1 or 2 other tiles, 8 threads", "microseconds per tile", "lower", run, allv,
           sorted({k[0] for k in run}), labels)
    # queued against default, within one build and one round
    print("\n## queued against default, same build, same round (percent)")
    for c in labels:
        for t in ("1target", "2target"):
            v = [100 * (run[f"queued-{t}", c, r] / run[f"default-{t}", c, r] - 1) for r in rounds
                 if (f"queued-{t}", c, r) in run and (f"default-{t}", c, r) in run]
            if v:
                m, lo, hi = q(v)
                print(f"    {c:13s} {t}: {m:+.1f} % [{lo:+.1f}, {hi:+.1f}] n={len(v)}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args:
        for a in args:
            gpu(a)
    else:
        for name, f in (("gpu-timing.csv", gpu), ("dtd-timing.csv", dtd), ("ptg-timing.csv", ptg)):
            p = os.path.join(HERE, name)
            if os.path.exists(p):
                f(p)
    print("\n## Summary: head 6de5922f1 against base e4db313f1; control = a second build of the base")
    print("| benchmark | unit (better) | base | head | head against base, median [quartiles] | rounds above base | control against base |")
    print("|---|---|---|---|---|---|---|")
    for r in SUMMARY:
        m, lo, hi, k, n = r["d" + HEAD]
        c = r.get("d" + CTL)
        cs = f"{c[0]:+.1f} % [{c[1]:+.1f}, {c[2]:+.1f}]" if c else "-"
        print(f"| {r['bench']} | {r['unit']} ({r['better']}) | {r[BASE]:.4g} | {r[HEAD]:.4g} | {m:+.1f} % [{lo:+.1f}, {hi:+.1f}] | {k} of {n} | {cs} |")
