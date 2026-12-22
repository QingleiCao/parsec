#!/usr/bin/env python3
"""GEMM rates and empty GPU tasks of the builds compared for the two PRs split from QingleiCao/parsec#72.
Input: gpu-up-*.csv (round,commit,bench,rep,value). In every round the builds follow each other; the order is reversed
in every other round. The test does not time pass 1; pass 2 (rep 1 in the file) is left out, as in the earlier reports.
Labels: a commit, or a commit followed by u for the benchmark as it was before ICLDisco/parsec#950 (it does not register
its memory with the devices)."""
import csv, collections, glob, os, statistics as st
BENCH = (("gemm-n8192-b512", 8192, 512), ("gemm-n8192-b1024", 8192, 1024), ("gemm-n16384-b2048", 16384, 2048))
def load(pattern):
    """(bench, label) -> all values; (bench, label, run) -> values of one run; number of files"""
    r = collections.defaultdict(list); run = collections.defaultdict(list); files = sorted(glob.glob(pattern))
    for i, f in enumerate(files):
        for x in csv.DictReader(open(f)):
            if x["bench"].startswith("gemm") and x["rep"] == "1": continue
            r[x["bench"], x["commit"]].append(float(x["value"])); run[x["bench"], x["commit"], (i, int(x["round"]))].append(float(x["value"]))
    return r, run, len(files)
def q(v): s = sorted(v); return st.median(s), s[len(s) // 4], s[3 * len(s) // 4]
def pairs(run, b, num, den):
    """per run that has both: median rate of num over median rate of den, as a change in percent"""
    ks = sorted(k[2] for k in run if k[0] == b and k[1] == num and (b, den, k[2]) in run)
    return [100 * (st.median(run[b, num, k]) / st.median(run[b, den, k]) - 1) for k in ks]
def pc(x, d=0): return "0" if round(x, d) == 0 else f"{x:+.{d}f}"
if __name__ == "__main__":
    import sys
    r, run, nf = load(sys.argv[1]); labels = sorted({k[1] for k in r})
    print(nf, "files; labels", labels)
    for b, n, t in BENCH:
        print(b, {c: "{:.0f} [{:.0f}, {:.0f}] n={}".format(*q(r[b, c]), len(r[b, c])) for c in labels})
    for b in ("noop1-us", "noop3-us"): print(b, {c: "{:.2f} [{:.2f}, {:.2f}]".format(*q(r[b, c])) for c in labels})
    for num, den in (("4faba33c0", "e4db313f1"), ("97efbd4db", "e4db313f1"), ("4faba33c0u", "e4db313f1u"), ("97efbd4dbu", "e4db313f1u"), ("e4db313f1u", "8bd668a17"), ("4faba33c0u", "8bd668a17"), ("e4db313f1", "e4db313f1u")):
        for b, n, t in BENCH + (("noop1-us", 0, 1), ("noop3-us", 0, 3)):
            v = pairs(run, b, num, den)
            if v: m, lo, hi = q(v); print(f"{num} vs {den} {b}: {pc(m,1)}% [{pc(lo,1)}, {pc(hi,1)}], higher in {sum(x > 0 for x in v)} of {len(v)}")
