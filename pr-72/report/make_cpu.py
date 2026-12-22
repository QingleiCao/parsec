#!/usr/bin/env python3
"""CPU timing table of the report: medians per phase from ../results/compare-final-a00.csv, and the layout control of
../results/compare-ctl-*.csv (e444c7805 base, add8b3e61 first commit alone, f7f8f864c earlier build, fb2b426b4 head)."""
import csv, collections, glob, os, statistics as st
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, "..", "results")
def load(f):
    r = collections.defaultdict(list)
    for x in csv.DictReader(open(f)):
        for m in ("ns", "instr"): r[x["window"], x["mode"], x["phase"], m, x["commit"]].append(float(x[m]))
    return r
q = lambda v: (sorted(v)[len(v) // 4], sorted(v)[3 * len(v) // 4])
r = load(os.path.join(R, "compare-final-a00.csv")); out = []
for w, wn in (("8000", "8000"), ("100000000", "unlimited")):
    for m, mn in (("c-1tile", "1"), ("c-3tiles", "3")):
        for p in ("insert", "execute", "flush"):
            a, b = r[w, m, p, "ns", "e444c7805"], r[w, m, p, "ns", "fb2b426b4"]
            ia, ib = (st.median(r[w, m, p, "instr", c]) for c in ("e444c7805", "fb2b426b4"))
            out.append(f"{wn} & {mn} & {p} & {st.median(a):.1f} [{q(a)[0]:.1f}, {q(a)[1]:.1f}] & {st.median(b):.1f} [{q(b)[0]:.1f}, {q(b)[1]:.1f}] & ${100*(st.median(b)/st.median(a)-1):+.1f}\\,\\%$ & ${100*(ib/ia-1):+.1f}\\,\\%$ \\\\")
        if (w, m) != ("100000000", "c-3tiles"): out.append(r"\addlinespace[2pt]")
open(os.path.join(H, "res_cpu.tex"), "w").write("\n".join(out) + "\n"); print("\n".join(out))
out = []
for f in sorted(glob.glob(os.path.join(R, "compare-ctl-*.csv"))):
    r = load(f); n = f.split("-")[-1][:-4]
    v = [st.median(r["100000000", "c-1tile", "execute", "ns", c]) for c in ("e444c7805", "add8b3e61", "f7f8f864c", "fb2b426b4")]
    out.append(f"{n} & {v[0]:.0f} & " + " & ".join(f"{x:.0f} (${100*(x/v[0]-1):+.1f}\\,\\%$)" for x in v[1:]) + r" \\")
open(os.path.join(H, "res_ctl.tex"), "w").write("\n".join(out) + "\n"); print("\n".join(out))
