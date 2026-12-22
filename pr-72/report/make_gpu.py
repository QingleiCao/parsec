#!/usr/bin/env python3
"""Table of the GEMM rates in the appendix, from ../results/gpu-fixpr.csv."""
import csv, collections, os, statistics as st
H = os.path.dirname(os.path.abspath(__file__)); r = collections.defaultdict(list)
for x in csv.DictReader(open(os.path.join(H, "..", "results", "gpu-fixpr.csv"))):
    if x["bench"].startswith("gemm") and x["rep"] != "1": r[x["bench"], x["commit"]].append(float(x["value"]))
f = lambda v: f"{st.median(v):.0f} [{sorted(v)[len(v)//4]:.0f}, {sorted(v)[3*len(v)//4]:.0f}]"
out = [f"{n} & {b} & " + " & ".join(f(r[f"gemm-n{n}-b{b}", c]) for c in ("8bd668a17", "e444c7805", "fb2b426b4")) + r" \\" for n, b in ((8192, 512), (8192, 1024), (16384, 2048))]
open(os.path.join(H, "res_gpu.tex"), "w").write("\n".join(out) + "\n"); print("\n".join(out), {len(v) for v in r.values()})
