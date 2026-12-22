import csv, os, statistics as st, sys, collections
r = collections.defaultdict(list); order = []
for t in sys.argv[1:]:
    for x in csv.DictReader(open(os.path.expanduser(f"~/py-parsec-deps/perf-cause/results/gpu-{t}.csv"))):
        if x["bench"].startswith("gemm") and x["rep"] == "1": continue   # first counted run: still warming up
        r[x["bench"], x["commit"]].append(float(x["value"]))
        if x["commit"] not in order: order.append(x["commit"])
try:
    full = [l.split()[1] for l in open(os.path.expanduser("~/py-parsec-deps/perf-cause/run/commits.txt"))]
    order.sort(key=lambda c: full.index(c) if c in full else 999)
except OSError: pass
for b in sorted({k[0] for k in r}):
    base = st.median(r[b, order[0]]); print(f"== {b}")
    for c in order:
        v = r.get((b, c))
        if v: q = sorted(v); print(f"  {c:12s} n={len(v):3d} median {st.median(v):9.2f} ({100*(st.median(v)/base-1):+6.1f}%)  quartiles [{q[len(q)//4]:.2f}, {q[3*len(q)//4]:.2f}]  best {max(v) if b.startswith('gemm') else min(v):.2f}")
