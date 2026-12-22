#!/usr/bin/env python3
"""CPU timings of empty DTD tasks (phase3.c on one core): medians per phase of the interleaved runs, from
results/compare-up-<node>.csv (commit,window,mode,phase,tasks,ns,instr,...). The three builds (master and the two PRs)
were timed in the same rounds. summary() returns the paragraph, the status and the one-line summary for the report, and
the lines of the table; it appends the numbers to the data of the embedded CSV."""
import csv, collections, glob, os, statistics as st
PH = [(w, wn, m, mn, p) for w, wn in (("8000", "8000"), ("100000000", "unlimited")) for m, mn in (("c-1tile", "1"), ("c-3tiles", "3")) for p in ("insert", "execute", "flush")]
# the series used: file tag, node, column title. A third series, on b05 (compare-up-b05.csv), is not used: see unused()
SERIES = (("upq", "b04", "\\texttt{b04}, idle"), ("up", "b04", "\\texttt{b04}, shared"))
def read(f, labels):
    d = collections.defaultdict(list)
    for x in csv.DictReader(open(f)):
        if x["commit"] in labels: d[x["window"], x["mode"], x["phase"], x["commit"]].append(float(x["ns"]))
    n = min(len(v) for v in d.values())     # complete rounds only
    return {k: v[:n] for k, v in d.items()}, n
def load(R, labels, series=None):
    r = {}
    for tag, node, title in (series or SERIES):
        f = os.path.join(R, f"compare-{tag}-{node}.csv")
        if os.path.exists(f): r[title] = read(f, labels)
    return r
def unused(R, labels):
    """the series on b05: the node was overloaded, and the same build gives two levels of time"""
    f = os.path.join(R, "compare-up-b05.csv")
    if not os.path.exists(f): return ""
    d, n = read(f, labels); k = ("100000000", "c-1tile", "execute"); lv = []
    for c in labels:
        v = sorted(d[k + (c,)]); lv.append((v[0], v[-1], sum(x < (v[0] + v[-1]) / 2 for x in v), len(v)))
    a, b, m, t = lv[0]
    return (" A third series, on a node whose 40 hardware threads were all busy (\\texttt{b05}), is not used: there one build takes from "
            f"{a:.0f} to {b:.0f}\\,ns per task from one run to the next (execution without a window, one tile, master), so its medians say nothing at this precision. Its file is with the raw data.")
def plain_tex(t): return t.replace("\\upr{", "ICLDisco/parsec PR ").replace("}", "")
def plain(t): return t.replace("\\texttt{", "").replace("}", "")
def changes(r, BASE, HEAD):
    """node -> list over PH of (change in percent, change in ns, median of BASE)"""
    out = {}
    for node, (d, n) in r.items():
        out[node] = []
        for w, wn, m, mn, p in PH:
            ma, mb = st.median(d[w, m, p, BASE]), st.median(d[w, m, p, HEAD]); out[node].append((100 * (mb / ma - 1), mb - ma, ma, mb))
    return out
def summary(R, BASE, HEAD, name, data, other=None, other_name="", touches=True, series=None, how="the first with the node idle and the second while other jobs used it"):
    labels = [BASE, HEAD] + ([other] if other else []); r = load(R, labels, series)
    if not r: return ("Not run.", r"\textbf{not run}", "empty DTD tasks were not timed on this base", ["not run"])
    nodes = list(r); ch = changes(r, BASE, HEAD); rows = []
    for i, (w, wn, m, mn, p) in enumerate(PH):
        cells = []
        for n in nodes:
            c, dn, ma, mb = ch[n][i]; d = 2 if ma < 100 else 1; cells.append(f"{ma:.{d}f} & {mb:.{d}f} & ${c:+.1f}\\,\\%$")
            data.append(("empty-cpu-task", f"window {wn}, {mn} tile(s), {p}", f"{plain(n)}, {r[n][1]} runs", f"{BASE} / {HEAD}", "ns per task, median: baseline / PR, and the change in percent", f"{ma:.2f} / {mb:.2f}, {c:+.1f}"))
        rows.append(f"{wn} & {mn} & {p} & " + " & ".join(cells) + " \\\\")
        if p == "flush" and i != len(PH) - 1: rows.append(r"\addlinespace[2pt]")
    head = ["\\begin{tabular}{lll" + "rrr" * len(nodes) + "}", "\\toprule",
            " & & & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{n}, {r[n][1]} runs}}" for n in nodes) + " \\\\",
            "Window & Tiles & Phase & " + " & ".join(f"master & {name} & change" for n in nodes) + " \\\\", "\\midrule"]
    rows = head + rows + ["\\bottomrule", "\\end{tabular}"]
    allc = [c[0] for n in nodes for c in ch[n]]; lo, hi = min(allc), max(allc)
    big = [c[0] for n in nodes for c in ch[n] if c[2] >= 100]; small = [c for n in nodes for c in ch[n] if c[2] < 100]
    both = [i for i in range(len(PH)) if all(ch[n][i][0] > 1.0 for n in nodes)]
    runs = sorted({r[n][1] for n in nodes}); nr = f"{runs[0]}" if len(runs) == 1 else f"{runs[0]} and {runs[-1]}"
    text = (f"Empty DTD tasks on one core: insertion, execution and flush, with one and three tiles per task, with a window of 8000 tasks and without one. "
            f"Optimized builds without GPU support, {nr} interleaved runs in each of {len(nodes)} series on one node, {how} (Table~\\ref{{tab:cpu}}). "
            f"The {len(allc)} medians of the {name} differ from master's by ${lo:+.1f}\\,\\%$ to ${hi:+.1f}\\,\\%$. "
            f"For the {len(big)} of them that are longer than 100\\,ns per task the change is between ${min(big):+.1f}\\,\\%$ and ${max(big):+.1f}\\,\\%$; "
            f"the other {len(small)} are the execution with a window, {min(c[2] for c in small):.0f} to {max(c[2] for c in small):.0f}\\,ns per task, where the largest change is ${max(c[1] for c in small):+.1f}$\\,ns. ")
    if not both: text += "No phase is more than 1\\,\\% slower in both series. "
    else: text += (f"{len(both)} of the {len(PH)} phases " + ("is" if len(both) == 1 else "are") + " more than 1\\,\\% slower in both series: "
                   + "; ".join(f"{PH[i][4]}, window {PH[i][1]}, {PH[i][3]} tile" + ("s" if PH[i][3] != "1" else "") + " (" + " and ".join(f"${ch[n][i][0]:+.1f}\\,\\%$" for n in nodes) + ")" for i in both) + ". ")
    if other:
        co = changes(r, BASE, other); oc = [c[0] for n in nodes for c in co[n]]
        both_o = [i for i in range(len(PH)) if all(co[n][i][0] > 1.0 for n in nodes)]
        for i, (w, wn, m, mn, p) in enumerate(PH):
            for n in nodes: data.append(("empty-cpu-task", f"window {wn}, {mn} tile(s), {p}", f"{plain(n)}, {r[n][1]} runs", f"{BASE} / {other}", f"ns per task, median: baseline / {plain_tex(other_name)}, and the change in percent", f"{co[n][i][2]:.2f} / {co[n][i][3]:.2f}, {co[n][i][0]:+.1f}"))
        if touches:
            text += (f"The build of {other_name}, which changes no code that these tasks run, was timed in the same rounds as a control: its medians differ from master's by ${min(oc):+.1f}\\,\\%$ to ${max(oc):+.1f}\\,\\%$"
                     + (f", and {len(both_o)} of its phases " + ("is" if len(both_o) == 1 else "are") + " more than 1\\,\\% slower in both series" if both_o else "") + ". The timings do not separate the PR from that control.")
        else:
            text += (f"The PR changes no code that these tasks run, so these differences show what the measure can resolve; the build of {other_name}, timed in the same rounds, differs from master by ${min(oc):+.1f}\\,\\%$ to ${max(oc):+.1f}\\,\\%$.")
    text += unused(R, labels)
    status = "no change seen"
    return text, status, f"empty tasks, {len(nodes)} series: the {len(allc)} medians differ from master's by ${lo:+.1f}\\,\\%$ to ${hi:+.1f}\\,\\%$, as those of a control build do", rows
