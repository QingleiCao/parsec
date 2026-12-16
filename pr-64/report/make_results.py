#!/usr/bin/env python3
"""Tables and macros of the report, from the raw logs in ../results."""
import json
import os
import re
import statistics

W = os.path.expanduser("~/pr_closest_copy")
R = os.path.join(W, "results")
OUT = os.path.join(W, "report")
BUILDS = [("brel", "Release", "before"), ("rel", "Release", "after"),
          ("bdbg", "Debug", "before"), ("dbg", "Debug", "after")]
RUNS = 20
NUSE = 8

macros = {}


def tex_escape(s):
    return s.replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("#", "\\#").replace("%", "\\%").replace("&", "\\&")


# ---------------------------------------------------------------- new test
new = {}
for b, _, _ in BUILDS:
    d = os.path.join(R, f"new-{b}")
    rcs = [int(m.group(1)) for m in re.finditer(r"rc=(\d+)", open(os.path.join(d, "rc.txt")).read())]
    m0 = m1 = vals = nodev = 0
    tasks0, tasks1 = set(), set()
    for r in range(1, len(rcs) + 1):
        log = open(os.path.join(d, f"run{r}.log"), errors="replace").read()
        if (x := re.search(r"TEST FAILED \(mode 0\): in (\d+) of (\d+) USE tasks the read-only", log)):
            m0 += 1; tasks0.add(f"{x.group(1)} of {x.group(2)}")
        if (x := re.search(r"TEST FAILED \(mode 1\): in (\d+) of (\d+) USE tasks the written", log)):
            m1 += 1; tasks1.add(f"{x.group(1)} of {x.group(2)}")
        if re.search(r"tiles hold the wrong value", log):
            vals += 1
        if re.search(r"the test proves nothing", log):
            nodev += 1
    new[b] = dict(runs=len(rcs), passed=sum(1 for x in rcs if x == 0), mode0=m0, mode1=m1,
                  tasks0=sorted(tasks0), tasks1=sorted(tasks1), wrong_values=vals, no_device_copy=nodev)

rows = []
for b, t, w in BUILDS:
    n = new[b]
    def cell(cnt, tasks):
        return f"{cnt}" + (f" ({', '.join(tasks)})" if tasks else "")
    rows.append(f"{t} & {w} & {n['runs']} & {n['passed']} & {cell(n['mode0'], n['tasks0'])} & "
                f"{cell(n['mode1'], n['tasks1'])} & {n['wrong_values']} & {n['no_device_copy']} \\\\")
open(os.path.join(OUT, "res_new_table.tex"), "w").write(
    "\\begin{tabular}{@{}llrr>{\\raggedright\\arraybackslash}p{2.9cm}>{\\raggedright\\arraybackslash}p{2.6cm}>{\\raggedleft\\arraybackslash}p{1.3cm}>{\\raggedleft\\arraybackslash}p{1.3cm}@{}}\n\\toprule\n"
    "Build & Code & Runs & Passed & Read flow not handed the GPU copy (mode 0) & Written flow moved (mode 1) & Wrong values & No GPU copy \\\\\n"
    "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

ctn = []
for b, t, w in BUILDS:
    log = open(os.path.join(R, f"ctest-new-{b}.log"), errors="replace").read()
    m = re.search(r"closest_copy_flow:gpu \.*\s*(\*\*\*)?(\w+)", log)
    ctn.append(f"{w} {t} {m.group(2).lower() if m else 'missing'}")
macros["CtestNewSummary"] = "; ".join(ctn)

# ---------------------------------------------------------------- full ctest
LINE = re.compile(r"^\s*\d+/\d+ Test\s+#\d+: (\S+) \.*\s*(\*\*\*)?([A-Za-z ]+?)(?:\s+[\d.]+ sec|$)", re.M)


def classify(status):
    s = status.strip()
    if s == "Passed":
        return "pass"
    if s.startswith("Skipped"):
        return "skip"
    if s.startswith("Not Run"):
        return "notrun"
    if s.startswith("Exception") or "SegFault" in s or "Child aborted" in s:
        return "crash"
    if s.startswith("Timeout"):
        return "timeout"
    return "fail"


full = {}
for b, _, _ in BUILDS:
    p = os.path.join(R, f"ctest-full-{b}.log")
    if not os.path.exists(p):
        continue
    log = open(p, errors="replace").read()
    res = {}
    for m in LINE.finditer(log):
        res[m.group(1)] = classify(m.group(3))
    full[b] = res

cats = ["pass", "fail", "timeout", "crash", "skip", "notrun"]
if len(full) == 4:
    rows = []
    for b, t, w in BUILDS:
        res = full[b]
        rows.append(f"{t} & {w} & {len(res)} & " + " & ".join(str(sum(1 for v in res.values() if v == c)) for c in cats) + " \\\\")
    open(os.path.join(OUT, "res_full_table.tex"), "w").write(
        "\\begin{tabular}{@{}llrrrrrrr@{}}\n\\toprule\nBuild & Code & Entries & Pass & Fail & Timeout & Crash & Skip & Not run \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    rows = []
    names = sorted({n for b in full for n, v in full[b].items() if v != "pass"})
    for n in names:
        rows.append("\\texttt{" + tex_escape(n) + "} & " + " & ".join(full[b].get(n, "--") for b, _, _ in BUILDS) + " \\\\")
    open(os.path.join(OUT, "res_nonpass_table.tex"), "w").write(
        "\\begin{tabular}{@{}p{7.2cm}llll@{}}\n\\toprule\nEntry & Rel.\\ before & Rel.\\ after & Dbg.\\ before & Dbg.\\ after \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    regress, fixed = {}, {}
    for (bb, t, _), (ab, _, _) in [(BUILDS[0], BUILDS[1]), (BUILDS[2], BUILDS[3])]:
        common = set(full[bb]) & set(full[ab])
        regress[t] = sorted(n for n in common if full[bb][n] == "pass" and full[ab][n] != "pass")
        fixed[t] = sorted(n for n in common if full[bb][n] != "pass" and full[ab][n] == "pass")
    nreg = sum(len(v) for v in regress.values())
    macros["FullSummary"] = (f"{len(regress['Release'])} regressions in Release and {len(regress['Debug'])} in Debug "
                             f"(an entry that passes before and not after)")
    txt = []
    for t in ("Release", "Debug"):
        txt.append(f"{t}: regressions: {', '.join(regress[t]) or 'none'}; entries that pass only after: {', '.join(fixed[t]) or 'none'}.")
    macros["FullText"] = tex_escape(" ".join(txt))
    json.dump(dict(full=full, regress=regress, fixed=fixed), open(os.path.join(R, "ctest_full_summary.json"), "w"), indent=1)
else:
    macros["FullSummary"] = "PENDING"
    macros["FullText"] = "PENDING"
    for f in ("res_full_table.tex", "res_nonpass_table.tex"):
        open(os.path.join(OUT, f), "w").write("PENDING\n")

# ---------------------------------------------------------------- device statistics
UNITS = {"B": 1, "KB": 1024, "MB": 1024 ** 2, "GB": 1024 ** 3, "TB": 1024 ** 4}
ROW = re.compile(r"^\|\s*Dev\s+(\d+)\s*\|\s*(\d+)\s*\|\s*[\d.]+\s*\|\s*([\d.]+)\s*(\w*)\s*\|\s*([\d.]+)\s*(\w*)\s*\(\s*([\w.\-]+)\)\s*\|"
                 r"\s*([\d.]+)\s*(\w*)\s*\(\s*([\w.\-]+)\)\s*\|\s*([\d.]+)\s*(\w*)\s*\|\s*([\d.]+)\s*(\w*)\s*\(\s*([\w.\-]+)\)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(.*)$", re.M)


def tob(v, u):
    return float(v) * UNITS.get(u or "B", 1)


stats = {}
sd = os.path.join(R, "stats")
if os.path.isdir(sd):
    for b in ("brel", "rel"):
        runs = []
        for r in range(1, 6):
            p = os.path.join(sd, f"{b}-run{r}.log")
            if not os.path.exists(p):
                continue
            log = open(p, errors="replace").read()
            gpu = [m for m in ROW.finditer(log) if "cuda" in m.group(18).lower()]
            if not gpu:
                continue
            m = gpu[-1]
            runs.append(dict(tasks=int(m.group(2)), req_in=tob(m.group(3), m.group(4)), h2d=tob(m.group(5), m.group(6)),
                             d2d=tob(m.group(8), m.group(9)), req_out=tob(m.group(11), m.group(12)),
                             d2h=tob(m.group(13), m.group(14)), evict=int(m.group(16)),
                             failed="TEST FAILED" in log))
        stats[b] = runs
    json.dump(stats, open(os.path.join(R, "stats_summary.json"), "w"), indent=1)

if stats.get("brel") and stats.get("rel"):
    def med(b, k):
        return statistics.median(x[k] for x in stats[b])
    def rng(b, k):
        v = [x[k] for x in stats[b]]
        return min(v), max(v)
    rows = []
    for k, lab in [("tasks", "GPU tasks"), ("req_in", "Required in (KiB)"), ("h2d", "Host to device (KiB)"),
                   ("d2d", "Device to device (KiB)"), ("req_out", "Required out (KiB)"), ("d2h", "Device to host (KiB)"), ("evict", "Evictions")]:
        sc = 1 if k in ("tasks", "evict") else 1024
        cells = []
        for b in ("brel", "rel"):
            lo, hi = rng(b, k)
            cells.append(f"{lo/sc:.0f}" if lo == hi else f"{lo/sc:.0f}--{hi/sc:.0f}")
        rows.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    open(os.path.join(OUT, "res_stats_table.tex"), "w").write(
        "\\begin{tabular}{@{}lrr@{}}\n\\toprule\nCUDA device, per run & Release before & Release after \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    same = all(rng("brel", k) == rng("rel", k) for k in ("h2d", "d2d", "d2h"))
    macros["StatsSummary"] = ("the same host-to-device, device-to-device and device-to-host volumes in every run"
                              if same else "the volumes differ; see Table~\\ref{tab:stats}")
    macros["StatsSame"] = "1" if same else "0"
else:
    macros["StatsSummary"] = "PENDING"
    macros["StatsSame"] = "0"
    open(os.path.join(OUT, "res_stats_table.tex"), "w").write("PENDING\n")

macros["RUNS"] = str(RUNS)
macros["NUSE"] = str(NUSE)
with open(os.path.join(OUT, "res_macros.tex"), "w") as f:
    for k, v in macros.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
json.dump(new, open(os.path.join(R, "new_test_summary.json"), "w"), indent=1)
print(json.dumps(new, indent=1))
print(macros)
