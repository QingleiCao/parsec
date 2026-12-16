#!/usr/bin/env python3
"""Parse the raw logs under ~/pr_easy_fixes/results and write the result tables (res_*.tex) and figures (fig/*.pdf)."""
import glob, os, re, statistics, collections, sys

W = os.path.expanduser('~/pr_easy_fixes')
R = f'{W}/results'
OUT = f'{W}/report'
os.makedirs(f'{OUT}/fig', exist_ok=True)

LINE = re.compile(r'Test +#\d+: (\S+) \.*\s*(?:\*+)?(.+?)\s+([\d.]+) sec')

def parse_ctest(path):
    res = {}
    for l in open(path, errors='replace'):
        m = LINE.search(l)
        if m:
            st = m.group(2).strip().replace('***', '')
            res[m.group(1)] = st
    # tests that could not be built show up as "Not Run" lines without time on some ctest versions
    for l in open(path, errors='replace'):
        m = re.search(r'Test +#\d+: (\S+) \.*\*+Not Run', l)
        if m: res[m.group(1)] = 'Not Run'
    return res

def norm(st):
    s = st.lower()
    if s.startswith('passed'): return 'pass'
    if 'skip' in s: return 'skip'
    if 'timeout' in s: return 'timeout'
    if 'segfault' in s or 'exception' in s: return 'crash'
    if 'not run' in s: return 'notbuilt'
    return 'fail'

new_tests = [l.strip() for l in open(f'{W}/new_tests.txt') if l.strip()]

def new_matrix(b):
    files = sorted(glob.glob(f'{R}/new-{b}/iter*.log'))
    per = collections.defaultdict(collections.Counter)
    for f in files:
        r = parse_ctest(f)
        for t in new_tests:
            per[t][norm(r.get(t, 'Not Run'))] += 1
    return len(files), per

def cell(n, c):
    if n == 0: return '--'
    parts = []
    order = [('pass', 'pass'), ('fail', 'fail'), ('crash', 'crash'), ('timeout', 'timeout'), ('skip', 'skip'), ('notbuilt', 'not built')]
    for k, lab in order:
        if c.get(k):
            parts.append(f'{c[k]}/{n} {lab}' if k != 'notbuilt' else 'not built')
    return ', '.join(parts)

def tex(s):
    return s.replace('_', r'\_').replace('#', r'\#').replace('&', r'\&').replace('%', r'\%')

builds = [('brel', 'before Rel'), ('rel', 'after Rel'), ('bdbg', 'before Dbg'), ('dbg', 'after Dbg')]
mats = {b: new_matrix(b) for b, _ in builds}

# group tests for compactness: collapse the per-scheduler families
def family(t):
    m = re.match(r'(runtime/scheduling:nokeep|runtime/cuda/gpu_decline:gpu):(\w+)$', t)
    return (m.group(1) + ':<sched>', m.group(2)) if m else (t, None)

rows = collections.OrderedDict()
for t in new_tests:
    fam, sched = family(t)
    rows.setdefault(fam, []).append((t, sched))

lines = []
lines.append(r'\begin{longtable}{@{}>{\raggedright\arraybackslash}p{4.4cm}>{\raggedright\arraybackslash}p{2.6cm}>{\raggedright\arraybackslash}p{2.6cm}>{\raggedright\arraybackslash}p{2.6cm}>{\raggedright\arraybackslash}p{2.6cm}@{}}')
lines.append(r"""\caption{New and changed ctest entries, run through \texttt{ctest} serially on methane. Each cell gives outcomes over the runs of that build (after: 5 runs, 300\,s limit; before: 3 runs, 60\,s limit). ``before'' = master \sha{\BASESHA} with this branch\textquotesingle s tests; ``after'' = this branch. For the per-scheduler families, the cell sums over the 11 schedulers and the schedulers that did not pass are named.}\label{tab:tests}\\""")
lines.append(r'\toprule')
lines.append('ctest entry & ' + ' & '.join(lab for _, lab in builds) + r' \\')
lines.append(r'\midrule\endfirsthead')
lines.append(r'\toprule ctest entry & ' + ' & '.join(lab for _, lab in builds) + r' \\ \midrule\endhead')
lines.append(r'\bottomrule\endfoot')
for fam, members in rows.items():
    cells = []
    for b, _ in builds:
        n, per = mats[b]
        if n == 0:
            cells.append('--'); continue
        if members[0][1] is None:
            cells.append(cell(n, per[members[0][0]]))
        else:
            tot = collections.Counter(); bad = []
            for t, s in members:
                tot.update(per[t])
                if per[t].get('pass', 0) != n:
                    worst = [k for k in ('crash', 'timeout', 'fail', 'notbuilt', 'skip') if per[t].get(k)]
                    bad.append(f'{s}' + (f' ({worst[0]})' if worst else ''))
            c = cell(n * len(members), tot)
            if bad: c += '; not passing: ' + ', '.join(bad)
            cells.append(c)
    lines.append(r'\texttt{' + tex(fam).replace('/', r'/\allowbreak{}').replace(':', r':\allowbreak{}') + '} & ' + ' & '.join(tex(c) for c in cells) + r' \\')
lines.append(r'\end{longtable}')
open(f'{OUT}/res_tests_table.tex', 'w').write('\n'.join(lines) + '\n')

# ---------- war_remote_reader / war_last_reader / again ----------
def rc_counts(path):
    c = collections.defaultdict(collections.Counter)
    if not os.path.exists(path): return c
    for l in open(path):
        p = l.split()
        key = p[0] if len(p) == 3 else 'run'
        rc = int(p[-1].split('=')[1])
        lab = {0: 'pass', 10: 'skip', 124: 'timeout', 137: 'timeout'}.get(rc, f'rc {rc}')
        if rc >= 128 + 1 and rc not in (137,): lab = f'signal {rc-128}'
        c[key][lab] += 1
    return c

def fmt(c):
    n = sum(c.values())
    if n == 0: return '--'
    return ', '.join(f'{v}/{n} {k}' for k, v in sorted(c.items(), key=lambda kv: (kv[0] != 'pass', kv[0])))

wrr = {b: rc_counts(f'{R}/wrr-{b}/rc.txt') for b, _ in builds}
wlr = {b: rc_counts(f'{R}/wlr-{b}/rc.txt') for b, _ in builds}
again = {b: rc_counts(f'{R}/again-{b}/rc.txt') for b in ('brel', 'rel')}

# wrong-reader counts from the war_remote_reader / war_last_reader output, if printed
def grep_wrong(pattern_dir):
    tot = 0; runs = 0
    for f in glob.glob(pattern_dir):
        txt = open(f, errors='replace').read()
        m = re.findall(r'(\d+) of (\d+) readers? (?:saw|read|got) (?:a )?wrong', txt)
        runs += 1
    return runs

t = []
t.append(r'\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{3pt}')
t.append(r'\caption{DTD reader-count tests run directly, outside ctest. \texttt{war\_remote\_reader} was launched with \texttt{mpiexec --bind-to none --oversubscribe}, the launcher of the upstream CI; under ctest\textquotesingle s plain \texttt{mpiexec -n N}, each rank is bound to one core and the test reports itself skipped because it needs three threads per rank. \texttt{war\_last\_reader} ran with 4 threads. Exit code 0 = pass, 124 = killed by the 120\,s limit. Outcomes are counts over the runs.}\label{tab:dtd}')
t.append(r'\begin{tabular}{@{}llllll@{}}\toprule')
t.append(r'Test & Configuration & before Rel & after Rel & before Dbg & after Dbg \\\midrule')
for key, lab in (('np2', '2 ranks'), ('np4', '4 ranks'), ('np2gpu', '2 ranks, first writers on GPU')):
    t.append(r'\texttt{war\_remote\_reader} & ' + lab + ' & ' + ' & '.join(fmt(wrr[b][key]) for b in ('brel', 'rel', 'bdbg', 'dbg')) + r' \\')
t.append(r'\texttt{war\_last\_reader} & 1 process, 4 threads & ' + ' & '.join(fmt(wlr[b]['run']) for b in ('brel', 'rel', 'bdbg', 'dbg')) + r' \\')
t.append(r'\bottomrule\end{tabular}\end{table}')
open(f'{OUT}/res_dtd_table.tex', 'w').write('\n'.join(t) + '\n')

a = []
a.append(r'\begin{table}[htbp]\centering\small')
a.append(r'\caption{\fpr{24}: \texttt{dtd\_test\_cuda\_again\_async} with the options of \texttt{cuda\_batch\_status:1stream:delay0:gpu} (one CUDA stream, batching on, 2 cores) under the three schedulers that hung on master in \fpr{24}\textquotesingle s description. Release builds, 60\,s limit, 5 runs each. 124 = killed at the limit.}\label{tab:again}')
a.append(r'\begin{tabular}{@{}lll@{}}\toprule Scheduler & before Rel & after Rel \\\midrule')
for s in ('rnd', 'll', 'ip'):
    a.append(f'\\texttt{{{s}}} & {fmt(again["brel"][s])} & {fmt(again["rel"][s])} \\\\')
a.append(r'\bottomrule\end{tabular}\end{table}')
open(f'{OUT}/res_again_table.tex', 'w').write('\n'.join(a) + '\n')

# ---------- full ctest ----------
def full(b):
    p = f'{R}/ctest-full-{b}.log'
    if not os.path.exists(p): return None
    r = parse_ctest(p)
    c = collections.Counter(norm(v) for v in r.values())
    return r, c
fulls = {b: full(b) for b, _ in builds}
f = []
f.append(r'\begin{table}[htbp]\centering\small')
f.append(r"""\caption{Full \texttt{ctest} suite, serial, 300\,s limit per test. In the ``before'' builds the 39 new or changed entries of Table~\ref{tab:tests} are excluded (\texttt{ctest -E}), so those columns cover the tests that exist on master. Skipped entries are tests that report themselves skipped (exit code 10), mostly MPI tests that need more threads than ctest\textquotesingle s one-core-per-rank binding gives.}\label{tab:full}""")
f.append(r'\begin{tabular}{@{}lrrrrrr@{}}\toprule Build & entries & pass & fail & crash & timeout & skip \\\midrule')
for b, lab in builds:
    if fulls[b] is None:
        f.append(f'{lab} & \\multicolumn{{6}}{{l}}{{not run}} \\\\'); continue
    r, c = fulls[b]
    f.append(f'{lab} & {len(r)} & {c["pass"]} & {c["fail"]} & {c["crash"]} & {c["timeout"]} & {c["skip"]} \\\\')
f.append(r'\bottomrule\end{tabular}\end{table}')
# list the non-passing, non-skipped entries per build
nonpass = {}
for b, lab in builds:
    if fulls[b] is None: continue
    r, _ = fulls[b]
    nonpass[b] = sorted((t, v) for t, v in r.items() if norm(v) not in ('pass', 'skip'))
open(f'{OUT}/res_full_table.tex', 'w').write('\n'.join(f) + '\n')
with open(f'{OUT}/res_full_nonpass.tex', 'w') as fh:
    for b, lab in builds:
        if b not in nonpass: continue
        items = nonpass[b]
        fh.write(r'\item \textbf{' + lab + '}: ' + (', '.join(r'\texttt{' + tex(t) + '} (' + tex(v) + ')' for t, v in items) if items else 'none') + '.\n')
# tests that pass before and not after (regressions), and the reverse, among the common entries
common_reg = {}
for x, y in (('brel', 'rel'), ('bdbg', 'dbg')):
    if fulls[x] is None or fulls[y] is None: continue
    rx, ry = fulls[x][0], fulls[y][0]
    reg = sorted(t for t in rx if t in ry and norm(rx[t]) == 'pass' and norm(ry[t]) not in ('pass', 'skip'))
    common_reg[y] = reg
with open(f'{OUT}/res_full_reg.tex', 'w') as fh:
    for y, reg in common_reg.items():
        fh.write(f'% {y}: {len(reg)} entries passed before and did not pass after\n')
        fh.write(r'\newcommand{\REG' + ('Rel' if y == 'rel' else 'Dbg') + '}{' + (', '.join(r'\texttt{' + tex(t) + '}' for t in reg) if reg else 'none') + '}\n')

# ---------- schedmicro ----------
def sched_ns(path):
    """ns per task: Avg of the row (level 64, 4096 tasks per level) / (64*4096)."""
    for l in open(path, errors='replace'):
        p = l.split()
        if len(p) == 4 and p[0] == '64' and p[1] == '4096':
            return float(p[2]) / (64 * 4096)
    return None

sm = collections.defaultdict(list)
for p in glob.glob(f'{R}/schedmicro/*.log'):
    m = re.match(r'(b?rel)_(\w+)_keep(\d)_c(\d+)_r(\d+)\.log', os.path.basename(p))
    b, s_, keep, c, r = m.groups()
    v = sched_ns(p)
    if v is not None: sm[(b, s_, int(keep), int(c))].append(v)
cfgs = [('lfq', 0, 1), ('lfq', 0, 4), ('lfq', 0, 18), ('lfq', 0, 36), ('lfq', 1, 36), ('ltq', 0, 36)]
def med(v): return statistics.median(v) if v else float('nan')
t = [r'\begin{table}[htbp]\centering\small',
     r"""\caption{\texttt{schedmicro}: nanoseconds per task for 64 levels of 4096 empty tasks (\texttt{-t 3 -l 64 -n 4096}). Each process reports the mean of 3 tries of the whole taskpool; the table gives the median over 5 processes and, in brackets, the minimum and maximum. The two builds ran alternately within each repetition. ``option'' is \texttt{runtime\_keep\_highest\_priority\_task}; 1 is the default. The \texttt{lfq} option-1 row is bimodal on both builds, so its 5-run median is not a stable estimate; Section~\ref{sec:perf} gives 20 runs per build, which show no difference.}\label{tab:sched}""",
     r'\begin{tabular}{@{}lrrrrr@{}}\toprule Scheduler & option & threads & before (master) & after (this PR) & after/before \\\midrule']
csv = ['sched,keep,threads,build,rep_values_ns']
for s_, k, c in cfgs:
    bv, av = sm[('brel', s_, k, c)], sm[('rel', s_, k, c)]
    csv.append(f'{s_},{k},{c},before,' + ' '.join(f'{x:.1f}' for x in sorted(bv)))
    csv.append(f'{s_},{k},{c},after,' + ' '.join(f'{x:.1f}' for x in sorted(av)))
    if not bv or not av:
        t.append(f'{s_} & {k} & {c} & -- & -- & -- \\\\'); continue
    t.append(f'\\texttt{{{s_}}} & {k} & {c} & {med(bv):.0f} [{min(bv):.0f}--{max(bv):.0f}] & {med(av):.0f} [{min(av):.0f}--{max(av):.0f}] & {med(av)/med(bv):.2f} \\\\')
t.append(r'\bottomrule\end{tabular}\end{table}')
open(f'{OUT}/res_sched_table.tex', 'w').write('\n'.join(t) + '\n')
open(f'{R}/schedmicro_ns_per_task.csv', 'w').write('\n'.join(csv) + '\n')
SCHED = {k: v for k, v in sm.items()}
import json
json.dump({f'{k[0]}|{k[1]}|{k[2]}|{k[3]}': v for k, v in sm.items()}, open(f'{R}/schedmicro_ns_per_task.json', 'w'), indent=1)

# wrong-reader counts in the war_* outputs
def wrong_counts(files):
    tot = collections.Counter()
    for fpath in files:
        txt = open(fpath, errors='replace').read()
        for a, b in re.findall(r'(\d+) saw the tile after the second writer changed it, (\d+) before the first writer', txt):
            tot['after'] += int(a); tot['before'] += int(b)
        for a, n in re.findall(r'(\d+) of (\d+) readers saw the value of the writer inserted after them', txt):
            tot['wlr_readers'] += int(a)
        for a, n in re.findall(r'(\d+) of (\d+) writers started before', txt):
            tot['wlr_writers'] += int(a)
        if 'no GPU device of the type built in' in txt: tot['nogpu_runs'] += 1
        if 'Assertion' in txt: tot['assert_runs'] += 1
    return tot
wc = {}
for b in ('rel', 'brel', 'dbg', 'bdbg'):
    for k in ('np2', 'np4', 'np2gpu'):
        wc[(b, k)] = wrong_counts(glob.glob(f'{R}/wrr-{b}/{k}_*.log'))
    wc[(b, 'wlr')] = wrong_counts(glob.glob(f'{R}/wlr-{b}/*.log'))
json.dump({f'{k[0]}|{k[1]}': dict(v) for k, v in wc.items()}, open(f'{R}/dtd_wrong_counts.json', 'w'), indent=1)
# extra repetitions of lfq, option 1, 36 threads (bimodal cell), builds alternating, 15 runs each
ex = {b: [v for v in (sched_ns(f'{R}/schedmicro_extra_lfq_keep1_c36/{b}_r{r}.log') for r in range(1, 16)) if v is not None]
      for b in ('brel', 'rel')}
json.dump(ex, open(f'{R}/schedmicro_extra_lfq_keep1_c36.json', 'w'), indent=1)
HI = 120.0  # boundary between the two modes (all runs are below 82 or above 135 ns)
with open(f'{OUT}/res_sched_extra.tex', 'w') as fh:
    for b, n in (('brel', 'Bef'), ('rel', 'Aft')):
        allv = ex[b] + sm[(b, 'lfq', 1, 36)]
        fh.write(f'\\newcommand{{\\XMed{n}}}{{{med(ex[b]):.1f}}}\\newcommand{{\\XHi{n}}}{{{sum(v > HI for v in ex[b])}}}'
                 f'\\newcommand{{\\XN{n}}}{{{len(ex[b])}}}\\newcommand{{\\AMed{n}}}{{{med(allv):.1f}}}'
                 f'\\newcommand{{\\AHi{n}}}{{{sum(v > HI for v in allv)}}}\\newcommand{{\\AN{n}}}{{{len(allv)}}}'
                 f'\\newcommand{{\\LoMed{n}}}{{{med([v for v in allv if v <= HI]):.1f}}}\\newcommand{{\\HiMed{n}}}{{{med([v for v in allv if v > HI]):.1f}}}\n')
print('parsed; schedmicro cells:', len(sm))
