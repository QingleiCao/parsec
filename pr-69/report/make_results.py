#!/usr/bin/env python3
"""Result tables for the five reports of the split of QingleiCao/parsec#63.

usage: make_results.py <group>      (sched | dtd | ptg | device | build)

before = master 5bc39764e plus the 20 test files of #63 (~/pr_easy_fixes/build-{brel,bdbg});
         its logs are under ~/pr_easy_fixes/results and are reused unchanged.
after  = the group's branch (~/pr_split/<group>/build-{rel,dbg}); logs under ~/pr_split/results/<group>.
schedmicro is the exception: both builds were run again, alternating, under ~/pr_split/results/sched/schedmicro.
Writes ~/pr_split/report/<group>/res_*.tex and ~/pr_split/results/<group>/*.json.
"""
import collections
import glob
import json
import os
import re
import statistics
import sys

G = sys.argv[1]
S = os.path.expanduser('~/pr_split')
W = os.path.expanduser('~/pr_easy_fixes')
RB = f'{W}/results'          # before
RA = f'{S}/results/{G}'      # after
OUT = f'{S}/report/{G}'
os.makedirs(OUT, exist_ok=True)

LINE = re.compile(r'Test +#\d+: (\S+) \.*\s*(?:\*+)?(.+?)\s+([\d.]+) sec')


def parse_ctest(path):
    res = {}
    for l in open(path, errors='replace'):
        m = LINE.search(l)
        if m:
            res[m.group(1)] = m.group(2).strip().replace('***', '')
        m = re.search(r'Test +#\d+: (\S+) \.*\*+Not Run', l)
        if m:
            res[m.group(1)] = 'Not Run'
    return res


def norm(st):
    s = st.lower()
    if s.startswith('passed'): return 'pass'
    if 'skip' in s: return 'skip'
    if 'timeout' in s: return 'timeout'
    if 'segfault' in s or 'exception' in s: return 'crash'
    if 'not run' in s: return 'notbuilt'
    return 'fail'


def tex(s):
    return s.replace('_', r'\_').replace('#', r'\#').replace('&', r'\&').replace('%', r'\%')


def macro(name, val):
    return '\\newcommand{\\' + name + '}{' + str(val) + '}\n'


macros = []
summary = {}
BUILDS = [('brel', 'before Rel'), ('rel', 'after Rel'), ('bdbg', 'before Dbg'), ('dbg', 'after Dbg')]


def bdir(b):
    return RB if b.startswith('b') else RA


# ------------------------------------------------------------ new tests
tests_file = f'{S}/scripts/tests-{G}.txt'
new_tests = [l.strip() for l in open(tests_file)] if os.path.exists(tests_file) else []
if new_tests:
    def new_matrix(b):
        files = sorted(glob.glob(f'{bdir(b)}/new-{b}/iter*.log'))
        per = collections.defaultdict(collections.Counter)
        for f in files:
            r = parse_ctest(f)
            for t in new_tests:
                per[t][norm(r.get(t, 'Not Run'))] += 1
        return len(files), per

    def cell(n, c):
        if n == 0: return '--'
        order = [('pass', 'pass'), ('fail', 'fail'), ('crash', 'crash'), ('timeout', 'timeout'), ('skip', 'skip'), ('notbuilt', 'not built')]
        return ', '.join((f'{c[k]}/{n} {lab}' if k != 'notbuilt' else 'not built') for k, lab in order if c.get(k))

    mats = {b: new_matrix(b) for b, _ in BUILDS}

    def family(t):
        m = re.match(r'(runtime/scheduling:nokeep|runtime/cuda/gpu_decline:gpu):(\w+)$', t)
        return (m.group(1) + ':<sched>', m.group(2)) if m else (t, None)

    rows = collections.OrderedDict()
    for t in new_tests:
        fam, sch = family(t)
        rows.setdefault(fam, []).append((t, sch))
    L = [r'\begin{longtable}{@{}>{\raggedright\arraybackslash}p{4.2cm}>{\raggedright\arraybackslash}p{2.65cm}>{\raggedright\arraybackslash}p{2.65cm}>{\raggedright\arraybackslash}p{2.65cm}>{\raggedright\arraybackslash}p{2.65cm}@{}}',
         r"""\caption{New and changed ctest entries of this pull request, run through \texttt{ctest} serially. Each cell gives outcomes over the runs of that build (after: 5 runs, 300\,s limit; before: 3 runs, 60\,s limit).""" + (r" For the per-scheduler families the cell sums over the 11 schedulers and names those that did not pass." if G == "sched" else "") + r"""}\label{tab:tests}\\""",
         r'\toprule', 'ctest entry & ' + ' & '.join(l for _, l in BUILDS) + r' \\', r'\midrule\endfirsthead',
         r'\toprule ctest entry & ' + ' & '.join(l for _, l in BUILDS) + r' \\ \midrule\endhead', r'\bottomrule\endfoot']
    newsum = {}
    for fam, members in rows.items():
        cells = []
        for b, _ in BUILDS:
            n, per = mats[b]
            if n == 0:
                cells.append('--'); continue
            if members[0][1] is None:
                c = cell(n, per[members[0][0]])
            else:
                tot = collections.Counter(); bad = collections.defaultdict(list)
                for t, s in members:
                    tot.update(per[t])
                    if per[t].get('pass', 0) != n:
                        worst = [k for k in ('crash', 'timeout', 'fail', 'notbuilt', 'skip') if per[t].get(k)]
                        bad[worst[0] if worst else 'other'].append(s)
                c = cell(n * len(members), tot)
                if bad: c += '. ' + '; '.join(f'{k}: ' + ', '.join(v) for k, v in bad.items())
            cells.append(c)
            newsum.setdefault(fam, {})[b] = c
        L.append(r'\texttt{' + tex(fam).replace('/', r'/\allowbreak{}').replace(':', r':\allowbreak{}') + '} & ' + ' & '.join(tex(c) for c in cells) + r' \\')
    L.append(r'\end{longtable}')
    open(f'{OUT}/res_tests_table.tex', 'w').write('\n'.join(L) + '\n')
    summary['new_tests'] = newsum
    summary['new_runs'] = {b: mats[b][0] for b, _ in BUILDS}
    # entries that pass in every run after
    allpass = {b: sum(1 for t in new_tests if mats[b][1][t].get('pass', 0) == mats[b][0]) for b in ('rel', 'dbg')}
    macros.append(macro('NewN', len(new_tests)))
    macros.append(macro('NewAllPassRel', allpass['rel']))
    macros.append(macro('NewAllPassDbg', allpass['dbg']))

# ------------------------------------------------------------ full ctest
def full(b):
    p = f'{bdir(b)}/ctest-full-{b}.log'
    return parse_ctest(p) if os.path.exists(p) else None

fulls = {b: full(b) for b, _ in BUILDS}
if all(fulls[b] is not None for b in ('rel', 'dbg')):
    f = [r'\begin{table}[htbp]\centering\small',
         r"""\caption{Full \texttt{ctest} suite, serial, 300\,s limit per entry. The ``before'' runs are those of master with all 39 new entries of \fpr{63} excluded (\texttt{ctest -E}); the ``after'' runs are of this branch alone and include its own new entries. Section~\ref{sec:full} compares the entries the two have in common.}\label{tab:full}""",
         r'\begin{tabular}{@{}lrrrrrr@{}}\toprule Build & entries & pass & fail & crash & timeout & skip \\\midrule']
    for b, lab in BUILDS:
        r = fulls[b]
        if r is None:
            f.append(f'{lab} & \\multicolumn{{6}}{{l}}{{not run}} \\\\'); continue
        c = collections.Counter(norm(v) for v in r.values())
        f.append(f'{lab} & {len(r)} & {c["pass"]} & {c["fail"]} & {c["crash"]} & {c["timeout"]} & {c["skip"]} \\\\')
    f.append(r'\bottomrule\end{tabular}\end{table}')
    open(f'{OUT}/res_full_table.tex', 'w').write('\n'.join(f) + '\n')
    np_lines = []
    nonpass = {}
    for b, lab in BUILDS:
        r = fulls[b]
        items = sorted((t, v) for t, v in r.items() if norm(v) not in ('pass', 'skip'))
        nonpass[b] = items
        np_lines.append(r'\item \textbf{' + lab + '}: ' + (', '.join(r'\texttt{' + tex(t) + '} (' + tex(v) + ')' for t, v in items) if items else 'none') + '.')
    open(f'{OUT}/res_full_nonpass.tex', 'w').write('\n'.join(np_lines) + '\n')
    reg = {}
    for x, y in (('brel', 'rel'), ('bdbg', 'dbg')):
        rx, ry = fulls[x], fulls[y]
        reg[y] = sorted(t for t in rx if t in ry and norm(rx[t]) == 'pass' and norm(ry[t]) not in ('pass', 'skip'))
        macros.append(macro('REG' + ('Rel' if y == 'rel' else 'Dbg'), ', '.join(r'\texttt{' + tex(t) + '}' for t in reg[y]) if reg[y] else 'none'))
        macros.append(macro('NREG' + ('Rel' if y == 'rel' else 'Dbg'), len(reg[y])))
    summary['full'] = {b: dict(collections.Counter(norm(v) for v in fulls[b].values())) for b, _ in BUILDS if fulls[b]}
    summary['full_nonpass'] = nonpass
    summary['regressions'] = reg


# ------------------------------------------------------------ helpers for rc.txt files
def rc_counts(path):
    c = collections.defaultdict(collections.Counter)
    if not os.path.exists(path): return c
    for l in open(path):
        p = l.split()
        key = p[0] if len(p) == 3 else 'run'
        rc = int(p[-1].split('=')[1])
        lab = {0: 'pass', 10: 'skip', 124: 'timeout', 137: 'timeout'}.get(rc, f'rc {rc}')
        if rc > 128 and rc != 137: lab = f'signal {rc - 128}'
        c[key][lab] += 1
    return c


def fmt(c):
    n = sum(c.values())
    if n == 0: return '--'
    return ', '.join(f'{v}/{n} {k}' for k, v in sorted(c.items(), key=lambda kv: (kv[0] != 'pass', kv[0])))


# ------------------------------------------------------------ dtd
def sfmt(c):
    lab = {'rc 1': 'fail', 'signal 6': 'abort', 'timeout': 'timeout', 'pass': 'pass'}
    return ', '.join(f'{v} {lab.get(k, k)}' for k, v in sorted(c.items(), key=lambda kv: (kv[0] != 'pass', kv[0])))


if G == 'dtd':
    wrr = {b: rc_counts(f'{bdir(b)}/wrr-{b}/rc.txt') for b, _ in BUILDS}
    wlr = {b: rc_counts(f'{bdir(b)}/wlr-{b}/rc.txt') for b, _ in BUILDS}

    def wrong_counts(files):
        tot = collections.Counter()
        for p in files:
            txt = open(p, errors='replace').read()
            for a, _ in re.findall(r'(\d+) saw the tile after the second writer changed it, (\d+) before the first writer', txt):
                tot['wrr_wrong'] += int(a)
            for a, _ in re.findall(r'(\d+) of (\d+) readers saw the value of the writer inserted after them', txt):
                tot['wlr_wrong'] += int(a)
            if 'Assertion' in txt: tot['assert_runs'] += 1
        return dict(tot)

    wc = {}
    for b, _ in BUILDS:
        for k in ('np2', 'np4', 'np2gpu'):
            wc[f'{b}|{k}'] = wrong_counts(glob.glob(f'{bdir(b)}/wrr-{b}/{k}_*.log'))
        wc[f'{b}|wlr'] = wrong_counts(glob.glob(f'{bdir(b)}/wlr-{b}/*.log'))
    t = [r'\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{3pt}',
         r"""\caption{Reader-count tests run directly, outside ctest. \texttt{war\_remote\_reader}: \texttt{mpiexec --bind-to none --oversubscribe}, 10 runs per cell, 120\,s limit. \texttt{war\_last\_reader}: one process, 4 threads, 20 runs. ``fail'': the test found wrong readers (exit code 1); ``timeout'': killed at the limit; ``abort'': signal 6. The last two rows give the readers that saw a later writer\textquotesingle s value, summed over the runs.}\label{tab:dtd}""",
         r'\begin{tabular}{@{}llllll@{}}\toprule', r'Test & Configuration & before Rel & after Rel & before Dbg & after Dbg \\\midrule']
    for key, lab in (('np2', '2 ranks'), ('np4', '4 ranks'), ('np2gpu', '2 ranks, GPU writers')):
        t.append(r'\texttt{war\_remote\_reader} & ' + lab + ' & ' + ' & '.join(sfmt(wrr[b][key]) for b, _ in BUILDS) + r' \\')
    t.append(r'\texttt{war\_last\_reader} & 1 process, 4 threads & ' + ' & '.join(sfmt(wlr[b]['run']) for b, _ in BUILDS) + r' \\\midrule')
    t.append(r'\multicolumn{2}{@{}l}{wrong readers, \texttt{war\_remote\_reader} 2 / 4 ranks} & ' + ' & '.join(f"{wc[f'{b}|np2'].get('wrr_wrong', 0)} / {wc[f'{b}|np4'].get('wrr_wrong', 0)}" for b, _ in BUILDS) + r' \\')
    t.append(r'\multicolumn{2}{@{}l}{wrong readers, \texttt{war\_last\_reader}} & ' + ' & '.join(str(wc[f'{b}|wlr'].get('wlr_wrong', 0)) for b, _ in BUILDS) + r' \\')
    t.append(r'\bottomrule\end{tabular}\end{table}')
    open(f'{OUT}/res_dtd_table.tex', 'w').write('\n'.join(t) + '\n')
    summary['wrr'] = {b: {k: dict(v) for k, v in wrr[b].items()} for b, _ in BUILDS}
    summary['wlr'] = {b: dict(wlr[b]['run']) for b, _ in BUILDS}
    summary['wrong'] = wc

# ------------------------------------------------------------ device (#24)
if G == 'device':
    again = {'brel': rc_counts(f'{RB}/again-brel/rc.txt'), 'rel': rc_counts(f'{RA}/again-rel/rc.txt')}
    a = [r'\begin{table}[htbp]\centering\small',
         r'\caption{\fpr{24}: \texttt{dtd\_test\_cuda\_again\_async} with the options of \texttt{cuda\_batch\_status:1stream:delay0:gpu} (one CUDA stream, batching on, 2 cores), under the three schedulers that hung on master in \fpr{24}\textquotesingle s description. Release builds, 60\,s limit, 5 runs each. 124 = killed at the limit.}\label{tab:again}',
         r'\begin{tabular}{@{}lll@{}}\toprule Scheduler & before Rel & after Rel \\\midrule']
    for s in ('rnd', 'll', 'ip'):
        a.append(f'\\texttt{{{s}}} & {fmt(again["brel"][s])} & {fmt(again["rel"][s])} \\\\')
    a.append(r'\bottomrule\end{tabular}\end{table}')
    open(f'{OUT}/res_again_table.tex', 'w').write('\n'.join(a) + '\n')
    summary['again'] = {b: {k: dict(v) for k, v in again[b].items()} for b in again}

# ------------------------------------------------------------ sched
if G == 'sched':
    # stress:gpu:capped:disable:llp, Debug only
    def stress(files):
        c = collections.Counter()
        for p in files:
            txt = open(p, errors='replace').read()
            if '100% tests passed' in txt: c['pass'] += 1
            elif 'SegFault' in txt: c['segfault'] += 1
            elif 'No tests were found' in txt: c['not found'] += 1
            else: c['fail'] += 1
        return c
    st = {'bdbg': stress(glob.glob(f'{RB}/followup/stress_disable_llp_bdbg_*.log')),
          'dbg': stress(glob.glob(f'{RA}/followup/stress_disable_llp_dbg_*.log'))}
    summary['stress_llp'] = {k: dict(v) for k, v in st.items()}
    macros.append(macro('StressBefore', fmt(st['bdbg'])))
    macros.append(macro('StressAfter', fmt(st['dbg'])))

    def sched_ns(path):
        for l in open(path, errors='replace'):
            p = l.split()
            if len(p) == 4 and p[0] == '64' and p[1] == '4096':
                return float(p[2]) / (64 * 4096)
        return None
    sm = collections.defaultdict(list)
    for p in glob.glob(f'{RA}/schedmicro/*.log'):
        m = re.match(r'(b?rel)_(\w+)_keep(\d)_c(\d+)_r(\d+)\.log', os.path.basename(p))
        b, s_, keep, c, r = m.groups()
        v = sched_ns(p)
        if v is not None: sm[(b, s_, int(keep), int(c), int(r) <= 5)].append(v)

    def vals(b, s_, k, c, main_only=True):
        v = list(sm[(b, s_, k, c, True)])
        if not main_only: v += sm[(b, s_, k, c, False)]
        return v

    def med(v): return statistics.median(v) if v else float('nan')
    cfgs = [('lfq', 0, 1), ('lfq', 0, 4), ('lfq', 0, 18), ('lfq', 0, 36), ('lfq', 1, 36), ('ltq', 0, 36)]
    t = [r'\begin{table}[htbp]\centering\small',
         r"""\caption{\texttt{schedmicro}: nanoseconds per task for 64 levels of 4096 empty tasks (\texttt{-t 3 -l 64 -n 4096}). Each process reports the mean of 3 tries; the table gives the median over 5 processes (20 for option 1) and, in brackets, the minimum and maximum. The two builds ran alternately within each repetition. ``option'' is \texttt{runtime\_keep\_highest\_priority\_task}; 1 is the default. The option-1 row is bimodal on both builds, so its median depends on how many runs fall in the slow mode (Section~\ref{sec:perf}).}\label{tab:sched}""",
         r'\begin{tabular}{@{}lrrrrr@{}}\toprule Scheduler & option & threads & before (master) & after (this PR) & after/before \\\midrule']
    csv = ['sched,keep,threads,build,values_ns']
    for s_, k, c in cfgs:
        allruns = (k == 1)   # the option-1 cell was run 20 times per build; it is bimodal, so all runs are used
        bv, av = vals('brel', s_, k, c, main_only=not allruns), vals('rel', s_, k, c, main_only=not allruns)
        csv.append(f'{s_},{k},{c},before,' + ' '.join(f'{x:.1f}' for x in sorted(bv)))
        csv.append(f'{s_},{k},{c},after,' + ' '.join(f'{x:.1f}' for x in sorted(av)))
        if not bv or not av:
            t.append(f'{s_} & {k} & {c} & -- & -- & -- \\\\'); continue
        t.append(f'\\texttt{{{s_}}} & {k} & {c} & {med(bv):.0f} [{min(bv):.0f}--{max(bv):.0f}] & {med(av):.0f} [{min(av):.0f}--{max(av):.0f}] & {med(av)/med(bv):.2f} \\\\')
    t.append(r'\bottomrule\end{tabular}\end{table}')
    open(f'{OUT}/res_sched_table.tex', 'w').write('\n'.join(t) + '\n')
    open(f'{RA}/schedmicro_ns_per_task.csv', 'w').write('\n'.join(csv) + '\n')
    json.dump({f'{k[0]}|{k[1]}|{k[2]}|{k[3]}|{"main" if k[4] else "extra"}': v for k, v in sm.items()}, open(f'{RA}/schedmicro_ns_per_task.json', 'w'), indent=1)
    names = {('lfq', 0, 1): 'One', ('lfq', 0, 4): 'Four', ('lfq', 0, 18): 'Eighteen', ('lfq', 0, 36): 'ThirtySix', ('ltq', 0, 36): 'Ltq'}
    for cfg, nm in names.items():
        macros.append(macro(f'SM{nm}Bef', f'{med(vals("brel", *cfg)):.0f}'))
        macros.append(macro(f'SM{nm}Aft', f'{med(vals("rel", *cfg)):.0f}'))
        macros.append(macro(f'SM{nm}Ratio', f'{med(vals("brel", *cfg)) / med(vals("rel", *cfg)):.1f}'))
    HI = 110.0
    for b, n in (('brel', 'Bef'), ('rel', 'Aft')):
        allv = vals(b, 'lfq', 1, 36, main_only=False)
        lo = [v for v in allv if v <= HI]; hi = [v for v in allv if v > HI]
        macros.append(macro(f'AN{n}', len(allv)))
        macros.append(macro(f'AMed{n}', f'{med(allv):.1f}'))
        macros.append(macro(f'AHi{n}', len(hi)))
        macros.append(macro(f'LoMed{n}', f'{med(lo):.1f}' if lo else '--'))
        macros.append(macro(f'HiMed{n}', f'{med(hi):.1f}' if hi else '--'))
        macros.append(macro(f'AMin{n}', f'{min(allv):.0f}'))
        macros.append(macro(f'AMax{n}', f'{max(allv):.0f}'))
    summary['schedmicro_medians'] = {f'{b}|{s_}|{k}|{c}': med(vals(b, s_, k, c)) for b in ('brel', 'rel') for s_, k, c in cfgs}
    summary['lfq_keep1_c36_all'] = {b: sorted(vals(b, 'lfq', 1, 36, main_only=False)) for b in ('brel', 'rel')}

# ------------------------------------------------------------ build (#45)
if G == 'build':
    d = f'{RA}/pkgconfig'
    rc = {}
    if os.path.exists(f'{d}/rc.txt'):
        for l in open(f'{d}/rc.txt'):
            m = re.match(r'(\w+) ?(\w*) rc=(\d+)', l.strip())
            if m: rc[(m.group(1) + ' ' + m.group(2)).strip()] = int(m.group(3))
    summary['pkgconfig_rc'] = rc
    for n in ('master', 'branch'):
        p = f'{d}/libs_{n}.txt'
        summary[f'libs_{n}'] = open(p).read().strip() if os.path.exists(p) else None
        p = f'{d}/link_{n}.log'
        summary[f'link_{n}'] = open(p).read().strip() if os.path.exists(p) else None

open(f'{OUT}/res_macros.tex', 'w').write(''.join(macros))
json.dump(summary, open(f'{RA}/summary.json', 'w'), indent=1, default=str)
print(json.dumps(summary, indent=1, default=str)[:6000])
