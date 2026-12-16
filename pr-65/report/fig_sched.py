#!/usr/bin/env python3
"""Figure: schedmicro ns/task vs threads, lfq, option 0, before vs after (median of 5, min-max bars);
option 1 at 36 threads shown as all 20 individual runs per build. Data: ~/pr_split/results/sched/schedmicro_ns_per_task.json."""
import json, os, statistics
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
R = os.path.expanduser('~/pr_split/results/sched'); OUT = os.path.expanduser('~/pr_split/report/sched/fig')
d = {}
for k, v in json.load(open(f'{R}/schedmicro_ns_per_task.json')).items():
    b, s, keep, c, part = k.split('|')
    d.setdefault((b, s, keep, c), []).extend(v)
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.linewidth': 0.6, 'pdf.fonttype': 42})
fig, ax = plt.subplots(figsize=(3.4, 2.3))
col = {'brel': '#D55E00', 'rel': '#0072B2'}; lab = {'brel': 'master (before)', 'rel': 'this PR (after)'}; mk = {'brel': 'o', 'rel': 's'}
for b in ('brel', 'rel'):
    th, md, lo, hi = [], [], [], []
    for c in (1, 4, 18, 36):
        v = d.get((b, 'lfq', '0', str(c)))
        if not v: continue
        m = statistics.median(v); th.append(c); md.append(m); lo.append(m - min(v)); hi.append(max(v) - m)
    ax.errorbar(th, md, yerr=[lo, hi], color=col[b], marker=mk[b], ms=3.5, lw=1.1, capsize=2, label=lab[b] + ', option 0')
    v = d.get((b, 'lfq', '1', '36'), [])
    if v:
        x0 = 36 * (0.90 if b == 'brel' else 1.10)
        ax.plot([x0] * len(v), v, marker=mk[b], mfc='white', mec=col[b], mew=0.7, ms=3.5, ls='none', alpha=0.8,
                label=lab[b] + f', option 1 (default), {len(v)} runs')
ax.set_xscale('log', base=2); ax.set_xlim(0.8, 48); ax.set_xticks([1, 4, 18, 36]); ax.set_xticklabels(['1', '4', '18', '36'])
ax.set_yscale('log')
ax.set_xlabel('threads (lfq scheduler)'); ax.set_ylabel('time per empty task (ns)')
ax.grid(True, which='major', lw=0.3, color='#cccccc')
ax.legend(frameon=False, fontsize=6.5, loc='upper left')
for s in ('top', 'right'): ax.spines[s].set_visible(False)
fig.tight_layout(pad=0.3)
fig.savefig(f'{OUT}/schedmicro.pdf'); fig.savefig(f'{OUT}/schedmicro.png', dpi=200)
print('ok')
