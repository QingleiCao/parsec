#!/usr/bin/env python3
"""Write ~/pr_split/report/<g>/main.tex and meta.tex for the five reports. usage: make_main.py <g> <PRNUM> <HEADSHA>"""
import sys, os
g, prnum, head = sys.argv[1], sys.argv[2], sys.argv[3]
INFO = {
 'sched': ('fix/runtime-scheduling-fixes', r'\fpr{7}, \fpr{47}, \fpr{59}',
           r'Three fixes in the runtime\textquotesingle s scheduling path:\\ the target of released tasks, the links of a rescheduled task,\\ and flow indexes in \texttt{\_\_parsec\_execute()}'),
 'dtd':   ('fix/dtd-overlap-reader-counts', r'\fpr{28}, \fpr{30}',
           r'DTD: count a reader before the tile\\ can release a writer'),
 'ptg':   ('fix/ptg-compiler-fixes', r'\fpr{17}, \fpr{20}, \fpr{26}',
           r'Three fixes in the PTG compiler:\\ control inputs in the datatype lookup, named ranges declared twice,\\ and the \texttt{device} property of a body'),
 'device':('fix/device-small-fixes', r'\fpr{11}, \fpr{24}',
           r'Two small device fixes: the list of device components,\\ and a bounded AGAIN loop in a DTD GPU test'),
 'build': ('fix/pkgconfig-target-files', r'\fpr{45}',
           r'Resolve CMake target names in \texttt{parsec.pc}'),
}
branch, sup, title = INFO[g]
d = os.path.expanduser(f'~/pr_split/report/{g}')
os.makedirs(d, exist_ok=True)
open(f'{d}/meta.tex', 'w').write(
    f'\\newcommand{{\\PRNUM}}{{{prnum}}}\n\\newcommand{{\\HEADSHA}}{{{head}}}\n\\newcommand{{\\REVDATE}}{{2026-12-16}}\n'
    f'\\newcommand{{\\BRANCH}}{{{branch}}}\n\\newcommand{{\\SUPERSEDES}}{{{sup}}}\n')
open(f'{d}/main.tex', 'w').write(rf'''\input{{../common/preamble.tex}}
\input{{meta.tex}}
\input{{res_macros.tex}}
\title{{{title}\\[0.4em]
\large Technical report for \fpr{{\PRNUM}}}}
\author{{PaRSEC fork QingleiCao/parsec}}
\date{{Revision \REVDATE}}
\begin{{document}}
\maketitle
\input{{../common/header.tex}}
\input{{body.tex}}
\end{{document}}
''')
print(d)
