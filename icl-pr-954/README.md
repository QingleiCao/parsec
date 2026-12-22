# Technical report for ICLDisco/parsec#954

DTD: the tasks that only order the others (the placeholder, the flush, the fences of `ATOMIC_WRITE`) make no new version of a tile. For item 1 of ICLDisco/parsec#952. Item 2 is ICLDisco/parsec#953; the two replace QingleiCao/parsec#72.

- **Report:** [`parsec-icl-pr954-technical-report.pdf`](parsec-icl-pr954-technical-report.pdf), revision 1, 2026-12-22. The numbers of the report are also in a CSV embedded in the PDF (`pdfdetach -saveall`).
- **Evaluated:** branch `fix/dtd-ordering-only-version`, head `4faba33c0`. **Baseline:** upstream `master` `e4db313f1`.

## Contents

- `report/`: LaTeX sources, and `make_954.py`, which writes the tables, the macros of the text and the embedded `icl-pr954-data.csv` from `results/`. Build from `report/` with `python3 make_954.py && tectonic -X compile main.tex`. Shared preamble in `common/`.
- `figures/`: `fig_speed.py` (Figure 1, reads `results/`), with the style and helpers it uses.
- `scripts/`: builds, tests and benchmarks, and `collect.sh`, which gathered `results/`. They expect the directory layout of the study (`~/py-parsec-deps`).
- `results/`: raw data and logs.
  - Test builds (debug, paranoid, MPI, CUDA): `up1-debug` this PR; `up1base-debug` upstream master with the test of the PR; `up12-debug` this PR and ICLDisco/parsec#953; `up1x-debug` the library change of this PR with the tests of both.
  - `count.csv`: failed checks by kind of every run of the new test (`2q`, `3q`: with `--mca runtime_comm_thread_multiple 0`). `*.ctest.txt`: the suites (`cpu8`: CPU; `gpu8`: one GPU). `late-successor.csv`: 30 runs per variant of the test that fails now and then.
  - Timing builds (optimized): `e4db313f1` master, `4faba33c0` this PR, `97efbd4db` ICLDisco/parsec#953, `8bd668a17` the commit before ICLDisco/parsec#931; a `u` after the label: the GEMM test without the registration of its memory.
  - `gpu-up-*.csv`: GEMM rates and empty GPU tasks, interleaved runs. `stats.txt`: bytes sent to the GPU. `compare-upq-b04.csv`, `compare-up-b04.csv`: empty DTD tasks on one core, with the node idle and shared; `compare-up-b05.csv`: the same on an overloaded node, not used in the report.
