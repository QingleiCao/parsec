# Technical report for QingleiCao/parsec#72

DTD: the version of a tile follows the tasks that write it. Fixes ICLDisco/parsec#952.

- **Report:** [`parsec-pr72-technical-report.pdf`](parsec-pr72-technical-report.pdf), revision 1, 2026-12-22.
- **Evaluated:** branch `fix/dtd-unwritten-tile-version`, code `fb2b426b4` (the head `29b4ccff2` changes only a comment). **Baseline:** `master` `e444c7805`.

## Contents

- `report/`: LaTeX sources, and `make_gpu.py` and `make_cpu.py`, which write the tables of the appendix from `results/`. Build with `tectonic -X compile main.tex` from `report/`. Shared preamble in `common/`.
- `figures/`: `fig_speed.py` (Figure 1, reads `results/`), with the style and helpers it uses.
- `scripts/`: builds, tests and benchmarks. They expect the directory layout of the study (`~/py-parsec-deps`).
- `results/`: raw data and logs. `*.ctest.txt`: test suites (`base`: master, `fix`: this PR; `cpu`, `gpu`: one GPU, `gpu2` to `gpu4`: two GPUs). `full.gpu.txt`: the new test on a GPU, three rounds (`naive`: second commit only, `first`: first commit only, `icl`, `iclfix`: upstream master without and with this PR). `gpu-fixpr.csv`: GEMM rates and empty tasks. `stats.txt`, `check.txt`: bytes sent, result check. `compare-*.csv`: CPU timings.
