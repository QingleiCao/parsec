# Technical report for ICLDisco/parsec#953

A tile the runtime writes a value back to is a new version of it: the copy that `parsec_remote_dep_memcpy()` makes into a tile now counts as a write, for PTG and for the flush of DTD. Since the maintainer's commit the PR also adds the public `parsec_data_mark_modified()`, with which an application declares a write it made outside a task. For item 2 of ICLDisco/parsec#952. Item 1 is ICLDisco/parsec#954; the two replace QingleiCao/parsec#72.

- **Report:** [`parsec-icl-pr953-technical-report.pdf`](parsec-icl-pr953-technical-report.pdf), revision 2, 2026-12-22. The numbers of the report are also in a CSV embedded in the PDF (`pdfdetach -saveall`). Revision 1 (head `e193e40cc`) is in the history of this branch.
- **Evaluated:** branch `fix/writeback-tile-version`, head `1bef44225` (the author's commit `e193e40cc` and one commit of the maintainer). **Baseline:** upstream `master` `e4db313f1`.

## Contents

- `report/`: LaTeX sources, and `make_953.py`, which writes the tables, the macros of the text and the embedded `icl-pr953-data.csv` from `results/`. Build from `report/` with `python3 make_953.py && tectonic -X compile main.tex`. Shared preamble in `common/`.
- `scripts/`: builds, tests and benchmarks, and `collect953r2.sh`, which gathered `results/`. They expect the directory layout of the study (`~/py-parsec-deps`).
- `results/`: raw data and logs.
  - Test builds (debug, paranoid, CUDA): `up3-debug` this PR at its head; `up3-nompi` the same without MPI; `up32-debug` the head and ICLDisco/parsec#954; `up3stub-debug` the head with `parsec_data_mark_modified()` made to do nothing (a check of the tests, not part of the PR). From revision 1: `up2base-debug`, `up2base-nompi` upstream master with the tests of `e193e40cc`; `up1x-debug` the library change of ICLDisco/parsec#954 with the tests of both PRs at that time; `up1base-debug` master with the test of ICLDisco/parsec#954.
  - `count.csv`: failed checks by kind of every run of the PTG and DTD tests (`2q`, `3q`, `queued`: with `--mca runtime_comm_thread_multiple 0`; `version`: the test of ICLDisco/parsec#954). `stub.csv`: the tests of the new function with the function disabled. `which.txt`: the routine that makes the copy in each mode of the PTG test, from a debugger; `which-benchmarks.txt`: calls of the new functions by the two GPU benchmarks (none). `*.ctest.txt`: the suites (`cpu8`, `cpu9`: CPU; `gpu8`, `gpu9`: one GPU). `late-successor.csv`: 30 runs per variant and build of the test that fails now and then.
  - Timing builds (optimized): `e4db313f1` master, `1bef44225` this PR, `97efbd4db` the PR before the maintainer's commit (control of the GPU timings), `4faba33c0` ICLDisco/parsec#954 (control of the CPU timings).
  - `gpu-up3-*.csv`: GEMM rates and empty GPU tasks, 23 interleaved runs in three files. `stats.txt`: bytes sent to the GPU. `compare-up3-b04.csv`, `compare-up3b-b04.csv`: empty DTD tasks on one core, two series.
