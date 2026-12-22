# Technical report for ICLDisco/parsec#953

A tile the runtime writes a value back to is a new version of it: the copy that `parsec_remote_dep_memcpy()` makes into a tile now counts as a write, for PTG and for the flush of DTD. For item 2 of ICLDisco/parsec#952. Item 1 is ICLDisco/parsec#954; the two replace QingleiCao/parsec#72.

- **Report:** [`parsec-icl-pr953-technical-report.pdf`](parsec-icl-pr953-technical-report.pdf), revision 1, 2026-12-22. The numbers of the report are also in a CSV embedded in the PDF (`pdfdetach -saveall`).
- **Evaluated:** branch `fix/writeback-tile-version`, head `e193e40cc` (the suites and the timings on `97efbd4db`, which differs by one space in a test). **Baseline:** upstream `master` `e4db313f1`.

## Contents

- `report/`: LaTeX sources, and `make_953.py`, which writes the tables, the macros of the text and the embedded `icl-pr953-data.csv` from `results/`. Build from `report/` with `python3 make_953.py && tectonic -X compile main.tex`. Shared preamble in `common/`.
- `scripts/`: builds, tests and benchmarks, and `collect.sh`, which gathered `results/`. They expect the directory layout of the study (`~/py-parsec-deps`).
- `results/`: raw data and logs.
  - Test builds (debug, paranoid, CUDA): `up2-debug` this PR; `up2base-debug` upstream master with the tests of the PR; `up2-nompi`, `up2base-nompi` the same without MPI; `up12-debug` this PR and ICLDisco/parsec#954; `up1x-debug` the library change of ICLDisco/parsec#954 with the tests of both.
  - `count.csv`: failed checks by kind of every run of the two new tests (`2q`, `3q`, `queued`: with `--mca runtime_comm_thread_multiple 0`); `count-before-amend.csv`: the runs of the DTD test before one space changed in it. `which.txt`: the routine that makes the copy in each mode of the PTG test, from a debugger. `*.ctest.txt`: the suites (`cpu8`: CPU; `gpu8`: one GPU). `late-successor.csv`: 30 runs per variant of the test that fails now and then.
  - Timing builds (optimized): `e4db313f1` master, `97efbd4db` this PR, `4faba33c0` ICLDisco/parsec#954.
  - `gpu-up-*.csv`: GEMM rates and empty GPU tasks, interleaved runs. `stats.txt`: bytes sent to the GPU. `compare-upq-b04.csv`, `compare-up-b04.csv`: empty DTD tasks on one core, with the node idle and shared; `compare-up-b05.csv`: the same on an overloaded node, not used in the report.
