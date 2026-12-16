# Technical report for QingleiCao/parsec#69

parsec.pc: give linkers files, not CMake target names (supersedes #45; split from #63).

- **Report:** [`parsec-pr69-technical-report.pdf`](parsec-pr69-technical-report.pdf), revision 2026-12-16.
- **Evaluated:** branch `fix/pkgconfig-target-files`, head `38ade2b71`. **Baseline:** upstream master `5bc39764e`.

## Contents

- `report/`: LaTeX sources (`main.tex`, `body.tex`, `meta.tex`, generated `res_*.tex`), `make_results.py <group>` (tables and macros from the logs), `make_main.py`. Shared parts are in `common/`. Build with `tectonic -X compile main.tex` from `report/`.
- `scripts/`: `build.sh` and `build_all.sh` (Release and Debug builds), `run_all.sh` (all experiments of the split, serialised), and the helpers named in the report.
- `results/new-<build>/`: the new ctest entries, 5 runs per build (`rel` = Release, `dbg` = Debug).
- `results/ctest-full-<build>.log`: the full suite, serial.
- `results/pkgconfig/`: `pkg-config --libs parsec` of master and this PR, link and run logs, exit codes in `rc.txt`.
- `results/pc_nogpu/`: `parsec.pc` of master and this PR configured without accelerators, and their comparison.
- `results/heads.txt`: the heads of the five branches that were evaluated.

The "before" results (master with the test files of #63) are reused from [`pr-63/results/`](../pr-63/results/); the report explains why they remain valid.
