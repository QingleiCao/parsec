# Technical report for QingleiCao/parsec#66

dtd: count a reader before its tile can release a writer (supersedes #28, #30; split from #63).

- **Report:** [`parsec-pr66-technical-report.pdf`](parsec-pr66-technical-report.pdf), revision 2026-12-16.
- **Evaluated:** branch `fix/dtd-overlap-reader-counts`, head `7d602bb16`. **Baseline:** upstream master `5bc39764e`.

## Contents

- `report/`: LaTeX sources (`main.tex`, `body.tex`, `meta.tex`, generated `res_*.tex`), `make_results.py <group>` (tables and macros from the logs), `make_main.py`. Shared parts are in `common/`. Build with `tectonic -X compile main.tex` from `report/`.
- `scripts/`: `build.sh` and `build_all.sh` (Release and Debug builds), `run_all.sh` (all experiments of the split, serialised), and the helpers named in the report.
- `results/new-<build>/`: the new ctest entries, 5 runs per build (`rel` = Release, `dbg` = Debug).
- `results/ctest-full-<build>.log`: the full suite, serial.
- `results/wrr-<build>/`, `results/wlr-<build>/`: direct runs of `war_remote_reader` and `war_last_reader`, exit codes in `rc.txt`.
- `results/recv_inplace/`: 20 alternating reruns of `recv_inplace:mp:3:mode2:fetch:even` on master and the five Debug branches.
- `results/heads.txt`: the heads of the five branches that were evaluated.

The "before" results (master with the test files of #63) are reused from [`pr-63/results/`](../pr-63/results/); the report explains why they remain valid.
