# Technical report for QingleiCao/parsec#64

- **Report:** [parsec-pr64-technical-report.pdf](parsec-pr64-technical-report.pdf), revision 2026-12-16 (revision 2: cross-references to the closed #63 now point to #65; code, tests and results unchanged)
- **Evaluated head:** `d03f4d822` (branch `fix/closest-copy-flow-index`); **baseline:** `5bc39764e` (ICLDisco/parsec master)
- `report/`: LaTeX sources (built with Tectonic) and `make_results.py`, which writes the tables from `results/`
- `scripts/`: `build.sh`, `run_exp.sh` (new test ×20 per build, ctest of the new test, full ctest), `run_stats.sh` (device statistics)
- `results/`: raw logs: `new-<build>/`, `ctest-new-<build>.log`, `ctest-full-<build>.log`, `stats/`, `followup/` (reruns of `recv_inplace`), and the parsed JSON summaries

Builds: `brel`/`bdbg` = master plus the test files only; `rel`/`dbg` = this branch. Debug builds use `PARSEC_DEBUG_PARANOID` and `PARSEC_DEBUG_NOISIER`.
