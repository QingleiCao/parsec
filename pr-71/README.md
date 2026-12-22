# Technical report for ICLDisco/parsec#951

First opened in the fork as QingleiCao/parsec#71, which gives this folder its name.

Refuse a stale pre-generated parser, and regenerate it.

- **Report:** [`parsec-pr71-technical-report.pdf`](parsec-pr71-technical-report.pdf), revision 2, 2026-12-22.
- **Evaluated:** branch `fix/pregen-parser-stale`, head `ec7957893`. **Baseline:** ICLDisco/parsec master `e444c7805`.

## Contents

- `report/`: LaTeX sources (`main.tex`, `body.tex`); shared preamble in `common/`. Build with `tectonic -X compile main.tex` from `report/`.
- `scripts/build-test.sh`: builds a PaRSEC tree (extra CMake arguments, e.g. `-DCMAKE_DISABLE_FIND_PACKAGE_BISON=TRUE` to hide bison), py-parsec against it, and runs py-parsec's redistribution tests on 2 ranks three times. `scripts/bisect-macos.yml`: the macOS workflow (branch `bisect-macos-mpi` of QingleiCao/py-parsec) used for the macOS runs.
- `results/`: configure and build logs of each Linux test (D: master without bison; A3: the check with the old archive and no git metadata; C, C2: this PR without and with bison; regen: the regeneration), `linux-tests.txt`, `macos-run.txt`, `archive-diff.txt` (changed lines per regenerated file, and the recorded hashes).
