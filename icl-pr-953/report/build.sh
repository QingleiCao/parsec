#!/bin/bash
# Build revision 3 of the report of ICLDisco/parsec PR 953: the tables from the data files, then the PDF.
# Usage: ./build.sh   (PY: a python3; P: the folder with tectonic, pdfinfo and pdfdetach)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python3}; P=${P:-$HOME/.local/share/paper-tools/env/bin}
$PY -I -B make_rev3.py > make_rev3.log
timeout 900 $P/tectonic -X compile main.tex > tectonic.log 2>&1 || { tail -25 tectonic.log; exit 1; }
grep -E 'Overfull|Underfull .hbox .badness 10000|LaTeX Warning: (Reference|Citation|Label)|undefined' tectonic.log | sort | uniq -c || true
$P/pdfinfo main.pdf | grep -E 'Pages|Page size|File size'
$P/pdfdetach -list main.pdf
