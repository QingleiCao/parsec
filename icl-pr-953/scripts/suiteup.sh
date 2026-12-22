#!/bin/bash
# suiteup.sh TAG LABEL...: the CPU suite of each build, one after the other
D=$HOME/py-parsec-deps/unwritten; T=$1; shift
for l in "$@"; do $D/suite.sh $l $T -E "gpu|cuda|hip" -j1 > /dev/null 2>&1; echo "$l: $(grep 'tests passed' $D/logs/$l.$T.ctest.txt) $(grep 'Total Test time' $D/logs/$l.$T.ctest.txt)"; done; echo done
