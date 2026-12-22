#!/bin/bash
# buildup.sh NODE LABEL...: debug builds of the upstream-based trees (LABEL-debug with MPI, LABEL-nompi without)
N=$1; shift; D=$HOME/py-parsec-deps/unwritten
for l in "$@"; do case $l in *-nompi) s=${l%-nompi}; MPI=OFF;; *) s=${l%-debug}; MPI=ON;; esac
  srun --immediate=180 -w $N -n1 -c36 --time=25 env J=36 MPI=$MPI $D/build.sh $l $D/src/$s Debug 2>&1 | grep -v "^srun"; done; echo "$N done"
