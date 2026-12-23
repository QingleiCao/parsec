#!/bin/bash
# build.sh LABEL SRC TYPE: PaRSEC with its tests, CUDA and MPI
L=$1; S=$2; T=$3; D=$HOME/py-parsec-deps/unwritten; B=$D/build/$L
source $HOME/py-parsec-deps/pypi-0.1.0/run/env.sh
for x in $(compgen -e | grep -E '^(SLURM|PMIX|PMI)_'); do unset $x; done
X=; [ $T = Debug ] && X="-DPARSEC_DEBUG_PARANOID=ON"
[ -e $B/build.ninja ] || cmake -S $S -B $B -G Ninja -DCMAKE_BUILD_TYPE=$T -DBUILD_SHARED_LIBS=ON -DBUILD_TESTING=ON -DSUPPORT_FORTRAN=OFF \
  -DPARSEC_DIST_WITH_MPI=${MPI:-ON} -DPARSEC_GPU_WITH_LEVEL_ZERO=OFF -DPARSEC_GPU_WITH_CUDA=ON -DPARSEC_GPU_WITH_HIP=OFF $X > $D/logs/$L.configure.log 2>&1 || { echo "$L configure failed"; tail -20 $D/logs/$L.configure.log; exit 1; }
cmake --build $B --parallel ${J:-18} > $D/logs/$L.build.log 2>&1 && echo "$L built" || { echo "$L build failed"; grep -n "error" $D/logs/$L.build.log | head; tail -5 $D/logs/$L.build.log; exit 1; }
