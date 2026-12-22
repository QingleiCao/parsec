#!/bin/bash
# t.sh LABEL cpu|gpu: the new test on 1 and 2 ranks
source $HOME/py-parsec-deps/pypi-0.1.0/run/env.sh
for x in $(compgen -e | grep -E '^(SLURM|PMIX|PMI)_'); do unset $x; done
export PARSEC_MCA_device_cuda_memory_use=20
B=$HOME/py-parsec-deps/unwritten/build/$1/tests/dsl/dtd/dtd_test_tile_version
M=$(sed -n 's/^MPIEXEC_EXECUTABLE:[^=]*=//p' $HOME/py-parsec-deps/unwritten/build/$1/CMakeCache.txt)
A="--mca device_cuda_enabled 0"; [ $2 = gpu ] && A="--gpu --mca device_cuda_enabled 1 --mca device cuda"
for n in 1 2; do echo "== $1 $2, $n rank(s)"; timeout 120 $M --oversubscribe -n $n $B $A 2>&1 | grep -v "^W@\|hwloc" | tail -200; echo "exit ${PIPESTATUS[0]}"; done
