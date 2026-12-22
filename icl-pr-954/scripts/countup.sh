#!/bin/bash
# countup.sh cpu|gpu REPEATS LABEL...: failed checks of the tests of the two split PRs, by kind, as CSV lines
#   test,build,device,ranks_or_mode,run,exit,wrong_values,versions,loads
# tests: version = dtd_test_tile_version (PR "ordering"), remote = dtd_test_tile_remote_writer and
#        ptg = gpu_writeback_version (PR "write-back"). A build runs the tests it has.
D=$HOME/py-parsec-deps/unwritten; K=$1; N=$2; shift 2
source $HOME/py-parsec-deps/pypi-0.1.0/run/env.sh
for x in $(compgen -e | grep -E '^(SLURM|PMIX|PMI)_'); do unset $x; done
export PARSEC_MCA_device_cuda_memory_use=20
O=/tmp/countup.$$.out
for i in $(seq 1 $N); do for L in "$@"; do
  M=$(sed -n 's/^MPIEXEC_EXECUTABLE:[^=]*=//p' $D/build/$L/CMakeCache.txt)
  A="--mca device_cuda_enabled 0"; [ $K = gpu ] && A="--gpu --mca device_cuda_enabled 1 --mca device cuda"
  for T in version remote; do
    B=$D/build/$L/tests/dsl/dtd/dtd_test_tile_$T; [ $T = remote ] && B=${B}_writer
    if [ -n "$M" ] && [ -x $B ]; then for n in 1 2 3 2q 3q; do   # 2q, 3q: the copy queued for the communication thread
      Q=; case $n in *q) Q="--mca runtime_comm_thread_multiple 0";; esac
      timeout 180 $M --oversubscribe -n ${n%q} $B $A $Q > $O 2>&1; rc=$?
      echo "$T,$L,$K,$n,$i,$rc,$(grep -c 'a task finds' $O),$(grep -c 'version [0-9]*, expected' $O),$(grep -c 'tile loaded' $O)"
    done; fi
    if [ -z "$M" ] && [ -x $B ]; then
      timeout 180 $B $A > $O 2>&1; rc=$?
      echo "$T,$L,$K,1,$i,$rc,$(grep -c 'a task finds' $O),$(grep -c 'version [0-9]*, expected' $O),$(grep -c 'tile loaded' $O)"
    fi
  done
  P=$D/build/$L/tests/runtime/cuda/gpu_writeback_version
  if [ $K = gpu ] && [ -x $P ]; then for a in default queued; do
    Q=; [ $a = queued ] && Q="--mca runtime_comm_thread_multiple 0"
    [ $a = queued ] && [ -z "$M" ] && continue                  # no communication engine to queue for without MPI
    timeout 120 $P $Q > $O 2>&1; rc=$?
    echo "ptg,$L,$K,$a,$i,$rc,$(grep -c 'finds 0x' $O),0,$(grep -c 'the device loaded' $O)"
  done; fi
done; done; rm -f $O
