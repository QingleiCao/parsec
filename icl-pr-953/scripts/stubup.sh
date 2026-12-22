#!/bin/bash
# stubup.sh LABEL: can the tests that the maintainer's commit added fail? LABEL is a build of the head 1bef44225 of
# ICLDisco/parsec#953 in which parsec_data_mark_modified() does nothing (one line of data.c removed; not part of the PR).
# Runs api/data_mark_modified, and gpu_writeback_version on one GPU, 3 times each.
source $HOME/py-parsec-deps/pypi-0.1.0/run/env.sh
for x in $(compgen -e | grep -E '^(SLURM|PMIX|PMI)_'); do unset $x; done
export PARSEC_MCA_device_cuda_memory_use=20
D=$HOME/py-parsec-deps/unwritten; O=/tmp/stubup.$$.out
for L in "$@"; do for i in 1 2 3; do
  timeout 60 $D/build/$L/tests/api/data_mark_modified > $O 2>&1; rc=$?
  echo "api,$L,cpu,1,$i,$rc,$(grep -c '^FAILED' $O),$(grep '^FAILED' $O | sort | uniq -c | sed 's/^ *//; s/,/;/g' | tr '\n' '|')"
  for a in default queued; do Q=; [ $a = queued ] && Q="--mca runtime_comm_thread_multiple 0"
    timeout 120 $D/build/$L/tests/runtime/cuda/gpu_writeback_version $Q > $O 2>&1; rc=$?
    echo "ptg,$L,gpu,$a,$i,$rc,$(grep -c 'finds 0x' $O),0,$(grep -c 'the device loaded' $O),$(grep 'the device loaded' $O | sed 's/,/;/g' | tr '\n' '|' | cut -c1-200)"
  done; done; done; rm -f $O
