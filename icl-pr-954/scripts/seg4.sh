#!/bin/bash
# seg4.sh N LABEL...: how often runtime/cuda/dtd_gpu_late_successor aborts or segfaults on one GPU (variants gpu, small
# and nopeer as in Testings.cmake, N runs each), and what the aborts say
source $HOME/py-parsec-deps/pypi-0.1.0/run/env.sh
for x in $(compgen -e | grep -E '^(SLURM|PMIX|PMI)_'); do unset $x; done
export PARSEC_MCA_runtime_warn_slow_binding=0
D=$HOME/py-parsec-deps/unwritten; N=$1; shift; O=/tmp/seg4.$$.out
V=("gpu|--mca device_cuda_enabled 2 --mca device_cuda_memory_use 10" "small|--mca device_cuda_enabled 2 --mca device_cuda_memory_number_of_blocks 4" "nopeer|--mca device_cuda_enabled 2 --mca device_cuda_memory_use 10 --mca device_cuda_nvlink_mask 0")
for l in "$@"; do for v in "${V[@]}"; do name=${v%%|*}; args=${v#*|}; ab=0; sg=0; ot=0
  for i in $(seq 1 $N); do cd $D/build/$l/tests; timeout 120 runtime/cuda/dtd_gpu_late_successor $args > $O 2>&1; rc=$?
    if [ $rc = 134 ]; then ab=$((ab+1)); echo "   $l $name run $i abort: $(grep -a -i 'assert\|abort\|fatal' $O | head -1 | sed 's/.*parsec\///' | cut -c1-150)"
    elif [ $rc = 139 ]; then sg=$((sg+1)); elif [ $rc != 0 ]; then ot=$((ot+1)); echo "   $l $name run $i exit $rc"; fi; done
  echo "$l,$name,$N,$ab,$sg,$ot"; done; done 2>/dev/null
rm -f $O; echo done
