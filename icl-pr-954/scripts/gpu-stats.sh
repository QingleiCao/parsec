#!/bin/bash
D=$HOME/py-parsec-deps/perf-cause; source $D/run/genv.sh; cd /tmp
CORES=$(taskset -cp $$ | sed 's/.*: //')
for C in "$@"; do for t in 0 5; do
  echo "=== $C, $((t+1)) passes"
  PARSEC_MCA_device_show_statistics=1 taskset -c $CORES timeout 200 $D/gpu/bin/${BIN:-gemm}-cuda-$C -M 8192 -N 8192 -K 8192 -m 1024 -n 1024 -k 1024 -t $t 2>&1 | grep -vE "DTD_GEMM|^$" | cut -c1-190
done; done
