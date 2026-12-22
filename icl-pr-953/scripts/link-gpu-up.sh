#!/bin/bash
# link-gpu-up.sh cuda|hip SHORT...: for PaRSEC since ICLDisco/parsec#950 (gpu_noop registers its memory): the two GPU benchmarks against the builds of build-gpu.sh, without
# the CMake target names (-lCUDA::..., -lhip::...) that PaRSEC's parsec.pc lists as libraries.
K=$1; shift; D=$HOME/py-parsec-deps/perf-cause; G=$D/gpu
source $HOME/py-parsec-deps/pypi-0.1.0/run/env.sh
if [ $K = cuda ]; then CU=$(dirname $(dirname $(which nvcc))); INC="-I$CU/include"; LIB="-L$CU/lib64 -Wl,-rpath,$CU/lib64 -lcublas -lcudart"
else INC="-DUSE_HIP -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include"; LIB="-L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lhipblas -lamdhip64"; fi
for C in "$@"; do
  N=$K-$C; S=$G/src/$N; B=$G/build/$N; I=$G/install/$N; M=$G/src/gemm-$N.c
  FL="$(PKG_CONFIG_PATH=$I/lib/pkgconfig:$PKG_CONFIG_PATH pkg-config --cflags --libs parsec | tr ' ' '\n' | grep -v '::' | tr '\n' ' ') -Wl,-rpath,$I/lib"
  mpicc -O2 -w -DREGISTER_MEMORY $D/run/gpu_noop_reg.c $INC $FL $LIB -lm -o $G/bin/noop-$N > $G/logs/$N.noop.log 2>&1 || { echo "$N: gpu_noop failed"; grep -m5 "error\|undefined" $G/logs/$N.noop.log; }
  mpicc -O2 -w -I$S -I$B $M $S/tests/tests_runtime.c $INC $FL $LIB -lm -o $G/bin/gemm-$N > $G/logs/$N.gemm.log 2>&1 || { echo "$N: gemm failed"; grep -m5 "error\|undefined" $G/logs/$N.gemm.log; continue; }
  echo "$N: linked"
done
