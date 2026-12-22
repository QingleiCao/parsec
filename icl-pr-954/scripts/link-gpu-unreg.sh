#!/bin/bash
# link-gpu-unreg.sh SHORT...: the two GPU benchmarks in the form they had before ICLDisco/parsec#950 (the
# application does not register its memory with the devices), against the CUDA builds of build-gpu.sh of
# newer commits. The binaries get the label SHORTu.
D=$HOME/py-parsec-deps/perf-cause; G=$D/gpu
source $HOME/py-parsec-deps/pypi-0.1.0/run/env.sh
CU=$(dirname $(dirname $(which nvcc))); INC="-I$CU/include"; LIB="-L$CU/lib64 -Wl,-rpath,$CU/lib64 -lcublas -lcudart"
for C in "$@"; do
  N=cuda-$C; S=$G/src/$N; B=$G/build/$N; I=$G/install/$N; M=$G/src/gemm-cuda-8bd668a17.c
  FL="$(PKG_CONFIG_PATH=$I/lib/pkgconfig:$PKG_CONFIG_PATH pkg-config --cflags --libs parsec | tr ' ' '\n' | grep -v '::' | tr '\n' ' ') -Wl,-rpath,$I/lib"
  mpicc -O2 -w $D/run/gpu_noop.c $INC $FL $LIB -lm -o $G/bin/noop-${N}u > $G/logs/${N}u.noop.log 2>&1 || { echo "${N}u: gpu_noop failed"; grep -m5 "error\|undefined" $G/logs/${N}u.noop.log; }
  mpicc -O2 -w -I$S -I$B $M $S/tests/tests_runtime.c $INC $FL $LIB -lm -o $G/bin/gemm-${N}u > $G/logs/${N}u.gemm.log 2>&1 || { echo "${N}u: gemm failed"; grep -m5 "error\|undefined" $G/logs/${N}u.gemm.log; continue; }
  echo "${N}u: linked"
done
