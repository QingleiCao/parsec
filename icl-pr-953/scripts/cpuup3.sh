#!/bin/bash
# cpuup3.sh: optimized CPU build (build-one.sh: Release, MPI, no GPU) of 1bef44225, the head of ICLDisco/parsec#953 since
# the maintainer's commit, with the empty-task benchmark phase3.c; and the optimized CUDA build with the two GPU benchmarks
P=$HOME/py-parsec-deps/perf-cause
for C in 1bef44225; do
  $P/run/build-one.sh $C $(git -C $HOME/parsec_lei rev-parse $C) | tail -1
  ( source $HOME/py-parsec-deps/pypi-0.1.0/run/env.sh; I=$P/install/$C; export PKG_CONFIG_PATH=$I/lib/pkgconfig:$PKG_CONFIG_PATH
    mpicc -O2 -w $P/run/phase3.c $(pkg-config --cflags --libs $I/lib/pkgconfig/parsec.pc) -Wl,-rpath,$I/lib -lm -o $P/bin/phase3-$C && echo "phase3-$C ok" )
  $P/run/build-gpu.sh cuda $C | tail -3; $P/run/link-gpu-up.sh cuda $C
done
