#!/bin/bash
# cpuup.sh: optimized CPU builds (build-one.sh: Release, MPI, no GPU) of upstream master e4db313f1, the ordering-only
# branch 4faba33c0 and the write-back branch 97efbd4db, with the empty-task benchmark phase3.c
P=$HOME/py-parsec-deps/perf-cause
for C in e4db313f1 4faba33c0 97efbd4db; do
  $P/run/build-one.sh $C $(git -C $HOME/parsec_lei rev-parse $C) | tail -1
  ( source $HOME/py-parsec-deps/pypi-0.1.0/run/env.sh; I=$P/install/$C; export PKG_CONFIG_PATH=$I/lib/pkgconfig:$PKG_CONFIG_PATH
    mpicc -O2 -w $P/run/phase3.c $(pkg-config --cflags --libs $I/lib/pkgconfig/parsec.pc) -Wl,-rpath,$I/lib -lm -o $P/bin/phase3-$C && echo "phase3-$C ok" )
done
