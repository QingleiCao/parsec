#!/bin/bash
D=$HOME/py-parsec-deps/perf-cause; cd $D; run/build-one.sh add8b3e61 $(git -C $HOME/parsec_lei rev-parse add8b3e61)
source $HOME/py-parsec-deps/pypi-0.1.0/run/env.sh; I=$D/install/add8b3e61; export PKG_CONFIG_PATH=$I/lib/pkgconfig:$PKG_CONFIG_PATH
mpicc -O2 -w $D/run/phase3.c $(pkg-config --cflags --libs $I/lib/pkgconfig/parsec.pc) -Wl,-rpath,$I/lib -lm -o $D/bin/phase3-add8b3e61
