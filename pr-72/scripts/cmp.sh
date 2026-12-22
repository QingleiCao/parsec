#!/bin/bash
D=$HOME/py-parsec-deps/perf-cause; source $HOME/py-parsec-deps/pypi-0.1.0/run/env.sh; C=fb2b426b4; I=$D/install/$C
export PKG_CONFIG_PATH=$I/lib/pkgconfig:$PKG_CONFIG_PATH
mpicc -O2 -w $D/run/phase3.c $(pkg-config --cflags --libs $I/lib/pkgconfig/parsec.pc) -Wl,-rpath,$I/lib -lm -o $D/bin/phase3-$C && $D/run/compare.sh final 12 e444c7805 $C
