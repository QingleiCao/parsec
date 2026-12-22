#!/bin/bash
# build-one.sh SHORT FULL: PaRSEC at a commit (git archive), same options as perf/run/build-parsec.sh
# (Release, shared, MPI, no GPU), plus the counter benchmark phase.c. Never overwrites a build.
C=$1; F=$2; D=$HOME/py-parsec-deps/perf-cause; S=$D/src/$C; B=$D/build/$C; I=$D/install/$C
[ -x $D/bin/phase-$C ] && { echo "$C: already built"; exit 0; }
if [ -e "$S" ] || [ -e "$B" ]; then echo "$C: partial build present"; exit 1; fi
source $HOME/py-parsec-deps/pypi-0.1.0/run/env.sh
for x in $(compgen -e | grep -E '^(SLURM|PMIX|PMI)_'); do unset $x; done
mkdir -p $S && git -C $HOME/parsec_lei archive $F | tar x -C $S || { echo "$C: archive failed"; exit 1; }
DATE=$(git -C $HOME/parsec_lei log -1 --format=%cI $F)
cmake -S "$S" -B "$B" -G Ninja -DCMAKE_INSTALL_PREFIX="$I" -DCMAKE_INSTALL_LIBDIR=lib \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DBUILD_TESTING=OFF -DSUPPORT_FORTRAN=OFF \
  -DPARSEC_WITH_DEVEL_HEADERS=ON -DPARSEC_DIST_WITH_MPI=ON -DPARSEC_GPU_WITH_CUDA=OFF \
  -DPARSEC_GPU_WITH_HIP=OFF -DPARSEC_GPU_WITH_LEVEL_ZERO=OFF $EXTRA \
  -DGIT_COMMIT_HASH=$C -DGIT_COMMIT_DATE=$DATE -DGIT_COMMIT_DIRTY=no > $D/logs/$C.configure.log 2>&1 \
  || { echo "$C: configure failed"; tail -3 $D/logs/$C.configure.log; exit 1; }
cmake --build "$B" --parallel 10 > $D/logs/$C.build.log 2>&1 || { echo "$C: build failed"; grep -m3 -i error $D/logs/$C.build.log; exit 1; }
cmake --install "$B" > $D/logs/$C.install.log 2>&1 || { echo "$C: install failed"; exit 1; }
export PKG_CONFIG_PATH=$I/lib/pkgconfig:$PKG_CONFIG_PATH
mpicc -O2 -w $D/run/phase.c $(pkg-config --cflags --libs parsec) -Wl,-rpath,$I/lib -lm -o $D/bin/phase-$C > $D/logs/$C.phase.log 2>&1 \
  || { echo "$C: phase.c failed"; tail -3 $D/logs/$C.phase.log; exit 1; }
echo "$C: ok"
