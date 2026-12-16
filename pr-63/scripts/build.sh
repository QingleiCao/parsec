#!/bin/bash
# usage: build.sh <Release|Debug> <suffix> [extra cmake args]; source: ~/pr_easy_fixes/src
set -e
W=~/pr_easy_fixes; type=$1; sfx=$2; shift 2
cmake -S $W/src -B $W/build-$sfx -G Ninja -DCMAKE_BUILD_TYPE=$type \
  -DCMAKE_INSTALL_PREFIX=$W/install-$sfx -DPARSEC_DIST_WITH_MPI=ON -DPARSEC_GPU_WITH_CUDA=ON \
  -DPARSEC_GPU_WITH_HIP=OFF -DBUILD_TESTING=ON "$@" > $W/log-configure-$sfx.txt 2>&1
ninja -C $W/build-$sfx -j 24 > $W/log-build-$sfx.txt 2>&1
ninja -C $W/build-$sfx install > $W/log-install-$sfx.txt 2>&1
echo "DONE $sfx"
