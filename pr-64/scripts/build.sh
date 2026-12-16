#!/bin/bash
# usage: build.sh <src dir name> <Release|Debug> <suffix> [extra cmake args]
W=~/pr_closest_copy; src=$1; type=$2; sfx=$3; shift 3
source ~/issue_triage_2026-12-07/env.sh
cmake -S $W/$src -B $W/build-$sfx -G Ninja -DCMAKE_BUILD_TYPE=$type \
  -DPARSEC_DIST_WITH_MPI=ON -DPARSEC_GPU_WITH_CUDA=ON \
  -DPARSEC_GPU_WITH_HIP=OFF -DBUILD_TESTING=ON "$@" > $W/log-configure-$sfx.txt 2>&1 || { echo "CONFIGURE FAIL $sfx"; exit 1; }
ninja -C $W/build-$sfx -j 18 > $W/log-build-$sfx.txt 2>&1; echo "build rc=$? $sfx"
