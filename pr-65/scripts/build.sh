#!/bin/bash
# usage: build.sh <group> <Release|Debug> <rel|dbg>; source ~/pr_split/<group>/src -> ~/pr_split/<group>/build-<sfx>
S=~/pr_split; g=$1; type=$2; sfx=$3; shift 3
source ~/issue_triage_2026-12-07/env.sh
extra=""; [ "$type" = Debug ] && extra="-DPARSEC_DEBUG_PARANOID=ON -DPARSEC_DEBUG_NOISIER=ON"
cmake -S $S/$g/src -B $S/$g/build-$sfx -G Ninja -DCMAKE_BUILD_TYPE=$type \
  -DCMAKE_INSTALL_PREFIX=$S/$g/install-$sfx -DPARSEC_DIST_WITH_MPI=ON -DPARSEC_GPU_WITH_CUDA=ON \
  -DPARSEC_GPU_WITH_HIP=OFF -DBUILD_TESTING=ON $extra > $S/logs/configure-$g-$sfx.txt 2>&1 || { echo "CONFIGURE FAIL $g $sfx"; exit 1; }
ninja -C $S/$g/build-$sfx -j 24 > $S/logs/build-$g-$sfx.txt 2>&1; rc=$?
echo "build $g $sfx rc=$rc $(date -Is)"
