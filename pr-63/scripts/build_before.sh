#!/bin/bash
# "before" = master 5bc39764e + only the bundle's test files; -k 0 because some new tests do not compile on master
W=~/pr_easy_fixes; type=$1; sfx=$2; shift 2
cmake -S $W/src-before -B $W/build-$sfx -G Ninja -DCMAKE_BUILD_TYPE=$type \
  -DCMAKE_INSTALL_PREFIX=$W/install-$sfx -DPARSEC_DIST_WITH_MPI=ON -DPARSEC_GPU_WITH_CUDA=ON \
  -DPARSEC_GPU_WITH_HIP=OFF -DBUILD_TESTING=ON "$@" > $W/log-configure-$sfx.txt 2>&1 || { echo "CONFIGURE FAIL $sfx"; exit 1; }
ninja -C $W/build-$sfx -k 0 -j 16 > $W/log-build-$sfx.txt 2>&1; echo "build rc=$? $sfx"
grep -E "^FAILED:" $W/log-build-$sfx.txt
