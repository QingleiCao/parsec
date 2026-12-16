#!/bin/bash
# #45: does a build without accelerators write the same parsec.pc as master? Configure only, same prefix.
S=~/pr_split; d=$S/results/build/pc_nogpu; mkdir -p $d
source ~/issue_triage_2026-12-07/env.sh
for p in master:$HOME/pr_easy_fixes/src-before branch:$S/build/src; do n=${p%%:*}; src=${p#*:}
  b=$S/build/cfg-nogpu-$n; rm -rf $b
  cmake -S $src -B $b -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/parsec-pc-test \
        -DPARSEC_DIST_WITH_MPI=ON -DPARSEC_GPU_WITH_CUDA=OFF -DPARSEC_GPU_WITH_HIP=OFF -DPARSEC_GPU_WITH_LEVEL_ZERO=OFF \
        -DBUILD_TESTING=OFF > $d/cmake_$n.log 2>&1; echo "cmake $n rc=$?" >> $d/rc.txt
  cp $b/parsec/include/parsec.pc $d/parsec_$n.pc
  grep -E "PARSEC_HAVE_CUDA|PARSEC_HAVE_HIP" $b/CMakeCache.txt > $d/have_$n.txt 2>&1
done
cmp $d/parsec_master.pc $d/parsec_branch.pc > $d/cmp.txt 2>&1; echo "cmp rc=$?" >> $d/rc.txt
diff $d/parsec_master.pc $d/parsec_branch.pc >> $d/cmp.txt
echo "PC_NOGPU_DONE $(date -Is)"
