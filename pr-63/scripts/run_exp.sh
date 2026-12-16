#!/bin/bash
# Experiments for the bundle PR. rel/dbg = bundle; brel/bdbg = master 5bc39764e + bundle's tests only.
W=~/pr_easy_fixes; source ~/issue_triage_2026-12-07/env.sh
MPIEXEC="mpiexec --bind-to none --oversubscribe"
# 1. new/changed ctests x5 on the other three builds
$W/run_new.sh dbg 5 300; $W/run_new.sh brel 3 60; $W/run_new.sh bdbg 3 60
# 2. war_remote_reader with the CI launcher, 10 runs per cell
for b in rel brel dbg bdbg; do
  d=$W/results/wrr-$b; mkdir -p $d; cd $W/build-$b/tests
  for k in $(seq 1 10); do
    timeout 120 $MPIEXEC -n 2 dsl/dtd/dtd_test_war_remote_reader > $d/np2_$k.log 2>&1; echo "np2 $k rc=$?" >> $d/rc.txt
    timeout 120 $MPIEXEC -n 4 dsl/dtd/dtd_test_war_remote_reader > $d/np4_$k.log 2>&1; echo "np4 $k rc=$?" >> $d/rc.txt
    timeout 120 $MPIEXEC -n 2 dsl/dtd/dtd_test_war_remote_reader 0 256 16384 8 1 gpu > $d/np2gpu_$k.log 2>&1; echo "np2gpu $k rc=$?" >> $d/rc.txt
  done
done
# 3. war_last_reader x20 (single process, CPU)
for b in rel brel dbg bdbg; do
  d=$W/results/wlr-$b; mkdir -p $d
  for k in $(seq 1 20); do timeout 120 $W/build-$b/tests/dsl/dtd/dtd_test_war_last_reader 4 > $d/$k.log 2>&1; echo "$k rc=$?" >> $d/rc.txt; done
done
$W/run_exp2.sh
echo EXP_DONE
