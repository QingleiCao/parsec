#!/bin/bash
# dsl/dtd/recv_inplace:mp:3:mode2:fetch:even failed once in the full suite of three Debug branches.
# 20 runs per Debug build, master and the five branches alternating, output kept.
S=~/pr_split; d=$S/results/common/recv_inplace; mkdir -p $d; : > $d/rc.txt
source ~/issue_triage_2026-12-07/env.sh
for k in $(seq 1 20); do
  for p in master:$HOME/pr_easy_fixes/build-bdbg sched:$S/sched/build-dbg dtd:$S/dtd/build-dbg ptg:$S/ptg/build-dbg device:$S/device/build-dbg build:$S/build/build-dbg; do
    n=${p%%:*}; b=${p#*:}
    (cd $b && ctest -R '^dsl/dtd/recv_inplace:mp:3:mode2:fetch:even$' --timeout 120 --output-on-failure > $d/${n}_$k.log 2>&1); echo "$n $k rc=$?" >> $d/rc.txt
  done
done
echo "RECV_DONE $(date -Is)"
