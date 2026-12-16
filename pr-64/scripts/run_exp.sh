#!/bin/bash
# Experiments for the closest-copy flow-index fix. Run under flock so nothing overlaps.
W=~/pr_closest_copy; R=$W/results
source ~/issue_triage_2026-12-07/env.sh
echo "start $(date -Is)"
# 1. the new test, 20 direct runs per build (both modes in each run)
for b in brel rel bdbg dbg; do
  mkdir -p $R/new-$b
  for r in $(seq 1 20); do
    timeout 120 $W/build-$b/tests/runtime/cuda/closest_copy_flow -v > $R/new-$b/run$r.log 2>&1; echo "run$r rc=$?" >> $R/new-$b/rc.txt
  done
done
# 2. the new test through ctest, once per build
for b in brel rel bdbg dbg; do (cd $W/build-$b && ctest -R closest_copy_flow --timeout 120 > $R/ctest-new-$b.log 2>&1); done
# 3. the full suite, serial, on the four builds
for b in rel dbg brel bdbg; do echo "ctest $b $(date -Is)"; (cd $W/build-$b && ctest --timeout 300 -j1 > $R/ctest-full-$b.log 2>&1); done
echo "end $(date -Is)"
