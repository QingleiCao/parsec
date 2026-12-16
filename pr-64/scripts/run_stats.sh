#!/bin/bash
# Device transfer statistics of the new test, before and after, Release builds, 5 runs each.
W=~/pr_closest_copy; R=$W/results/stats; mkdir -p $R
source ~/issue_triage_2026-12-07/env.sh
for b in brel rel; do
  for r in 1 2 3 4 5; do
    timeout 120 $W/build-$b/tests/runtime/cuda/closest_copy_flow -n=64 -- --mca device_show_statistics 1 > $R/$b-run$r.log 2>&1; echo "$b run$r rc=$?" >> $R/rc.txt
  done
done
echo "stats end $(date -Is)"
