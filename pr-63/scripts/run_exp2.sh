#!/bin/bash
W=~/pr_easy_fixes; source ~/issue_triage_2026-12-07/env.sh
# #24: cuda_batch_status:1stream:delay0 under rnd/ll/ip (schedulers that hung on master), 5 runs, 60 s limit
for b in rel brel; do d=$W/results/again-$b; mkdir -p $d
  for s in rnd ll ip; do for k in 1 2 3 4 5; do
    timeout 60 $W/build-$b/tests/dsl/dtd/dtd_test_cuda_again_async --mca device_cuda_enabled 1 --mca device_cuda_mask 1 --mca device_enable_batching 1 --mca device_cuda_max_streams 3 --mca device_cuda_exec_delay_batch 0 --mca device cuda --mca runtime_num_cores 2 --mca mca_sched $s > $d/${s}_$k.log 2>&1
    echo "$s $k rc=$?" >> $d/rc.txt
  done; done
done
# #7: schedmicro, ns per task for 64 x 4096 empty tasks; builds alternate within each repetition
d=$W/results/schedmicro; mkdir -p $d
for r in 1 2 3 4 5; do
  for cfg in "lfq 0 1" "lfq 0 4" "lfq 0 18" "lfq 0 36" "lfq 1 36" "ltq 0 36"; do set -- $cfg
    for b in brel rel; do
      out=$d/${b}_${1}_keep${2}_c${3}_r$r.log
      $W/build-$b/tests/runtime/scheduling/schedmicro -t 3 -l 64 -n 4096 -c $3 -- --mca runtime_keep_highest_priority_task $2 --mca mca_sched $1 > $out 2>&1
    done
  done
done
# full ctest, serial, on the four builds
# after builds: everything; before builds: everything except the bundle's new/changed tests (run above)
re=$(sed 's/[][\\.^$*+?(){}|]/\\&/g' $W/new_tests.txt | sed 's/.*/^&$/' | paste -sd'|')
for b in rel dbg; do (cd $W/build-$b && ctest --timeout 300 -j1 > $W/results/ctest-full-$b.log 2>&1); done
for b in brel bdbg; do (cd $W/build-$b && ctest -E "$re" --timeout 300 -j1 > $W/results/ctest-full-$b.log 2>&1); done
echo EXP2_DONE
