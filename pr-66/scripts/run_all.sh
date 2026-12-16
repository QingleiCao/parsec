#!/bin/bash
# Experiments for the five-PR split of QingleiCao/parsec#63. Before = ~/pr_easy_fixes/build-{brel,bdbg}
# (master 5bc39764e + the 20 test files of #63, results reused); after = ~/pr_split/<group>/build-{rel,dbg}.
S=~/pr_split; W=~/pr_easy_fixes; R=$S/results; mkdir -p $R
source ~/issue_triage_2026-12-07/env.sh
MPIEXEC="mpiexec --bind-to none --oversubscribe"
echo "start $(date -Is)"
for g in sched dtd ptg device build; do echo "$g $(git -C $S/$g/src rev-parse HEAD)"; done > $R/heads.txt

newtests() { # group build N timeout
  local g=$1 b=$2 N=$3 TO=$4 d=$R/$1/new-$2
  local re=$(sed 's/[][\\.^$*+?(){}|]/\\&/g' $S/scripts/tests-$g.txt | sed 's/.*/^&$/' | paste -sd'|')
  mkdir -p $d
  for k in $(seq 1 $N); do (cd $S/$g/build-$b && ctest -R "$re" --timeout $TO -j1 --output-on-failure > $d/iter$k.log 2>&1); done
  grep -hE "^ *[0-9]+/[0-9]+ Test +#[0-9]+: " $d/iter*.log | sed -E 's/^.*Test +#[0-9]+: ([^ ]+) .*\.\.\.+ *\**([A-Za-z]+).*/\1 \2/' | sort | uniq -c > $d/summary.txt
}
# 1. the group's new tests, 5 runs per build
for g in sched dtd ptg device; do for b in rel dbg; do newtests $g $b 5 300; echo "new $g $b $(date -Is)"; done; done

# 2. sched: the stress test that #47 fixes (Debug only), 10 runs
d=$R/sched/followup; mkdir -p $d
for k in $(seq 1 10); do (cd $S/sched/build-dbg && ctest -R '^runtime/cuda/stress:gpu:capped:disable:llp$' --timeout 120 --output-on-failure > $d/stress_disable_llp_dbg_$k.log 2>&1); done
# 3. sched: schedmicro, master and branch alternating
d=$R/sched/schedmicro; mkdir -p $d
for r in 1 2 3 4 5; do
  for cfg in "lfq 0 1" "lfq 0 4" "lfq 0 18" "lfq 0 36" "lfq 1 36" "ltq 0 36"; do set -- $cfg
    for b in brel rel; do
      if [ $b = brel ]; then bin=$W/build-brel; else bin=$S/sched/build-rel; fi
      $bin/tests/runtime/scheduling/schedmicro -t 3 -l 64 -n 4096 -c $3 -- --mca runtime_keep_highest_priority_task $2 --mca mca_sched $1 > $d/${b}_${1}_keep${2}_c${3}_r$r.log 2>&1
    done
  done
done
for r in $(seq 6 20); do for b in brel rel; do
  if [ $b = brel ]; then bin=$W/build-brel; else bin=$S/sched/build-rel; fi
  $bin/tests/runtime/scheduling/schedmicro -t 3 -l 64 -n 4096 -c 36 -- --mca runtime_keep_highest_priority_task 1 --mca mca_sched lfq > $d/${b}_lfq_keep1_c36_r$r.log 2>&1
done; done
echo "sched extra $(date -Is)"

# 4. dtd: war_remote_reader with the CI launcher (10 runs per cell), war_last_reader (20 runs)
for b in rel dbg; do
  d=$R/dtd/wrr-$b; mkdir -p $d; cd $S/dtd/build-$b/tests
  for k in $(seq 1 10); do
    timeout 120 $MPIEXEC -n 2 dsl/dtd/dtd_test_war_remote_reader > $d/np2_$k.log 2>&1; echo "np2 $k rc=$?" >> $d/rc.txt
    timeout 120 $MPIEXEC -n 4 dsl/dtd/dtd_test_war_remote_reader > $d/np4_$k.log 2>&1; echo "np4 $k rc=$?" >> $d/rc.txt
    timeout 120 $MPIEXEC -n 2 dsl/dtd/dtd_test_war_remote_reader 0 256 16384 8 1 gpu > $d/np2gpu_$k.log 2>&1; echo "np2gpu $k rc=$?" >> $d/rc.txt
  done
  d=$R/dtd/wlr-$b; mkdir -p $d
  for k in $(seq 1 20); do timeout 120 $S/dtd/build-$b/tests/dsl/dtd/dtd_test_war_last_reader 4 > $d/$k.log 2>&1; echo "$k rc=$?" >> $d/rc.txt; done
done
echo "dtd extra $(date -Is)"

# 5. device: #24's test under the schedulers that hung on master, 5 runs, 60 s limit
d=$R/device/again-rel; mkdir -p $d
for s in rnd ll ip; do for k in 1 2 3 4 5; do
  timeout 60 $S/device/build-rel/tests/dsl/dtd/dtd_test_cuda_again_async --mca device_cuda_enabled 1 --mca device_cuda_mask 1 --mca device_enable_batching 1 --mca device_cuda_max_streams 3 --mca device_cuda_exec_delay_batch 0 --mca device cuda --mca runtime_num_cores 2 --mca mca_sched $s > $d/${s}_$k.log 2>&1
  echo "$s $k rc=$?" >> $d/rc.txt
done; done

# 6. build: install, then link and run a program with pkg-config, against master's install and the branch's
d=$R/build/pkgconfig; mkdir -p $d; cp $W/results/pkgconfig/hello.c $d/
ninja -C $S/build/build-rel install > $d/install_rel.log 2>&1; echo "install rc=$?" >> $d/rc.txt
for p in master:$HOME/issue_triage_2026-12-07/install-mrel branch:$S/build/install-rel; do n=${p%%:*}; inst=${p#*:}
  pc=$(ls -d $inst/lib*/pkgconfig | head -1)
  PKG_CONFIG_PATH=$pc pkg-config --libs parsec > $d/libs_$n.txt 2>&1
  PKG_CONFIG_PATH=$pc cc $d/hello.c $(PKG_CONFIG_PATH=$pc pkg-config --cflags --libs parsec) -o $d/hello_$n > $d/link_$n.log 2>&1; echo "link $n rc=$?" >> $d/rc.txt
  if [ -x $d/hello_$n ]; then LD_LIBRARY_PATH=$(dirname $pc):$LD_LIBRARY_PATH $d/hello_$n > $d/run_$n.log 2>&1; echo "run $n rc=$?" >> $d/rc.txt; fi
done
echo "build extra $(date -Is)"

# 7. full suite, serial, every branch, Release and Debug
for g in sched dtd ptg device build; do for b in rel dbg; do
  (cd $S/$g/build-$b && ctest --timeout 300 -j1 > $R/$g/ctest-full-$b.log 2>&1 || true); echo "full $g $b $(date -Is)"
done; done
echo "RUN_ALL_DONE $(date -Is)"
