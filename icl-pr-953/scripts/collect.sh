#!/bin/bash
# collect.sh: copy the raw results of the two PRs split from QingleiCao/parsec#72 into their report directories,
# with the home directory written as ~
U=$HOME/py-parsec-deps/unwritten; P=$HOME/py-parsec-deps/perf-cause; R=$HOME/py-parsec-deps/report
san() { sed "s|$HOME|~|g" "$1" > "$2"; }
for pr in 953 954; do D=$R/icl-pr-$pr; rm -rf $D/results $D/scripts; mkdir -p $D/results $D/scripts
  # failed checks of the new tests: job,test,build,device,ranks_or_mode,run,exit,wrong_values,versions,loads
  echo "job,test,build,device,ranks_or_mode,run,exit,wrong_values,versions,loads" > $D/results/count.csv
  for j in cpuA cpuB cpuC cpuE gpuA gpuB gpuC gpuD gpuE; do
    if [ $pr = 954 ]; then sel='^version,'; else sel='^(remote|ptg),'; fi
    grep -E "$sel" $U/logs/countup.$j.csv | sed "s/^/$j,/" >> $D/results/count.all.csv; done
  if [ $pr = 953 ]; then
    # dtd_test_tile_remote_writer was rebuilt from the head commit (one space changed in a macro) before the jobs
    # cpuC, cpuE, gpuD and gpuE: its earlier runs are kept apart, in count-before-amend.csv
    grep -vE "^(cpuA|cpuB|gpuA|gpuB|gpuC),remote," $D/results/count.all.csv >> $D/results/count.csv
    (echo "job,test,build,device,ranks_or_mode,run,exit,wrong_values,versions,loads"; grep -E "^(cpuA|cpuB|gpuA|gpuB|gpuC),remote," $D/results/count.all.csv) > $D/results/count-before-amend.csv
  else cat $D/results/count.all.csv >> $D/results/count.csv; fi
  rm -f $D/results/count.all.csv
  if [ $pr = 954 ]; then L="up1-debug up1base-debug up12-debug"; else L="up2-debug up2base-debug up2-nompi up2base-nompi up12-debug"; fi
  for l in $L; do for t in cpu8 gpu8; do [ -e $U/logs/$l.$t.ctest.txt ] && san $U/logs/$l.$t.ctest.txt $D/results/$l.$t.ctest.txt; done; done
  for f in $P/results/gpu-up-*.csv; do cp $f $D/results/; done
  # empty DTD tasks on one core: master and the two PRs were timed in the same rounds
  for f in $P/results/compare-up-*.csv $P/results/compare-upq-*.csv; do [ -e $f ] && cp $f $D/results/; done
  san $U/logs/gpustats.up.out $D/results/stats.txt; sed -i '/^srun/d' $D/results/stats.txt
  cat $U/logs/seg4.y1.out $U/logs/seg4.y2.out > $D/results/late-successor.tmp; [ -e $U/logs/which8.txt ] && sed -n '/^up2base-debug,/p; /^   up2base/p' $U/logs/which8.txt >> $D/results/late-successor.tmp
  (echo "build,variant,runs,aborts,segfaults,other_failures"; grep -E "^up[0-9a-z]+-debug," $D/results/late-successor.tmp) > $D/results/late-successor.csv; rm -f $D/results/late-successor.tmp
  [ $pr = 953 ] && [ -e $U/logs/which8.txt ] && sed -n '/^== /,/^up2base-debug,/p' $U/logs/which8.txt | grep -v "^up2base-debug,\|^srun\|LWP\|^[0-9]*$" | sed "s|$HOME|~|g" > $D/results/which.txt
  for s in build.sh buildup.sh countup.sh testup.sh gpuup.sh suite.sh suiteup.sh r7gpu.sh seg4.sh which.sh timingup.sh timingup2.sh cpuup.sh cmpup.sh cmpup2.sh; do san $U/$s $D/scripts/$s; done
  for s in build-gpu.sh link-gpu-up.sh link-gpu-unreg.sh gpu-sweep.sh gpu-stats.sh genv.sh gpu_noop.c gpu_noop_reg.c build-one.sh compare.sh phase3.c; do san $P/run/$s $D/scripts/$s; done
  for s in collect.sh gpu_rates.py cpu_phases.py; do san $R/up-common/$s $D/scripts/$s; done
done
grep -rl "$USER" $R/icl-pr-953 $R/icl-pr-954 2>/dev/null | head; echo collected
