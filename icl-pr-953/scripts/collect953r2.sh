#!/bin/bash
# collect953r2.sh: the raw results of revision 2 of the report of ICLDisco/parsec#953 (head 1bef44225), with the home
# directory written as ~. Kept from revision 1: what was measured on upstream master e4db313f1 (builds up2base-debug,
# up2base-nompi, and up1base-debug for the test that fails now and then) and on the library change of ICLDisco/parsec#954
# alone (up1x-debug). New: the head (up3-debug, up3-nompi), the head with #954 (up32-debug), the head with
# parsec_data_mark_modified() made to do nothing (up3stub-debug), and all timings.
U=$HOME/py-parsec-deps/unwritten; P=$HOME/py-parsec-deps/perf-cause; R=$HOME/py-parsec-deps/report
san() { sed "s|$HOME|~|g" "$1" > "$2"; }
D=$R/icl-pr-953; rm -rf $D/results $D/scripts; mkdir -p $D/results $D/scripts
# failed checks of the new tests
H="job,test,build,device,ranks_or_mode,run,exit,wrong_values,versions,loads"; echo $H > $D/results/count.csv
for j in cpuC cpuE gpuA gpuB gpuC gpuD gpuE; do      # master and #954 alone, with the tests of e193e40cc
  grep -E "^(remote|ptg),(up2base-debug|up2base-nompi|up1x-debug)," $U/logs/countup.$j.csv | sed "s/^/$j,/"; done | grep -vE "^(gpuA|gpuB|gpuC),remote," >> $D/results/count.csv
for j in cpuF gpuF cpuG gpuG; do grep -E "^(remote|ptg|version)," $U/logs/countup.$j.csv | sed "s/^/$j,/" >> $D/results/count.csv; done   # version: the test of #954, in the build with both PRs
# the head with parsec_data_mark_modified() doing nothing: failed checks of api/data_mark_modified, old values found by gpu_writeback_version
(echo "test,build,device,mode,run,exit,failed_checks,messages"; awk -F, -v OFS=, '$1=="api"{print $1,$2,$3,$4,$5,$6,$7,$8} $1=="ptg"{print $1,$2,$3,$4,$5,$6,$7,$10}' $U/logs/stubup.out) > $D/results/stub.csv
for l in up2base-debug up2base-nompi; do for t in cpu8 gpu8; do san $U/logs/$l.$t.ctest.txt $D/results/$l.$t.ctest.txt; done; done
for l in up3-debug up3-nompi up32-debug; do for t in cpu9 gpu9; do san $U/logs/$l.$t.ctest.txt $D/results/$l.$t.ctest.txt; done; done
for f in $P/results/gpu-up3-*.csv $P/results/compare-up3*-*.csv; do cp $f $D/results/; done
san $U/logs/gpustats.up3.out $D/results/stats.txt; sed -i '/^srun/d' $D/results/stats.txt
(echo "build,variant,runs,aborts,segfaults,other_failures"
 cat $U/logs/seg4.y1.out $U/logs/seg4.y2.out $U/logs/which8.txt | grep -E "^(up1base|up2base)-debug,"; grep -hE "^up3[0-9]*-debug," $U/logs/gpuup.gpuF.out $U/logs/gpuup.gpuG.out) > $D/results/late-successor.csv
sed -n '/^== /,/^up3-debug,/p' $U/logs/gpuup.gpuF.out | grep -v "^up3-debug,\|^srun\|LWP\|^[0-9]*$\|Inferior" | sed "s|$HOME|~|g" > $D/results/which.txt
# the two GPU benchmarks under gdb: calls of the two new functions (none), and of a function that they do call
grep -v "^srun" $U/logs/whichgemm.out | sed "s|$HOME|~|g" > $D/results/which-benchmarks.txt
for s in whichgemm.sh build.sh buildup.sh countup.sh testup.sh gpuup.sh suite.sh suiteup.sh r7gpu.sh seg4.sh which2.sh stubup.sh timingup3.sh cpuup.sh cpuup3.sh cmpup3.sh; do san $U/$s $D/scripts/$s; done
for s in build-gpu.sh link-gpu-up.sh gpu-sweep.sh gpu-stats.sh genv.sh gpu_noop.c gpu_noop_reg.c build-one.sh compare.sh phase3.c; do san $P/run/$s $D/scripts/$s; done
for s in collect953r2.sh gpu_rates.py cpu_phases.py; do san $R/up-common/$s $D/scripts/$s; done
grep -rl "$USER" $D 2>/dev/null | head; echo collected
