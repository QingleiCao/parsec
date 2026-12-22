#!/bin/bash
# compare.sh TAG ROUNDS LABEL...: phase3 of the given builds, interleaved, one core
D=$HOME/py-parsec-deps/perf-cause; T=$1; N=$2; shift 2; H=$(hostname -s); source $D/run/genv.sh; cd /tmp
CPU=$(taskset -cp $$ | sed 's/.*: //; s/[,-].*//'); O=$D/results/compare-$T-$H.csv
[ -e $O ] && { echo "$O exists"; exit 1; }
echo "commit,window,mode,phase,tasks,ns,instr,cycles,kcycles,locks,l1miss,l3miss,faults,scale" > $O
for r in $(seq 1 $N); do L="$*"; [ $((r%2)) = 0 ] && L=$(echo $L | tr ' ' '\n' | tac | tr '\n' ' ')
  for C in $L; do for W in 8000 100000000; do for M in c-1tile c-3tiles; do
    PARSEC_MCA_dtd_window_size=$W taskset -c $CPU timeout 120 $D/bin/phase3-$C 1 200000 $M 2>/dev/null | sed "s/^/$C,$W,/" >> $O
  done; done; done; done
echo "$H: $(wc -l < $O) lines"
