#!/bin/bash
# gpu-sweep.sh TAG ROUNDS COMMIT...: GEMM and empty-kernel tasks on one GPU, commits interleaved,
# on the 16 cores next to the GPU (needs the whole node: the cores are chosen by taskset).
D=$HOME/py-parsec-deps/perf-cause; T=$1; N=$2; shift 2; source $D/run/genv.sh; cd /tmp
[ -n "$GPU" ] && export CUDA_VISIBLE_DEVICES=$GPU; CORES=${CORES:-$(taskset -cp $$ | sed "s/.*: //")}
echo "$(hostname -s) GPU $CUDA_VISIBLE_DEVICES cores $CORES $(nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-gpu=name,utilization.gpu --format=csv,noheader)"
O=$D/results/gpu-$T.csv; [ -e $O ] && { echo "$O exists"; exit 1; }
echo "round,commit,bench,rep,value" > $O
for r in $(seq 1 $N); do
  L="$*"; [ $((r%2)) = 0 ] && L=$(echo $L | tr ' ' '\n' | tac | tr '\n' ' ')
  for C in $L; do
    [ -x $D/gpu/bin/gemm-cuda-$C ] || continue
    for b in ${TILES:-512 1024 2048}; do
      M=$((b*8)); [ $b = 512 ] && M=8192
      taskset -c $CORES timeout 200 $D/gpu/bin/gemm-cuda-$C -M $M -N $M -K $M -m $b -n $b -k $b -t 5 2>&1 | grep -o "gflops: [0-9.]*" | awk -v p="$r,$C,gemm-n$M-b$b," '{print p NR "," $2}' >> $O
    done
    taskset -c $CORES timeout 100 $D/gpu/bin/noop-cuda-$C 8 50000 256 1 8192 2>/dev/null | awk -F, -v p="$r,$C,noop1-us," '{print p $5 "," $6}' >> $O
    taskset -c $CORES timeout 100 $D/gpu/bin/noop-cuda-$C 8 50000 256 3 8192 2>/dev/null | awk -F, -v p="$r,$C,noop3-us," '{print p $5 "," $6}' >> $O
  done
done
echo "$(wc -l < $O) lines, load $(cut -d' ' -f1 /proc/loadavg)"
