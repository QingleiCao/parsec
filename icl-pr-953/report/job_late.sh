#!/bin/bash -l
#SBATCH -p shared
#SBATCH -c 8
#SBATCH -t 0:40:00
#SBATCH -J pr953-late
# How often runtime/cuda/dtd_gpu_late_successor fails on one GPU: the merged head 6de5922f1 of
# ICLDisco/parsec PR 953 and its base e4db313f1, paranoid Debug builds with CUDA and MPI.
# Each round runs the variants that ctest registers, once, on the head and then on the base.
# Submit with:
#   sbatch -w leconte --gres=gpu:nvidia:1 -o <OUT>/job-late-%j.log --export=ALL,OUT=<OUT>[,ROUNDS=40] job_late.sh
# Builds are node-local and removed at exit; only logs are written to $OUT.
: "${OUT:?set OUT to the log folder}"
ROUNDS=${ROUNDS:-40}
ARCH=${ARCH:-70}
W=/tmp/${USER}_pr953_late_$SLURM_JOB_ID
REPO=$HOME/parsec_icl
NEW=6de5922f1941dea8b6255d34f681866cce056f24
BASE=e4db313f1bdbf126938e0241f67908dd67dd5030
trap 'rm -rf $W' EXIT
ulimit -c 0
echo "job $SLURM_JOB_ID on $(hostname) at $(date)"
# keep to the CPUs of the job (Slurm does not fence them here)
ids=$(scontrol show job -d $SLURM_JOB_ID | grep -o 'CPU_IDs=[^ ]*' | head -1 | cut -d= -f2)
mapfile -t map < <(lscpu -p=CPU,CORE,SOCKET | grep -v '^#' | sort -t, -k3,3n -k2,2n -k1,1n | cut -d, -f1)
list=""
for r in ${ids//,/ }; do a=${r%-*}; b=${r#*-}; for ((i=a;i<=b;i++)); do list="$list,${map[$i]}"; done; done
list=${list#,}
echo "Slurm CPU_IDs=$ids -> Linux CPUs $list"
[ -n "$list" ] && taskset -cp "$list" $$
GPUS=$CUDA_VISIBLE_DEVICES
for v in $(env | grep -E '^(SLURM|PMIX|PMI)' | cut -d= -f1); do unset $v; done
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=$GPUS
echo "CUDA_VISIBLE_DEVICES=$GPUS"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader -i "$GPUS"
nvcc --version | tail -1
mpiexec --version | head -1; cmake --version | head -1; gcc --version | head -1
mkdir -p $W && cd $W || exit 1

build() { # tag sha
  local t=$1 sha=$2 rc
  mkdir -p $W/src_$t && git -C $REPO archive $sha | tar -x -C $W/src_$t || { echo "ARCHIVE FAILED $t"; return 1; }
  SOURCE_DATE_EPOCH=1766000000 cmake -S $W/src_$t -B $W/build_$t -G Ninja -DCMAKE_BUILD_TYPE=Debug -DPARSEC_DEBUG_PARANOID=ON \
    -DBUILD_TESTING=ON -DMPIEXEC_PREFLAGS='--bind-to;none;--oversubscribe' -DPARSEC_GPU_WITH_CUDA=ON -DPARSEC_GPU_WITH_HIP=OFF \
    -DCMAKE_CUDA_ARCHITECTURES=$ARCH > $OUT/cfg_$t.log 2>&1 || { echo "CONFIGURE FAILED $t"; return 1; }
  ninja -C $W/build_$t -k 0 -j8 > $OUT/ninja_$t.log 2>&1
  rc=$?
  echo "build $t (${sha:0:9}) rc=$rc failed=$(grep -c '^FAILED' $OUT/ninja_$t.log) paranoid=$(grep -c 'PARSEC_DEBUG_PARANOID:BOOL=ON' $W/build_$t/CMakeCache.txt) cuda=$(grep -c 'PARSEC_GPU_WITH_CUDA:BOOL=ON' $W/build_$t/CMakeCache.txt) at $(date +%T)"
  return $rc
}
build head $NEW || exit 1
build base $BASE || exit 1
for t in head base; do echo "=== variants registered on the $t"; ( cd $W/build_$t && ctest -N -R dtd_gpu_late_successor | grep 'Test *#' ); done
echo "round,build,test,result" > $OUT/late.csv
for r in $(seq 1 $ROUNDS); do
  for t in head base; do
    ( cd $W/build_$t && ctest -j1 --timeout 120 -R dtd_gpu_late_successor > $W/ctest.out 2>&1 )
    grep -E 'Test +#[0-9]+:' $W/ctest.out | sed -E 's/^.*Test +#[0-9]+: +([^ ]+) [. ]*(\*\*\*)?(Passed|Failed|Exception: [A-Za-z]+|Timeout|Not Run|Skipped|Subprocess aborted).*$/\1,\3/' | sed "s/^/$r,$t,/" >> $OUT/late.csv
    if grep -q -E '\*\*\*|Not Run' $W/ctest.out; then cp $W/ctest.out $OUT/fail_${t}_r$r.out; cp $W/build_$t/Testing/Temporary/LastTest.log $OUT/fail_${t}_r${r}_LastTest.log; fi
  done
done
echo "=== counts (build, test, result)"
tail -n +2 $OUT/late.csv | cut -d, -f2- | sort | uniq -c
echo "JOB DONE $(date)"
