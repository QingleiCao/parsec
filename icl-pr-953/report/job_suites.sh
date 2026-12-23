#!/bin/bash -l
#SBATCH -p shared
#SBATCH -c 16
#SBATCH -t 0:55:00
# Test suites of ICLDisco/parsec PR 953 at head 6de5922f1, paranoid Debug builds.
# MODE=gpu: CUDA + MPI build, one GPU shared by all MPI ranks, ctest -R 'gpu|cuda'.
# MODE=cpu: MPI build without CUDA, then a build without MPI; the whole ctest suite on each.
# Whatever fails is run again up to 3 times on the head, and up to 3 times on master e4db313f1
# (same build options) as control.
# Submit with:
#   sbatch -w <node> [--gres=gpu:nvidia:1] -o <OUT>/job-<mode>-%j.log --export=ALL,OUT=<OUT>,MODE=<mode>[,ARCH=80] job_suites.sh
# Builds are node-local and removed at exit; only logs are written to $OUT.
: "${OUT:?set OUT to the log folder}" "${MODE:?set MODE to gpu or cpu}"
ARCH=${ARCH:-70}
W=/tmp/${USER}_pr953_${MODE}_$SLURM_JOB_ID
REPO=$HOME/parsec_icl
NEW=6de5922f1941dea8b6255d34f681866cce056f24
BASE=e4db313f1bdbf126938e0241f67908dd67dd5030
trap 'rm -rf $W' EXIT
ulimit -c 0
echo "job $SLURM_JOB_ID mode $MODE on $(hostname) at $(date)"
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
if [ "$MODE" = gpu ]; then
  export CUDA_DEVICE_ORDER=PCI_BUS_ID
  export CUDA_VISIBLE_DEVICES=$GPUS
  echo "CUDA_VISIBLE_DEVICES=$GPUS"
  nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader -i "$GPUS"
  nvcc --version | tail -1
fi
mpiexec --version | head -1; cmake --version | head -1; gcc --version | head -1
mkdir -p $W && cd $W || exit 1

build() { # tag sha [cmake flags]
  local t=$1 sha=$2 rc; shift 2
  mkdir -p $W/src_$t && git -C $REPO archive $sha | tar -x -C $W/src_$t || { echo "ARCHIVE FAILED $t"; return 1; }
  SOURCE_DATE_EPOCH=1766000000 cmake -S $W/src_$t -B $W/build_$t -G Ninja -DCMAKE_BUILD_TYPE=Debug -DPARSEC_DEBUG_PARANOID=ON \
    -DBUILD_TESTING=ON -DMPIEXEC_PREFLAGS='--bind-to;none;--oversubscribe' "$@" > $OUT/cfg_$t.log 2>&1 || { echo "CONFIGURE FAILED $t"; return 1; }
  ninja -C $W/build_$t -k 0 -j16 > $OUT/ninja_$t.log 2>&1
  rc=$?
  echo "build $t (${sha:0:9}) rc=$rc failed=$(grep -c '^FAILED' $OUT/ninja_$t.log) paranoid=$(grep -c 'PARSEC_DEBUG_PARANOID:BOOL=ON' $W/build_$t/CMakeCache.txt) mpi=$(grep -c 'PARSEC_DIST_WITH_MPI:BOOL=ON' $W/build_$t/CMakeCache.txt) cuda=$(grep -c 'PARSEC_GPU_WITH_CUDA:BOOL=ON' $W/build_$t/CMakeCache.txt) found_cuda=$(grep -c 'Found CUDA' $OUT/cfg_$t.log) at $(date +%T)"
  return $rc
}

run() { # tree tag jobs [ctest args]
  local t=$1 tag=$2 j=$3; shift 3
  ( cd $W/build_$t || exit 1
    ctest -j$j --timeout 300 "$@" > $OUT/${t}_$tag.log 2>&1; echo "ctest $t $tag rc=$? at $(date +%T)"
    cp Testing/Temporary/LastTest.log $OUT/${t}_${tag}_LastTest.log
    grep -E "tests passed|Total Test time" $OUT/${t}_$tag.log
    grep -E "\*\*\*(Failed|Timeout|Exception|Skipped|Not Run)|Not Run|SEGFAULT|Subprocess aborted" $OUT/${t}_$tag.log | cut -c1-140 | sort | uniq -c | sort -rn | head -60 )
}

suite() { # tag jobs "ctest selection" [cmake flags]
  local tag=$1 j=$2 sel=$3 f n re; shift 3
  build new_$tag $NEW "$@" || echo "the head build of $tag is incomplete: its tests show as Not Run"
  [ -d $W/build_new_$tag ] || return 1
  echo "=== head, $tag: ctest $sel"
  run new_$tag all $j $sel
  f=$W/build_new_$tag/Testing/Temporary/LastTestsFailed.log
  [ -s "$f" ] || { echo "no failed test on the head ($tag)"; return 0; }
  cp $f $OUT/new_${tag}_failed.txt
  n=$(wc -l < $f)
  echo "$n failed or not run on the head ($tag)"
  [ $n -le 60 ] || { echo "too many to run again one by one"; return 0; }
  re="^($(cut -d: -f2- $f | sed 's/[][\.*^$+?(){}|]/\\&/g' | paste -sd'|'))\$"
  echo "$re" > $OUT/new_${tag}_failed.regex
  echo "=== head, $tag: the failed tests again, up to 3 times each"
  run new_$tag again 1 -R "$re" --repeat until-fail:3
  echo "=== master (control), $tag: the same tests, up to 3 times each"
  build base_$tag $BASE "$@"
  [ -d $W/build_base_$tag ] && run base_$tag control 1 -R "$re" --repeat until-fail:3
}

if [ "$MODE" = gpu ]; then
  suite gpu 1 "-R gpu|cuda" -DPARSEC_GPU_WITH_CUDA=ON -DPARSEC_GPU_WITH_HIP=OFF -DCMAKE_CUDA_ARCHITECTURES=$ARCH
else
  suite mpi 3 "" -DPARSEC_GPU_WITH_CUDA=OFF -DPARSEC_GPU_WITH_HIP=OFF
  suite nompi 3 "" -DPARSEC_GPU_WITH_CUDA=OFF -DPARSEC_GPU_WITH_HIP=OFF -DPARSEC_DIST_WITH_MPI=OFF
fi
echo "JOB DONE $(date)"
