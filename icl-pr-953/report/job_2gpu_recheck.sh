#!/bin/bash -l
#SBATCH -p shared
#SBATCH --gres=gpu:nvidia:2
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH -t 0:30:00
#SBATCH -J pr953-2gpu-recheck
# Re-check of ICLDisco/parsec PR 953 at head 6de5922f1 with two GPUs without peer access:
# the crash of dsl/dtd/user_copy_coherence:gpu seen at 98659b367, then the GPU test suite.
# Submit with: sbatch -w hexane -o <OUT>/job-%j.log --export=ALL,OUT=<OUT> job_2gpu_recheck.sh
# Builds are node-local and removed at exit; only logs are written to $OUT.
: "${OUT:?set OUT to the log folder}"
W=/tmp/${USER}_pr953_recheck_$SLURM_JOB_ID
REPO=$HOME/parsec_icl
NEW=6de5922f1941dea8b6255d34f681866cce056f24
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
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
GPUS=$CUDA_VISIBLE_DEVICES
for v in $(env | grep -E '^(SLURM|PMIX|PMI)' | cut -d= -f1); do unset $v; done
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=$GPUS
nvidia-smi --query-gpu=index,name,compute_cap,memory.used,memory.total --format=csv,noheader -i "$GPUS"
echo "--- peer-to-peer read matrix (whole node)"
nvidia-smi topo -p2p r 2>/dev/null | head -12
# sm_70 code runs on both the V100 (7.0) and the H100 (9.0), so ctest's arch_probe fixture passes on both
ARCHFLAG="-DCMAKE_CUDA_ARCHITECTURES=70"
echo "CUDA architecture flag: $ARCHFLAG"
mpiexec --version | head -1; cmake --version | head -1; nvcc --version | tail -1; (gcc --version | head -1)
mkdir -p $W/src && cd $W || exit 1
git -C $REPO archive $NEW | tar -x -C $W/src || { echo "ARCHIVE FAILED"; exit 1; }
echo "fix present: $(grep -c 'PARSEC_LIST_ITEM_SINGLETON(task);' $W/src/parsec/scheduling.c) SINGLETON(task) lines in scheduling.c"

build() { # tag build_type [extra cmake flags]
  local t=$1 type=$2; shift 2
  SOURCE_DATE_EPOCH=1766000000 cmake -S $W/src -B $W/build_$t -G Ninja -DCMAKE_BUILD_TYPE=$type -DBUILD_SHARED_LIBS=ON \
    -DPARSEC_PROF_TRACE=OFF -DPARSEC_GPU_WITH_CUDA=ON -DPARSEC_GPU_WITH_HIP=OFF $ARCHFLAG -DBUILD_TESTING=ON \
    -DMPIEXEC_PREFLAGS='--bind-to;none;--oversubscribe' "$@" > $OUT/cfg_$t.log 2>&1 || { echo "CONFIGURE FAILED $t"; return 1; }
  ninja -C $W/build_$t -k 0 -j16 > $OUT/ninja_$t.log 2>&1
  echo "build $t ($type) rc=$? failed=$(grep -c '^FAILED' $OUT/ninja_$t.log) warnings=$(grep -c 'warning:' $OUT/ninja_$t.log) cuda=$(grep -c 'Found CUDA' $OUT/cfg_$t.log) at $(date +%T)"
}

TEST=./dsl/dtd/dtd_test_user_copy_coherence
ARGS="--mca device_cuda_enabled 2 --mca device cuda"

plain() { # tree tag n [extra test args]: run the test n times, count the failures, keep the first failing output
  local t=$1 tag=$2 n=$3; shift 3
  local i rc fails=0 codes=""
  cd $W/build_$t/tests || return
  for ((i=1;i<=n;i++)); do
    timeout -s KILL 120 $TEST $ARGS "$@" > $W/run.out 2>&1; rc=$?
    [ $i -eq 1 ] && cp $W/run.out $OUT/${t}_${tag}_run1.out
    if [ $rc -ne 0 ]; then
      fails=$((fails+1)); codes="$codes $rc"
      [ $fails -eq 1 ] && cp $W/run.out $OUT/${t}_${tag}_firstfail.out
    fi
  done
  echo "RESULT $t $tag [$ARGS $*]: $fails failures in $n runs (exit codes:${codes:- none})"
}

suite() { # tree: the GPU tests as ctest runs them, once
  local t=$1
  cd $W/build_$t || return
  ctest -j1 -R 'gpu|cuda' --timeout 180 --output-on-failure > $OUT/${t}_ctest_gpu.log 2>&1
  echo "ctest $t 'gpu|cuda' rc=$? at $(date +%T)"
  grep -aE "tests passed|Total Test time" $OUT/${t}_ctest_gpu.log
  echo "--- not passed in $t:"
  grep -aE "\*\*\*(Failed|Exception|Timeout|Not Run|Skipped)" $OUT/${t}_ctest_gpu.log | cut -c1-160
}

build rel Release '-DCMAKE_C_FLAGS_RELEASE=-O3 -DNDEBUG -g' || exit 1
build dbg Debug -DPARSEC_DEBUG_PARANOID=ON

T='^dsl/dtd/user_copy_coherence:gpu$'
cd $W/build_rel
echo "=== the test as ctest runs it"
ctest -N -V -R "$T" 2>&1 | grep -E "Test command|Test +#" | cut -c1-400
echo "=== Release, as in CI: ctest, 10 times"
ctest -j1 -R "$T" --repeat until-fail:10 --timeout 120 --output-on-failure > $OUT/rel_ctest.log 2>&1; echo "ctest rc=$?"
grep -aE "tests passed|Test +#|declining|Signal|Failing at|libparsec|Assertion|Not Run" $OUT/rel_ctest.log | cut -c1-220 | tail -16

echo "=== Release, direct runs (30 of 30 crashed at 98659b367)"
plain rel default 30
plain rel nopeer 30 --mca device_cuda_nvlink_mask 0
echo "--- output of the first default run"; cut -c1-200 $OUT/rel_default_run1.out | head -30
if [ -d $W/build_dbg/tests ]; then
  echo "=== Debug paranoid, direct runs (20 of 20 crashed at 98659b367)"
  plain dbg default 20
  plain dbg nopeer 20 --mca device_cuda_nvlink_mask 0
  for f in $OUT/dbg_default_firstfail.out $OUT/dbg_nopeer_firstfail.out; do
    [ -f $f ] && { echo "--- $(basename $f)"; grep -aE "Assertion|declining|Signal|Failing at|\[ *[0-9]+\]|fatal|FAIL" $f | cut -c1-260 | head -20; }
  done
fi
echo "=== GPU test suite, Release"
suite rel
if [ -d $W/build_dbg/tests ]; then
  echo "=== GPU test suite, Debug paranoid"
  suite dbg
fi
echo "JOB DONE $(date)"
