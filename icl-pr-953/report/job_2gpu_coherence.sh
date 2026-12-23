#!/bin/bash -l
#SBATCH -p shared
#SBATCH --gres=gpu:nvidia:2
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH -t 0:25:00
#SBATCH -J pr953-2gpu-coherence
# Reproduce the CI failure of dsl/dtd/user_copy_coherence:gpu (ICLDisco/parsec PR 953, head 98659b367)
# with two GPUs. Submit with: sbatch -w <node> -o <OUT>/job-%j.log --export=ALL,OUT=<OUT> job_2gpu_coherence.sh
# Builds are node-local and removed at exit; only logs are written to $OUT.
: "${OUT:?set OUT to the log folder}"
W=/tmp/${USER}_pr953_2gpu_$SLURM_JOB_ID
REPO=$HOME/parsec_icl
NEW=98659b367a2e124f1bf27cb52d522918713a9019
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
cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i "$GPUS" 2>/dev/null | head -1 | tr -d '. ')
ARCHFLAG=""
[[ "$cap" =~ ^[0-9]+$ ]] && ARCHFLAG="-DCMAKE_CUDA_ARCHITECTURES=$cap"
echo "CUDA architecture flag: ${ARCHFLAG:-(none)}"
mpiexec --version | head -1; cmake --version | head -1; nvcc --version | tail -1; (gcc --version | head -1)
echo "gdb: $(command -v gdb || echo none)"
mkdir -p $W/src && cd $W || exit 1
git -C $REPO archive $NEW | tar -x -C $W/src || { echo "ARCHIVE FAILED"; exit 1; }

build() { # tag build_type [extra cmake flags]
  local t=$1 type=$2; shift 2
  SOURCE_DATE_EPOCH=1766000000 cmake -S $W/src -B $W/build_$t -G Ninja -DCMAKE_BUILD_TYPE=$type -DBUILD_SHARED_LIBS=ON \
    -DPARSEC_PROF_TRACE=OFF -DPARSEC_GPU_WITH_CUDA=ON -DPARSEC_GPU_WITH_HIP=OFF $ARCHFLAG -DBUILD_TESTING=ON \
    -DMPIEXEC_PREFLAGS='--bind-to;none;--oversubscribe' "$@" > $OUT/cfg_$t.log 2>&1 || { echo "CONFIGURE FAILED $t"; return 1; }
  ninja -C $W/build_$t -k 0 -j16 > $OUT/ninja_$t.log 2>&1
  echo "build $t ($type) rc=$? failed=$(grep -c '^FAILED' $OUT/ninja_$t.log) cuda=$(grep -c 'Found CUDA' $OUT/cfg_$t.log) at $(date +%T)"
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

gdbrun() { # tree tag n [extra test args]: run under gdb until the first crash, keep its backtrace
  local t=$1 tag=$2 n=$3; shift 3
  local i
  command -v gdb > /dev/null || { echo "RESULT $t $tag gdb: gdb not available"; return; }
  cd $W/build_$t/tests || return
  for ((i=1;i<=n;i++)); do
    timeout -s KILL 180 gdb -q -batch -ex "set pagination off" -ex "set print thread-events off" \
      -ex "handle SIGUSR1 SIGUSR2 nostop noprint pass" -ex run \
      -ex "echo \n=== CRASH: backtrace of the faulting thread ===\n" -ex bt \
      -ex "echo \n=== faulting instruction and registers ===\n" -ex "x/4i \$pc" -ex "info registers" \
      -ex "echo \n=== frames ===\n" -ex "frame 0" -ex "info locals" -ex "info args" \
      -ex "up" -ex "info locals" -ex "info args" \
      -ex "echo \n=== all threads ===\n" -ex "thread apply all bt 12" \
      --args $TEST $ARGS "$@" > $W/gdb.out 2>&1
    if grep -qE "received signal SIG(SEGV|ABRT|BUS)" $W/gdb.out; then
      cp $W/gdb.out $OUT/${t}_${tag}_gdb_crash.log
      echo "RESULT $t $tag gdb: crash at run $i of $n, see ${t}_${tag}_gdb_crash.log"
      grep -aE "received signal" -A 12 $W/gdb.out | cut -c1-220 | head -30
      return
    fi
  done
  cp $W/gdb.out $OUT/${t}_${tag}_gdb_lastrun.log
  echo "RESULT $t $tag gdb: no crash in $n runs"
}

build rel Release '-DCMAKE_C_FLAGS_RELEASE=-O3 -DNDEBUG -g' || exit 1
build dbg Debug -DPARSEC_DEBUG_PARANOID=ON

T='^dsl/dtd/user_copy_coherence:gpu$'
cd $W/build_rel
echo "=== the test as ctest runs it"
ctest -N -V -R "$T" 2>&1 | grep -E "Test command|Test +#" | cut -c1-400
echo "=== does PaRSEC see full peer access? (runtime/cuda/nvlink:gpu)"
ctest -R '^runtime/cuda/nvlink:gpu$' -V --timeout 120 > $OUT/rel_nvlink.log 2>&1
grep -aE "peer access|\*\*\*Skipped|Passed|Failed" $OUT/rel_nvlink.log | cut -c1-200 | head -6
echo "=== Release, as in CI: ctest, up to 20 times"
ctest -j1 -R "$T" --repeat until-fail:20 --timeout 120 --output-on-failure > $OUT/rel_ctest.log 2>&1; echo "ctest rc=$?"
grep -aE "tests passed|Test +#|declining|Signal|Failing at|libparsec|dtd_test_user_copy|Assertion" $OUT/rel_ctest.log | cut -c1-220 | tail -24

echo "=== Release, direct runs"
plain rel default 30
plain rel nopeer 30 --mca device_cuda_nvlink_mask 0
echo "--- output of the first default run"; cut -c1-200 $OUT/rel_default_run1.out | head -40
gdbrun rel default 30
gdbrun rel nopeer 30 --mca device_cuda_nvlink_mask 0

if [ -d $W/build_dbg/tests ]; then
  echo "=== Debug paranoid, direct runs"
  plain dbg default 20
  plain dbg nopeer 20 --mca device_cuda_nvlink_mask 0
  for f in $OUT/dbg_default_firstfail.out $OUT/dbg_nopeer_firstfail.out; do
    [ -f $f ] && { echo "--- $(basename $f)"; grep -aE "Assertion|declining|Signal|Failing at|\[ *[0-9]+\]|fatal|FAIL" $f | cut -c1-260 | head -20; }
  done
  gdbrun dbg default 20
  gdbrun dbg nopeer 20 --mca device_cuda_nvlink_mask 0
fi
echo "JOB DONE $(date)"
