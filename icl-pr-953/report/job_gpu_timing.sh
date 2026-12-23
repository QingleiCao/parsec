#!/bin/bash -l
#SBATCH -p shared
#SBATCH -c 16
#SBATCH -t 0:50:00
# GPU timing of ICLDisco/parsec PR 953: head 6de5922f1 against its base e4db313f1, on one V100.
# Same benchmarks and command lines as the PR's earlier report (py-parsec-deps/perf-cause/run/gpu-sweep.sh):
#   gemm: PaRSEC's tests/dsl/dtd/dtd_test_simple_gemm.c (identical at both commits), tiles 512, 1024, 2048,
#         "-t 5": the test prints the rate of 5 passes.
#   noop: gpu_noop_reg.c of that study, DTD tasks whose GPU body returns at once, 1 and 3 flows.
# Three labels: e4db313f1 (base), 6de5922f1 (head), e4db313f1ctl (a second, separate build of the base:
# the difference between it and the first build is the noise of this method).
# The labels follow each other in every round; the order is reversed in every other round.
# Release builds, node-local, removed at exit; only logs and the CSV go to $OUT.
# Submit: sbatch -w leconte --gres=gpu:nvidia:1 -o <OUT>/job-gpu-%j.log --export=ALL,OUT=<OUT>[,ROUNDS=23] job_gpu_timing.sh
# CLUSTER_NET: the private network of the cluster (site-specific); the home directory is written $HOME in this copy.
: "${OUT:?set OUT to the result folder}"
ROUNDS=${ROUNDS:-23}
W=/tmp/${USER}_pr953_timing_$SLURM_JOB_ID
REPO=$HOME/parsec_icl
NOOP_SRC=$HOME/py-parsec-deps/perf-cause/run/gpu_noop_reg.c
declare -A SHA=( [e4db313f1]=e4db313f1bdbf126938e0241f67908dd67dd5030
                 [6de5922f1]=6de5922f1941dea8b6255d34f681866cce056f24
                 [e4db313f1ctl]=e4db313f1bdbf126938e0241f67908dd67dd5030 )
LABELS="e4db313f1 6de5922f1 e4db313f1ctl"
trap 'rm -rf $W' EXIT
ulimit -c 0
echo "job $SLURM_JOB_ID on $(hostname) at $(date -u +%FT%TZ), $ROUNDS rounds"
# keep to the CPUs of the job (Slurm does not fence them here)
ids=$(scontrol show job -d $SLURM_JOB_ID | grep -o 'CPU_IDs=[^ ]*' | head -1 | cut -d= -f2)
mapfile -t map < <(lscpu -p=CPU,CORE,SOCKET | grep -v '^#' | sort -t, -k3,3n -k2,2n -k1,1n | cut -d, -f1)
list=""
for r in ${ids//,/ }; do a=${r%-*}; b=${r#*-}; for ((i=a;i<=b;i++)); do list="$list,${map[$i]}"; done; done
list=${list#,}
echo "Slurm CPU_IDs=$ids -> Linux CPUs $list"
[ -n "$list" ] && taskset -cp "$list" $$ > /dev/null
GPUS=$CUDA_VISIBLE_DEVICES
for v in $(env | grep -E '^(SLURM|PMIX|PMI)' | cut -d= -f1); do unset $v; done
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPUS
# the environment of the report's runs (its env.sh and genv.sh)
export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,sm,tcp OMPI_MCA_btl_tcp_if_include=$CLUSTER_NET
export PRTE_MCA_oob_tcp_if_include=$CLUSTER_NET PMIX_MCA_ptl_tcp_if_include=$CLUSTER_NET
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PARSEC_MCA_device_cuda_memory_use=40
echo "CUDA_VISIBLE_DEVICES=$GPUS: $(nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader -i "$GPUS")"
echo "all GPUs (index, utilization): $(nvidia-smi --query-gpu=index,utilization.gpu --format=csv,noheader | tr '\n' ';')"
nvcc --version | tail -1; mpiexec --version | head -1; cmake --version | head -1; gcc --version | head -1
lscpu | grep -E "Model name|^CPU\(s\)|Thread|Socket" | tr -s ' ' | tr '\n' ';'; echo; uptime
mkdir -p $W/bin && cd $W || exit 1
CU=$(dirname $(dirname $(which nvcc)))

build() { # label
  local C=$1 S=$W/src/$1 B=$W/build/$1 I=$W/install/$1
  mkdir -p $S && git -C $REPO archive ${SHA[$C]} | tar -x -C $S || { echo "$C: archive failed"; return 1; }
  cmake -S $S -B $B -G Ninja -DCMAKE_INSTALL_PREFIX=$I -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=ON -DBUILD_TESTING=OFF -DSUPPORT_FORTRAN=OFF -DPARSEC_WITH_DEVEL_HEADERS=ON \
    -DPARSEC_DIST_WITH_MPI=ON -DPARSEC_GPU_WITH_LEVEL_ZERO=OFF -DPARSEC_GPU_WITH_CUDA=ON -DPARSEC_GPU_WITH_HIP=OFF \
    -DCMAKE_CUDA_ARCHITECTURES=70 -DGIT_COMMIT_HASH=${C%ctl} -DGIT_COMMIT_DIRTY=no > $OUT/cfg_$C.log 2>&1 \
    || { echo "$C: configure failed"; tail -3 $OUT/cfg_$C.log; return 1; }
  cmake --build $B --parallel 16 > $OUT/build_$C.log 2>&1 || { echo "$C: build failed"; grep -m3 -i error $OUT/build_$C.log; return 1; }
  cmake --install $B > $OUT/install_$C.log 2>&1 || { echo "$C: install failed"; return 1; }
  local FL="$(PKG_CONFIG_PATH=$I/lib/pkgconfig:$PKG_CONFIG_PATH pkg-config --cflags --libs parsec | tr ' ' '\n' | grep -v '::' | tr '\n' ' ') -Wl,-rpath,$I/lib"
  local GL="-I$CU/include -L$CU/lib64 -Wl,-rpath,$CU/lib64 -lcublas -lcudart -lm"
  mpicc -O2 -w -DREGISTER_MEMORY $NOOP_SRC $FL $GL -o $W/bin/noop-$C > $OUT/noop_$C.log 2>&1 \
    || { echo "$C: gpu_noop failed"; grep -m5 "error\|undefined" $OUT/noop_$C.log; return 1; }
  mpicc -O2 -w -I$S -I$B $S/tests/dsl/dtd/dtd_test_simple_gemm.c $S/tests/tests_runtime.c $FL $GL -o $W/bin/gemm-$C > $OUT/gemm_$C.log 2>&1 \
    || { echo "$C: gemm failed"; grep -m5 "error\|undefined" $OUT/gemm_$C.log; return 1; }
  echo "$C: built ($(grep -c 'CMAKE_BUILD_TYPE:STRING=Release' $B/CMakeCache.txt) Release, cuda=$(grep -c 'PARSEC_GPU_WITH_CUDA:BOOL=ON' $B/CMakeCache.txt), libparsec $(md5sum $I/lib/libparsec.so | cut -c1-12)) at $(date -u +%T)"
}
for C in $LABELS; do build $C || exit 1; done

# One run per label with the device statistics: do the tasks run on the GPU, and how much is transferred?
for C in $LABELS; do
  echo "=== $C" >> $OUT/stats.txt
  PARSEC_MCA_device_show_statistics=1 timeout 200 $W/bin/gemm-$C -M 8192 -N 8192 -K 8192 -m 1024 -n 1024 -k 1024 -t 1 2>&1 | cut -c1-200 >> $OUT/stats.txt
done

O=$OUT/gpu-timing.csv
echo "round,commit,bench,rep,value" > $O
echo "round,commit,flows,rep,on_gpu" > $OUT/noop_on_gpu.csv
for r in $(seq 1 $ROUNDS); do
  L="$LABELS"; [ $((r%2)) = 0 ] && L=$(echo $L | tr ' ' '\n' | tac | tr '\n' ' ')
  for C in $L; do
    for b in 512 1024 2048; do
      M=$((b*8)); [ $b = 512 ] && M=8192
      timeout 200 $W/bin/gemm-$C -M $M -N $M -K $M -m $b -n $b -k $b -t 5 > $W/run.out 2>&1; rc=$?
      n=$(grep -c "gflops: [0-9.]*" $W/run.out)
      [ $rc = 0 ] && [ $n -gt 0 ] || { echo "round $r $C gemm b=$b: rc=$rc, $n rates"; cp $W/run.out $OUT/failed_r${r}_${C}_b$b.out; }
      [ $r = 1 ] && cp $W/run.out $OUT/raw_r1_${C}_b$b.out
      grep -o "gflops: [0-9.]*" $W/run.out | awk -v p="$r,$C,gemm-n$M-b$b," '{print p NR "," $2}' >> $O
    done
    for f in 1 3; do
      timeout 100 $W/bin/noop-$C 8 50000 256 $f 8192 > $W/run.out 2> $W/run.err; rc=$?
      [ $rc = 0 ] || { echo "round $r $C noop$f: rc=$rc"; cp $W/run.err $OUT/failed_r${r}_${C}_noop$f.err; }
      awk -F, -v p="$r,$C,noop$f-us," '{print p $5 "," $6}' $W/run.out >> $O
      awk -F, -v p="$r,$C,$f," '{print p $5 "," $7}' $W/run.out >> $OUT/noop_on_gpu.csv
    done
  done
  echo "round $r done at $(date -u +%T), load $(cut -d' ' -f1 /proc/loadavg), GPU util $(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader | tr '\n' ' ')"
done
echo "$(wc -l < $O) lines in $O; finished at $(date -u +%FT%TZ)"
