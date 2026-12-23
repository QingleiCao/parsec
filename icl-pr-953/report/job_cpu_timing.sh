#!/bin/bash -l
#SBATCH -p shared
#SBATCH -c 16
#SBATCH -t 0:45:00
# CPU timing of ICLDisco/parsec PR 953: head 6de5922f1 against its base e4db313f1.
# 1. dtd: empty DTD tasks on one core, phase3.c of the PR's earlier report with its command lines
#    (py-parsec-deps/perf-cause/run/compare.sh): 200000 tasks, 1 or 3 tiles per task, default window and no window.
# 2. ptg: the write-back that the PR orders. The JDF is tests/collections/reshape/writeback_reuse.jdf of the
#    head, used for every build, with two changes made below by sed: the number of tiles can be set at compile
#    time, and the time from parsec_context_start() to the return of parsec_context_wait() is printed.
#    Every tile is one PRODUCE task (writes into 1 or 2 other tiles through parsec_remote_dep_memcpy) and one
#    REUSE task. 8 threads (set by the test). Two modes, the two command lines of the test:
#    default, and "--mca runtime_comm_thread_multiple 0" (the copy is queued to the communication thread).
#    On the base the queued mode gives wrong values (the bug the PR fixes); its time is still the cost before.
# Three labels: e4db313f1 (base), 6de5922f1 (head), e4db313f1ctl (a second, separate build of the base).
# The labels follow each other in every round; the order is reversed in every other round.
# Release builds without GPU support, node-local, removed at exit; only logs and CSV files go to $OUT.
# Submit: sbatch -w b04 -o <OUT>/job-cpu-%j.log --export=ALL,OUT=<OUT>[,PARTS=ptg] job_cpu_timing.sh
# (job 84502 ran the dtd part with an earlier copy of this script, in which parsec-ptgpp lacked -E;
#  the ptg part was run by a second job with PARTS=ptg.)
# CLUSTER_NET: the private network of the cluster (site-specific); the home directory is written $HOME in this copy.
: "${OUT:?set OUT to the result folder}"
ROUNDS=${ROUNDS:-12}
PARTS=${PARTS:-dtd ptg}   # which of the two benchmarks to run
NB_TILES=${NB_TILES:-262144}
W=/tmp/${USER}_pr953_cputiming_$SLURM_JOB_ID
REPO=$HOME/parsec_icl
PHASE3_SRC=$HOME/py-parsec-deps/perf-cause/run/phase3.c
HEAD=6de5922f1941dea8b6255d34f681866cce056f24
declare -A SHA=( [e4db313f1]=e4db313f1bdbf126938e0241f67908dd67dd5030 [6de5922f1]=$HEAD
                 [e4db313f1ctl]=e4db313f1bdbf126938e0241f67908dd67dd5030 )
LABELS="e4db313f1 6de5922f1 e4db313f1ctl"
trap 'rm -rf $W' EXIT
ulimit -c 0
echo "job $SLURM_JOB_ID on $(hostname) at $(date -u +%FT%TZ), $ROUNDS rounds, $NB_TILES tiles"
ids=$(scontrol show job -d $SLURM_JOB_ID | grep -o 'CPU_IDs=[^ ]*' | head -1 | cut -d= -f2)
mapfile -t map < <(lscpu -p=CPU,CORE,SOCKET | grep -v '^#' | sort -t, -k3,3n -k2,2n -k1,1n | cut -d, -f1)
list=""
for r in ${ids//,/ }; do a=${r%-*}; b=${r#*-}; for ((i=a;i<=b;i++)); do list="$list,${map[$i]}"; done; done
list=${list#,}
echo "Slurm CPU_IDs=$ids -> Linux CPUs $list"
[ -n "$list" ] && taskset -cp "$list" $$ > /dev/null
CPU1=${list%%,*}
for v in $(env | grep -E '^(SLURM|PMIX|PMI)' | cut -d= -f1); do unset $v; done
export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,sm,tcp OMPI_MCA_btl_tcp_if_include=$CLUSTER_NET
export PRTE_MCA_oob_tcp_if_include=$CLUSTER_NET PMIX_MCA_ptl_tcp_if_include=$CLUSTER_NET
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mpiexec --version | head -1; cmake --version | head -1; gcc --version | head -1
lscpu | grep -E "Model name|^CPU\(s\)|Thread|Socket" | tr -s ' ' | tr '\n' ';'; echo; uptime
mkdir -p $W/bin $W/ptg && cd $W || exit 1

# the PTG benchmark source: the head's test, tile count settable, timed
git -C $REPO show $HEAD:tests/collections/reshape/writeback_reuse.jdf > $W/ptg/wb.jdf || exit 1
sed -i -e 's|^#define NB_TILES 4096$|#include <time.h>\n#ifndef NB_TILES\n#define NB_TILES 4096\n#endif|' \
       -e 's|^    rc = parsec_context_start(context);$|    struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, \&t0);\n    rc = parsec_context_start(context);|' \
       -e 's|^    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");$|    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");\n    clock_gettime(CLOCK_MONOTONIC, \&t1);\n    printf("wb,%d,%d,%.4f\\n", write_second + 1, NB_TILES, ((t1.tv_sec - t0.tv_sec) * 1e9 + (t1.tv_nsec - t0.tv_nsec)) / 1e3 / NB_TILES);|' $W/ptg/wb.jdf
[ "$(grep -c 'clock_gettime' $W/ptg/wb.jdf)" = 2 ] && [ "$(grep -c 'ifndef NB_TILES' $W/ptg/wb.jdf)" = 1 ] || { echo "the sed edits of the JDF did not apply"; exit 1; }
cp $W/ptg/wb.jdf $OUT/writeback_reuse_timed.jdf

build() { # label
  local C=$1 S=$W/src/$1 B=$W/build/$1 I=$W/install/$1
  mkdir -p $S && git -C $REPO archive ${SHA[$C]} | tar -x -C $S || { echo "$C: archive failed"; return 1; }
  cmake -S $S -B $B -G Ninja -DCMAKE_INSTALL_PREFIX=$I -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=ON -DBUILD_TESTING=OFF -DSUPPORT_FORTRAN=OFF -DPARSEC_WITH_DEVEL_HEADERS=ON \
    -DPARSEC_DIST_WITH_MPI=ON -DPARSEC_GPU_WITH_CUDA=OFF -DPARSEC_GPU_WITH_HIP=OFF -DPARSEC_GPU_WITH_LEVEL_ZERO=OFF \
    -DGIT_COMMIT_HASH=${C%ctl} -DGIT_COMMIT_DIRTY=no > $OUT/cfg_cpu_$C.log 2>&1 \
    || { echo "$C: configure failed"; tail -3 $OUT/cfg_cpu_$C.log; return 1; }
  cmake --build $B --parallel 16 > $OUT/build_cpu_$C.log 2>&1 || { echo "$C: build failed"; grep -m3 -i error $OUT/build_cpu_$C.log; return 1; }
  cmake --install $B > $OUT/install_cpu_$C.log 2>&1 || { echo "$C: install failed"; return 1; }
  local FL="$(PKG_CONFIG_PATH=$I/lib/pkgconfig:$PKG_CONFIG_PATH pkg-config --cflags --libs parsec | tr ' ' '\n' | grep -v '::' | tr '\n' ' ') -Wl,-rpath,$I/lib"
  mpicc -O2 -w $PHASE3_SRC $FL -lm -o $W/bin/phase3-$C > $OUT/phase3_$C.log 2>&1 \
    || { echo "$C: phase3 failed"; grep -m5 "error\|undefined" $OUT/phase3_$C.log; return 1; }
  mkdir -p $W/ptg/$C && ( cd $W/ptg/$C && $I/bin/parsec-ptgpp --noline -E -i $W/ptg/wb.jdf -o writeback_reuse -f writeback_reuse > $OUT/ptgpp_$C.log 2>&1 \
    && mpicc -O2 -w -DNB_TILES=$NB_TILES -I$S -I$B -I. writeback_reuse.c $S/tests/tests_runtime.c $FL -lm -o $W/bin/wb-$C > $OUT/wb_$C.log 2>&1 ) \
    || { echo "$C: ptg benchmark failed"; tail -5 $OUT/ptgpp_$C.log; grep -m5 "error\|undefined" $OUT/wb_$C.log; PTG_OK=0; }
  echo "$C: built (libparsec $(md5sum $I/lib/libparsec.so | cut -c1-12), ptg $([ -x $W/bin/wb-$C ] && echo yes || echo no)) at $(date -u +%T)"
}
PTG_OK=1
for C in $LABELS; do build $C || exit 1; done

# 1. empty DTD tasks, one core
if [[ " $PARTS " == *" dtd "* ]]; then
O=$OUT/dtd-timing.csv
echo "round,commit,window,mode,phase,tasks,ns,instr,cycles,kcycles,locks,l1miss,l3miss,faults,scale" > $O
for r in $(seq 1 $ROUNDS); do
  L="$LABELS"; [ $((r%2)) = 0 ] && L=$(echo $L | tr ' ' '\n' | tac | tr '\n' ' ')
  for C in $L; do for WIN in 8000 100000000; do for M in c-1tile c-3tiles; do
    PARSEC_MCA_dtd_window_size=$WIN taskset -c $CPU1 timeout 120 $W/bin/phase3-$C 1 200000 $M < /dev/null 2> $W/run.err | sed "s/^/$r,$C,$WIN,/" >> $O
    [ ${PIPESTATUS[0]} = 0 ] || { echo "round $r $C dtd $WIN $M: rc=${PIPESTATUS[0]}"; cp $W/run.err $OUT/failed_dtd_r${r}_${C}_${WIN}_$M.err; }
  done; done; done
done
echo "dtd: $(wc -l < $O) lines at $(date -u +%T), load $(cut -d' ' -f1 /proc/loadavg)"
fi

# 2. PTG write-back, 8 threads
if [ $PTG_OK = 1 ] && [[ " $PARTS " == *" ptg "* ]]; then
  O=$OUT/ptg-timing.csv
  echo "round,commit,mode,targets,tiles,us_per_tile,exit_code" > $O
  for r in $(seq 1 $ROUNDS); do
    L="$LABELS"; [ $((r%2)) = 0 ] && L=$(echo $L | tr ' ' '\n' | tac | tr '\n' ' ')
    for C in $L; do for MODE in default queued; do
      A=""; [ $MODE = queued ] && A="--mca runtime_comm_thread_multiple 0"
      timeout 300 $W/bin/wb-$C $A > $W/run.out 2> $W/run.err < /dev/null; rc=$?
      [ $r = 1 ] && { echo "=== $C $MODE rc=$rc"; cat $W/run.out; grep -a -v -E "^$|UCX|PERFORMANCE|hide the real|managed env" $W/run.err | cut -c1-200 | head -6; } >> $OUT/ptg_round1.txt
      grep "^wb," $W/run.out | awk -F, -v p="$r,$C,$MODE," -v rc=$rc '{print p $2 "," $3 "," $4 "," rc}' >> $O
    done; done
  done
  echo "ptg: $(wc -l < $O) lines at $(date -u +%T), load $(cut -d' ' -f1 /proc/loadavg)"
fi
echo "finished at $(date -u +%FT%TZ)"
