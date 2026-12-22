#!/bin/bash
# build-gpu.sh cuda|hip SHORT...: PaRSEC with that GPU support (otherwise the options of
# build-one.sh), gpu_noop.c, and PaRSEC's own dtd_test_simple_gemm.c (identical at the three
# commits; for HIP, translated by renaming the CUDA/cuBLAS calls to HIP/hipBLAS).
K=$1; shift; D=$HOME/py-parsec-deps/perf-cause; G=$D/gpu
source $HOME/py-parsec-deps/pypi-0.1.0/run/env.sh
for x in $(compgen -e | grep -E '^(SLURM|PMIX|PMI)_'); do unset $x; done
if [ $K = cuda ]; then OPT="-DPARSEC_GPU_WITH_CUDA=ON -DPARSEC_GPU_WITH_HIP=OFF"
  CU=$(dirname $(dirname $(which nvcc))); INC="-I$CU/include"; LIB="-L$CU/lib64 -Wl,-rpath,$CU/lib64 -lcublas -lcudart"
else OPT="-DPARSEC_GPU_WITH_CUDA=OFF -DPARSEC_GPU_WITH_HIP=ON -DCMAKE_PREFIX_PATH=/opt/rocm"
  INC="-DUSE_HIP -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include"; LIB="-L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lhipblas -lamdhip64"; fi
for C in "$@"; do
  N=$K-$C; S=$G/src/$N; B=$G/build/$N; I=$G/install/$N
  if [ -e $S ] || [ -e $B ]; then echo "$N: exists"; continue; fi
  F=$(git -C $HOME/parsec_lei rev-parse $C)
  mkdir -p $S && git -C $HOME/parsec_lei archive $F | tar x -C $S
  cmake -S $S -B $B -G Ninja -DCMAKE_INSTALL_PREFIX=$I -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=ON -DBUILD_TESTING=OFF -DSUPPORT_FORTRAN=OFF -DPARSEC_WITH_DEVEL_HEADERS=ON \
    -DPARSEC_DIST_WITH_MPI=ON -DPARSEC_GPU_WITH_LEVEL_ZERO=OFF $OPT -DGIT_COMMIT_HASH=$C -DGIT_COMMIT_DIRTY=no \
    > $G/logs/$N.configure.log 2>&1 && cmake --build $B --parallel 16 > $G/logs/$N.build.log 2>&1 \
    && cmake --install $B > $G/logs/$N.install.log 2>&1 || { echo "$N: PaRSEC failed"; tail -3 $G/logs/$N.*.log; continue; }
  FL="$(PKG_CONFIG_PATH=$I/lib/pkgconfig:$PKG_CONFIG_PATH pkg-config --cflags --libs parsec) -Wl,-rpath,$I/lib"
  mpicc -O2 -w $D/run/gpu_noop.c $INC $FL $LIB -lm -o $G/bin/noop-$N > $G/logs/$N.noop.log 2>&1 || { echo "$N: gpu_noop failed"; grep -m3 error $G/logs/$N.noop.log; }
  T=$S/tests/dsl/dtd/dtd_test_simple_gemm.c; M=$G/src/gemm-$N.c
  if [ $K = hip ]; then sed -e 's/cublasDgemm_v2/hipblasDgemm/g; s/cublasDestroy_v2/hipblasDestroy/g; s/cublas_v2\.h/hipblas\/hipblas.h/; s/cublas/hipblas/g; s/CUBLAS/HIPBLAS/g; s/CUDA/HIP/g; s/cudaMemAttachGlobal/hipMemAttachGlobal/g; s/cuda/hip/g' $T > $M
  else cp $T $M; fi
  mpicc -O2 -w -I$S -I$B $M $S/tests/tests_runtime.c $INC $FL $LIB -lm -o $G/bin/gemm-$N > $G/logs/$N.gemm.log 2>&1 || { echo "$N: gemm failed"; grep -m5 error $G/logs/$N.gemm.log; continue; }
  echo "$N: ok"
done
