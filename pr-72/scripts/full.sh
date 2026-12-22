#!/bin/bash
D=$HOME/py-parsec-deps/unwritten; export LD_LIBRARY_PATH=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/intel-oneapi-mkl-2024.2.2-gmswvhnqpsibivkjbt5nuay46ydpn6n4/mkl/2024.2/lib:$LD_LIBRARY_PATH
for i in 1 2 3; do for l in base naive first fix icl iclfix; do echo "### run $i"; $D/tfull.sh $l-debug gpu; done; done
source $HOME/py-parsec-deps/pypi-0.1.0/run/env.sh; for x in $(compgen -e | grep -E '^(SLURM|PMIX|PMI)_'); do unset $x; done
export PARSEC_MCA_device_cuda_memory_use=40
for l in icl iclfix; do for t in 0 5; do echo "### gemm $l -t $t"; PARSEC_MCA_device_show_statistics=1 timeout 100 $D/build/$l-debug/tests/dsl/dtd/dtd_test_simple_gemm -M 8192 -N 8192 -K 8192 -m 1024 -n 1024 -k 1024 -t $t 2>&1 | grep -E "Dev +[0-9]|rror"; done; done
