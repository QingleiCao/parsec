#!/bin/bash
# r7gpu.sh LABEL...: the one-GPU suite, with MKL on the library path (dtd_test_simple_gemm is linked with it)
export LD_LIBRARY_PATH=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/intel-oneapi-mkl-2024.2.2-gmswvhnqpsibivkjbt5nuay46ydpn6n4/mkl/2024.2/lib:$LD_LIBRARY_PATH
D=$HOME/py-parsec-deps/unwritten
for l in "$@"; do $D/suite.sh $l ${TAG:-gpu7} -R "gpu|cuda" -j1 > /dev/null; echo "$l: $(grep 'tests passed' $D/logs/$l.${TAG:-gpu7}.ctest.txt)"; done; uptime; echo done
