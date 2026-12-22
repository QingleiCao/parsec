#!/bin/bash
export LD_LIBRARY_PATH=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/intel-oneapi-mkl-2024.2.2-gmswvhnqpsibivkjbt5nuay46ydpn6n4/mkl/2024.2/lib:$LD_LIBRARY_PATH
D=$HOME/py-parsec-deps/unwritten; for l in base fix; do $D/suite.sh $l-debug gpu3 -R "simple_gemm:gpu|dtd_multigpu_read" -j1; done
