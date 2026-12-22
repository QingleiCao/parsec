#!/bin/bash
# suite.sh LABEL TAG CTEST-ARGS...: ctest of a build, serial
source $HOME/py-parsec-deps/pypi-0.1.0/run/env.sh
for x in $(compgen -e | grep -E '^(SLURM|PMIX|PMI)_'); do unset $x; done
export PARSEC_MCA_runtime_warn_slow_binding=0 OMPI_MCA_rmaps_base_oversubscribe=1 PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe
D=$HOME/py-parsec-deps/unwritten; L=$1; T=$2; shift 2
cd $D/build/$L && ctest --timeout 300 "$@" > $D/logs/$L.$T.ctest.txt 2>&1; tail -30 $D/logs/$L.$T.ctest.txt
