#!/bin/bash
# timingup.sh TAG ROUNDS: GEMM and empty tasks on one GPU, interleaved: upstream master e4db313f1, the
# ordering-only branch 4faba33c0, the write-back branch 97efbd4db, and 8bd668a17 (before ICLDisco/parsec#931)
R=$HOME/py-parsec-deps/perf-cause/run
nvidia-smi --query-gpu=index,utilization.gpu --format=csv,noheader | tr '\n' ';'; uptime
$R/gpu-sweep.sh $1 $2 e4db313f1 4faba33c0 97efbd4db 8bd668a17; uptime
