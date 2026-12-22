#!/bin/bash
# timingup2.sh TAG ROUNDS: GEMM and empty tasks on one GPU, interleaved. Upstream master e4db313f1, the ordering-only
# branch 4faba33c0 and the write-back branch 97efbd4db, each with the benchmark of the tree (registers its memory with
# the devices) and with the benchmark as it was before ICLDisco/parsec#950 (label ...u, does not register it), and
# 8bd668a17 (before ICLDisco/parsec#931, does not register it)
R=$HOME/py-parsec-deps/perf-cause/run
nvidia-smi --query-gpu=index,utilization.gpu --format=csv,noheader | tr '\n' ';'; uptime
$R/gpu-sweep.sh $1 $2 e4db313f1 4faba33c0 97efbd4db 8bd668a17 e4db313f1u 4faba33c0u 97efbd4dbu; uptime
