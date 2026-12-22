#!/bin/bash
# timingup3.sh TAG ROUNDS: GEMM and empty tasks on one GPU, interleaved: upstream master e4db313f1, 1bef44225 (the head of
# ICLDisco/parsec#953) and 97efbd4db (the PR before the maintainer's commit, as a control)
R=$HOME/py-parsec-deps/perf-cause/run
nvidia-smi --query-gpu=index,utilization.gpu --format=csv,noheader | tr '\n' ';'; uptime
$R/gpu-sweep.sh $1 $2 e4db313f1 1bef44225 97efbd4db; uptime
