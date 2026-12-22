#!/bin/bash
# transfers, result check, then interleaved GEMM and empty kernels: master and the fix
R=$HOME/py-parsec-deps/perf-cause/run; D=$HOME/py-parsec-deps/unwritten; nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader
$R/gpu-stats.sh e444c7805 fb2b426b4 > $D/logs/stats.txt 2>&1
BIN=gemmcheck $R/gpu-stats.sh e444c7805 fb2b426b4 > $D/logs/check.txt 2>&1
$R/gpu-sweep.sh fixpr 10 e444c7805 fb2b426b4 8bd668a17
