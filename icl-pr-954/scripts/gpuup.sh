#!/bin/bash
# gpuup.sh TAG REPEATS LABEL...: on one GPU, the failed checks by kind of the split PRs' tests
D=$HOME/py-parsec-deps/unwritten; T=$1; R=$2; shift 2
nvidia-smi --query-gpu=index,name,utilization.gpu --format=csv,noheader | tr '\n' ';'; uptime
$D/countup.sh gpu $R "$@" > $D/logs/countup.$T.csv 2> $D/logs/countup.$T.err
uptime; echo "$T done: $(wc -l < $D/logs/countup.$T.csv) lines"
