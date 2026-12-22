#!/bin/bash
# testup.sh NODE TAG REPEATS LABEL...: on a CPU node, the failed checks of the split PRs' tests (CPU)
N=$1; T=$2; R=$3; shift 3; D=$HOME/py-parsec-deps/unwritten
srun --immediate=600 -w $N -n1 -c20 --time=20 $D/countup.sh cpu $R "$@" 2> $D/logs/countup.$T.err | grep -v "^srun" > $D/logs/countup.$T.csv; echo "$T done: $(wc -l < $D/logs/countup.$T.csv) lines"
