#!/bin/bash
# cmpup2.sh TAG: a second series of cmpup.sh (empty DTD tasks on one core, 12 interleaved runs of the three builds)
P=$HOME/py-parsec-deps/perf-cause
uptime; $P/run/compare.sh $1 12 e4db313f1 4faba33c0 97efbd4db; uptime
