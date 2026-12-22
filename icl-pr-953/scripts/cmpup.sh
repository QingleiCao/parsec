#!/bin/bash
# cmpup.sh: empty DTD tasks on one core (phase3.c), 12 interleaved runs of upstream master e4db313f1, the
# ordering-only branch 4faba33c0 and the write-back branch 97efbd4db
P=$HOME/py-parsec-deps/perf-cause
while [ ! -x $P/bin/phase3-97efbd4db ]; do sleep 5; done; sleep 3
uptime; $P/run/compare.sh up 12 e4db313f1 4faba33c0 97efbd4db; uptime
