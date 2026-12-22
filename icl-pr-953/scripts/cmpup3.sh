#!/bin/bash
# cmpup3.sh TAG: empty DTD tasks on one core, 12 interleaved runs: upstream master e4db313f1, the ordering-only branch
# 4faba33c0 (control) and 1bef44225, the head of ICLDisco/parsec#953
P=$HOME/py-parsec-deps/perf-cause
uptime; $P/run/compare.sh $1 12 e4db313f1 4faba33c0 1bef44225; uptime
