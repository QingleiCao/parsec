#!/bin/bash
D=$HOME/py-parsec-deps/unwritten; for l in base fix; do $D/suite.sh $l-debug gpu2 -R "gpu_memory_pressure|war_loop|dtd.*gpu" -j1 > $D/logs/$l.gpu2.out 2>&1; done
