#!/bin/bash
D=$HOME/py-parsec-deps/unwritten; for l in base fix; do $D/suite.sh $l-debug gpu4 -R "managed|device_config" -j1; done
