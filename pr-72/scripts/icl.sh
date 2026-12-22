#!/bin/bash
D=$HOME/py-parsec-deps/unwritten; for l in icl iclfix; do $D/build.sh $l-debug $D/src/$l Debug; $D/t.sh $l-debug cpu 2>&1 | grep "^==\|tile_version\|exit\|ssert\|rror"; done
