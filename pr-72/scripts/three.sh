#!/bin/bash
D=$HOME/py-parsec-deps/unwritten; for l in base naive fix; do $D/build.sh $l-debug $D/src/$l Debug; done
for l in base naive fix; do for w in cpu gpu; do $D/t.sh $l-debug $w 2>&1 | grep "^==\|tile_version\|exit\|ssert\|rror"; done; done
