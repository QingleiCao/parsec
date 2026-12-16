#!/bin/bash
for g in sched dtd ptg device build; do
  ~/pr_split/scripts/build.sh $g Release rel
  ~/pr_split/scripts/build.sh $g Debug dbg
done
echo "BUILD_ALL_DONE $(date -Is)"
