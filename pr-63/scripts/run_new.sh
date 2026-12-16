#!/bin/bash
# usage: run_new.sh <build-suffix> <iterations> [timeout s]; runs the bundle new/changed ctests N times, serially
W=~/pr_easy_fixes; b=$1; N=$2; TO=${3:-300}
source ~/issue_triage_2026-12-07/env.sh
re=$(sed 's/[][\\.^$*+?(){}|]/\\&/g' $W/new_tests.txt | sed 's/.*/^&$/' | paste -sd'|')
mkdir -p $W/results/new-$b
for k in $(seq 1 $N); do
  (cd $W/build-$b && ctest -R "$re" --timeout $TO -j1 --output-on-failure > $W/results/new-$b/iter$k.log 2>&1)
done
# summary: test -> passes/N
grep -hE "^ *[0-9]+/[0-9]+ Test +#[0-9]+: " $W/results/new-$b/iter*.log | sed -E 's/^.*Test +#[0-9]+: ([^ ]+) .*\.\.\.+ *\**([A-Za-z]+).*/\1 \2/' | sort | uniq -c > $W/results/new-$b/summary.txt
echo "done $b"
