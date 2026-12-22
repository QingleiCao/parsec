#!/bin/bash
# whichgemm.sh LABEL: do the two GPU benchmarks call the functions that the head of ICLDisco/parsec#953 adds?
# (breakpoint hit counts in the optimized build LABEL, one GEMM of 2 passes and one run of empty GPU tasks)
D=$HOME/py-parsec-deps/perf-cause; source $D/run/genv.sh; export DEBUGINFOD_URLS=; cd /tmp
cat > /tmp/whichgemm.$$.gdb <<'G'
set pagination off
set breakpoint pending on
set confirm off
break parsec_data_mark_modified_from_copy
commands
silent
echo HIT parsec_data_mark_modified_from_copy\n
continue
end
break parsec_data_mark_modified
commands
silent
echo HIT parsec_data_mark_modified\n
continue
end
break parsec_dtd_data_flush_all
commands
silent
echo HIT parsec_dtd_data_flush_all (a function the benchmarks do call: the breakpoints work)\n
continue
end
run
G
for L in "$@"; do
  for cmd in "gemm-cuda-$L -M 8192 -N 8192 -K 8192 -m 1024 -n 1024 -k 1024 -t 1" "noop-cuda-$L 8 50000 256 3 8192"; do echo "== $cmd"
    timeout 150 gdb -q -batch -iex "set debuginfod enabled off" -x /tmp/whichgemm.$$.gdb --args $D/gpu/bin/$cmd > /tmp/whichgemm.$$.out 2>&1; echo "gdb exit $?"
    grep "^HIT" /tmp/whichgemm.$$.out | sort | uniq -c; grep -c "^HIT parsec_data_mark" /tmp/whichgemm.$$.out; tail -1 /tmp/whichgemm.$$.out | cut -c1-120; done; done
rm -f /tmp/whichgemm.$$.gdb /tmp/whichgemm.$$.out
