#!/bin/bash
# which2.sh BUILD: as which.sh, for the head 1bef44225 of ICLDisco/parsec#953: the function that counts a write-back is
# parsec_data_mark_modified_from_copy(), and parsec_data_mark_modified() counts a write of the application
source $HOME/py-parsec-deps/pypi-0.1.0/run/env.sh
for x in $(compgen -e | grep -E '^(SLURM|PMIX|PMI)_'); do unset $x; done
export PARSEC_MCA_device_cuda_memory_use=20 DEBUGINFOD_URLS=
B=${1:-up3-debug}
cat > /tmp/which.$$.gdb <<'G'
set pagination off
set breakpoint pending on
set confirm off
break remote_dep_nothread_memcpy
commands
silent
printf "HIT queued copy, action %d (DEP_MEMCPY is %d), thread %d\n", item->action, DEP_MEMCPY, $_thread
continue
end
break remote_dep_inline_reshape
commands
silent
printf "HIT inline copy pin_dst=%d\n", pin_dst
continue
end
break parsec_data_mark_modified_from_copy
commands
silent
echo HIT written_back\n
continue
end
break parsec_data_mark_modified
commands
silent
echo HIT application_write\n
continue
end
run
G
for a in "" "--mca runtime_comm_thread_multiple 0"; do echo "== $B mode '${a:-default}'"
  timeout 100 gdb -q -batch -iex "set debuginfod enabled off" -x /tmp/which.$$.gdb --args $HOME/py-parsec-deps/unwritten/build/$B/tests/runtime/cuda/gpu_writeback_version $a > /tmp/which.$$.out 2>&1
  echo "gdb exit $?"; grep "^HIT" /tmp/which.$$.out | sort | uniq -c; grep -c . /tmp/which.$$.out; tail -3 /tmp/which.$$.out | cut -c1-200; done
rm -f /tmp/which.$$.gdb /tmp/which.$$.out
