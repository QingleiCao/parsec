start 15:53:19 load 1.71 2.75 6.39
end 15:54:06 load 1.61 2.56 6.13
command (from ~/pr_easy_fixes, after `source ~/issue_triage_2026-12-07/env.sh`):
for r in $(seq 1 15); do for b in brel rel; do
  build-$b/tests/runtime/scheduling/schedmicro -t 3 -l 64 -n 4096 -c 36 -- \
    --mca runtime_keep_highest_priority_task 1 --mca mca_sched lfq > $d/${b}_r$r.log 2>&1
done; done
ns/task = Avg column of the row "64 4096" / 262144 (make_results.py, sched_ns)
