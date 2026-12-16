stress_disable_llp_<build>_<k>.log: 10 runs per build of
  (cd build-<b> && ctest -R '^runtime/cuda/stress:gpu:capped:disable:llp$' --timeout 120 --output-on-failure)
  The test exists only in the Debug builds (bdbg: master, dbg: this branch); the Release builds report "No tests were found".
  Result: bdbg 10/10 SegFault at 0xdeadbf4f in __parsec_reschedule -> __parsec_schedule; dbg 10/10 Passed.
broadcast_rel.log: ctest -R '^dsl/dtd/broadcast:mp:chain:list$' --output-on-failure in build-rel;
  the entry runs `mpiexec -n 70`, which exceeds the 36 slots of methane: mpiexec refuses to start (same in build-brel).
