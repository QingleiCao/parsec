dsl/dtd/recv_inplace:mp:3:mode2:fetch:even failed once in ctest-full-bdbg.log (master, Debug).
Reruns, ctest -R '^dsl/dtd/recv_inplace:mp:3:mode2:fetch:even$' --timeout 120 --output-on-failure:
  recv_inplace-{bdbg,dbg}-run1..10.log : 10 consecutive runs per build (bdbg 1 fail, dbg 5 fail)
  recv_inplace-alt-{bdbg,dbg}-run1..30.log : 30 runs per build, the two builds alternating
  recv_inplace_alt_summary.txt : 5/30 fail on each build
Every failure is the test's coverage check: "the memory of the matrix was never in use when a
version came in, with a slow reader on the owner" (a timing it needs did not happen).
