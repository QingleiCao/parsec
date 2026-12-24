#
# Copyright (c) 2026      The University of Tennessee and The University
#                         of Tennessee Research Foundation.  All rights
#                         reserved.
#
# Every test here opts in to the QPU layer with device_qpu_enabled and runs on
# the mock backend, on a backend of its own that drives nothing, or on the
# adapter backend with the adapter of the tests beside it. Delays are
# kept at or below 100 ms, except where a test is about a job that outlasts
# something else.

if(PARSEC_HAVE_QPU)
  # Register a QPU test. A completion that never comes is a hang, so every
  # one of them has a timeout.
  function(qpu_addtest name)
    parsec_addtest_cmd(${name} ${ARGN})
    set_tests_properties(${name} PROPERTIES TIMEOUT 180)
  endfunction(qpu_addtest)

  # A test of qpu_bind that also has limits on the wall clock (-t, -w and -D,
  # before the "--"). They tell a rule that waits for nothing from one that does
  # not, but a busy node misses them with nothing wrong in PaRSEC. So they are
  # taken out here, and the test keeps its checks on counters and results. With
  # PARSEC_QPU_TIMING_TESTS they stay, and the test runs alone.
  option(PARSEC_QPU_TIMING_TESTS "Keep the wall-clock limits of the QPU tests (needs a quiet node)" OFF)
  mark_as_advanced(PARSEC_QPU_TIMING_TESTS)
  function(qpu_addtest_timed name)
    set(_args ${ARGN})
    if(NOT PARSEC_QPU_TIMING_TESTS)
      set(_args)
      set(_skip OFF)
      set(_options ON)
      foreach(_arg IN LISTS ARGN)
        if(_arg STREQUAL "--")
          set(_options OFF)
        endif()
        if(_skip)
          set(_skip OFF)
        elseif(_options AND _arg MATCHES "^-[twD]$")
          set(_skip ON)
        else()
          list(APPEND _args "${_arg}")
        endif()
      endforeach()
    endif()
    qpu_addtest(${name} ${_args})
    if(PARSEC_QPU_TIMING_TESTS)
      set_tests_properties(${name} PROPERTIES RUN_SERIAL ON)
    endif()
  endfunction(qpu_addtest_timed)

  set(_qpu -- --mca device_qpu_enabled 1)

  add_test(NAME runtime/qpu/no_hardware_in_tests
           COMMAND ${CMAKE_COMMAND} -DTESTS_DIR=${PROJECT_SOURCE_DIR}/tests
                   -P ${PROJECT_SOURCE_DIR}/tests/runtime/qpu/check_no_hardware.cmake)
  # That script, given definitions that break its rules: it has to refuse each.
  add_test(NAME runtime/qpu/no_hardware_in_tests:itself
           COMMAND ${CMAKE_COMMAND} -DSCRIPT=${PROJECT_SOURCE_DIR}/tests/runtime/qpu/check_no_hardware.cmake
                   -DWORK=${PROJECT_BINARY_DIR}/tests/runtime/qpu/no_hardware_selftest
                   -P ${PROJECT_SOURCE_DIR}/tests/runtime/qpu/check_no_hardware_selftest.cmake)

  # A backend that drives, or says it drives, a quantum device is refused;
  # one that does not exist is not replaced by another; and the same task
  # runs when the mock is asked for.
  qpu_addtest(runtime/qpu/hardware_guard ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_guard
              ${_qpu} --mca device_qpu_backend guard_physical)
  qpu_addtest(runtime/qpu/hardware_guard:late ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_guard
              ${_qpu} --mca device_qpu_backend guard_late)
  qpu_addtest(runtime/qpu/hardware_guard:unknown ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_guard
              ${_qpu} --mca device_qpu_backend guard_missing)
  qpu_addtest(runtime/qpu/hardware_guard:control ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_guard
              ${_qpu} --mca device_qpu_backend mock)
  # In a list of QPUs, one backend that may not be used takes the others with
  # it: the mock that is listed first is not opened either.
  qpu_addtest(runtime/qpu/hardware_guard:list ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_guard
              ${_qpu} --mca device_qpu_backend guard_physical --mca device_qpu_devices "mock|guard_physical")
  qpu_addtest(runtime/qpu/hardware_guard:list:unknown ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_guard
              ${_qpu} --mca device_qpu_backend guard_missing --mca device_qpu_devices "mock|guard_missing")
  # The same refusal from a test registered without parsec_addtest_cmd, which
  # sets the environment of its tests, ...
  add_test(NAME runtime/qpu/hardware_guard:plain
           COMMAND ${CMAKE_COMMAND} -DREPEAT=1 -P ${PROJECT_SOURCE_DIR}/tests/runtime/qpu/repeat_test.cmake --
                   ${PROJECT_BINARY_DIR}/tests/runtime/qpu/qpu_guard
                   -- --mca device_qpu_enabled 1 --mca device_qpu_backend guard_physical)
  set_tests_properties(runtime/qpu/hardware_guard:plain PROPERTIES TIMEOUT 180)
  # ... and both again, run by ctest from an environment that allows hardware,
  # as a shell left from a run on a device would: every test of the project
  # sets device_qpu_allow_hardware to 0 for itself (tests/CMakeLists.txt).
  add_test(NAME runtime/qpu/hardware_guard:environment
           COMMAND ${CMAKE_COMMAND} -DCTEST=${CMAKE_CTEST_COMMAND} -DTESTS=${PROJECT_BINARY_DIR}/tests
                   -P ${PROJECT_SOURCE_DIR}/tests/runtime/qpu/hardware_guard_environment.cmake)
  set_tests_properties(runtime/qpu/hardware_guard:environment PROPERTIES TIMEOUT 300)

  # The QPU as a device: none unless asked for; one on every rank when it is;
  # a backend on the rank that owns it and nowhere else; and a quantum task on
  # any other rank is refused.
  qpu_addtest(runtime/qpu/discovery ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_discovery ${_qpu})
  qpu_addtest(runtime/qpu/discovery:off ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_discovery -x)
  # No task at all: the backend that was opened with the device is closed unused.
  qpu_addtest(runtime/qpu/discovery:idle ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_discovery -i ${_qpu})
  qpu_addtest(runtime/qpu/discovery:noowner ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_discovery -o -2
              ${_qpu} --mca device_qpu_owner_rank 5)

  # CPU, GPU and QPU incarnations in one task graph over the same tiles: what
  # an accelerator wrote is read by a quantum task, and what the quantum task
  # wrote is read by an accelerator. Without a CUDA device the CPU bodies of
  # the same task classes stand in.
  qpu_addtest(runtime/qpu/cpu_gpu_qpu ${SHM_TEST_CMD_LIST} runtime/qpu/cpu_gpu_qpu -n 16 -q 1
              ${_qpu} --mca device_qpu_mock_delay uniform:200:5000)
  # The same with three QPUs: the quantum task of a chain runs on whichever
  # has a place, between the same two accelerator tasks.
  qpu_addtest(runtime/qpu/cpu_gpu_qpu:qpus ${SHM_TEST_CMD_LIST} runtime/qpu/cpu_gpu_qpu -n 16 -q 3
              ${_qpu} --mca device_qpu_mock_delay uniform:200:5000 --mca device_qpu_devices "mock|mock|mock")
  # What a QPU prints with device_show_statistics: the tasks it ran. The
  # device layer prints its table first and sets its counts back to zero, so
  # the QPU has to have counted them itself.
  # The run has to succeed and to print the line: repeat_test.cmake checks both.
  add_test(NAME runtime/qpu/cpu_gpu_qpu:statistics
           COMMAND ${CMAKE_COMMAND} -DREPEAT=1 "-DEXPECT=QPU 0, qpu[(]mock[)] on rank 0: 16 task[(]s[)], 16 job[(]s[)] at the backend"
                   -P ${PROJECT_SOURCE_DIR}/tests/runtime/qpu/repeat_test.cmake --
                   ${PROJECT_BINARY_DIR}/tests/runtime/qpu/cpu_gpu_qpu -n 16 -q 1
                   -- --mca device_qpu_enabled 1 --mca device_show_statistics 1)
  set_tests_properties(runtime/qpu/cpu_gpu_qpu:statistics PROPERTIES TIMEOUT 180)
  # The same line of each of two QPUs, with every block naming one in turn:
  # 12 of the 24 tasks each, whichever thread gets to them first.
  add_test(NAME runtime/qpu/multi:named:statistics
           COMMAND ${CMAKE_COMMAND} -DREPEAT=1
                   "-DEXPECT=QPU 0, qpu0[(]mock[)] on rank 0: 12 task[(]s[)], 12 job[(]s[)] at the backend.*QPU 1, qpu1[(]mock[)] on rank 0: 12 task[(]s[)], 12 job[(]s[)] at the backend"
                   -P ${PROJECT_SOURCE_DIR}/tests/runtime/qpu/repeat_test.cmake --
                   ${PROJECT_BINARY_DIR}/tests/runtime/qpu/qpu_multi -n 12 -l 2 -P turn
                   -- --mca device_qpu_enabled 1 --mca device_qpu_max_outstanding 2 --mca device_qpu_mock_slots 2
                   --mca device_qpu_mock_delay uniform:200:5000 --mca device_show_statistics 1
                   --mca device_qpu_devices "mock|mock")
  set_tests_properties(runtime/qpu/multi:named:statistics PROPERTIES TIMEOUT 180)
  if(PARSEC_HAVE_CUDA)
    qpu_addtest(runtime/qpu/cpu_gpu_qpu:gpu ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/qpu/cpu_gpu_qpu -g -n 16 -q 1
                ${_qpu} --mca device_cuda_enabled 1 --mca device_qpu_mock_delay uniform:200:5000)
    qpu_addtest(runtime/qpu/cpu_gpu_qpu:gpu:qpus ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/qpu/cpu_gpu_qpu -g -n 16 -q 3
                ${_qpu} --mca device_cuda_enabled 1 --mca device_qpu_mock_delay uniform:200:5000
                --mca device_qpu_devices "mock|mock|mock")
    # Two device components that both give modules: every device of both is there.
    qpu_addtest(runtime/qpu/discovery:gpu ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/qpu/qpu_discovery -g 1
                ${_qpu} --mca device_cuda_enabled 1)
  endif(PARSEC_HAVE_CUDA)

  # What a body may not submit: each case is refused, and the run goes on.
  qpu_addtest(runtime/qpu/misuse ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_misuse ${_qpu})

  # The sampler and the mock backend, without the runtime.
  qpu_addtest(runtime/qpu/sampler ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_sampler_test)
  qpu_addtest(runtime/qpu/mock ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_mock_test)
  # Circuits as OpenQASM 3 text: written and read back, and read as Qiskit writes them.
  # The texts are kept (-o) for a reader that is not the component's: the
  # adapter of tools/qpu for CUDA-Q has one, checked against them below.
  qpu_addtest(runtime/qpu/qasm ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_qasm_test -o runtime/qpu/qasm_texts)
  set_tests_properties(runtime/qpu/qasm PROPERTIES FIXTURES_SETUP qpu_qasm_texts)

  # Submission, asynchronous completion, dependency release. Every fifth job
  # is empty.
  qpu_addtest(runtime/qpu/chain ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_chain -n 32 -l 3 -e 5
              ${_qpu} --mca device_qpu_mock_delay uniform:200:5000)
  qpu_addtest(runtime/qpu/chain:dtd ${SHM_TEST_CMD_LIST} runtime/qpu/dtd_qpu_chain -n 32
              ${_qpu} --mca device_qpu_mock_delay const:20000)
  # A DTD class with a CPU and a QPU chore, added in either order: the body
  # of the chore the device layer selected runs, the QPU's when the context
  # has a QPU, the CPU's when it has none.
  qpu_addtest(runtime/qpu/mixed:dtd ${SHM_TEST_CMD_LIST} runtime/qpu/dtd_qpu_mixed -n 8 -x qpu ${_qpu})
  qpu_addtest(runtime/qpu/mixed:dtd:cpufirst ${SHM_TEST_CMD_LIST} runtime/qpu/dtd_qpu_mixed -n 8 -c -x qpu ${_qpu})
  qpu_addtest(runtime/qpu/mixed:dtd:noqpu ${SHM_TEST_CMD_LIST} runtime/qpu/dtd_qpu_mixed -n 8 -x cpu)
  qpu_addtest(runtime/qpu/mixed:dtd:noqpu:cpufirst ${SHM_TEST_CMD_LIST} runtime/qpu/dtd_qpu_mixed -n 8 -c -x cpu)
  # The QPU chore is taken away again, with a QPU in the context.
  qpu_addtest(runtime/qpu/mixed:dtd:trimmed ${SHM_TEST_CMD_LIST} runtime/qpu/dtd_qpu_mixed -n 8 -t ${_qpu})
  # The same chains with a quantum task whose body is not of the QPU type.
  qpu_addtest(runtime/qpu/chain:cputype ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_chain_cputype -n 32 -l 3 -e 5
              ${_qpu} --mca device_qpu_mock_delay uniform:200:5000)

  # Completion order: the dependents follow the order the jobs finish in.
  qpu_addtest(runtime/qpu/order:reverse ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_chain -n 12 -l 1 -O reverse
              ${_qpu} --mca device_qpu_max_outstanding 12 --mca device_qpu_mock_slots 12)
  qpu_addtest(runtime/qpu/order:random ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_chain -n 12 -l 1 -O random
              ${_qpu} --mca device_qpu_max_outstanding 12 --mca device_qpu_mock_slots 12)

  # Several outstanding tasks under a limit: far more tasks than the limit,
  # which has to be reached and never passed.
  qpu_addtest(runtime/qpu/capacity ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_chain -n 64 -l 1 -c 6
              ${_qpu} --mca device_qpu_max_outstanding 6 --mca device_qpu_mock_slots 3
              --mca device_qpu_mock_delay const:20000)

  # The same with a minimum time between two submissions: the limit is still
  # reached, and no two jobs get to the backend closer than that. The jobs are
  # long next to the interval, so that the fourth is in before the first ends
  # even when the progress thread is kept waiting for a core.
  qpu_addtest(runtime/qpu/capacity:interval ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_chain -n 24 -l 1 -c 4
              ${_qpu} --mca device_qpu_max_outstanding 4 --mca device_qpu_mock_slots 4
              --mca device_qpu_mock_delay const:60000 --mca device_qpu_submit_interval 5)

  # Classical work while a job is outstanding, with all workers and with one.
  qpu_addtest(runtime/qpu/overlap ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_overlap -d 400000
              ${_qpu} --mca device_qpu_mock_delay const:400000)
  qpu_addtest(runtime/qpu/overlap:1worker ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_overlap -t 1 -d 400000
              ${_qpu} --mca device_qpu_mock_delay const:400000)
  # These two measure a run against the length of its job. Every process binds
  # its first worker to the first core, so a test running beside them takes
  # time from the one worker: they run alone.
  set_tests_properties(runtime/qpu/overlap runtime/qpu/overlap:1worker PROPERTIES RUN_SERIAL TRUE)

  # Termination with tasks outstanding.
  qpu_addtest(runtime/qpu/termination ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_termination -n 8 -d 100000
              ${_qpu} --mca device_qpu_mock_delay const:100000)
  qpu_addtest(runtime/qpu/termination:two ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_termination -2 -n 8 -d 300000
              ${_qpu} --mca device_qpu_mock_delay const:300000)
  qpu_addtest(runtime/qpu/termination:loop ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_termination -L 50 -n 6 -d 2000
              ${_qpu} --mca device_qpu_mock_delay const:2000)
  if( MPI_C_FOUND )
    qpu_addtest(runtime/qpu/termination:dynamic ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_termination_dynamic -n 8 -d 100000
                ${_qpu} --mca device_qpu_mock_delay const:100000)
  endif( MPI_C_FOUND )

  # A result written into a second tile. With MPI calls from one thread
  # (":queued") the completion of the quantum task waits for that copy; so it
  # does with several QPUs, and with the QPU on the last of several ranks.
  qpu_addtest(runtime/qpu/writeback ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_writeback -L 5 ${_qpu})
  if( MPI_C_FOUND )
    qpu_addtest(runtime/qpu/writeback:queued ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_writeback -L 5
                ${_qpu} --mca runtime_comm_thread_multiple 0)
    qpu_addtest(runtime/qpu/writeback:queued:multi ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_writeback -L 5
                ${_qpu} --mca runtime_comm_thread_multiple 0 --mca device_qpu_devices "mock|mock|mock")
    foreach(_np 2 4)
      qpu_addtest(runtime/qpu/writeback:queued:mp:${_np} ${MPI_TEST_CMD_LIST} ${_np} runtime/qpu/qpu_writeback -L 5 -q 99
                  ${_qpu} --mca runtime_comm_thread_multiple 0 --mca device_qpu_owner_rank -1)
    endforeach()
  endif( MPI_C_FOUND )

  # Races between submission, completion and sleep: many tasks, no delay or
  # next to none, with all workers, with one, and with two virtual processes.
  qpu_addtest(runtime/qpu/stress ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_chain -n 400 -l 5
              ${_qpu} --mca device_qpu_mock_delay const:0 --mca device_qpu_max_outstanding 16 --mca device_qpu_mock_slots 16)
  qpu_addtest(runtime/qpu/stress:jitter ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_chain -n 400 -l 5
              ${_qpu} --mca device_qpu_mock_delay uniform:0:300)
  qpu_addtest(runtime/qpu/stress:1worker ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_chain -n 400 -l 5
              ${_qpu} --mca device_qpu_mock_delay const:0 --mca runtime_num_cores 1)
  # One virtual process per socket: more than one where there are several sockets.
  qpu_addtest(runtime/qpu/stress:vp ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_chain -n 400 -l 5
              ${_qpu} --mca device_qpu_mock_delay uniform:0:300 --mca runtime_vpmap hwloc)

  # Jobs that fail, hang, are refused, lose their reply or report their end
  # twice; a backend that is down for a while, or for good; circuits the
  # backend cannot run. As many slots as jobs outstanding, so that a job that
  # hangs never keeps another one waiting past the time-out.
  set(_qpu_fail ${_qpu} --mca device_qpu_mock_delay const:2000 --mca device_qpu_mock_slots 8
                --mca device_qpu_job_timeout 250 --mca device_qpu_retry_backoff 2)
  qpu_addtest(runtime/qpu/failure ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_failure -n 40 -m mixed ${_qpu_fail})
  qpu_addtest(runtime/qpu/failure:noretry ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_failure -n 20 -m mixed
              ${_qpu_fail} --mca device_qpu_max_retries 0)
  qpu_addtest(runtime/qpu/failure:once ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_failure -n 16 -m once ${_qpu_fail})
  qpu_addtest(runtime/qpu/failure:always ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_failure -n 16 -m always ${_qpu_fail})
  qpu_addtest(runtime/qpu/failure:timeout ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_failure -n 8 -m timeout ${_qpu_fail})
  qpu_addtest(runtime/qpu/failure:ambiguous ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_failure -n 24 -m ambiguous ${_qpu_fail})
  qpu_addtest(runtime/qpu/failure:down:short ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_failure -n 16 -m down:short
              ${_qpu} --mca device_qpu_mock_delay const:2000 --mca device_qpu_unavailable_timeout 5000
              --mca device_qpu_retry_backoff 5)
  qpu_addtest(runtime/qpu/failure:down:long ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_failure -n 16 -m down:long
              ${_qpu} --mca device_qpu_mock_delay const:2000 --mca device_qpu_unavailable_timeout 200
              --mca device_qpu_retry_backoff 5)
  qpu_addtest(runtime/qpu/failure:rejected ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_failure -n 16 -m rejected
              ${_qpu} --mca device_qpu_mock_max_qubits 3)
  # An outage that lasted past the time-out, then a second taskpool that is
  # refused three times and has to end well all the same.
  qpu_addtest(runtime/qpu/failure:down:twice ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_failure -n 16 -m down:twice
              ${_qpu} --mca device_qpu_mock_delay const:2000 --mca device_qpu_unavailable_timeout 200
              --mca device_qpu_retry_backoff 5)
  # The backend takes a job and never says so: the job has to be gone from
  # it before the task that owns its inputs completes.
  qpu_addtest(runtime/qpu/failure:lost:down ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_failure -n 16 -m lost:down
              ${_qpu} --mca device_qpu_mock_delay const:2000 --mca device_qpu_unavailable_timeout 200
              --mca device_qpu_retry_backoff 5)
  # Every kind of answer to a submission, with a minimum time between two
  # submissions: it holds whatever the backend answered.
  qpu_addtest(runtime/qpu/failure:interval ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_failure -n 20 -m mixed
              ${_qpu_fail} --mca device_qpu_submit_interval 3)

  # Tasks whose circuits share a job. One job at a time at the backend: the
  # tasks that wait go four by four.
  set(_qpu_one -- --mca device_qpu_enabled 1 --mca device_qpu_max_outstanding 1 --mca device_qpu_mock_slots 1
               --mca device_qpu_mock_job_delay const:2000)
  qpu_addtest(runtime/qpu/coalesce ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_coalesce -n 17
              ${_qpu_one} --mca device_qpu_max_batch 4)
  # The same with tasks that have no priority: they are taken as they arrived.
  qpu_addtest(runtime/qpu/coalesce:arrival ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_coalesce -n 17 -p 0
              ${_qpu_one} --mca device_qpu_max_batch 4)
  # The same with no sharing allowed, and with a backend that takes two circuits per job.
  qpu_addtest(runtime/qpu/coalesce:off ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_coalesce -n 17 ${_qpu_one})
  qpu_addtest(runtime/qpu/coalesce:cap ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_coalesce -n 17
              ${_qpu_one} --mca device_qpu_max_batch 4 --mca device_qpu_mock_max_circuits 2)
  # A place at the backend for every task: nobody shares, whatever is allowed.
  qpu_addtest(runtime/qpu/coalesce:spare ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_coalesce -n 6
              ${_qpu} --mca device_qpu_max_outstanding 8 --mca device_qpu_mock_slots 8 --mca device_qpu_max_batch 8)
  # Two places for thirteen tasks: seven and six, not eight and five.
  qpu_addtest(runtime/qpu/coalesce:spread ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_coalesce -n 14
              ${_qpu} --mca device_qpu_max_outstanding 3 --mca device_qpu_mock_slots 3 --mca device_qpu_max_batch 8)
  # Places to spare and a minimum time between two submissions: each submission takes all it may.
  qpu_addtest(runtime/qpu/coalesce:interval ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_coalesce -n 9
              ${_qpu} --mca device_qpu_max_outstanding 8 --mca device_qpu_mock_slots 8 --mca device_qpu_max_batch 4
              --mca device_qpu_submit_interval 5)
  # A job of several tasks that fails: each of them is retried alone, and
  # the one whose circuit always fails takes nobody with it a second time.
  qpu_addtest(runtime/qpu/coalesce:fail ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_coalesce -n 17 -f 8
              ${_qpu_one} --mca device_qpu_max_batch 4)
  qpu_addtest(runtime/qpu/coalesce:fail:always ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_coalesce -n 17 -F 8
              ${_qpu_one} --mca device_qpu_max_batch 4)
  # Two tasks of a higher priority arrive while the job that fails is at the
  # backend: they go next, and the tasks that failed are not taken along.
  qpu_addtest(runtime/qpu/coalesce:fail:overtaken ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_coalesce -n 19 -f 8 -w 2
              ${_qpu_one} --mca device_qpu_max_batch 4)
  # ... and with no retry allowed, each of them completes as failed.
  qpu_addtest(runtime/qpu/coalesce:fail:noretry ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_coalesce -n 17 -f 8
              ${_qpu_one} --mca device_qpu_max_batch 4 --mca device_qpu_max_retries 0)
  # Tasks that ask for different numbers of shots do not share a job: a job
  # ends where the number changes, and nobody is taken from further back.
  qpu_addtest(runtime/qpu/coalesce:shots ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_coalesce -n 33 -a
              ${_qpu_one} --mca device_qpu_max_batch 8)
  # A job that somebody at the provider cancels: its tasks say so, and are not tried again.
  qpu_addtest(runtime/qpu/coalesce:cancelled ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_coalesce -n 17 -c 8
              ${_qpu_one} --mca device_qpu_max_batch 4)
  # The time a job may take is that of a job of one task for each task it
  # carries: jobs of four circuits of 60 ms end well under a limit of 200 ms.
  qpu_addtest(runtime/qpu/coalesce:deadline ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_coalesce -n 9 -d 60000
              ${_qpu_one} --mca device_qpu_max_batch 4 --mca device_qpu_job_timeout 200)
  # Many tasks that arrive as they come, on two places.
  qpu_addtest(runtime/qpu/coalesce:stress ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_coalesce -n 600 -m free -d 100
              ${_qpu} --mca device_qpu_max_outstanding 2 --mca device_qpu_mock_slots 2 --mca device_qpu_max_batch 16
              --mca device_qpu_mock_job_delay const:300)

  # Jobs of several tasks through everything that can happen to a job: a
  # backend that takes every other submission, answers that are lost, jobs that are
  # refused, that end with no result, that are cancelled at the provider,
  # that hang until they are cancelled here, and ends reported twice. Two
  # places at the backend, jobs of up to eight tasks. The kinds that are
  # drawn per circuit are also given one evaluation by its key (that of
  # task k is k * 2^32), so that each of them is sure to happen.
  set(_qpu_two -- --mca device_qpu_enabled 1 --mca device_qpu_max_outstanding 2 --mca device_qpu_mock_slots 2
               --mca device_qpu_max_batch 8 --mca device_qpu_mock_job_delay const:300 --mca device_qpu_retry_backoff 2)
  qpu_addtest(runtime/qpu/coalesce:down ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_coalesce -n 300 -x -d 100
              ${_qpu_two} --mca device_qpu_mock_faults unavailable:every=2)
  qpu_addtest(runtime/qpu/coalesce:lost ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_coalesce -n 300 -x -d 100
              ${_qpu_two} --mca device_qpu_mock_faults lost:every=3)
  qpu_addtest(runtime/qpu/coalesce:mixed ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_coalesce -n 300 -x -d 100
              ${_qpu_two} --mca device_qpu_mock_faults cancelled:key=644245094400,duplicate:key=648540061696,reject:every=7,noresult:p=0.03,fail:p=0.03,duplicate:p=0.05,unavailable:every=5,cancelled:p=0.02)
  qpu_addtest(runtime/qpu/coalesce:timeout ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_coalesce -n 120 -x -d 100
              ${_qpu_two} --mca device_qpu_mock_faults hang:key=214748364800,late:key=219043332096,hang:p=0.02,late:p=0.02 --mca device_qpu_job_timeout 30)
  # The backend takes one job and is out of reach from then on, for longer
  # than the service waits: the tasks of the job that was being asked for,
  # and those that wait, complete as unavailable, and that job is taken back.
  qpu_addtest(runtime/qpu/coalesce:unavailable ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_coalesce -n 17 -u
              ${_qpu_one} --mca device_qpu_max_batch 4 --mca device_qpu_unavailable_timeout 60 --mca device_qpu_retry_backoff 2)

  # The service stopped with a job of four tasks at the backend and twelve
  # tasks waiting: sixteen tasks given up, none completed.
  qpu_addtest(runtime/qpu/coalesce:abandoned ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_coalesce -n 17 -A -d 100000
              ${_qpu_one} --mca device_qpu_max_batch 4)
  # The same while the job of four tasks is being asked for and its answer is lost.
  qpu_addtest(runtime/qpu/coalesce:abandoned:asked ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_coalesce -n 17 -A -u
              ${_qpu_one} --mca device_qpu_max_batch 4 --mca device_qpu_retry_backoff 2)
  # Fifty taskpools one after the other whose tasks are completed four by four.
  qpu_addtest(runtime/qpu/termination:loop:coalesce ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_termination -L 50 -n 9 -d 2000
              ${_qpu} --mca device_qpu_mock_delay const:500 --mca device_qpu_max_outstanding 1 --mca device_qpu_mock_slots 1
              --mca device_qpu_max_batch 4)

  # The benchmark of experiments E1 and E2, small: the QPU body with jobs of
  # no time and of 2 ms; the same graph with an empty CPU body; a CPU body
  # that holds its worker for 2 ms; and the same work without the runtime.
  qpu_addtest(runtime/qpu/bench ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bench -n 8 -l 50 -w 20
              ${_qpu} --mca device_qpu_mock_delay const:0)
  qpu_addtest(runtime/qpu/bench:latency ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bench -n 16 -l 10
              ${_qpu} --mca device_qpu_mock_delay const:2000 --mca device_qpu_max_outstanding 16 --mca device_qpu_mock_slots 16
              --mca runtime_num_cores 2)
  qpu_addtest(runtime/qpu/bench:cpu ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bench -n 8 -l 50 -w 20)
  qpu_addtest(runtime/qpu/bench:block ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bench -n 16 -l 10 -b 2000 -- --mca runtime_num_cores 2)
  qpu_addtest(runtime/qpu/bench:sequential ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bench -n 4 -l 10 -b 2000 -A)
  # Work of 2 ms per link, longer than anything else in the run: a run that
  # does not do it ends before the least time its work can take.
  qpu_addtest(runtime/qpu/bench:work ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bench -n 4 -l 10 -w 2000
              ${_qpu} --mca device_qpu_mock_delay const:0)

  # The QPU service started and stopped many times in one process.
  qpu_addtest(runtime/qpu/restart ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_chain -I 30 -n 8 -l 2
              ${_qpu} --mca device_qpu_mock_delay uniform:0:500)

  # Several QPUs in one run. Their list separates its entries with '|' here:
  # a ';' would end the argument in a CMake list.
  #
  # Two and three QPUs of one rank that are alike: every answer is the one of
  # its inputs whichever QPU gave it, no QPU goes over its own limit, and at
  # the end each task was counted by one QPU and no QPU carries a load. Then
  # the same with tasks that name their QPU, all of them and every other
  # chain; with jobs that carry several tasks; and with the list left out,
  # where device_qpu_enabled says how many QPUs there are.
  set(_qpu_m0 -- --mca device_qpu_enabled 1 --mca device_qpu_max_outstanding 2 --mca device_qpu_mock_slots 2)
  set(_qpu_m ${_qpu_m0} --mca device_qpu_mock_delay uniform:200:5000)
  qpu_addtest(runtime/qpu/multi ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_multi -n 24 -l 3
              ${_qpu_m} --mca device_qpu_devices "mock|mock")
  qpu_addtest(runtime/qpu/multi:three ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_multi -n 24 -l 3
              ${_qpu_m} --mca device_qpu_devices "mock | mock | mock")
  qpu_addtest(runtime/qpu/multi:enabled ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_multi -n 24 -l 3
              -- --mca device_qpu_enabled 3 --mca device_qpu_max_outstanding 2 --mca device_qpu_mock_slots 2
              --mca device_qpu_mock_delay uniform:200:5000)
  qpu_addtest(runtime/qpu/multi:named ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_multi -n 24 -l 3 -P turn
              ${_qpu_m} --mca device_qpu_devices "mock|mock|mock")
  qpu_addtest(runtime/qpu/multi:named:half ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_multi -n 24 -l 3 -P half
              ${_qpu_m} --mca device_qpu_devices "mock|mock|mock")
  qpu_addtest(runtime/qpu/multi:named:one ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_multi -n 12 -l 2 -P 1
              ${_qpu_m} --mca device_qpu_devices "mock|mock|mock")
  qpu_addtest(runtime/qpu/multi:batch ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_multi -n 60 -l 2
              ${_qpu_m} --mca device_qpu_devices "mock max_outstanding=1 slots=1|mock max_outstanding=1 slots=1"
              --mca device_qpu_max_batch 4 --mca device_qpu_mock_job_delay const:2000)
  # Each QPU has its own limits: one place here, three there.
  qpu_addtest(runtime/qpu/multi:limits ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_multi -n 40 -l 2 -c
              ${_qpu_m0} --mca device_qpu_devices "mock max_outstanding=1 slots=1|mock max_outstanding=3 slots=3"
              --mca device_qpu_mock_delay const:10000)
  # No place stays free while a task waits: 48 tasks at once on three QPUs of
  # two places, with jobs of very different lengths.
  qpu_addtest(runtime/qpu/multi:noidle ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_multi -n 48 -l 1 -W
              ${_qpu_m0} --mca device_qpu_devices "mock|mock|mock" --mca device_qpu_mock_delay exp:40000)
  # It reads times too, and runs alone: when other processes take its cores,
  # the three threads get to ask for their first jobs 10 to 30 ms after the
  # tasks were submitted, and those are moments with a free place. With the
  # same processes on other cores, not one moment is off.
  set_tests_properties(runtime/qpu/multi:noidle PROPERTIES RUN_SERIAL TRUE)
  # A task that is submitted while its QPU is at work, and that has a place the
  # moment after, is not left on the way: the thread looks once more before
  # it sleeps. Here the mock holds the thread, asked again for a job it did
  # not take at first, until the second task is submitted; that task found
  # no place shown and woke nobody. Jobs of two seconds, and threads that
  # sleep for 30 s when nobody wakes them.
  qpu_addtest(runtime/qpu/multi:wake:reask ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_multi -G
              -- --mca device_qpu_enabled 1 --mca device_qpu_max_outstanding 2 --mca device_qpu_mock_slots 2
              --mca device_qpu_mock_delay const:2000000 --mca device_qpu_retry_backoff 2 --mca device_qpu_poll_max 30000)
  # A QPU that is twice as fast runs more than half of the tasks.
  qpu_addtest(runtime/qpu/multi:speeds ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_multi -n 60 -l 1 -M 1
              ${_qpu_m} --mca device_qpu_devices "mock delay=const:20000|mock delay=const:10000")
  # Circuits of four qubits, and one QPU that is too narrow for them: the
  # other one runs them all. When both are too narrow, every task is rejected.
  qpu_addtest(runtime/qpu/multi:width ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_multi -n 24 -l 2 -O 1
              ${_qpu_m} --mca device_qpu_devices "mock max_qubits=3|mock max_qubits=12")
  qpu_addtest(runtime/qpu/multi:width:none ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_multi -n 24 -l 2 -R
              ${_qpu_m} --mca device_qpu_devices "mock max_qubits=3|mock max_qubits=2")
  # A QPU whose jobs all fail: a task that named none gets its answer from
  # the other QPU, and a task that named the one that fails ends without one.
  qpu_addtest(runtime/qpu/multi:fail ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_multi -n 24 -l 2 -f 0
              ${_qpu_m} --mca device_qpu_devices "mock faults=fail:p=1|mock" --mca device_qpu_retry_backoff 2)
  qpu_addtest(runtime/qpu/multi:fail:named ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_multi -n 24 -l 2 -f 0 -P half
              ${_qpu_m} --mca device_qpu_devices "mock faults=fail:p=1|mock" --mca device_qpu_retry_backoff 2)
  # The task of a job that failed goes to the other QPU at once, also when
  # that one sleeps and nothing else is going on: two chains only, and
  # threads that sleep for 30 s when nobody wakes them. The run is done in a
  # fraction of a second (it is given 5). Whether the last task of a run goes
  # to the QPU that fails first is a matter of turns, so the run is done 10
  # times.
  add_test(NAME runtime/qpu/multi:fail:prompt
           COMMAND ${CMAKE_COMMAND} -DREPEAT=10 -P ${PROJECT_SOURCE_DIR}/tests/runtime/qpu/repeat_test.cmake --
                   ${PROJECT_BINARY_DIR}/tests/runtime/qpu/qpu_multi -n 2 -l 6 -f 0 -t 5000
                   -- --mca device_qpu_enabled 1 --mca device_qpu_max_outstanding 2 --mca device_qpu_mock_slots 2
                   --mca device_qpu_mock_delay uniform:200:5000 --mca device_qpu_retry_backoff 2
                   --mca device_qpu_poll_max 30000 --mca device_qpu_devices "mock faults=fail:p=1|mock")
  set_tests_properties(runtime/qpu/multi:fail:prompt PROPERTIES TIMEOUT 180)
  # A QPU that never takes a job: it is given up on, its tasks go to the
  # other one, and those that named it complete as unavailable.
  qpu_addtest(runtime/qpu/multi:down ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_multi -n 24 -l 2 -f 0
              ${_qpu_m} --mca device_qpu_devices "mock faults=unavailable:p=1 unavailable_timeout=60|mock"
              --mca device_qpu_retry_backoff 2)
  qpu_addtest(runtime/qpu/multi:down:named ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_multi -n 24 -l 2 -f 0 -P half
              ${_qpu_m} --mca device_qpu_devices "mock faults=unavailable:p=1 unavailable_timeout=60|mock"
              --mca device_qpu_retry_backoff 2)
  # Once it is given up on, it is left alone: in a run of two seconds it is
  # asked a dozen times (while its first job is asked again, and once each
  # time it is tried), not the two hundred times of a QPU that is handed
  # every task in turn.
  qpu_addtest(runtime/qpu/multi:down:away ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_multi -n 16 -l 12 -f 0 -a 40
              ${_qpu_m0} --mca device_qpu_devices "mock faults=unavailable:p=1 unavailable_timeout=50|mock"
              --mca device_qpu_retry_backoff 2 --mca device_qpu_mock_delay const:20000)
  # A QPU that takes no job for the first 300 ms and then does: the tasks
  # go to the other one in the meantime, and it is used again afterwards.
  qpu_addtest(runtime/qpu/multi:back ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_multi -n 16 -l 12 -u 0
              ${_qpu_m0} --mca device_qpu_devices "mock faults=unavailable:for=300 unavailable_timeout=50|mock"
              --mca device_qpu_retry_backoff 2 --mca device_qpu_mock_delay const:20000)
  # A QPU whose backend cannot be opened gives no device, and the others
  # run the tasks: here the second mock is given a delay it cannot read, and
  # the third one says only when it is opened that it drives a quantum device.
  qpu_addtest(runtime/qpu/multi:noopen ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_multi -n 24 -l 2 -X 1
              ${_qpu_m} --mca device_qpu_devices "mock|mock delay=nonsense")
  # A QPU that takes its jobs and loses the answer, for the first 400 ms: the
  # submission is given up on, which cancels the job, and its task goes to
  # the other QPU or, later, to this one again. That is another job, under
  # another tag: no backend is asked twice under one tag for two jobs.
  qpu_addtest(runtime/qpu/multi:lost ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_multi -n 8 -l 2 -u 0
              -- --mca device_qpu_enabled 1 --mca device_qpu_max_outstanding 1 --mca device_qpu_mock_slots 1
              --mca device_qpu_devices "mock faults=lost:for=400 unavailable_timeout=50|mock"
              --mca device_qpu_retry_backoff 2 --mca device_qpu_mock_delay const:300000)
  qpu_addtest(runtime/qpu/multi:lost:noretry ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_multi -n 8 -l 2 -u 0
              -- --mca device_qpu_enabled 1 --mca device_qpu_max_outstanding 1 --mca device_qpu_mock_slots 1
              --mca device_qpu_devices "mock faults=lost:for=400 unavailable_timeout=50|mock"
              --mca device_qpu_retry_backoff 2 --mca device_qpu_mock_delay const:300000 --mca device_qpu_max_retries 0)
  # A list that cannot be read gives no QPU at all, and says so.
  qpu_addtest(runtime/qpu/multi:badlist ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_discovery -x
              -- --mca device_qpu_enabled 1 --mca device_qpu_devices "mock slots=2|mock sluts=2")

  # Which QPU takes a task (device_qpu_bind). With finish, a task that costs
  # more on a QPU than on another (the first job of its circuit there, or
  # jobs that take longer there) waits for the other one first, for as long
  # as it costs more, and a QPU with a free place may leave it for as long.
  # Here the mocks make the first job of a circuit take longer
  # (device_qpu_mock_first_delay) and count the circuits that were new to
  # them. Jobs of 2 ms, one place per QPU.
  set(_qpu_b -- --mca device_qpu_enabled 1 --mca device_qpu_max_outstanding 1 --mca device_qpu_mock_slots 1
             --mca device_qpu_mock_delay const:2000)
  set(_qpu_bf ${_qpu_b} --mca device_qpu_bind finish)
  # Every task is taken as one whose circuit was on its QPU, on none, or
  # elsewhere; and with the default nothing of the kind is counted.
  qpu_addtest(runtime/qpu/bind ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 24 -l 3 -b finish
              ${_qpu_bf} --mca device_qpu_devices "mock|mock|mock")
  qpu_addtest(runtime/qpu/bind:free ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 24 -l 3 -b free
              ${_qpu_b} --mca device_qpu_devices "mock|mock|mock" --mca device_qpu_mock_first_delay const:0)
  # Three chains, each with a circuit of its own, on three QPUs, and a first
  # job of 30 ms: each circuit is compiled once, on the QPU that then runs
  # its chain, and no task goes to a QPU that would compile it again. The
  # bodies wake the QPUs in turn, so with free a chain meets several QPUs:
  # six circuits are compiled then in three runs of four, and up to nine,
  # but three in one run of three hundred, so that run asserts no number.
  qpu_addtest(runtime/qpu/bind:first ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 3 -l 12 -b finish -F 3 -N -h 30 -T 20000
              ${_qpu_bf} --mca device_qpu_devices "mock|mock|mock" --mca device_qpu_mock_first_delay const:30000)
  qpu_addtest(runtime/qpu/bind:first:free ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 3 -l 12 -b free
              ${_qpu_b} --mca device_qpu_devices "mock|mock|mock" --mca device_qpu_mock_first_delay const:30000)
  # What a backend holds. With device_qpu_mock_keep_circuits a mock keeps its
  # circuits across starts of the service, as an adapter that outlives its
  # client: the same three chains run twice in one process, the service
  # stopped in between, and in the second run the QPUs take the three
  # circuits from what their mocks hold, every task goes to the QPU that
  # holds its circuit, and nothing is compiled. Without it the second run
  # compiles the three again; with free nothing of it is counted.
  qpu_addtest(runtime/qpu/bind:keep ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 3 -l 12 -R 2 -b finish -F 0 -E 0 -N -h 36 -k 3 -j 3
              ${_qpu_bf} --mca device_qpu_devices "mock|mock|mock" --mca device_qpu_mock_first_delay const:30000
              --mca device_qpu_mock_keep_circuits 1)
  qpu_addtest(runtime/qpu/bind:keep:off ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 3 -l 12 -R 2 -b finish -F 3 -f 3 -E 3 -e 3 -j 0 -N
              ${_qpu_bf} --mca device_qpu_devices "mock|mock|mock" --mca device_qpu_mock_first_delay const:30000)
  qpu_addtest(runtime/qpu/bind:keep:free ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 3 -l 12 -R 2 -b free
              ${_qpu_b} --mca device_qpu_devices "mock|mock|mock" --mca device_qpu_mock_first_delay const:30000
              --mca device_qpu_mock_keep_circuits 1)
  # A circuit per task, kept by the mocks, and QPUs that remember four: the
  # three take no more than twelve from what their mocks hold, and every
  # answer is right. (Which four each takes, the most recent, is checked
  # where the order is seen: qpu_mock_test, qpu_adapter_test, adapter:*:protocol.)
  qpu_addtest(runtime/qpu/bind:keep:kept ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 6 -l 4 -C task -R 2 -k 4 -j 12
              ${_qpu_bf} --mca device_qpu_devices "mock|mock|mock" --mca device_qpu_mock_first_delay const:1000
              --mca device_qpu_mock_keep_circuits 1 --mca device_qpu_circuits_kept 4)
  # Kept without a first delay: the mocks still say which jobs were the first
  # of their circuit, and what they say is what they counted, in every run.
  qpu_addtest(runtime/qpu/bind:keep:said ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 3 -l 4 -R 3 -b finish -k 1
              ${_qpu_bf} --mca device_qpu_devices "mock|mock|mock" --mca device_qpu_mock_keep_circuits 1)
  # A held circuit whose job fails is still held: on one QPU whose every first
  # attempt fails, the second run counts no circuit as new.
  qpu_addtest(runtime/qpu/bind:keep:fail ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 3 -l 4 -R 2 -b finish -r -u 0 -F 0 -E 0 -k 3
              ${_qpu_bf} --mca device_qpu_devices "mock" --mca device_qpu_mock_first_delay const:5000
              --mca device_qpu_mock_keep_circuits 1 --mca device_qpu_mock_faults fail:first=1)
  # What was given (first=, device_qpu_bind_first) goes before what the
  # backend says: told 100 ms, the QPUs keep it in the second run, where the
  # mocks would say 30.
  qpu_addtest(runtime/qpu/bind:keep:given ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 3 -l 12 -R 2 -b finish -F 0 -T 90000
              ${_qpu_bf} --mca device_qpu_devices "mock|mock|mock" --mca device_qpu_mock_first_delay const:30000
              --mca device_qpu_mock_keep_circuits 1 --mca device_qpu_bind_first 100000)
  # A QPU whose table is smaller than the circuits it runs takes every job for
  # a first job; the mock says which were, and what a job and a first job take
  # is learnt from that.
  qpu_addtest(runtime/qpu/bind:said:table ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 4 -l 6 -T 20000 -J 1000:5000 -F 4 -f 4 -E 4 -e 4
              ${_qpu_bf} --mca device_qpu_devices "mock" --mca device_qpu_mock_first_delay const:30000 --mca device_qpu_circuits_kept 2)
  # Two chains on three QPUs: one QPU runs nothing at all, though it is woken
  # for a task every third time, and leaves it to the QPU that has the
  # circuit. Over long chains too: the tasks it leaves are taken at once
  # where their circuit is, so no task waits beside it, and the time it
  # stands there is not time it could have worked.
  qpu_addtest(runtime/qpu/bind:spare ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 2 -l 10 -b finish -F 2 -N -I 1 -L 1
              ${_qpu_bf} --mca device_qpu_devices "mock|mock|mock" --mca device_qpu_mock_first_delay const:30000)
  qpu_addtest(runtime/qpu/bind:spare:long ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 2 -l 150 -b finish -F 2 -N -I 1 -L 1
              ${_qpu_bf} --mca device_qpu_devices "mock|mock|mock" --mca device_qpu_mock_first_delay const:30000)
  # The time a QPU stands idle beside tasks it leaves pays for one of them
  # only while the QPUs that have its circuit are busy for at least as long
  # as the first job it would cost. Two chains with two circuits, both
  # compiled on QPU 0 (their first tasks name it), then taking turns there,
  # 2 ms each: a task of one waits while QPU 0 runs the other. QPU 1 stands
  # idle beside it all along, and is told that a first job takes 150 ms. Its
  # idle time reaches that after some 70 jobs; QPU 0 is then never more than
  # 2 ms from free, so the idle time is held back, and QPU 1 runs nothing.
  # (The run is over long before the idle time held back reaches six first
  # jobs, 900 ms.)
  # Here that costs time: QPU 0 runs both chains, where QPU 1 would have
  # taken one; it is what holding back costs beside a QPU that is never
  # short of tasks, and what the six first jobs bound (bind:idle:escape).
  # QPU 1 looks again when QPU 0 is to be free, not at once: the threads go
  # to wait some 420 times, and would some 3,000 looking every 100 us.
  qpu_addtest(runtime/qpu/bind:idle:held ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 2 -l 80 -H 0 -b finish -F 2 -N -I 1 -P 0 -B 1 -Y 0 -K 1500
              ${_qpu_bf} --mca device_qpu_devices "mock|mock" --mca device_qpu_mock_first_delay const:30000
              --mca device_qpu_bind_job 2000 --mca device_qpu_bind_first 150000)
  # The same run twice, the service stopped in between: the counters are
  # those of the last run, and the idle time is held back once per look
  # that left the tasks to the other QPU, not more (-Q).
  qpu_addtest(runtime/qpu/bind:idle:held:twice ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 2 -l 80 -H 0 -R 2 -b finish -F 2 -N -I 1 -P 0 -B 1 -Y 0 -Q
              ${_qpu_bf} --mca device_qpu_devices "mock|mock" --mca device_qpu_mock_first_delay const:30000
              --mca device_qpu_bind_job 2000 --mca device_qpu_bind_first 150000)
  # The same with one circuit for the first two chains, compiled in 100 ms,
  # and QPU 1 alone told that a first job takes 50 ms: the idle time is held
  # back while the two take turns. A third chain with a circuit of its own
  # starts 300 ms late, its first task naming QPU 0, which compiles it for
  # 100 ms while the other two wait: then QPU 1 takes one of them for its
  # idle time, before any has waited the 50 ms that would move it anyway.
  # (By then its idle time is some 200 ms, short of six first jobs.)
  qpu_addtest(runtime/qpu/bind:idle:paid ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 3 -l 140 -C one -q 2 -H 0 -d 2:300000 -b finish
              -M 1 -B 1 -Y 0
              ${_qpu_bf} --mca device_qpu_devices "mock|mock first=50000" --mca device_qpu_mock_first_delay const:100000
              --mca device_qpu_bind_job 2000)
  # The same with first jobs of 60 ms that count twice: QPU 1 is told 50 ms,
  # which counts for 100, and QPU 0 compiles the third circuit for 62 ms,
  # which counts for 124. The time the holder is busy counts as first jobs
  # count, so QPU 1 takes a task for its idle time; counted as it is, 62 ms
  # would fall short of 100, and no task would wait the 100 ms that moves
  # it anyway.
  qpu_addtest(runtime/qpu/bind:idle:paid:weight ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 3 -l 140 -C one -q 2 -H 0 -d 2:300000 -b finish
              -M 1 -B 1 -Y 0
              ${_qpu_bf} --mca device_qpu_devices "mock|mock first=50000" --mca device_qpu_mock_first_delay const:60000
              --mca device_qpu_bind_job 2000 --mca device_qpu_bind_first_weight 2)
  # Six chains of one circuit, which QPU 0 compiles, taking turns there: a
  # task waits some 10 ms, less than the 40 ms QPU 1 alone is told a first
  # job takes, and QPU 0 is never more than 2 ms from free. QPU 1's idle
  # time is held back until it is six first jobs, 240 ms, and then pays all
  # the same: QPU 1 compiles the circuit too and takes its share, as a QPU
  # should beside one that is never short of tasks.
  qpu_addtest(runtime/qpu/bind:idle:escape ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 6 -l 100 -C one -H 0 -b finish -S 1 -B 1 -A 1:60
              ${_qpu_bf} --mca device_qpu_devices "mock|mock first=40000" --mca device_qpu_mock_first_delay const:30000
              --mca device_qpu_bind_job 2000)
  # One circuit, 48 tasks at once, a first job of 10 ms, and QPUs that are
  # told what they need: the tasks wait for the QPU that has the circuit for
  # as long as a first job takes, 10 ms, and then the other one compiles it
  # too and takes its half. It takes the first for the time that task has
  # waited, not for the time it stood idle itself.
  qpu_addtest(runtime/qpu/bind:queue ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 48 -l 1 -C one -b finish
              -F 2 -f 2 -m 1 -x 0 -A 0:12 -A 1:12
              ${_qpu_bf} --mca device_qpu_devices "mock|mock" --mca device_qpu_mock_first_delay const:10000
              --mca device_qpu_bind_job 2000 --mca device_qpu_bind_first 10000)
  # The same with a first job that counts one and a half times: 15 ms.
  qpu_addtest(runtime/qpu/bind:queue:deep ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 48 -l 1 -C one -b finish
              -F 2 -f 2 -m 1 -x 0 -A 0:12 -A 1:12
              ${_qpu_bf} --mca device_qpu_devices "mock|mock" --mca device_qpu_mock_first_delay const:10000
              --mca device_qpu_bind_job 2000 --mca device_qpu_bind_first 10000 --mca device_qpu_bind_first_weight 1.5)
  # Four chains on two QPUs: each QPU has two of them, and a chain whose QPU
  # is busy with the other chain for 2 ms waits for it, where compiling its
  # circuit on the QPU that is free would take 30 ms. Told what a job and a
  # first job take, and left to find out. At the start a chain's task may
  # wait while its QPU compiles the other chain's circuit, for as long as a
  # first job takes, and then go to the other QPU: once in about fifty runs.
  qpu_addtest(runtime/qpu/bind:share ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 4 -l 10 -b finish -F 6 -X 2
              ${_qpu_bf} --mca device_qpu_devices "mock|mock" --mca device_qpu_mock_first_delay const:30000
              --mca device_qpu_bind_job 2000 --mca device_qpu_bind_first 30000)
  qpu_addtest(runtime/qpu/bind:share:learn ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 4 -l 10 -b finish -F 6 -X 2 -T 20000
              ${_qpu_bf} --mca device_qpu_devices "mock|mock" --mca device_qpu_mock_first_delay const:30000)
  # One circuit and 48 tasks again, and a first job that counts twenty times:
  # no task waits 200 ms, and the other QPU runs nothing.
  qpu_addtest(runtime/qpu/bind:weight ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 48 -l 1 -C one -b finish -F 1 -N -I 1 -L 1
              ${_qpu_bf} --mca device_qpu_devices "mock|mock" --mca device_qpu_mock_first_delay const:10000
              --mca device_qpu_bind_job 2000 --mca device_qpu_bind_first 10000 --mca device_qpu_bind_first_weight 20)
  # A job that takes far longer than its QPU was said to need: 300 ms, for
  # 2 ms. The other QPU, for which a first job is said to take 100 ms, leaves
  # the tasks to it at first, looks again by itself, and takes them over once
  # they have waited that long. Nobody wakes it for that: every task was
  # submitted at the start, and the threads sleep for 5 s.
  qpu_addtest(runtime/qpu/bind:overrun ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 6 -l 1 -C one -b finish -A 1:4 -L 1
              ${_qpu_bf} --mca device_qpu_devices "mock delay=const:300000 job=2000 first=1|mock first=100000"
              --mca device_qpu_bind_job 2000 --mca device_qpu_poll_max 5000)
  # A circuit per task: nothing to wait for, every circuit is new once.
  qpu_addtest(runtime/qpu/bind:task ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 6 -l 4 -C task -b finish -F 24 -f 24 -N
              ${_qpu_bf} --mca device_qpu_devices "mock|mock|mock" --mca device_qpu_mock_first_delay const:1000)
  # A QPU that is 30 times slower, beside two that are not. Told so, it gets
  # no job. Left to find out, it gets the one or two it takes while nothing
  # is known (with free five or six).
  qpu_addtest(runtime/qpu/bind:slow ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 4 -l 6 -b finish -Z 2:0 -L 1 -J 20000:70000
              ${_qpu_bf} --mca device_qpu_devices "mock|mock|mock delay=const:60000 job=60000" --mca device_qpu_bind_job 2000)
  qpu_addtest(runtime/qpu/bind:slow:learn ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 4 -l 30 -b finish -Z 2:3 -L 1
              ${_qpu_bf} --mca device_qpu_devices "mock|mock|mock delay=const:60000")
  # A QPU that remembers one circuit only, and tasks that share jobs: every
  # answer is right all the same.
  qpu_addtest(runtime/qpu/bind:kept ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 6 -l 6
              ${_qpu_bf} --mca device_qpu_devices "mock|mock|mock" --mca device_qpu_mock_first_delay const:5000
              --mca device_qpu_circuits_kept 1)
  qpu_addtest(runtime/qpu/bind:batch ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 48 -l 2 -C one -b finish
              ${_qpu_bf} --mca device_qpu_devices "mock|mock|mock" --mca device_qpu_mock_first_delay const:5000
              --mca device_qpu_max_batch 4 --mca device_qpu_mock_job_delay const:2000)
  # With width, a QPU keeps to the number of qubits of its last task while
  # tasks of that width and priority wait (a simulator spends time on a
  # change of width; the mocks do not, so nothing here is about time). Half
  # the chains have 2 qubits: free changes width often (47 to 83 times in 30
  # runs), width rarely (2 or 3 times; at least 62 tasks taken for their
  # width).
  qpu_addtest(runtime/qpu/bind:width ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 24 -l 6 -q 12 -b width -V 12 -i 20
              ${_qpu_b} --mca device_qpu_devices "mock|mock|mock" --mca device_qpu_bind width)
  qpu_addtest(runtime/qpu/bind:width:free ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 24 -l 6 -q 12 -b free -O 16
              ${_qpu_b} --mca device_qpu_devices "mock|mock|mock")
  # One wide chain among 23 of 2 qubits, on one QPU: there are 2-qubit tasks
  # waiting nearly all the time, and a wide task passed over 16 times is taken
  # next all the same. Measured: a wide task waited at most 81 ms (free: 47);
  # without that bound one waited 285 ms, for the 2-qubit tasks to run out.
  qpu_addtest_timed(runtime/qpu/bind:width:passed ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 24 -l 6 -q 1 -b width -i 16 -w 0:160
              ${_qpu_b} --mca device_qpu_devices "mock" --mca device_qpu_bind width)
  # A rule that does not exist is taken for the default, with a warning.
  qpu_addtest(runtime/qpu/bind:unknown ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 4 -l 2 -b free
              ${_qpu_b} --mca device_qpu_devices "mock|mock" --mca device_qpu_bind fastest)
  set_tests_properties(runtime/qpu/bind:unknown PROPERTIES
                       PASS_REGULAR_EXPRESSION "device_qpu_bind is 'fastest'; expected free, finish or width[^\n]*\n(.*\n)*qpu_bind: [^\n]*: passed")
  # What the review of the first form of the rule found; each of these
  # failed with it.
  # A QPU that was down comes back to six circuits that are all on the other
  # one. No task waits there for as long as a first job takes, so none is
  # ever its to take for itself; but tasks do wait, and it stands idle. Once
  # it has done so for as long as a first job takes, it takes one, and so on
  # (measured: 245 of 600 jobs). Since QPUs that are about to be free hold
  # that idle time back until it is six first jobs: 168 of 600, 1.0 s
  # against 0.87.
  qpu_addtest(runtime/qpu/bind:back ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 6 -l 100 -b finish -r -A 0:150 -W 1
              ${_qpu_bf} --mca device_qpu_devices "mock faults=unavailable:for=100 unavailable_timeout=20|mock"
              --mca device_qpu_mock_first_delay const:20000 --mca device_qpu_retry_backoff 2)
  # A QPU that is 300 ms inside its backend with a job is not a QPU that has
  # a free place: the other one takes the second task at once.
  qpu_addtest_timed(runtime/qpu/bind:call ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 2 -l 1 -C one -b finish -t 450 -A 0:1 -A 1:1
              ${_qpu_bf} --mca device_qpu_devices "mock|mock" --mca device_qpu_mock_submit_delay 300000
              --mca device_qpu_poll_max 5000)
  # The same with two places a QPU: the one that is inside its backend has a
  # place, and does not look at the tasks for 300 ms. Nothing is known of
  # first jobs, so the other QPU takes the second task at once; and told that
  # a first job adds 100 ms, it takes it after 100 ms (403 ms in all), not
  # when the first QPU comes out of its backend (603 ms).
  qpu_addtest_timed(runtime/qpu/bind:call:places ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 2 -l 1 -C one -b finish -t 450 -A 0:1 -A 1:1
              -- --mca device_qpu_enabled 1 --mca device_qpu_max_outstanding 2 --mca device_qpu_mock_slots 2
              --mca device_qpu_mock_delay const:2000 --mca device_qpu_bind finish
              --mca device_qpu_devices "mock|mock" --mca device_qpu_mock_submit_delay 300000
              --mca device_qpu_poll_max 5000)
  qpu_addtest_timed(runtime/qpu/bind:call:told ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 2 -l 1 -C one -b finish -t 500 -A 0:1 -A 1:1
              -- --mca device_qpu_enabled 1 --mca device_qpu_max_outstanding 2 --mca device_qpu_mock_slots 2
              --mca device_qpu_mock_delay const:2000 --mca device_qpu_bind finish
              --mca device_qpu_devices "mock job=2000 first=100000|mock job=2000 first=100000"
              --mca device_qpu_mock_submit_delay 300000 --mca device_qpu_poll_max 5000)
  # The QPU the tasks are left for hangs with a job for a second: the other
  # one, that was told it is thirty times slower, takes the other chain over
  # once a task has waited for what a job takes longer on it, 58 ms, and not
  # when it next wakes by itself, five seconds later.
  qpu_addtest_timed(runtime/qpu/bind:takeover ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 2 -l 60 -C one -b finish -r -c 1 -w 1:300
              ${_qpu_bf} --mca device_qpu_devices "mock job=60000|mock job=2000 faults=hang:key=40 job_timeout=1000"
              --mca device_qpu_max_retries 2 --mca device_qpu_poll_max 5000)
  # Submissions that have to be 200 ms apart: the QPU looks again when it may
  # submit, and takes what waits then (three jobs in 500 ms).
  qpu_addtest_timed(runtime/qpu/bind:interval ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 4 -l 1 -C one -p 1:0 -b finish -t 800 -A 0:3
              ${_qpu_bf} --mca device_qpu_devices "mock job=60000 submit_interval=200|mock delay=const:500000 job=2000"
              --mca device_qpu_poll_max 5000)
  # Four hundred tasks that only one QPU can run, and four late ones that
  # both can: the QPU that has nothing to do finds them behind the others.
  qpu_addtest_timed(runtime/qpu/bind:window ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 404 -l 1 -q 400 -d 400:50000 -b finish
              -w 1:100 -A 0:4
              ${_qpu_bf} --mca device_qpu_devices "mock max_qubits=3|mock max_qubits=12")
  # Twenty chains name one QPU, and the circuit of a chain that names none is
  # there too: its tasks are not left to wait behind the four hundred. The
  # other QPU takes the first of them once it has waited as long as a first
  # job takes.
  qpu_addtest_timed(runtime/qpu/bind:named ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 21 -l 20 -p 20:1 -H 1 -d 20:600000 -b finish
              -D 1:1000 -A 0:19 -m 1 -x 0
              ${_qpu_bf} --mca device_qpu_devices "mock|mock" --mca device_qpu_mock_first_delay const:20000
              --mca device_qpu_bind_job 2000 --mca device_qpu_bind_first 20000)
  # Every circuit is on the slow QPU only, where the first task of its chain
  # asked to be: the fast one takes all the rest.
  qpu_addtest(runtime/qpu/bind:slow:home ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 6 -l 30 -H 0 -b finish -Z 0:6 -m 6
              ${_qpu_bf} --mca device_qpu_devices "mock delay=const:60000 job=60000|mock job=2000")
  # Four QPUs alike whose jobs take 0.1 to 30 ms, 3 ms on average: no QPU is
  # called slower than the others for an average that one long job made. The
  # delays are drawn from the keys, so the run takes what free takes, 1.10 s
  # (the first rule: 1.40 s).
  qpu_addtest_timed(runtime/qpu/bind:vary ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 4 -l 300 -C one -b finish -t 1300
              -A 0:150 -A 1:150 -A 2:150 -A 3:150
              -- --mca device_qpu_enabled 1 --mca device_qpu_max_outstanding 1 --mca device_qpu_mock_slots 1
              --mca device_qpu_bind finish --mca device_qpu_mock_delay lognormal:1000:1.5
              --mca device_qpu_devices "mock|mock|mock|mock")
  # Thirty tasks at once, each with a circuit of its own, and a QPU ten times
  # slower beside a fast one: the slow one takes the tasks that are so far
  # back in the queue that it is done first (two of them, in six runs of six).
  qpu_addtest(runtime/qpu/bind:far ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 30 -l 1 -C task -b finish -A 1:1 -Z 1:5
              ${_qpu_bf} --mca device_qpu_devices "mock job=2000|mock delay=const:20000 job=20000")
  # Four chains on two QPUs, two on each, and a first job of 20 ms. QPU 0
  # hangs for a second on a task of its second chain: its first chain waits
  # for it as long as a first job takes, and then goes to QPU 1, though QPU 1
  # always has a task of its own chains to take. A task that costs more on a
  # QPU counts there as if it had come that much later, so it is not
  # overtaken for good (measured: it waits 22 ms at most; taking a QPU's own
  # circuits first whatever their age, 368 ms).
  qpu_addtest_timed(runtime/qpu/bind:held ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 4 -l 100 -G 2 -c 1 -r -w 0:150 -b finish
              ${_qpu_bf} --mca device_qpu_mock_first_delay const:20000 --mca device_qpu_max_retries 2
              --mca device_qpu_devices "mock faults=hang:key=4294967306 job_timeout=1000|mock")
  # A QPU that was told it is thirty times slower, and is not. Two chains
  # wait for each other on the fast one, 2 ms each time, never the 58 ms a
  # job is said to take longer on the slow one (with 18 ms, a build with the
  # sanitizers paused for that long now and then). Once it has stood idle
  # beside them for twenty times that, it takes one to see, and then its
  # share.
  qpu_addtest(runtime/qpu/bind:probe ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 2 -l 400 -C one -b finish -A 0:20 -W 1
              ${_qpu_bf} --mca device_qpu_devices "mock job=60000|mock job=2000")
  # What the review of the second form found; each of these failed with it.
  # Four thousand chains of two, jobs of 0.2 ms, eight QPUs of which one
  # cannot run the tasks: a look costs what it costs with the default,
  # however many tasks wait (measured: 0.33 s; the second form: 7.3 s).
  qpu_addtest_timed(runtime/qpu/bind:deep ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 4000 -l 2 -b finish -t 3000
              -- --mca device_qpu_enabled 1 --mca device_qpu_max_outstanding 1 --mca device_qpu_mock_slots 1
              --mca device_qpu_bind finish --mca device_qpu_mock_delay const:200
              --mca device_qpu_devices "mock max_qubits=3|mock|mock|mock|mock|mock|mock|mock")
  # Five thousand tasks that only one QPU can run, and four late ones that
  # both can, behind them all in the heap.
  qpu_addtest_timed(runtime/qpu/bind:window:deep ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 5004 -l 1 -q 5000 -d 5000:300000 -b finish
              -w 1:100 -A 0:4
              -- --mca device_qpu_enabled 1 --mca device_qpu_max_outstanding 1 --mca device_qpu_mock_slots 1
              --mca device_qpu_bind finish --mca device_qpu_mock_delay const:200
              --mca device_qpu_devices "mock max_qubits=3|mock max_qubits=12")
  # QPUs of 2, 6 and 20 ms a job and a first job of 20 ms, nine chains: the
  # fast QPU is kept busy, so the slower ones keep the chains they took at
  # the start, while nothing was known (measured: 0.94-0.99 s, as the
  # default; the second form: 1.29 s).
  qpu_addtest_timed(runtime/qpu/bind:speeds ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 9 -l 60 -b finish -t 1150 -A 0:300
              -- --mca device_qpu_enabled 1 --mca device_qpu_max_outstanding 1 --mca device_qpu_mock_slots 1
              --mca device_qpu_bind finish --mca device_qpu_mock_first_delay const:20000
              --mca device_qpu_devices "mock delay=const:2000|mock delay=const:6000|mock delay=const:20000")
  # Four QPUs of 2 ms and two of 10 ms, six chains, and a first job of 20 ms:
  # each slow QPU takes a chain at the start, while nothing is known. Each
  # next job of it is done sooner there (10 ms) than with a first job on a
  # fast QPU (22 ms), so weighing one job at a time the chain would stay. A
  # fast QPU with a free place takes it over once it has cost the slow one
  # what a first job costs (measured: 0.28-0.37 s, the slow QPUs 8 to 25 jobs;
  # without that, 0.64 s and 60 jobs; the default 0.39 s).
  qpu_addtest_timed(runtime/qpu/bind:slow:chains ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 6 -l 60 -b finish -t 450 -Z 4:40 -Z 5:40
              ${_qpu_bf} --mca device_qpu_mock_first_delay const:20000
              --mca device_qpu_devices "mock|mock|mock|mock|mock delay=const:10000|mock delay=const:10000")
  # Tasks that share a job, and a first job of 30 ms: what the first job
  # added is what is left once its tasks are taken off, and not a quarter of
  # that; and with a circuit for each chain, per circuit that was new, and
  # not four first jobs taken for one.
  qpu_addtest(runtime/qpu/bind:batch:first ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 48 -l 2 -C one -b finish -T 20000
              ${_qpu_bf} --mca device_qpu_devices "mock|mock|mock" --mca device_qpu_mock_first_delay const:30000
              --mca device_qpu_max_batch 4)
  qpu_addtest(runtime/qpu/bind:batch:circuits ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 48 -l 4 -C chain -b finish -T 15000 -U 30000
              ${_qpu_bf} --mca device_qpu_devices "mock|mock|mock" --mca device_qpu_mock_first_delay const:20000
              --mca device_qpu_max_batch 4)
  # What the third review of the rule found; each of these failed with the
  # form it reviewed.
  # The default limits, eight places a QPU and four jobs at once in a mock:
  # what a backend holds beyond what it runs counts in what a task costs
  # there, so the chains are not queued at one backend while another is
  # idle; and a QPU whose first four jobs compiled is not taken for a slow
  # one (measured: 0.51-0.54 s, 700 to 900 jobs on each QPU, in sixteen
  # runs; the default 0.53 s; the form the third review saw 0.73 s; one
  # that judged a QPU by four first jobs, 0.84 s two times in twelve).
  qpu_addtest_timed(runtime/qpu/bind:places ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 8 -l 200 -b finish -t 650 -A 0:500 -A 1:500
              -- --mca device_qpu_enabled 1 --mca device_qpu_mock_delay const:2000 --mca device_qpu_bind finish
              --mca device_qpu_mock_first_delay const:20000 --mca device_qpu_devices "mock|mock")
  # Eight places and one job at once, four QPUs alike, no first job
  # (measured: 0.80 s, as the default; the form it reviewed 1.13-1.25 s).
  qpu_addtest_timed(runtime/qpu/bind:places:alike ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 8 -l 200 -b finish -t 950
              -- --mca device_qpu_enabled 1 --mca device_qpu_max_outstanding 8 --mca device_qpu_mock_slots 1
              --mca device_qpu_mock_delay const:2000 --mca device_qpu_bind finish --mca device_qpu_devices "mock|mock|mock|mock")
  # What the fourth review found. QPU 1 may submit only every 100 ms, or
  # takes no job for 1.5 s; QPU 1 five times slower: the other QPU is not
  # kept from its places, and the threads do not wake each other for
  # nothing (measured: 0.80 s, 1.98 s and 0.42 s, as the default or faster,
  # with about as many waits; the form it reviewed 3.19 s, 2.18 s for the
  # chains not held at QPU 1, and 172,000 waits).
  qpu_addtest_timed(runtime/qpu/bind:places:interval ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 8 -l 200 -b finish -t 1100
              -- --mca device_qpu_enabled 1 --mca device_qpu_mock_delay const:2000 --mca device_qpu_bind finish
              --mca device_qpu_devices "mock|mock submit_interval=100")
  qpu_addtest_timed(runtime/qpu/bind:places:unavailable ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 8 -l 200 -c 4 -r -b finish -t 2300
              -- --mca device_qpu_enabled 1 --mca device_qpu_mock_delay const:2000 --mca device_qpu_bind finish
              --mca device_qpu_devices "mock|mock faults=unavailable:for=1500")
  qpu_addtest_timed(runtime/qpu/bind:places:slow ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 8 -l 100 -b finish -t 700 -K 10000
              -- --mca device_qpu_enabled 1 --mca device_qpu_mock_delay const:2000 --mca device_qpu_bind finish
              --mca device_qpu_devices "mock|mock delay=const:10000")
  # What the fifth review found. Mocks that take 2 ms to start every job: that
  # is not a queue, and the QPUs share the chains (measured: 0.43-0.44 s and
  # 400 jobs each, the default 0.46-0.47 s; with the start taken for a
  # queue, one QPU was held to three jobs at once, 0.48-0.69 s).
  qpu_addtest(runtime/qpu/bind:places:latency ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 8 -l 100 -b finish -A 0:360 -A 1:360
              -- --mca device_qpu_enabled 1 --mca device_qpu_mock_delay const:2000 --mca device_qpu_bind finish
              --mca device_qpu_mock_queue_delay const:2000 --mca device_qpu_devices "mock|mock")
  # A QPU that may submit every 50 ms only: the other one, which leaves it
  # the tasks of its circuit, does not look again before that QPU may submit
  # (measured: 53 waits, as the default; looking every 100 us meanwhile,
  # 360 now and then).
  qpu_addtest(runtime/qpu/bind:interval:storm ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 48 -l 1 -C one -b finish -K 150
              ${_qpu_bf} --mca device_qpu_mock_first_delay const:50000
              --mca device_qpu_devices "mock submit_interval=50 job=2000 first=50100|mock job=2000 first=50100")
  # Only QPU 0 compiles, 100 ms a circuit. Its first jobs are taken for what
  # they are, and not for a slow QPU on one job, nor for jobs that cost
  # nothing more: it keeps its own chains (measured: 1.62 s and 433 jobs on
  # QPU 0; the default 1.49 s; the form it reviewed 2.45 s and 18 jobs, now
  # and then). Since QPUs that are about to be free hold idle time back
  # until it is six first jobs: 1.87 s and 292 jobs, the same within 0.5%
  # in 100 runs on a quiet node. The limit is 2.2 s, not 2.0, so that a
  # machine busy with other tests does not fail it.
  qpu_addtest_timed(runtime/qpu/bind:first:long ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 6 -l 200 -b finish -t 2200 -A 0:200
              ${_qpu_bf} --mca device_qpu_devices "mock first_delay=const:100000|mock first_delay=const:0")
  # Submissions that take 100 ms, eight places: what a job takes is what the
  # backend says it took, 2 ms, and not the time the thread was away in its
  # other submissions (the form it reviewed: 252 ms, and a first job of 698
  # ms more).
  qpu_addtest(runtime/qpu/bind:submissions ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_bind -n 16 -l 1 -C one -b finish -J 1000:5000 -U 10000
              -- --mca device_qpu_enabled 1 --mca device_qpu_max_outstanding 8 --mca device_qpu_mock_slots 8
              --mca device_qpu_mock_delay const:2000 --mca device_qpu_bind finish --mca device_qpu_mock_submit_delay 100000
              --mca device_qpu_devices "mock job=2000 first=100000|mock job=2000 first=100000")
  # The tests of several QPUs with finish, and a first job of 3 ms: tasks that
  # name a QPU, tasks that share jobs, a faster QPU, one that is too narrow,
  # one whose jobs fail, one that is down, one that comes back, one that
  # loses an answer.
  set(_qpu_mf ${_qpu_m} --mca device_qpu_bind finish --mca device_qpu_mock_first_delay const:3000)
  set(_qpu_m0f ${_qpu_m0} --mca device_qpu_bind finish --mca device_qpu_mock_first_delay const:3000)
  qpu_addtest(runtime/qpu/bind:multi ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_multi -n 24 -l 3
              ${_qpu_mf} --mca device_qpu_devices "mock|mock|mock")
  qpu_addtest(runtime/qpu/bind:multi:named:half ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_multi -n 24 -l 3 -P half
              ${_qpu_mf} --mca device_qpu_devices "mock|mock|mock")
  qpu_addtest(runtime/qpu/bind:multi:batch ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_multi -n 60 -l 2
              ${_qpu_mf} --mca device_qpu_devices "mock max_outstanding=1 slots=1|mock max_outstanding=1 slots=1"
              --mca device_qpu_max_batch 4 --mca device_qpu_mock_job_delay const:2000)
  qpu_addtest(runtime/qpu/bind:multi:speeds ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_multi -n 60 -l 1 -M 1
              ${_qpu_mf} --mca device_qpu_devices "mock delay=const:20000|mock delay=const:10000")
  qpu_addtest(runtime/qpu/bind:multi:width ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_multi -n 24 -l 2 -O 1
              ${_qpu_mf} --mca device_qpu_devices "mock max_qubits=3|mock max_qubits=12")
  qpu_addtest(runtime/qpu/bind:multi:fail ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_multi -n 24 -l 2 -f 0
              ${_qpu_mf} --mca device_qpu_devices "mock faults=fail:p=1|mock" --mca device_qpu_retry_backoff 2)
  qpu_addtest(runtime/qpu/bind:multi:down ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_multi -n 24 -l 2 -f 0
              ${_qpu_mf} --mca device_qpu_devices "mock faults=unavailable:p=1 unavailable_timeout=60|mock"
              --mca device_qpu_retry_backoff 2)
  qpu_addtest(runtime/qpu/bind:multi:back ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_multi -n 16 -l 12 -u 0
              ${_qpu_m0f} --mca device_qpu_devices "mock faults=unavailable:for=300 unavailable_timeout=50|mock"
              --mca device_qpu_retry_backoff 2 --mca device_qpu_mock_delay const:20000)
  qpu_addtest(runtime/qpu/bind:multi:lost ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_multi -n 8 -l 2 -u 0
              -- --mca device_qpu_enabled 1 --mca device_qpu_max_outstanding 1 --mca device_qpu_mock_slots 1
              --mca device_qpu_devices "mock faults=lost:for=400 unavailable_timeout=50|mock"
              --mca device_qpu_retry_backoff 2 --mca device_qpu_mock_delay const:300000
              --mca device_qpu_bind finish --mca device_qpu_mock_first_delay const:3000)
  if( MPI_C_FOUND )
    # The classical tasks on two ranks, the QPUs on one; and QPUs on two ranks.
    qpu_addtest(runtime/qpu/bind:first:mp ${MPI_TEST_CMD_LIST} 2 runtime/qpu/qpu_bind -n 3 -l 12 -b finish -F 5 -X 2
                ${_qpu_bf} --mca device_qpu_devices "mock|mock|mock" --mca device_qpu_mock_first_delay const:30000)
    qpu_addtest(runtime/qpu/bind:multi:mp ${MPI_TEST_CMD_LIST} 2 runtime/qpu/qpu_multi -n 24 -l 3 -E 0,1,1
                ${_qpu_mf} --mca device_qpu_devices "mock@0|mock@1|mock@1")
    qpu_addtest(runtime/qpu/bind:multi:mp:fail ${MPI_TEST_CMD_LIST} 2 runtime/qpu/qpu_multi -n 24 -l 2 -f 1
                ${_qpu_mf} --mca device_qpu_devices "mock@0|mock@1 faults=fail:p=1|mock@1" --mca device_qpu_retry_backoff 2)
  endif( MPI_C_FOUND )

  if( MPI_C_FOUND )
    # QPUs on two ranks, one and two of them; and ranks that own none.
    qpu_addtest(runtime/qpu/multi:mp ${MPI_TEST_CMD_LIST} 2 runtime/qpu/qpu_multi -n 24 -l 3 -E 0,1,1
                ${_qpu_m} --mca device_qpu_devices "mock@0|mock@1|mock@1")
    qpu_addtest(runtime/qpu/multi:mp:named ${MPI_TEST_CMD_LIST} 2 runtime/qpu/qpu_multi -n 24 -l 3 -P turn
                ${_qpu_m} --mca device_qpu_devices "mock@0|mock@1|mock@1")
    qpu_addtest(runtime/qpu/multi:mp:4 ${MPI_TEST_CMD_LIST} 4 runtime/qpu/qpu_multi -n 24 -l 3 -P half -E 0,-1,-1
                ${_qpu_m} --mca device_qpu_devices "mock@0|mock@-1|mock@-1")
    qpu_addtest(runtime/qpu/multi:mp:fail ${MPI_TEST_CMD_LIST} 2 runtime/qpu/qpu_multi -n 24 -l 2 -f 1
                ${_qpu_m} --mca device_qpu_devices "mock@0|mock@1 faults=fail:p=1|mock@1" --mca device_qpu_retry_backoff 2)
  endif( MPI_C_FOUND )

  if( MPI_C_FOUND )
    foreach(_np 2 4)
      # The QPU and the quantum tasks on the last rank, their neighbours everywhere.
      qpu_addtest(runtime/qpu/chain:mp:${_np} ${MPI_TEST_CMD_LIST} ${_np} runtime/qpu/qpu_chain -n 32 -l 3 -e 5 -q 99
                  ${_qpu} --mca device_qpu_owner_rank -1 --mca device_qpu_mock_delay uniform:200:5000)
      qpu_addtest(runtime/qpu/discovery:mp:${_np} ${MPI_TEST_CMD_LIST} ${_np} runtime/qpu/qpu_discovery ${_qpu})
      qpu_addtest(runtime/qpu/termination:mp:${_np} ${MPI_TEST_CMD_LIST} ${_np} runtime/qpu/qpu_termination -n 8 -d 100000
                  ${_qpu} --mca device_qpu_mock_delay const:100000)
      # (The dynamic termination detector asserts when a message arrives for a
      # taskpool its rank has not yet marked ready, termdet_fourcounter_module.c
      # in parsec_termdet_fourcounter_incoming_message_start: once in a hundred
      # runs of this test under load, and once in two thousand of a test of
      # that detector without any quantum task. A failure of that kind here is
      # that race, which is the detector's.)
      qpu_addtest(runtime/qpu/termination:dynamic:mp:${_np} ${MPI_TEST_CMD_LIST} ${_np} runtime/qpu/qpu_termination_dynamic -n 8 -d 100000
                  ${_qpu} --mca device_qpu_mock_delay const:100000)
      qpu_addtest(runtime/qpu/stress:mp:${_np} ${MPI_TEST_CMD_LIST} ${_np} runtime/qpu/qpu_chain -n 200 -l 5
                  ${_qpu} --mca device_qpu_mock_delay uniform:0:300)
    endforeach()
    qpu_addtest(runtime/qpu/discovery:mp:last ${MPI_TEST_CMD_LIST} 4 runtime/qpu/qpu_discovery -o -1
                ${_qpu} --mca device_qpu_owner_rank -1)
    qpu_addtest(runtime/qpu/chain:cputype:mp ${MPI_TEST_CMD_LIST} 2 runtime/qpu/qpu_chain_cputype -n 32 -l 3 -e 5 -q 1
                ${_qpu} --mca device_qpu_owner_rank 1 --mca device_qpu_mock_delay uniform:200:5000)
    qpu_addtest(runtime/qpu/chain:dtd:mp ${MPI_TEST_CMD_LIST} 2 runtime/qpu/dtd_qpu_chain -n 32 -q 1
                ${_qpu} --mca device_qpu_owner_rank 1 --mca device_qpu_mock_delay const:20000)
    qpu_addtest(runtime/qpu/restart:mp ${MPI_TEST_CMD_LIST} 4 runtime/qpu/qpu_chain -I 10 -n 8 -l 2 -q 1
                ${_qpu} --mca device_qpu_owner_rank 1 --mca device_qpu_mock_delay uniform:0:500)
    # Tasks that share a job, their neighbours on every rank; then with the QPU on the last rank and a job that fails.
    qpu_addtest(runtime/qpu/coalesce:mp ${MPI_TEST_CMD_LIST} 2 runtime/qpu/qpu_coalesce -n 17
                ${_qpu_one} --mca device_qpu_max_batch 4)
    qpu_addtest(runtime/qpu/coalesce:fail:mp ${MPI_TEST_CMD_LIST} 4 runtime/qpu/qpu_coalesce -n 17 -F 8
                ${_qpu_one} --mca device_qpu_max_batch 4 --mca device_qpu_owner_rank -1)
    # The QPU and the quantum tasks on the last rank, the tasks that read their status elsewhere.
    qpu_addtest(runtime/qpu/failure:mp ${MPI_TEST_CMD_LIST} 2 runtime/qpu/qpu_failure -n 40 -m mixed -q 99
                ${_qpu_fail} --mca device_qpu_owner_rank -1)
  endif( MPI_C_FOUND )

  # ---- The adapter backend: the client of a separate program that runs the jobs ----
  #
  # No test here reaches anything but the test's own adapter, qpu_adapter_loopback,
  # which answers from the exact sampler over a Unix-domain socket in the
  # build directory. Sockets are named relative to the directory the tests run
  # in, so their paths stay short wherever the build is.
  #
  # The client alone, as the progress thread would drive it, against adapters
  # that lose answers, fail jobs, forget everything or go away.
  qpu_addtest(runtime/qpu/adapter ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_adapter_test
              -L runtime/qpu/qpu_adapter_loopback -d runtime/qpu)

  # Tests of the runtime with the adapter backend: qpu_adapter_run starts the
  # loopback, runs the test and stops the loopback, and fails when the loopback
  # saw its client break the protocol. The tests compare their counts with the
  # sampler's, as they do with the mock: they are the same only if every
  # circuit that crossed the socket as OpenQASM 3 was read back as it was.
  # qpu_adapter_addtest(<name> <socket> [<option of the loopback> ...] RUN <command> [<argument> ...])
  # adds the three parameters that name the adapter at the end of the command,
  # which therefore has to end with the parameters of the runtime.
  function(qpu_adapter_addtest name socket)
    set(_loopback)
    set(_command)
    set(_in_command FALSE)
    foreach(_arg ${ARGN})
      if(_in_command)
        list(APPEND _command "${_arg}")
      elseif(_arg STREQUAL "RUN")
        set(_in_command TRUE)
      else()
        list(APPEND _loopback "${_arg}")
      endif()
    endforeach()
    qpu_addtest(${name} ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_adapter_run -s runtime/qpu/${socket}.sock
                runtime/qpu/qpu_adapter_loopback -s runtime/qpu/${socket}.sock ${_loopback}
                -- ${_command} --mca device_qpu_enabled 1 --mca device_qpu_backend adapter
                --mca device_qpu_adapter_address runtime/qpu/${socket}.sock)
  endfunction(qpu_adapter_addtest)

  qpu_adapter_addtest(runtime/qpu/adapter:chain a_chain RUN runtime/qpu/qpu_chain -n 32 -l 3 --)
  qpu_adapter_addtest(runtime/qpu/adapter:chain:dtd a_dtd RUN runtime/qpu/dtd_qpu_chain -n 32 --)
  # Jobs that carry the circuits of several tasks.
  qpu_adapter_addtest(runtime/qpu/adapter:chain:shared a_shared RUN runtime/qpu/qpu_chain -n 32 -l 3 --
                      --mca device_qpu_max_outstanding 2 --mca device_qpu_max_batch 4)
  # ... and an adapter that takes fewer circuits in a job than the runtime would give it.
  qpu_adapter_addtest(runtime/qpu/adapter:chain:shared:cap a_cap -c 2 RUN runtime/qpu/qpu_chain -n 32 -l 3 --
                      --mca device_qpu_max_outstanding 2 --mca device_qpu_max_batch 4)
  # Jobs that take longer than the runtime waits in one go for its adapter.
  qpu_adapter_addtest(runtime/qpu/adapter:chain:slow a_slow -d 150000 RUN runtime/qpu/qpu_chain -n 8 -l 2 --
                      --mca device_qpu_poll_max 20)
  # An adapter beside two mocks, and two QPUs on one adapter: each is its own
  # client there, with jobs of its own.
  qpu_addtest(runtime/qpu/adapter:multi ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_adapter_run -s runtime/qpu/a_multi.sock
              runtime/qpu/qpu_adapter_loopback -s runtime/qpu/a_multi.sock
              -- runtime/qpu/qpu_multi -n 12 -l 2 -- --mca device_qpu_enabled 1
              --mca device_qpu_devices "mock|adapter address=runtime/qpu/a_multi.sock|mock")
  qpu_addtest(runtime/qpu/adapter:multi:two ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_adapter_run -s runtime/qpu/a_two.sock
              runtime/qpu/qpu_adapter_loopback -s runtime/qpu/a_two.sock
              -- runtime/qpu/qpu_multi -n 12 -l 2 -- --mca device_qpu_enabled 1
              --mca device_qpu_devices "adapter address=runtime/qpu/a_two.sock|adapter address=runtime/qpu/a_two.sock")
  # The adapter is started again while it has jobs, or loses an answer: the
  # jobs that were lost are run again, and the counts are those of the sampler
  # all the same. QPU_TEST_ADAPTER_UNSTEADY tells the checks of the tests that
  # requests without an answer and lost jobs are what is meant to happen.
  qpu_adapter_addtest(runtime/qpu/adapter:restart a_restart -d 20000 -F forget:20 RUN runtime/qpu/qpu_chain -n 32 -l 3 --
                      --mca device_qpu_retry_backoff 30)
  qpu_adapter_addtest(runtime/qpu/adapter:lost_answer a_lost -F drop_submit:7 RUN runtime/qpu/qpu_chain -n 32 -l 3 --
                      --mca device_qpu_retry_backoff 30)
  set_property(TEST runtime/qpu/adapter:restart runtime/qpu/adapter:lost_answer
               APPEND PROPERTY ENVIRONMENT "QPU_TEST_ADAPTER_UNSTEADY=1")
  # What an adapter holds, with device_qpu_bind = finish. Two QPUs, each with
  # an adapter of its own whose first job of a circuit takes 30 ms more; the
  # same chains run twice in one process, the service stopped in between.
  # The adapters outlive the clients of the first run: in the second the QPUs
  # take the circuits from what the adapters say they hold, every task goes
  # to the QPU whose adapter holds its circuit, and the adapters say that no
  # job compiled one. With adapters of before "held" the QPUs take nothing
  # from them, and are told nothing of first jobs.
  qpu_addtest(runtime/qpu/bind:adapter:held ${SHM_TEST_CMD_LIST}
              runtime/qpu/qpu_adapter_run -s runtime/qpu/a_held0.sock runtime/qpu/qpu_adapter_loopback -s runtime/qpu/a_held0.sock -f 30000
              -- runtime/qpu/qpu_adapter_run -s runtime/qpu/a_held1.sock runtime/qpu/qpu_adapter_loopback -s runtime/qpu/a_held1.sock -f 30000
              -- runtime/qpu/qpu_bind -n 2 -l 12 -R 2 -b finish -E 0 -N -h 24 -k 2
              ${_qpu_bf} --mca device_qpu_devices "adapter address=runtime/qpu/a_held0.sock|adapter address=runtime/qpu/a_held1.sock")
  qpu_addtest(runtime/qpu/bind:adapter:old ${SHM_TEST_CMD_LIST}
              runtime/qpu/qpu_adapter_run -s runtime/qpu/a_old0.sock runtime/qpu/qpu_adapter_loopback -s runtime/qpu/a_old0.sock -f 30000 -O
              -- runtime/qpu/qpu_adapter_run -s runtime/qpu/a_old1.sock runtime/qpu/qpu_adapter_loopback -s runtime/qpu/a_old1.sock -f 30000 -O
              -- runtime/qpu/qpu_bind -n 2 -l 12 -R 2 -b finish -E 0 -j 0
              ${_qpu_bf} --mca device_qpu_devices "adapter address=runtime/qpu/a_old0.sock|adapter address=runtime/qpu/a_old1.sock")
  # An adapter started again in the middle of a run: the QPU forgets the
  # circuits it had there, so the next job of the other chain counts as new
  # by its table, and the adapter says that the next job of each was a first
  # job again. One that dropped the session and kept the circuits: the QPU
  # takes them back from what it holds, counts nothing new, and is told no
  # first job but the two of the start. One that only lost a connection: the
  # session is resumed, and the QPU forgets nothing.
  qpu_adapter_addtest(runtime/qpu/bind:adapter:restart a_brestart -f 20000 -F forget:12 RUN runtime/qpu/qpu_bind -n 2 -l 12 -b finish -r -o 1 -g 3 -e 4 --
                      --mca device_qpu_bind finish --mca device_qpu_retry_backoff 30)
  qpu_adapter_addtest(runtime/qpu/bind:adapter:session a_bsession -f 20000 -F nosession:12 RUN runtime/qpu/qpu_bind -n 2 -l 12 -b finish -r -o 1 -k 2 -u 2 -E 2 --
                      --mca device_qpu_bind finish --mca device_qpu_retry_backoff 30)
  qpu_adapter_addtest(runtime/qpu/bind:adapter:resume a_bresume -f 20000 -F drop_submit:7 RUN runtime/qpu/qpu_bind -n 2 -l 12 -b finish -r -y 0 -u 2 -E 2 --
                      --mca device_qpu_bind finish --mca device_qpu_retry_backoff 30)
  set_property(TEST runtime/qpu/bind:adapter:restart runtime/qpu/bind:adapter:session runtime/qpu/bind:adapter:resume
               APPEND PROPERTY ENVIRONMENT "QPU_TEST_ADAPTER_UNSTEADY=1")
  # The hardware guard: an adapter that says it drives a quantum device (the
  # loopback with -P, which drives nothing) is closed as soon as it has said
  # so. With -N the loopback fails the test if it is given a job.
  qpu_adapter_addtest(runtime/qpu/adapter:guard a_guard -P -N RUN runtime/qpu/qpu_guard --)
  # No adapter where one is said to be: no QPU device, and the same answers as
  # for a backend that may not be used.
  qpu_addtest(runtime/qpu/adapter:absent ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_guard -A
              ${_qpu} --mca device_qpu_backend adapter --mca device_qpu_adapter_address runtime/qpu/a_nobody.sock)
  # A key the adapter backend does not know is a list that cannot be read, as for the mock: no QPU at all.
  qpu_addtest(runtime/qpu/adapter:badlist ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_discovery -x
              -- --mca device_qpu_enabled 1 --mca device_qpu_devices "mock|adapter adress=runtime/qpu/a_nobody.sock")
  # The circuits the tests with a simulator of its own use (below) tell the
  # operations of the circuit format apart: taking one for another moves their
  # outcomes far more than sampling does. This needs no adapter.
  qpu_addtest(runtime/qpu/adapter:stat:circuits ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_adapter_stat -S)

  # ---- Optional: the adapter of tools/qpu with Qiskit Aer, a simulator ----
  #
  # Registered only when a Python is found that has qiskit, qiskit-aer and
  # qiskit-qasm3-import; nothing is built with it, and no other test needs it.
  # PARSEC_QPU_ADAPTER_PYTHON names the interpreter; without it, python3 of
  # the path is tried. The adapter is started with --backend aer, the only
  # backend it has: it runs on this machine and reaches no network and no
  # quantum device (no_hardware_in_tests reads these lines too).
  set(PARSEC_QPU_ADAPTER_PYTHON "" CACHE FILEPATH
      "Python interpreter with qiskit, qiskit-aer and qiskit-qasm3-import, for the optional tests of the QPU adapter with Qiskit Aer")
  set(_qpu_python "${PARSEC_QPU_ADAPTER_PYTHON}")
  if(NOT _qpu_python)
    find_program(PARSEC_QPU_ADAPTER_PYTHON3 NAMES python3)
    mark_as_advanced(PARSEC_QPU_ADAPTER_PYTHON3)
    set(_qpu_python "${PARSEC_QPU_ADAPTER_PYTHON3}")
  endif()
  set(PARSEC_QPU_HAVE_AER_ADAPTER FALSE)
  if(_qpu_python)
    execute_process(COMMAND "${_qpu_python}" -c "import qiskit, qiskit_aer, qiskit_qasm3_import"
                    RESULT_VARIABLE _qpu_python_rc OUTPUT_QUIET ERROR_QUIET)
    if(_qpu_python_rc EQUAL 0)
      set(PARSEC_QPU_HAVE_AER_ADAPTER TRUE)
    endif()
  endif()
  # What an adapter holds, through the protocol alone (qpu_held_check.py, which
  # needs a Python and nothing else), first against the adapter of the tests;
  # below against the adapter programs too.
  set(_qpu_any_python "${_qpu_python}")
  if(NOT _qpu_any_python)
    set(_qpu_any_python "${PARSEC_QPU_ADAPTER_PYTHON3}")
  endif()
  if(_qpu_any_python)
    qpu_addtest(runtime/qpu/adapter:protocol ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_adapter_run -s runtime/qpu/a_proto.sock
                runtime/qpu/qpu_adapter_loopback -s runtime/qpu/a_proto.sock -f 20000
                -- "${_qpu_any_python}" ${PROJECT_SOURCE_DIR}/tests/runtime/qpu/qpu_held_check.py --socket runtime/qpu/a_proto.sock
                --texts runtime/qpu/qasm_texts --first-ns 20000000 --no-bad-requests)
    set_tests_properties(runtime/qpu/adapter:protocol PROPERTIES FIXTURES_REQUIRED qpu_qasm_texts)
  endif()
  if(PARSEC_QPU_HAVE_AER_ADAPTER)
    message(STATUS "QPU adapter: tests with Qiskit Aer are registered (${_qpu_python})")
    set(_qpu_aer runtime/qpu/qpu_adapter_run -w 180 -s runtime/qpu/a_aer.sock
        "${_qpu_python}" ${PROJECT_SOURCE_DIR}/tools/qpu/parsec_qpu_adapter_qiskit.py --socket runtime/qpu/a_aer.sock --backend aer)
    # What a circuit PaRSEC wrote means to Qiskit: bit order, parameter slots,
    # every operation against the exact probabilities, the same counts for the
    # same key. An ideal simulator; the gates and the connectivity of a device
    # model, 5 qubits in a line; and that model with its noise.
    qpu_addtest(runtime/qpu/adapter:aer ${SHM_TEST_CMD_LIST} ${_qpu_aer}
                -- runtime/qpu/qpu_adapter_stat -a runtime/qpu/a_aer.sock -w 25)
    qpu_addtest(runtime/qpu/adapter:aer:device ${SHM_TEST_CMD_LIST} ${_qpu_aer} --device generic:5:line --no-noise
                -- runtime/qpu/qpu_adapter_stat -a runtime/qpu/a_aer.sock -w 6)
    qpu_addtest(runtime/qpu/adapter:aer:noise ${SHM_TEST_CMD_LIST} ${_qpu_aer} --device generic:5:line
                -- runtime/qpu/qpu_adapter_stat -a runtime/qpu/a_aer.sock -n -t 0.2 -w 6)
    # What the adapter keeps for a client whose connection is gone: the
    # session, for as long as another connection uses it, for --idle-drop
    # seconds after the last one left, and no longer. No job is submitted.
    qpu_addtest(runtime/qpu/adapter:aer:sessions ${SHM_TEST_CMD_LIST} ${_qpu_aer} --idle-drop 2
                -- runtime/qpu/qpu_adapter_sessions -a runtime/qpu/a_aer.sock -i 2)
    # What the counts follow: three adapters, two started alike and one with
    # another seed. An evaluation gives the same counts at the two, in two
    # processes, and other counts at the third.
    qpu_addtest(runtime/qpu/adapter:aer:seed ${SHM_TEST_CMD_LIST} ${_qpu_aer}
                -- runtime/qpu/qpu_adapter_run -w 180 -s runtime/qpu/a_aer_b.sock
                "${_qpu_python}" ${PROJECT_SOURCE_DIR}/tools/qpu/parsec_qpu_adapter_qiskit.py --socket runtime/qpu/a_aer_b.sock --backend aer
                -- runtime/qpu/qpu_adapter_run -w 180 -s runtime/qpu/a_aer_c.sock
                "${_qpu_python}" ${PROJECT_SOURCE_DIR}/tools/qpu/parsec_qpu_adapter_qiskit.py --socket runtime/qpu/a_aer_c.sock --backend aer --seed 2
                -- runtime/qpu/qpu_adapter_stat -a runtime/qpu/a_aer.sock -b runtime/qpu/a_aer_b.sock -B runtime/qpu/a_aer_c.sock)
    # What it holds: the same chains run twice against it, the service
    # stopped in between, and the second run takes the two circuits from what
    # it says it holds, and is told that no job compiled one.
    qpu_addtest(runtime/qpu/adapter:aer:held ${SHM_TEST_CMD_LIST} ${_qpu_aer}
                -- runtime/qpu/qpu_bind -n 2 -l 4 -R 2 -b finish -E 0 -k 2 -j 2 -a -- --mca device_qpu_enabled 1
                --mca device_qpu_backend adapter --mca device_qpu_adapter_address runtime/qpu/a_aer.sock --mca device_qpu_bind finish)
    # Its protocol: what it holds, in what order, a circuit it dropped (it keeps two here).
    qpu_addtest(runtime/qpu/adapter:aer:protocol ${SHM_TEST_CMD_LIST} ${_qpu_aer} --max-prepared 2
                -- "${_qpu_python}" ${PROJECT_SOURCE_DIR}/tests/runtime/qpu/qpu_held_check.py --socket runtime/qpu/a_aer.sock
                --texts runtime/qpu/qasm_texts --max-prepared 2)
    set_tests_properties(runtime/qpu/adapter:aer:protocol PROPERTIES FIXTURES_REQUIRED qpu_qasm_texts)
    # The seven share a socket, and a Python that starts takes a few seconds: one at a time.
    set_tests_properties(runtime/qpu/adapter:aer runtime/qpu/adapter:aer:device runtime/qpu/adapter:aer:noise
                         runtime/qpu/adapter:aer:sessions runtime/qpu/adapter:aer:seed runtime/qpu/adapter:aer:held
                         runtime/qpu/adapter:aer:protocol
                         PROPERTIES RESOURCE_LOCK qpu_aer_socket TIMEOUT 600)
  else()
    message(STATUS "QPU adapter: no Python with qiskit, qiskit-aer and qiskit-qasm3-import; the optional tests with Qiskit Aer are not registered (PARSEC_QPU_ADAPTER_PYTHON)")
  endif()

  # ---- Optional: the adapter of tools/qpu for CUDA-Q, with its CPU simulator ----
  #
  # PARSEC_QPU_CUDAQ_PYTHON names a Python that has cudaq; without it, python3
  # of the path is tried. Nothing is built with it, and no other test needs it.
  # The adapter is started with --target qpp-cpu, the simulator of CUDA-Q that
  # runs on the CPU: on this machine, with no network and no quantum device.
  # It takes that target and the GPU simulator, and no other
  # (no_hardware_in_tests reads these lines too).
  set(PARSEC_QPU_CUDAQ_PYTHON "" CACHE FILEPATH
      "Python interpreter with cudaq, for the optional tests of the QPU adapter with CUDA-Q")
  set(_qpu_cudaq_python "${PARSEC_QPU_CUDAQ_PYTHON}")
  if(NOT _qpu_cudaq_python)
    find_program(PARSEC_QPU_ADAPTER_PYTHON3 NAMES python3)
    mark_as_advanced(PARSEC_QPU_ADAPTER_PYTHON3)
    set(_qpu_cudaq_python "${PARSEC_QPU_ADAPTER_PYTHON3}")
  endif()
  set(PARSEC_QPU_HAVE_CUDAQ_ADAPTER FALSE)
  if(_qpu_cudaq_python)
    execute_process(COMMAND "${_qpu_cudaq_python}" -c "import sys; sys.exit(0 if sys.version_info >= (3, 6) else 1)"
                    RESULT_VARIABLE _qpu_python_rc OUTPUT_QUIET ERROR_QUIET)
    if(NOT _qpu_python_rc EQUAL 0)
      set(_qpu_cudaq_python "")       # not a Python that can run the adapter: nothing below is registered
    endif()
  endif()
  if(_qpu_cudaq_python)
    # The adapter reads the circuits itself, in Python, and its reader needs
    # no CUDA-Q: so it is checked with any Python, against every text the
    # test of the component's writer wrote (runtime/qpu/qasm, which runs
    # first). Each has to be read as the circuit that was written, and the
    # texts the component's reader refuses have to be refused.
    qpu_addtest(runtime/qpu/adapter:cudaq:reader ${SHM_TEST_CMD_LIST}
                "${_qpu_cudaq_python}" ${PROJECT_SOURCE_DIR}/tools/qpu/parsec_qpu_adapter_cudaq.py --check-reader runtime/qpu/qasm_texts)
    set_tests_properties(runtime/qpu/adapter:cudaq:reader PROPERTIES FIXTURES_REQUIRED qpu_qasm_texts)
    # The targets the adapter takes are its two simulators, and no third: its
    # own help says which. (A test that gave it another target to see it
    # refused would be a test definition that names one.)
    qpu_addtest(runtime/qpu/adapter:cudaq:targets ${SHM_TEST_CMD_LIST}
                "${_qpu_cudaq_python}" ${PROJECT_SOURCE_DIR}/tools/qpu/parsec_qpu_adapter_cudaq.py --help)
    set_tests_properties(runtime/qpu/adapter:cudaq:targets PROPERTIES PASS_REGULAR_EXPRESSION "{nvidia,qpp-cpu}")
    # Two things it says before it loads or starts anything. An option written
    # short is no option: what reads these definitions for their targets reads
    # the whole word. And a target takes the options its table has, no other.
    qpu_addtest(runtime/qpu/adapter:cudaq:short_option ${SHM_TEST_CMD_LIST}
                "${_qpu_cudaq_python}" ${PROJECT_SOURCE_DIR}/tools/qpu/parsec_qpu_adapter_cudaq.py --socket runtime/qpu/a_none.sock --targ qpp-cpu)
    set_tests_properties(runtime/qpu/adapter:cudaq:short_option PROPERTIES PASS_REGULAR_EXPRESSION "unrecognized arguments: --targ" TIMEOUT 60)
    qpu_addtest(runtime/qpu/adapter:cudaq:option ${SHM_TEST_CMD_LIST}
                "${_qpu_cudaq_python}" ${PROJECT_SOURCE_DIR}/tools/qpu/parsec_qpu_adapter_cudaq.py --socket runtime/qpu/a_none.sock --target qpp-cpu --option mqpu)
    set_tests_properties(runtime/qpu/adapter:cudaq:option PROPERTIES PASS_REGULAR_EXPRESSION "the target qpp-cpu takes no option" TIMEOUT 60)
    # Whether cudaq is there, without loading it: loaded, it starts on a GPU if it sees one.
    execute_process(COMMAND "${_qpu_cudaq_python}" -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('cudaq') else 1)"
                    RESULT_VARIABLE _qpu_python_rc OUTPUT_QUIET ERROR_QUIET)
    if(_qpu_python_rc EQUAL 0)
      set(PARSEC_QPU_HAVE_CUDAQ_ADAPTER TRUE)
    endif()
  endif()
  if(PARSEC_QPU_HAVE_CUDAQ_ADAPTER)
    message(STATUS "QPU adapter: tests with CUDA-Q are registered (${_qpu_cudaq_python})")
    set(_qpu_cudaq runtime/qpu/qpu_adapter_run -w 180 -s runtime/qpu/a_cudaq.sock
        "${_qpu_cudaq_python}" ${PROJECT_SOURCE_DIR}/tools/qpu/parsec_qpu_adapter_cudaq.py --socket runtime/qpu/a_cudaq.sock --target qpp-cpu)
    # What a circuit PaRSEC wrote means to this adapter and to CUDA-Q: bit
    # order, parameter slots, every operation against the exact
    # probabilities, the same counts for the same key.
    qpu_addtest(runtime/qpu/adapter:cudaq ${SHM_TEST_CMD_LIST} ${_qpu_cudaq}
                -- runtime/qpu/qpu_adapter_stat -a runtime/qpu/a_cudaq.sock -w 25)
    # The sessions are the protocol half the two adapter programs share.
    qpu_addtest(runtime/qpu/adapter:cudaq:sessions ${SHM_TEST_CMD_LIST} ${_qpu_cudaq} --idle-drop 2
                -- runtime/qpu/qpu_adapter_sessions -a runtime/qpu/a_cudaq.sock -i 2)
    # What the counts follow: the seed the adapter was started with and the
    # key, in another process as in this one, and no seed gives the counts of
    # another. CUDA-Q has one seed for a process, which the adapter sets for
    # every evaluation.
    qpu_addtest(runtime/qpu/adapter:cudaq:seed ${SHM_TEST_CMD_LIST} ${_qpu_cudaq}
                -- runtime/qpu/qpu_adapter_run -w 180 -s runtime/qpu/a_cudaq_b.sock
                "${_qpu_cudaq_python}" ${PROJECT_SOURCE_DIR}/tools/qpu/parsec_qpu_adapter_cudaq.py --socket runtime/qpu/a_cudaq_b.sock --target qpp-cpu
                -- runtime/qpu/qpu_adapter_run -w 180 -s runtime/qpu/a_cudaq_c.sock
                "${_qpu_cudaq_python}" ${PROJECT_SOURCE_DIR}/tools/qpu/parsec_qpu_adapter_cudaq.py --socket runtime/qpu/a_cudaq_c.sock --target qpp-cpu --seed 2
                -- runtime/qpu/qpu_adapter_stat -a runtime/qpu/a_cudaq.sock -b runtime/qpu/a_cudaq_b.sock -B runtime/qpu/a_cudaq_c.sock)
    # An adapter does not start on a path where another one listens: started
    # beside the first, on its socket, a second one says so and ends. (The
    # protocol half does this, for both programs.)
    qpu_addtest(runtime/qpu/adapter:cudaq:taken ${SHM_TEST_CMD_LIST} ${_qpu_cudaq}
                -- "${_qpu_cudaq_python}" ${PROJECT_SOURCE_DIR}/tools/qpu/parsec_qpu_adapter_cudaq.py --socket runtime/qpu/a_cudaq.sock --target qpp-cpu)
    set_tests_properties(runtime/qpu/adapter:cudaq:taken PROPERTIES PASS_REGULAR_EXPRESSION "an adapter listens at runtime/qpu/a_cudaq.sock already")
    # What it holds, as for the adapter with Qiskit Aer.
    qpu_addtest(runtime/qpu/adapter:cudaq:held ${SHM_TEST_CMD_LIST} ${_qpu_cudaq}
                -- runtime/qpu/qpu_bind -n 2 -l 4 -R 2 -b finish -E 0 -k 2 -j 2 -a -- --mca device_qpu_enabled 1
                --mca device_qpu_backend adapter --mca device_qpu_adapter_address runtime/qpu/a_cudaq.sock --mca device_qpu_bind finish)
    # Its protocol, as for the adapter with Qiskit Aer; and it compiles at the
    # first run, so it says what a first job takes more.
    qpu_addtest(runtime/qpu/adapter:cudaq:protocol ${SHM_TEST_CMD_LIST} ${_qpu_cudaq} --max-prepared 2
                -- "${_qpu_cudaq_python}" ${PROJECT_SOURCE_DIR}/tests/runtime/qpu/qpu_held_check.py --socket runtime/qpu/a_cudaq.sock
                --texts runtime/qpu/qasm_texts --max-prepared 2 --first-costs)
    set_tests_properties(runtime/qpu/adapter:cudaq:protocol PROPERTIES FIXTURES_REQUIRED qpu_qasm_texts)
    # The six share a socket: one at a time.
    set_tests_properties(runtime/qpu/adapter:cudaq runtime/qpu/adapter:cudaq:sessions runtime/qpu/adapter:cudaq:seed
                         runtime/qpu/adapter:cudaq:taken runtime/qpu/adapter:cudaq:held runtime/qpu/adapter:cudaq:protocol
                         PROPERTIES RESOURCE_LOCK qpu_cudaq_socket TIMEOUT 600)
  else()
    message(STATUS "QPU adapter: no Python with cudaq; the optional tests with CUDA-Q are not registered (PARSEC_QPU_CUDAQ_PYTHON)")
  endif()

  # The qrmi backends (PARSEC_QPU_WITH_QRMI). None of these tests can reach
  # QRMI or a provider: qpu_qrmi_lowering drives Qiskit's C library alone, on
  # qrmi_target_made_up.json, the configuration of no device; qpu_qrmi_test
  # runs the qrmi_test backend, which makes no call but those of the test's
  # fake service. The qrmi backend itself is never named here
  # (check_no_hardware.cmake).
  if(PARSEC_HAVE_QPU_QRMI)
    set(_qpu_qrmi_target ${PROJECT_SOURCE_DIR}/tests/runtime/qpu/qrmi_target_made_up.json)
    # The target, compiled texts checked line by line, the Sampler's input,
    # and the decoder on results good and broken.
    qpu_addtest(runtime/qpu/qrmi:lowering ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_qrmi_lowering ${_qpu_qrmi_target})
    # Results of Aer's Sampler, stored as IBM's service encodes them
    # (qrmi_results, written by qpu_qrmi_check.py with Qiskit 2.6.2 and Aer
    # 0.18.4, 64 shots, seed 4242), read by the decoder.
    qpu_addtest(runtime/qpu/qrmi:decode ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_qrmi_lowering ${_qpu_qrmi_target}
                --decode ${PROJECT_SOURCE_DIR}/tests/runtime/qpu/qrmi_results --shots 64)
    if(PARSEC_QPU_HAVE_AER_ADAPTER)
      # The texts read by Qiskit and compared with its own writer, their exact
      # distributions with the native circuits', and Aer's results of them
      # read back by the decoder.
      qpu_addtest(runtime/qpu/qrmi:write ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_qrmi_lowering ${_qpu_qrmi_target}
                  --write runtime/qpu/qrmi_texts --shots 64)
      add_test(NAME runtime/qpu/qrmi:qiskit
               COMMAND "${_qpu_python}" -I ${PROJECT_SOURCE_DIR}/tests/runtime/qpu/qpu_qrmi_check.py runtime/qpu/qrmi_texts --shots 64)
      qpu_addtest(runtime/qpu/qrmi:aer ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_qrmi_lowering ${_qpu_qrmi_target}
                  --decode runtime/qpu/qrmi_texts --shots 64)
      set_tests_properties(runtime/qpu/qrmi:write PROPERTIES FIXTURES_SETUP qpu_qrmi_texts)
      set_tests_properties(runtime/qpu/qrmi:qiskit PROPERTIES FIXTURES_REQUIRED qpu_qrmi_texts FIXTURES_SETUP qpu_qrmi_aer
                           TIMEOUT 300 ENVIRONMENT "OMP_NUM_THREADS=2;OPENBLAS_NUM_THREADS=2")
      set_tests_properties(runtime/qpu/qrmi:aer PROPERTIES FIXTURES_REQUIRED qpu_qrmi_aer)
    endif(PARSEC_QPU_HAVE_AER_ADAPTER)

    # The device lists are written out in full: no_hardware_in_tests reads
    # the backend of each, and takes no variable for one.
    # A key the qrmi backends do not know is a list that cannot be read, as
    # for the mock: no QPU at all.
    qpu_addtest(runtime/qpu/qrmi:badlist ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_discovery -x
                -- --mca device_qpu_enabled 1 --mca device_qpu_devices "mock|qrmi_test resource=fake pol=5")
    # Jobs through the backend, the outcomes of each task its own.
    qpu_addtest(runtime/qpu/qrmi:chain ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_qrmi_test
                ${_qpu} --mca device_qpu_devices "qrmi_test resource=fake target=${_qpu_qrmi_target} poll=5 poll_max=20")
    # The target given by the service rather than read from a file.
    qpu_addtest(runtime/qpu/qrmi:chain:target ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_qrmi_test -T ${_qpu_qrmi_target}
                ${_qpu} --mca device_qpu_devices "qrmi_test resource=fake poll=5 poll_max=20")
    # Tasks together in a job: pubs of several sets, tasks of several pubs.
    qpu_addtest(runtime/qpu/qrmi:batch ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_qrmi_test -B -n 48
                ${_qpu} --mca device_qpu_max_batch 4 --mca device_qpu_devices "qrmi_test resource=fake target=${_qpu_qrmi_target} poll=5 poll_max=20 max_circuits=4 max_outstanding=1")
    # Batched requests of a circuit that keeps no parameter: a pub each.
    qpu_addtest(runtime/qpu/qrmi:batch:free ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_qrmi_test -B -Z -n 48
                ${_qpu} --mca device_qpu_max_batch 4 --mca device_qpu_devices "qrmi_test resource=fake target=${_qpu_qrmi_target} poll=5 poll_max=20 max_circuits=4 max_outstanding=1")
    # More outcomes than a task's block holds: the most frequent are kept.
    qpu_addtest(runtime/qpu/qrmi:truncated ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_qrmi_test -W -s 1830 -n 12
                ${_qpu} --mca device_qpu_devices "qrmi_test resource=fake target=${_qpu_qrmi_target} poll=5 poll_max=20")
    # Every way the service can misbehave, once or twice, alone and in batches.
    set(_qpu_qrmi_faults -F refuse:1 -F unknown:1 -F start_denied:1 -F fail:1 -F cancel:1 -F lost:1 -F mute:1 -F hang:1
                         -F flaky:1 -F denied:1
                         -F status_error:2 -F result_error:1 -F corrupt:1)
    qpu_addtest(runtime/qpu/qrmi:faults ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_qrmi_test -n 36 ${_qpu_qrmi_faults}
                ${_qpu} --mca device_qpu_max_retries 8 --mca device_qpu_job_timeout 2000
                --mca device_qpu_devices "qrmi_test resource=fake target=${_qpu_qrmi_target} poll=5 poll_max=20 unavailable_timeout=300")
    qpu_addtest(runtime/qpu/qrmi:faults:batch ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_qrmi_test -B -n 60 ${_qpu_qrmi_faults}
                ${_qpu} --mca device_qpu_max_retries 8 --mca device_qpu_job_timeout 2000 --mca device_qpu_max_batch 4
                --mca device_qpu_devices "qrmi_test resource=fake target=${_qpu_qrmi_target} poll=5 poll_max=20 unavailable_timeout=300 max_circuits=4 max_outstanding=2")

    # The deadline of the calls (call_timeout=, 300 ms here): calls of the
    # fake service that stall, for 2 s or until the test lets them go once
    # the runtime is gone. A start past its deadline is kept under its tag
    # and taken when asked again; a state or a result is asked again; a stop
    # and the end of the handle are waited for by nobody. Each kind once,
    # alone and in batches.
    set(_qpu_qrmi_stalls -F stall_start:1 -F stall_status:1 -F stall_result:1 -F stall_stop:1 -F stall_close:1 -F hang:1
                         --stall-ms 2000 --call-timeout 300)
    qpu_addtest(runtime/qpu/qrmi:stall ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_qrmi_test -n 24 ${_qpu_qrmi_stalls}
                ${_qpu} --mca device_qpu_max_retries 8 --mca device_qpu_job_timeout 10000
                --mca device_qpu_devices "qrmi_test resource=fake target=${_qpu_qrmi_target} poll=5 poll_max=20 unavailable_timeout=8000 call_timeout=300")
    qpu_addtest(runtime/qpu/qrmi:stall:batch ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_qrmi_test -B -n 48 ${_qpu_qrmi_stalls}
                ${_qpu} --mca device_qpu_max_retries 8 --mca device_qpu_job_timeout 10000 --mca device_qpu_max_batch 4
                --mca device_qpu_devices "qrmi_test resource=fake target=${_qpu_qrmi_target} poll=5 poll_max=20 unavailable_timeout=8000 call_timeout=300 max_circuits=4 max_outstanding=2")
    # A start past its deadline that comes back with its credentials refused:
    # no task was created, the job is started again, and fails nothing.
    qpu_addtest(runtime/qpu/qrmi:stall:denied ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_qrmi_test -n 24 -F stall_start:1 -F start_denied:1
                --stall-ms 2000 --call-timeout 300
                ${_qpu} --mca device_qpu_devices "qrmi_test resource=fake target=${_qpu_qrmi_target} poll=5 poll_max=20 unavailable_timeout=10000 call_timeout=300")
    # A job asked again while the credentials are refused, until 1.9 s: the
    # back-off asks at 1.5 s and then 3.1 s, and the job is asked once more
    # when its 2.5 s are up, and taken then.
    qpu_addtest(runtime/qpu/qrmi:last ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_qrmi_test -n 24 --deny-ms 1900 --call-timeout 300
                ${_qpu} --mca device_qpu_devices "qrmi_test resource=fake target=${_qpu_qrmi_target} poll=5 poll_max=20 unavailable_timeout=2500 call_timeout=300")
    # QPU fake refuses the credentials until it is taken for down, and every
    # start of it then takes 700 ms, past its 300 ms deadline: tried again,
    # the start is pending, asked again every 100 ms, and taken once it
    # returns: fake comes back. fake2 takes a job every 100 ms meanwhile.
    qpu_addtest(runtime/qpu/qrmi:stall:back ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_qrmi_test -n 60 --deny-ms 2000 --slow-start-ms 700
                --aim fake --back --kept-wait-ms 200 --call-timeout 300
                ${_qpu} --mca device_qpu_max_retries 8
                --mca device_qpu_devices "qrmi_test resource=fake target=${_qpu_qrmi_target} poll=5 poll_max=20 unavailable_timeout=1500 call_timeout=300 max_outstanding=1|qrmi_test resource=fake2 target=${_qpu_qrmi_target} poll=5 poll_max=20 unavailable_timeout=1500 call_timeout=300 submit_interval=100")
    # A state of QPU fake that never comes: its calls fail at once, its jobs
    # fail after unavailable_timeout and are tried again, it is taken for
    # down once it took no job for as long, and its tasks run on fake2; its
    # backend's thread frees the handle once the call returns, after the end
    # of the context. fake2 takes a submission every 100 ms, so that fake is
    # asked again before the run ends.
    qpu_addtest(runtime/qpu/qrmi:stall:forever ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_qrmi_test -n 40
                -F stall_status:1 --stall-ms 0 --aim fake --down --call-timeout 300
                ${_qpu} --mca device_qpu_max_retries 8
                --mca device_qpu_devices "qrmi_test resource=fake target=${_qpu_qrmi_target} poll=5 poll_max=20 unavailable_timeout=1000 call_timeout=300|qrmi_test resource=fake2 target=${_qpu_qrmi_target} poll=5 poll_max=20 unavailable_timeout=1000 call_timeout=300 submit_interval=100")
    # A start of QPU fake that never comes: kept under its tag, given up, the
    # QPU taken for down; tried again later, it is still held and stays down.
    # fake2 takes a submission every 100 ms, so the run lasts past that.
    qpu_addtest(runtime/qpu/qrmi:stall:startdown ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_qrmi_test -n 40
                -F stall_start:1 --stall-ms 0 --aim fake --down --call-timeout 300
                ${_qpu} --mca device_qpu_max_retries 8
                --mca device_qpu_devices "qrmi_test resource=fake target=${_qpu_qrmi_target} poll=5 poll_max=20 unavailable_timeout=1000 call_timeout=300|qrmi_test resource=fake2 target=${_qpu_qrmi_target} poll=5 poll_max=20 unavailable_timeout=1000 call_timeout=300 submit_interval=100")
    # Every call takes 0.8 of the deadline: nothing is late. Then a backend
    # with 4 jobs in flight: its wait() makes no call past its own time but
    # the first, and one more at most once woken; it is closed with them in
    # flight, its stops take longer than the deadline: close() returns after
    # it, and the stops are sent after.
    qpu_addtest(runtime/qpu/qrmi:slow ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_qrmi_test -n 6 --slow-ms 400 --call-timeout 500 --direct 4 --direct-wake
                ${_qpu} --mca device_qpu_devices "qrmi_test resource=fake target=${_qpu_qrmi_target} poll=5 poll_max=20 unavailable_timeout=8000 call_timeout=500")
    # Every call takes the deadline, give or take 10%: answers that come as
    # the deadline passes, a few hundred of them.
    qpu_addtest(runtime/qpu/qrmi:edge ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_qrmi_test -n 50 --slow-ms 20 --jitter 10 --call-timeout 20
                ${_qpu} --mca device_qpu_devices "qrmi_test resource=fake target=${_qpu_qrmi_target} poll=5 poll_max=20 unavailable_timeout=30000 call_timeout=20")
    # The target of QPU fake never comes: it does not open, and the run uses
    # fake2.
    qpu_addtest(runtime/qpu/qrmi:stall:open ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_qrmi_test -T ${_qpu_qrmi_target}
                -F stall_target:1 --stall-ms 0 --aim fake --usable 1 --opens 2 --call-timeout 300
                ${_qpu} --mca device_qpu_devices "qrmi_test resource=fake poll=5 poll_max=20 call_timeout=300|qrmi_test resource=fake2 target=${_qpu_qrmi_target} poll=5 poll_max=20 call_timeout=300")
    # The service stopped by hand between two taskpools, and brought up again
    # by a worker, which opens the backend again.
    qpu_addtest(runtime/qpu/qrmi:reopen ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_qrmi_test --pools 2 --opens 2
                ${_qpu} --mca device_qpu_devices "qrmi_test resource=fake target=${_qpu_qrmi_target} poll=5 poll_max=20")
    # The service stopped by hand and brought up again while the backend
    # thread of the first taskpool's QPU fake is still inside a call. (Not a
    # second context: PaRSEC adds no device to one.)
    qpu_addtest(runtime/qpu/qrmi:stall:twice ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_qrmi_test -n 40 --pools 2 --opens 4
                -F stall_status:1 --stall-ms 0 --aim fake --down --call-timeout 300
                ${_qpu} --mca device_qpu_max_retries 8
                --mca device_qpu_devices "qrmi_test resource=fake target=${_qpu_qrmi_target} poll=5 poll_max=20 unavailable_timeout=1000 call_timeout=300|qrmi_test resource=fake2 target=${_qpu_qrmi_target} poll=5 poll_max=20 unavailable_timeout=1000 call_timeout=300 submit_interval=100")
    # The service stopped by hand with jobs in flight and tasks waiting, every
    # call 400 ms of a 500 ms deadline: its progress thread ends the call it
    # is in and makes one more at most, admits no other job, and the backend
    # closes within a deadline. Its tasks never complete: the test leaves
    # without parsec_fini().
    qpu_addtest(runtime/qpu/qrmi:stop ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_qrmi_test -n 48 --slow-ms 400 --call-timeout 500 --stop-in-flight 4
                ${_qpu} --mca device_qpu_devices "qrmi_test resource=fake target=${_qpu_qrmi_target} poll=5 poll_max=20 max_outstanding=16 unavailable_timeout=8000 call_timeout=500")
    # The same, the progress thread asking about its 8 jobs when the stop
    # comes: wait() makes one call more at most.
    qpu_addtest(runtime/qpu/qrmi:stop:wait ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_qrmi_test -n 48 --slow-ms 400 --call-timeout 500 --stop-asked 2
                ${_qpu} --mca device_qpu_devices "qrmi_test resource=fake target=${_qpu_qrmi_target} poll=5 poll_max=20 max_outstanding=8 unavailable_timeout=8000 call_timeout=500")
    set_tests_properties(runtime/qpu/qrmi:stall runtime/qpu/qrmi:stall:batch runtime/qpu/qrmi:stall:denied runtime/qpu/qrmi:last
                         runtime/qpu/qrmi:stall:back runtime/qpu/qrmi:stall:forever
                         runtime/qpu/qrmi:stall:startdown runtime/qpu/qrmi:slow runtime/qpu/qrmi:edge
                         runtime/qpu/qrmi:stall:open runtime/qpu/qrmi:reopen runtime/qpu/qrmi:stall:twice
                         runtime/qpu/qrmi:stop runtime/qpu/qrmi:stop:wait
                         PROPERTIES TIMEOUT 180)
  endif(PARSEC_HAVE_QPU_QRMI)

  if( MPI_C_FOUND )
    # The QPU on rank 0 and on the last rank, tasks on every rank.
    qpu_adapter_addtest(runtime/qpu/adapter:chain:mp a_mp RUN ${MPI_TEST_CMD_LIST} 4 runtime/qpu/qpu_chain -n 24 -l 3 --)
    qpu_adapter_addtest(runtime/qpu/adapter:chain:mp:last a_mplast RUN ${MPI_TEST_CMD_LIST} 4 runtime/qpu/qpu_chain -n 24 -l 3 -q 99 --
                        --mca device_qpu_owner_rank -1)
  endif( MPI_C_FOUND )
endif(PARSEC_HAVE_QPU)
