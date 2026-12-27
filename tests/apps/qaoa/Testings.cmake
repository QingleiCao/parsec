#
# Copyright (c) 2026      The University of Tennessee and The University
#                         of Tennessee Research Foundation.  All rights
#                         reserved.
#
# The quantum jobs go to the exact sampler of the QPU component or to its
# mock backend; no test can reach a device. The first four tests do not
# start the runtime; the others run the application on it.

if(PARSEC_HAVE_QPU)
  function(qaoa_addtest name)
    parsec_addtest_cmd(${name} ${ARGN})
    set_tests_properties(${name} PROPERTIES TIMEOUT 300)
  endfunction(qaoa_addtest)

  # The arithmetic: decomposition, fields, bit order, circuit, closed forms,
  # accept rule, optimizer, enumerations, statistics.
  qaoa_addtest(apps/qaoa/math ${SHM_TEST_CMD_LIST} apps/qaoa/qaoa_math_test)

  # The sequential reference on every fixed instance, with its invariants.
  qaoa_addtest(apps/qaoa/reference ${SHM_TEST_CMD_LIST} apps/qaoa/qaoa_reference)
  # The same with the circuits of before, the fields as numbers (-N). The
  # programs say which they ran, and a test of -N fails if it was not that.
  qaoa_addtest(apps/qaoa/reference:numbers ${SHM_TEST_CMD_LIST} apps/qaoa/qaoa_reference -N)
  set_tests_properties(apps/qaoa/reference:numbers PROPERTIES FAIL_REGULAR_EXPRESSION "fields were parameters")

  # The same program as it is run for a measurement: a generated graph, two
  # layers, timers; and every job a blocking call of one millisecond through
  # the mock backend, which is the sequential baseline.
  qaoa_addtest(apps/qaoa/reference:generated ${SHM_TEST_CMD_LIST} apps/qaoa/qaoa_reference
               -g 6:6:3:2 -p 2 -T 3 -R 2 -s 200 -P 1 -t)
  qaoa_addtest(apps/qaoa/reference:blocking ${SHM_TEST_CMD_LIST} apps/qaoa/qaoa_reference
               -i ring64 -b -d const:1000 -T 2 -R 2)

  # The application, one taskpool per instance and setting, each compared
  # with the sequential reference: the same states, byte for byte. A job
  # takes up to two milliseconds, drawn per job, so jobs end in an order
  # that is not the one they were submitted in.
  set(_qaoa -- --mca device_qpu_enabled 1 --mca device_qpu_mock_delay uniform:0:2000)
  qaoa_addtest(apps/qaoa ${SHM_TEST_CMD_LIST} apps/qaoa/testing_qaoa ${_qaoa})
  # Every run checks that its updates ran the reference's circuits, and that
  # a block kept one circuit for the whole run; and it runs the reference
  # with the fields as numbers too, which has to end in the same states.
  # Here the application with the circuits of before.
  qaoa_addtest(apps/qaoa:numbers ${SHM_TEST_CMD_LIST} apps/qaoa/testing_qaoa -N ${_qaoa})
  set_tests_properties(apps/qaoa:numbers PROPERTIES FAIL_REGULAR_EXPRESSION "fields were parameters")
  # Fields that reach 0 and leave it, which a circuit that drops a rotation
  # by 0 would show; and three layers.
  qaoa_addtest(apps/qaoa:fields:zero ${SHM_TEST_CMD_LIST} apps/qaoa/testing_qaoa -g rand:6:12:6:2 -p 3 -T 2 -R 3 -P 1 ${_qaoa})
  # Other seeds of the mock: other samples, and other job times.
  qaoa_addtest(apps/qaoa:seed2 ${SHM_TEST_CMD_LIST} apps/qaoa/testing_qaoa ${_qaoa} --mca device_qpu_mock_seed 2)
  qaoa_addtest(apps/qaoa:seed3 ${SHM_TEST_CMD_LIST} apps/qaoa/testing_qaoa ${_qaoa} --mca device_qpu_mock_seed 3)
  # One job at a time at the QPU, and sixteen.
  qaoa_addtest(apps/qaoa:1slot ${SHM_TEST_CMD_LIST} apps/qaoa/testing_qaoa
               ${_qaoa} --mca device_qpu_max_outstanding 1 --mca device_qpu_mock_slots 1)
  qaoa_addtest(apps/qaoa:16slots ${SHM_TEST_CMD_LIST} apps/qaoa/testing_qaoa
               ${_qaoa} --mca device_qpu_max_outstanding 16 --mca device_qpu_mock_slots 16 --mca device_qpu_mock_threads 4)
  # One worker thread: nothing in the application waits for a job.
  qaoa_addtest(apps/qaoa:1worker ${SHM_TEST_CMD_LIST} apps/qaoa/testing_qaoa ${_qaoa} --mca runtime_num_cores 1)
  # One evaluation in five fails for good, the same ones in the reference;
  # and every evaluation fails once and works when the runtime tries again,
  # which the application must not see.
  qaoa_addtest(apps/qaoa:fail ${SHM_TEST_CMD_LIST} apps/qaoa/testing_qaoa -F keys ${_qaoa})
  qaoa_addtest(apps/qaoa:fail:retried ${SHM_TEST_CMD_LIST} apps/qaoa/testing_qaoa -F first
               ${_qaoa} --mca device_qpu_mock_faults fail:first=1)
  # Tasks that share jobs: one job at a time at the QPU, of up to eight
  # tasks. The states are the reference's all the same; with evaluations
  # that fail for good, which take those that share their job down once;
  # and with every first job failing, shared or not.
  set(_qaoa_one ${_qaoa} --mca device_qpu_max_outstanding 1 --mca device_qpu_mock_slots 1 --mca device_qpu_max_batch 8
                --mca device_qpu_mock_job_delay const:500)
  qaoa_addtest(apps/qaoa:coalesce ${SHM_TEST_CMD_LIST} apps/qaoa/testing_qaoa -C ${_qaoa_one})
  qaoa_addtest(apps/qaoa:coalesce:fail ${SHM_TEST_CMD_LIST} apps/qaoa/testing_qaoa -C -F keys ${_qaoa_one})
  qaoa_addtest(apps/qaoa:coalesce:fail:retried ${SHM_TEST_CMD_LIST} apps/qaoa/testing_qaoa -C -F first
               ${_qaoa_one} --mca device_qpu_mock_faults fail:first=1)
  # Three places at the QPU and jobs of up to four tasks; and a minimum time between two submissions.
  qaoa_addtest(apps/qaoa:coalesce:3slots ${SHM_TEST_CMD_LIST} apps/qaoa/testing_qaoa -C
               ${_qaoa} --mca device_qpu_max_outstanding 3 --mca device_qpu_mock_slots 3 --mca device_qpu_max_batch 4)
  qaoa_addtest(apps/qaoa:coalesce:interval ${SHM_TEST_CMD_LIST} apps/qaoa/testing_qaoa -C -i ring64
               ${_qaoa} --mca device_qpu_max_batch 16 --mca device_qpu_submit_interval 2)
  # The colour-synchronous control (C-sync): every instance under four
  # settings, the same states, and no block of a colour started before the
  # colour before was done.
  qaoa_addtest(apps/qaoa:sync ${SHM_TEST_CMD_LIST} apps/qaoa/testing_qaoa -y ${_qaoa})
  qaoa_addtest(apps/qaoa:sync:fail ${SHM_TEST_CMD_LIST} apps/qaoa/testing_qaoa -y -F keys ${_qaoa})
  # Block graphs of other shapes: a grid, all pairs, random pairs; with C-sync on the random one.
  qaoa_addtest(apps/qaoa:grid ${SHM_TEST_CMD_LIST} apps/qaoa/testing_qaoa -g grid:16:6:2:2 -T 3 -R 3 ${_qaoa})
  qaoa_addtest(apps/qaoa:complete ${SHM_TEST_CMD_LIST} apps/qaoa/testing_qaoa -g complete:8:5:2:1 -T 3 -R 3 ${_qaoa})
  qaoa_addtest(apps/qaoa:rand ${SHM_TEST_CMD_LIST} apps/qaoa/testing_qaoa -g rand:12:6:2:2 -T 3 -R 6 -P 1 ${_qaoa})
  qaoa_addtest(apps/qaoa:rand:sync ${SHM_TEST_CMD_LIST} apps/qaoa/testing_qaoa -y -g rand:12:6:2:2 -T 3 -R 6 -P 1 ${_qaoa})
  # A generated instance, as for a measurement: 8 blocks of 10 qubits, two layers.
  qaoa_addtest(apps/qaoa:generated ${SHM_TEST_CMD_LIST} apps/qaoa/testing_qaoa -g 8:10:4:3 -p 2 -T 4 -R 3 -s 256 ${_qaoa})
  # Blocks of different sizes: 4 and 6 vertices in turn on a grid (-g with lists).
  qaoa_addtest(apps/qaoa:mixed ${SHM_TEST_CMD_LIST} apps/qaoa/testing_qaoa -g grid:16:4,6:1,3:2 -T 3 -R 3 ${_qaoa})

  # Several QPUs. Three on one rank: the blocks' jobs go to whichever has a
  # place, or each block names its own (-Q), and the answers are the
  # reference's either way, because what an evaluation gives depends on its
  # key and not on the QPU that ran it. The list separates its entries with
  # '|': a ';' would end the argument in a CMake list.
  qaoa_addtest(apps/qaoa:qpus ${SHM_TEST_CMD_LIST} apps/qaoa/testing_qaoa ${_qaoa} --mca device_qpu_devices "mock|mock|mock")
  qaoa_addtest(apps/qaoa:qpus:named ${SHM_TEST_CMD_LIST} apps/qaoa/testing_qaoa -Q ${_qaoa} --mca device_qpu_devices "mock|mock|mock")
  qaoa_addtest(apps/qaoa:qpus:sync ${SHM_TEST_CMD_LIST} apps/qaoa/testing_qaoa -y ${_qaoa} --mca device_qpu_devices "mock|mock")
  qaoa_addtest(apps/qaoa:qpus:fail ${SHM_TEST_CMD_LIST} apps/qaoa/testing_qaoa -F keys ${_qaoa} --mca device_qpu_devices "mock|mock|mock")
  qaoa_addtest(apps/qaoa:qpus:fail:named ${SHM_TEST_CMD_LIST} apps/qaoa/testing_qaoa -Q -F keys ${_qaoa} --mca device_qpu_devices "mock|mock")
  qaoa_addtest(apps/qaoa:qpus:grid ${SHM_TEST_CMD_LIST} apps/qaoa/testing_qaoa -g grid:16:6:2:2 -T 3 -R 3 ${_qaoa}
               --mca device_qpu_devices "mock slots=1 max_outstanding=1|mock slots=3 max_outstanding=3")
  qaoa_addtest(apps/qaoa:qpus:mixed ${SHM_TEST_CMD_LIST} apps/qaoa/testing_qaoa -g grid:16:4,6:1,3:2 -T 3 -R 3 ${_qaoa}
               --mca device_qpu_devices "mock|mock|mock")
  # And with device_qpu_bind = width, which takes the blocks' jobs out of their
  # order to keep each QPU at one width: the answers are the reference's still.
  qaoa_addtest(apps/qaoa:qpus:mixed:width ${SHM_TEST_CMD_LIST} apps/qaoa/testing_qaoa -g grid:16:4,6:1,3:2 -T 3 -R 3 ${_qaoa}
               --mca device_qpu_devices "mock|mock|mock" --mca device_qpu_bind width)

  # The same with device_qpu_bind = finish, and mocks whose first job of a
  # circuit takes 3 ms longer: which QPU a task goes to is another matter
  # then, and a QPU may leave a task to another one. No answer changes.
  # (The lists are written out: the script that reads these definitions for
  # backends that drive hardware refuses a list it cannot read.)
  set(_qaoa_bind ${_qaoa} --mca device_qpu_bind finish --mca device_qpu_mock_first_delay const:3000)
  qaoa_addtest(apps/qaoa:bind ${SHM_TEST_CMD_LIST} apps/qaoa/testing_qaoa ${_qaoa_bind} --mca device_qpu_devices "mock|mock|mock")
  qaoa_addtest(apps/qaoa:bind:1slot ${SHM_TEST_CMD_LIST} apps/qaoa/testing_qaoa ${_qaoa_bind} --mca device_qpu_devices "mock slots=1 max_outstanding=1|mock slots=1 max_outstanding=1|mock slots=1 max_outstanding=1|mock slots=1 max_outstanding=1")
  qaoa_addtest(apps/qaoa:bind:sync ${SHM_TEST_CMD_LIST} apps/qaoa/testing_qaoa -y ${_qaoa_bind} --mca device_qpu_devices "mock slots=1 max_outstanding=1|mock slots=1 max_outstanding=1|mock slots=1 max_outstanding=1|mock slots=1 max_outstanding=1")
  qaoa_addtest(apps/qaoa:bind:fail ${SHM_TEST_CMD_LIST} apps/qaoa/testing_qaoa -F keys ${_qaoa_bind} --mca device_qpu_devices "mock|mock|mock")
  qaoa_addtest(apps/qaoa:bind:batch ${SHM_TEST_CMD_LIST} apps/qaoa/testing_qaoa ${_qaoa_bind} --mca device_qpu_devices "mock slots=1 max_outstanding=1|mock slots=1 max_outstanding=1|mock slots=1 max_outstanding=1|mock slots=1 max_outstanding=1"
               --mca device_qpu_max_batch 4)
  qaoa_addtest(apps/qaoa:bind:grid ${SHM_TEST_CMD_LIST} apps/qaoa/testing_qaoa -g grid:16:6:2:2 -T 3 -R 3 ${_qaoa_bind}
               --mca device_qpu_devices "mock slots=1 max_outstanding=1|mock slots=1 max_outstanding=1|mock slots=1 max_outstanding=1|mock slots=1 max_outstanding=1")

  if( MPI_C_FOUND )
    # The same on several ranks: block b on rank b modulo their number, the
    # QPU on rank 0. Some instances have fewer blocks than there are ranks.
    foreach(_np 2 4)
      qaoa_addtest(apps/qaoa:mp:${_np} ${MPI_TEST_CMD_LIST} ${_np} apps/qaoa/testing_qaoa ${_qaoa})
    endforeach()
    # Three ranks: a block count that is a multiple of the rank count for some instances only.
    qaoa_addtest(apps/qaoa:mp:3 ${MPI_TEST_CMD_LIST} 3 apps/qaoa/testing_qaoa ${_qaoa})
    # The QPU on the last rank.
    qaoa_addtest(apps/qaoa:mp:last ${MPI_TEST_CMD_LIST} 4 apps/qaoa/testing_qaoa ${_qaoa} --mca device_qpu_owner_rank -1)
    # QPUs on several ranks: the blocks' quantum tasks go to the ranks that
    # own one in turn, and the ranks that own none run only classical tasks.
    qaoa_addtest(apps/qaoa:qpus:mp:2 ${MPI_TEST_CMD_LIST} 2 apps/qaoa/testing_qaoa ${_qaoa} --mca device_qpu_devices "mock@0|mock@1")
    qaoa_addtest(apps/qaoa:qpus:mp:4 ${MPI_TEST_CMD_LIST} 4 apps/qaoa/testing_qaoa -Q ${_qaoa} --mca device_qpu_devices "mock@0|mock@-1|mock@-1")
    qaoa_addtest(apps/qaoa:qpus:sync:mp:3 ${MPI_TEST_CMD_LIST} 3 apps/qaoa/testing_qaoa -y ${_qaoa} --mca device_qpu_devices "mock@1|mock@2")
    qaoa_addtest(apps/qaoa:qpus:fail:mp ${MPI_TEST_CMD_LIST} 2 apps/qaoa/testing_qaoa -F keys ${_qaoa} --mca device_qpu_devices "mock@0|mock@1|mock@1")
    qaoa_addtest(apps/qaoa:bind:mp:2 ${MPI_TEST_CMD_LIST} 2 apps/qaoa/testing_qaoa ${_qaoa_bind} --mca device_qpu_devices "mock@0|mock@0|mock@1|mock@1")
    qaoa_addtest(apps/qaoa:bind:fail:mp ${MPI_TEST_CMD_LIST} 2 apps/qaoa/testing_qaoa -F keys ${_qaoa_bind} --mca device_qpu_devices "mock@0|mock@1|mock@1")
    qaoa_addtest(apps/qaoa:fail:mp ${MPI_TEST_CMD_LIST} 2 apps/qaoa/testing_qaoa -F keys ${_qaoa})
    # C-sync on three ranks, and with failing evaluations on four.
    qaoa_addtest(apps/qaoa:sync:mp:3 ${MPI_TEST_CMD_LIST} 3 apps/qaoa/testing_qaoa -y ${_qaoa})
    qaoa_addtest(apps/qaoa:sync:fail:mp ${MPI_TEST_CMD_LIST} 4 apps/qaoa/testing_qaoa -y -F keys ${_qaoa})
    # Baseline B, the hand-written MPI program, on 1, 2 and 4 ranks; on a
    # random block graph with skipped updates; with one job at a time.
    foreach(_np 1 2 4)
      qaoa_addtest(apps/qaoa/mpi:${_np} ${MPI_TEST_CMD_LIST} ${_np} apps/qaoa/qaoa_mpi ${_qaoa})
    endforeach()
    qaoa_addtest(apps/qaoa/mpi:rand ${MPI_TEST_CMD_LIST} 3 apps/qaoa/qaoa_mpi -g rand:12:6:2:2 -T 3 -R 6 -P 1 ${_qaoa})
    # The baseline with the circuits of before (-N), as the reference has them.
    qaoa_addtest(apps/qaoa/mpi:numbers ${MPI_TEST_CMD_LIST} 2 apps/qaoa/qaoa_mpi -N ${_qaoa})
    set_tests_properties(apps/qaoa/mpi:numbers PROPERTIES FAIL_REGULAR_EXPRESSION "fields were parameters")
    # More ranks than blocks: a rank with no block takes part in every exchange.
    qaoa_addtest(apps/qaoa/mpi:spare ${MPI_TEST_CMD_LIST} 4 apps/qaoa/qaoa_mpi -i rand12 ${_qaoa})
    # C-sync with more ranks than blocks, and a complete block graph (a colour per block).
    qaoa_addtest(apps/qaoa:sync:spare ${MPI_TEST_CMD_LIST} 4 apps/qaoa/testing_qaoa -y -i rand12 ${_qaoa})
    qaoa_addtest(apps/qaoa:sync:complete ${MPI_TEST_CMD_LIST} 3 apps/qaoa/testing_qaoa -y -g complete:8:5:2:1 -T 2 -R 2 ${_qaoa})
    qaoa_addtest(apps/qaoa/mpi:1slot ${MPI_TEST_CMD_LIST} 2 apps/qaoa/qaoa_mpi -g grid:16:6:2:2 -T 3 -R 2
                 ${_qaoa} --mca device_qpu_max_outstanding 1 --mca device_qpu_mock_slots 1)
    # Tasks that share jobs, the blocks on four ranks; and with failing evaluations, the QPU on the last of three.
    qaoa_addtest(apps/qaoa:coalesce:mp ${MPI_TEST_CMD_LIST} 4 apps/qaoa/testing_qaoa -C ${_qaoa_one})
    qaoa_addtest(apps/qaoa:coalesce:fail:mp ${MPI_TEST_CMD_LIST} 3 apps/qaoa/testing_qaoa -C -F keys
                 ${_qaoa_one} --mca device_qpu_owner_rank -1)
  endif( MPI_C_FOUND )
  # The same application with the adapter backend: its circuits cross a socket
  # as OpenQASM 3 to the adapter of the tests (tests/runtime/qpu), which answers
  # from the sampler. The final states are the reference's bit for bit only if
  # every circuit was read back as it was written.
  qaoa_addtest(apps/qaoa:adapter ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_adapter_run -s apps/qaoa/a_qaoa.sock
               runtime/qpu/qpu_adapter_loopback -s apps/qaoa/a_qaoa.sock
               -- apps/qaoa/testing_qaoa -- --mca device_qpu_enabled 1 --mca device_qpu_backend adapter
               --mca device_qpu_adapter_address apps/qaoa/a_qaoa.sock)
  # Tasks that share jobs.
  qaoa_addtest(apps/qaoa:adapter:shared ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_adapter_run -s apps/qaoa/a_shared.sock
               runtime/qpu/qpu_adapter_loopback -s apps/qaoa/a_shared.sock
               -- apps/qaoa/testing_qaoa -- --mca device_qpu_enabled 1 --mca device_qpu_backend adapter
               --mca device_qpu_adapter_address apps/qaoa/a_shared.sock
               --mca device_qpu_max_outstanding 2 --mca device_qpu_max_batch 8)
  # Run twice against one adapter that stays up, with device_qpu_bind =
  # finish: the first run compiles its circuits there; the second takes them
  # from what the adapter says it holds, and the adapter says none of its jobs
  # compiled one. Both compare with the reference.
  set(_qaoa_twice -- --mca device_qpu_enabled 1 --mca device_qpu_backend adapter
      --mca device_qpu_adapter_address apps/qaoa/a_twice.sock --mca device_qpu_bind finish)
  qaoa_addtest(apps/qaoa:adapter:twice ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_adapter_run -s apps/qaoa/a_twice.sock
               runtime/qpu/qpu_adapter_loopback -s apps/qaoa/a_twice.sock -f 2000
               -- apps/qaoa/testing_qaoa -i rand16 -Z 1 ${_qaoa_twice}
               --then apps/qaoa/testing_qaoa -i rand16 -Y 0 -W 1 ${_qaoa_twice})
  if( MPI_C_FOUND )
    qaoa_addtest(apps/qaoa:adapter:mp ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_adapter_run -s apps/qaoa/a_mp.sock
                 runtime/qpu/qpu_adapter_loopback -s apps/qaoa/a_mp.sock
                 -- ${MPI_TEST_CMD_LIST} 4 apps/qaoa/testing_qaoa -- --mca device_qpu_enabled 1 --mca device_qpu_backend adapter
                 --mca device_qpu_adapter_address apps/qaoa/a_mp.sock)
  endif( MPI_C_FOUND )
  # Optional (tests/runtime/qpu/Testings.cmake says when): the application on
  # Qiskit Aer through the adapter of tools/qpu. A simulator of its own does
  # not give the counts of the sampler, so nothing is compared with the
  # reference (-c 0): every circuit of the application is taken and run by
  # Qiskit, and every evaluation comes back.
  if(PARSEC_QPU_HAVE_AER_ADAPTER)
    qaoa_addtest(apps/qaoa:adapter:aer ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_adapter_run -w 180 -s apps/qaoa/a_aer.sock
                 "${_qpu_python}" ${PROJECT_SOURCE_DIR}/tools/qpu/parsec_qpu_adapter_qiskit.py --socket apps/qaoa/a_aer.sock --backend aer
                 -- apps/qaoa/testing_qaoa -c 0 -- --mca device_qpu_enabled 1 --mca device_qpu_backend adapter
                 --mca device_qpu_adapter_address apps/qaoa/a_aer.sock)
    set_tests_properties(apps/qaoa:adapter:aer PROPERTIES TIMEOUT 600)
  endif()
  # Optional as well: the application on the CPU simulator of CUDA-Q, through
  # the other adapter of tools/qpu, on one QPU; and on two, each an adapter of
  # its own. There every task names its QPU (-Q), in turn, and a task that
  # names a QPU runs on no other: a run that ends had its jobs on both.
  # Nothing is compared with the reference here either.
  if(PARSEC_QPU_HAVE_CUDAQ_ADAPTER)
    qaoa_addtest(apps/qaoa:adapter:cudaq ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_adapter_run -w 180 -s apps/qaoa/a_cudaq.sock
                 "${_qpu_cudaq_python}" ${PROJECT_SOURCE_DIR}/tools/qpu/parsec_qpu_adapter_cudaq.py --socket apps/qaoa/a_cudaq.sock --target qpp-cpu
                 -- apps/qaoa/testing_qaoa -c 0 -- --mca device_qpu_enabled 1 --mca device_qpu_backend adapter
                 --mca device_qpu_adapter_address apps/qaoa/a_cudaq.sock)
    qaoa_addtest(apps/qaoa:adapter:cudaq:two ${SHM_TEST_CMD_LIST} runtime/qpu/qpu_adapter_run -w 180 -s apps/qaoa/a_cudaq0.sock
                 "${_qpu_cudaq_python}" ${PROJECT_SOURCE_DIR}/tools/qpu/parsec_qpu_adapter_cudaq.py --socket apps/qaoa/a_cudaq0.sock --target qpp-cpu
                 -- runtime/qpu/qpu_adapter_run -w 180 -s apps/qaoa/a_cudaq1.sock
                 "${_qpu_cudaq_python}" ${PROJECT_SOURCE_DIR}/tools/qpu/parsec_qpu_adapter_cudaq.py --socket apps/qaoa/a_cudaq1.sock --target qpp-cpu
                 -- apps/qaoa/testing_qaoa -Q -c 0 -- --mca device_qpu_enabled 1
                 --mca device_qpu_devices "adapter address=apps/qaoa/a_cudaq0.sock|adapter address=apps/qaoa/a_cudaq1.sock")
    set_tests_properties(apps/qaoa:adapter:cudaq apps/qaoa:adapter:cudaq:two PROPERTIES TIMEOUT 600)
  endif()
endif(PARSEC_HAVE_QPU)
