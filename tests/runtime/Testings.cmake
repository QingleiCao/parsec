#
# Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
#

include(runtime/scheduling/Testings.cmake)
include(runtime/cuda/Testings.cmake)
include(runtime/nb_tasks/Testings.cmake)

if( MPI_C_FOUND )
  parsec_addtest_cmd(runtime/multichain:mp ${MPI_TEST_CMD_LIST} 4 runtime/multichain -l=1 -c=2)
  # Change the communicator after a run: SELF in between, then WORLD with the
  # ranks renumbered (-c=3), and every communicator of the test in turn (-c=6)
  parsec_addtest_cmd(runtime/multichain:mp:c3 ${MPI_TEST_CMD_LIST} 4 runtime/multichain -l=1 -c=3)
  parsec_addtest_cmd(runtime/multichain:mp:c6 ${MPI_TEST_CMD_LIST} 4 runtime/multichain -l=1 -c=6)
  # Start alone on SELF, then switch to the larger WORLD
  parsec_addtest_cmd(runtime/multichain:mp:self_world ${MPI_TEST_CMD_LIST} 4 runtime/multichain -l=1 -o=1,0)
  # Create the context on SELF, then switch to WORLD: before the first run, and after one
  parsec_addtest_cmd(runtime/multichain:mp:init_self ${MPI_TEST_CMD_LIST} 4 runtime/multichain -l=1 -a -o=0)
  parsec_addtest_cmd(runtime/multichain:mp:init_self_world ${MPI_TEST_CMD_LIST} 4 runtime/multichain -l=1 -a -o=1,0)
  # The same processes in another communicator, and back: the engine is kept
  parsec_addtest_cmd(runtime/multichain:mp:same ${MPI_TEST_CMD_LIST} 4 runtime/multichain -l=1 -o=0,5,0)
endif( MPI_C_FOUND )
# an arena caching chunks of several elements by power-of-two class
parsec_addtest_cmd(runtime/arena_classes ${SHM_TEST_CMD_LIST} runtime/arena_classes)
# two or three users releasing the copy of a data without a collection at once: the data and its copy must go
parsec_addtest_cmd(runtime/data_copy_release_race ${SHM_TEST_CMD_LIST} runtime/data_copy_release_race)
set_tests_properties(runtime/data_copy_release_race PROPERTIES TIMEOUT 300)
