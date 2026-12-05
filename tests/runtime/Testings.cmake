#
# Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
#

include(runtime/scheduling/Testings.cmake)
include(runtime/cuda/Testings.cmake)

if( MPI_C_FOUND )
  parsec_addtest_cmd(runtime/multichain:mp ${MPI_TEST_CMD_LIST} 4 runtime/multichain -l=1 -c=2)
  # Change the communicator after a run: SELF in between, then WORLD with the
  # ranks renumbered (-c=3), and every communicator of the test in turn (-c=6)
  parsec_addtest_cmd(runtime/multichain:mp:c3 ${MPI_TEST_CMD_LIST} 4 runtime/multichain -l=1 -c=3)
  parsec_addtest_cmd(runtime/multichain:mp:c6 ${MPI_TEST_CMD_LIST} 4 runtime/multichain -l=1 -c=6)
  # Start alone on SELF, then switch to the larger WORLD
  parsec_addtest_cmd(runtime/multichain:mp:self_world ${MPI_TEST_CMD_LIST} 4 runtime/multichain -l=1 -o=1,0)
endif( MPI_C_FOUND )
# an arena caching chunks of several elements by power-of-two class
parsec_addtest_cmd(runtime/arena_classes ${SHM_TEST_CMD_LIST} runtime/arena_classes)
