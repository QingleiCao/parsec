#
# Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
#

parsec_addtest_executable(C reduce SOURCES reduce.c)
target_link_libraries(reduce PRIVATE tests_runtime_common)

parsec_addtest_executable(C vector_distrib SOURCES vector_distrib.c)
target_link_libraries(vector_distrib PRIVATE tests_runtime_common)

parsec_addtest_executable(C reduce_rowcol SOURCES reduce_rowcol.c)
target_link_libraries(reduce_rowcol PRIVATE tests_runtime_common)

parsec_addtest_executable(C lapack_extents SOURCES lapack_extents.c)
target_link_libraries(lapack_extents PRIVATE tests_runtime_common)

parsec_addtest_executable(C band_local_tiles SOURCES band_local_tiles.c)
target_link_libraries(band_local_tiles PRIVATE tests_runtime_common)

parsec_addtest_executable(C data_io SOURCES data_io.c)
target_link_libraries(data_io PRIVATE tests_runtime_common)

parsec_addtest_executable(C kcyclic)
target_link_libraries(kcyclic PRIVATE tests_runtime_common)
target_ptg_sources(kcyclic PRIVATE "kcyclic.jdf")
target_link_libraries(kcyclic PRIVATE m)

add_subdirectory(two_dim_band)

if(MPI_C_FOUND)
  add_subdirectory(redistribute)
endif(MPI_C_FOUND)
add_subdirectory(reshape)
