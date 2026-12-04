
#
# Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
#

parsec_addtest_executable(C ctl_gather_ranges)
target_link_libraries(ctl_gather_ranges PRIVATE tests_runtime_common)
target_ptg_sources(ctl_gather_ranges PRIVATE "ctl_gather_ranges.jdf")

parsec_addtest_executable(C write_check SOURCES vector.c)
target_link_libraries(write_check PRIVATE tests_runtime_common)
target_ptg_sources(write_check PRIVATE "write_check.jdf")

parsec_addtest_executable(C new_copy)
target_link_libraries(new_copy PRIVATE tests_runtime_common)
target_ptg_sources(new_copy PRIVATE "new_copy.jdf")

# A NEW of no byte must stop the run with a message that names its flow
parsec_addtest_executable(C new_zero_size)
target_link_libraries(new_zero_size PRIVATE tests_runtime_common)
target_ptg_sources(new_zero_size PRIVATE "new_zero_size.jdf")
parsec_addtest_executable(C named_ranges)
target_link_libraries(named_ranges PRIVATE tests_runtime_common)
target_ptg_sources(named_ranges PRIVATE "named_ranges.jdf")
parsec_addtest_executable(C local_defs)
target_link_libraries(local_defs PRIVATE tests_runtime_common)
target_ptg_sources(local_defs PRIVATE "local_defs.jdf")

parsec_addtest_executable(C data_local_defs)
target_link_libraries(data_local_defs PRIVATE tests_runtime_common)
target_ptg_sources(data_local_defs PRIVATE "data_local_defs.jdf")

parsec_addtest_executable(C jdf_forward_RW_NULL)
target_link_libraries(jdf_forward_RW_NULL PRIVATE tests_runtime_common)
target_ptg_sources(jdf_forward_RW_NULL PRIVATE "forward_RW_NULL.jdf")
parsec_addtest_executable(C jdf_forward_READ_NULL)
target_link_libraries(jdf_forward_READ_NULL PRIVATE tests_runtime_common)
target_ptg_sources(jdf_forward_READ_NULL PRIVATE "forward_READ_NULL.jdf")

parsec_addtest_executable(C must_fail_too_many_in_deps NODEFAULTBUILD)
target_ptg_sources(must_fail_too_many_in_deps PRIVATE "too_many_in_deps.jdf")
# Avoid building these targets normally
set_target_properties(must_fail_too_many_in_deps PROPERTIES
                      EXCLUDE_FROM_ALL TRUE
                      EXCLUDE_FROM_DEFAULT_BUILD TRUE)
parsec_addtest_executable(C must_fail_too_many_out_deps NODEFAULTBUILD)
target_ptg_sources(must_fail_too_many_out_deps PRIVATE "too_many_out_deps.jdf")
# Avoid building these targets normally
set_target_properties(must_fail_too_many_out_deps PROPERTIES
                      EXCLUDE_FROM_ALL TRUE
                      EXCLUDE_FROM_DEFAULT_BUILD TRUE)
parsec_addtest_executable(C must_fail_too_many_read_flows NODEFAULTBUILD)
target_ptg_sources(must_fail_too_many_read_flows PRIVATE "too_many_read_flows.jdf")
# Avoid building these targets normally
set_target_properties(must_fail_too_many_read_flows PROPERTIES
                      EXCLUDE_FROM_ALL TRUE
                      EXCLUDE_FROM_DEFAULT_BUILD TRUE)
parsec_addtest_executable(C must_fail_too_many_write_flows NODEFAULTBUILD)
target_ptg_sources(must_fail_too_many_write_flows PRIVATE "too_many_write_flows.jdf")
# Avoid building these targets normally
set_target_properties(must_fail_too_many_write_flows PROPERTIES
                      EXCLUDE_FROM_ALL TRUE
                      EXCLUDE_FROM_DEFAULT_BUILD TRUE)
parsec_addtest_executable(C must_fail_too_many_local_vars NODEFAULTBUILD)
target_ptg_sources(must_fail_too_many_local_vars PRIVATE "too_many_local_vars.jdf")
# Avoid building these targets normally
set_target_properties(must_fail_too_many_local_vars PROPERTIES
                      EXCLUDE_FROM_ALL TRUE
                      EXCLUDE_FROM_DEFAULT_BUILD TRUE)

target_link_libraries(must_fail_too_many_in_deps PRIVATE tests_runtime_common)
target_link_libraries(must_fail_too_many_out_deps PRIVATE tests_runtime_common)
target_link_libraries(must_fail_too_many_read_flows PRIVATE tests_runtime_common)
target_link_libraries(must_fail_too_many_write_flows PRIVATE tests_runtime_common)
target_link_libraries(must_fail_too_many_local_vars PRIVATE tests_runtime_common)

if(PARSEC_HAVE_CUDA)
  # A CUDA body whose outputs read the local definitions of their dependency
  parsec_addtest_executable(C local_defs_gpu)
  target_link_libraries(local_defs_gpu PRIVATE tests_runtime_common)
  target_ptg_sources(local_defs_gpu PRIVATE "local_defs_gpu.jdf")
endif(PARSEC_HAVE_CUDA)
