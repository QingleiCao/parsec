#
# Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
#

include(ParsecCompilePTG)

parsec_addtest_executable(C schedmicro SOURCES main.c ep_wrapper.c schedmicro_data.c)
target_ptg_sources(schedmicro PRIVATE "ep.jdf")
target_link_libraries(schedmicro PRIVATE m tests_runtime_common)

parsec_addtest_executable(C llp_order SOURCES llp_order.c)
target_link_libraries(llp_order PRIVATE tests_runtime_common)

parsec_addtest_executable(C llp_concurrent_push SOURCES llp_concurrent_push.c)
target_link_libraries(llp_concurrent_push PRIVATE tests_runtime_common Threads::Threads)

parsec_addtest_executable(C lfq_flush SOURCES lfq_flush.c)
target_link_libraries(lfq_flush PRIVATE tests_runtime_common)

parsec_addtest_executable(C stalled SOURCES stalled_main.c schedmicro_data.c)
target_ptg_sources(stalled PRIVATE "stalled.jdf")
target_link_libraries(stalled PRIVATE tests_runtime_common)
