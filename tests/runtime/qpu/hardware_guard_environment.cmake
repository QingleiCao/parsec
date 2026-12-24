#
# Copyright (c) 2026      The University of Tennessee and The University
#                         of Tennessee Research Foundation.  All rights
#                         reserved.
#
# Run as a test: cmake -DCTEST=<ctest> -DTESTS=<build directory of tests/> -P hardware_guard_environment.cmake
#
# device_qpu_allow_hardware is an MCA parameter, so it can come from the
# environment (PARSEC_MCA_device_qpu_allow_hardware) or from a file of MCA
# parameters as well as from a command line, and a shell left from a run on a
# device may still allow it. Every test sets it to 0 in its own environment
# (tests/CMakeLists.txt), which wins over both. Checked here twice:
# 1. every test ctest lists carries that setting;
# 2. two tests of the guard, one registered through parsec_addtest_cmd and
#    one without, run by ctest from an environment that allows hardware,
#    still see the guard's refusal. The backend they ask for, guard_physical,
#    says it drives a device and drives nothing.
# ctest is run in the build directory of tests/, so that its logs do not
# overwrite those of a ctest run from the top of the build.

if(NOT CTEST OR NOT TESTS)
  message(FATAL_ERROR "CTEST and TESTS are not set")
endif()

# 1.
execute_process(COMMAND ${CTEST} --test-dir ${TESTS} --show-only=json-v1
                RESULT_VARIABLE _rc OUTPUT_VARIABLE _json ERROR_VARIABLE _err)
if(NOT _rc EQUAL 0)
  message(FATAL_ERROR "ctest could not list the tests (${_rc}): ${_err}")
endif()
string(JSON _nb LENGTH "${_json}" tests)
set(_without)
math(EXPR _last "${_nb} - 1")
foreach(_i RANGE 0 ${_last})
  # One parse of the whole listing per test; the queries below read that test's
  # object alone (each string(JSON) call parses the text it is given).
  string(JSON _test GET "${_json}" tests ${_i})
  string(JSON _name GET "${_test}" name)
  set(_set 0)
  string(JSON _nb_props ERROR_VARIABLE _none LENGTH "${_test}" properties)
  if(NOT _none AND _nb_props GREATER 0)
    math(EXPR _last_prop "${_nb_props} - 1")
    foreach(_p RANGE 0 ${_last_prop})
      string(JSON _prop GET "${_test}" properties ${_p} name)
      if(_prop STREQUAL "ENVIRONMENT")
        string(JSON _value GET "${_test}" properties ${_p} value)
        # The last setting of the variable is the one that counts.
        set(_last_value)
        string(REGEX MATCHALL "PARSEC_MCA_device_qpu_allow_hardware=[^;\"]*" _all "${_value}")
        foreach(_one ${_all})
          set(_last_value "${_one}")
        endforeach()
        if(_last_value STREQUAL "PARSEC_MCA_device_qpu_allow_hardware=0")
          set(_set 1)
        endif()
      endif()
    endforeach()
  endif()
  if(NOT _set)
    list(APPEND _without "${_name}")
  endif()
endforeach()
if(_without)
  string(REPLACE ";" "\n  " _without "${_without}")
  message(FATAL_ERROR "These tests do not set device_qpu_allow_hardware to 0 for themselves:\n  ${_without}")
endif()

# 2.
execute_process(COMMAND ${CMAKE_COMMAND} -E env PARSEC_MCA_device_qpu_allow_hardware=1
                        ${CTEST} --test-dir ${TESTS} -R "^runtime/qpu/hardware_guard(:plain)?$" --output-on-failure
                RESULT_VARIABLE _rc OUTPUT_VARIABLE _out ERROR_VARIABLE _err)
if(NOT _rc EQUAL 0 OR NOT _out MATCHES "100% tests passed, 0 tests failed out of 2")
  message(FATAL_ERROR "From an environment that allows hardware, the guard's tests did not both pass (${_rc}):\n${_out}\n${_err}")
endif()
message(STATUS "${_nb} tests each set device_qpu_allow_hardware to 0 for themselves; from an environment that allows "
               "hardware, both tests of the guard still saw its refusal")
