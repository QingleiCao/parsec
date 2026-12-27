#
# Copyright (c) 2026      The University of Tennessee and The University
#                         of Tennessee Research Foundation.  All rights
#                         reserved.
#

# Find the C library of Qiskit (qiskit.h, libqiskit), built from Qiskit's
# sources with `make c` (dist/c). Used by the qrmi backend of the device/qpu
# component only.
#
# Qiskit's C library is linked against the libpython of the Python it was
# built with, and needs it to link and to run, though it starts no
# interpreter. Name that library with QISKIT_C_PYTHON_LIBRARY when it is not
# the one that find_package(Python3 COMPONENTS Development.Embed) finds; a
# program is linked against both to check that they go together.
#
# Hints: QISKIT_C_ROOT (the dist/c directory), QISKIT_C_PYTHON_LIBRARY.
# Sets: QiskitC_FOUND, QISKIT_C_INCLUDE_DIR, QISKIT_C_LIBRARY,
#       QISKIT_C_PYTHON_LIBRARY, QISKIT_C_LIBRARIES (all three libraries).

find_path(QISKIT_C_INCLUDE_DIR qiskit.h
  HINTS ${QISKIT_C_ROOT} ENV QISKIT_C_ROOT
  PATH_SUFFIXES include)
find_library(QISKIT_C_LIBRARY qiskit
  HINTS ${QISKIT_C_ROOT} ENV QISKIT_C_ROOT
  PATH_SUFFIXES lib lib64)

if(NOT QISKIT_C_PYTHON_LIBRARY)
  find_package(Python3 QUIET COMPONENTS Development.Embed)
  if(Python3_Development.Embed_FOUND)
    list(GET Python3_LIBRARIES 0 _qiskit_c_python)
    set(QISKIT_C_PYTHON_LIBRARY ${_qiskit_c_python} CACHE FILEPATH
        "The libpython that Qiskit's C library was built against")
  endif()
endif()

set(_qiskit_c_links FALSE)
if(QISKIT_C_INCLUDE_DIR AND QISKIT_C_LIBRARY AND QISKIT_C_PYTHON_LIBRARY)
  include(CheckCSourceCompiles)
  include(CMakePushCheckState)
  cmake_push_check_state(RESET)
  set(CMAKE_REQUIRED_INCLUDES ${QISKIT_C_INCLUDE_DIR})
  set(CMAKE_REQUIRED_LIBRARIES ${QISKIT_C_LIBRARY} ${QISKIT_C_PYTHON_LIBRARY})
  set(CMAKE_REQUIRED_QUIET TRUE)
  unset(PARSEC_QISKIT_C_LINKS CACHE)
  check_c_source_compiles("
#include <qiskit.h>
int main(void)
{
    QkCircuit *qc = qk_circuit_new(1, 0);
    qk_circuit_free(qc);
    return 0;
}" PARSEC_QISKIT_C_LINKS)
  cmake_pop_check_state()
  set(_qiskit_c_links ${PARSEC_QISKIT_C_LINKS})
  if(NOT _qiskit_c_links)
    message(STATUS "Qiskit's C library (${QISKIT_C_LIBRARY}) does not link with ${QISKIT_C_PYTHON_LIBRARY}: "
                   "set QISKIT_C_PYTHON_LIBRARY to the libpython it was built against")
  endif()
endif()

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(QiskitC
  REQUIRED_VARS QISKIT_C_LIBRARY QISKIT_C_INCLUDE_DIR QISKIT_C_PYTHON_LIBRARY _qiskit_c_links)
if(QiskitC_FOUND)
  set(QISKIT_C_LIBRARIES ${QISKIT_C_LIBRARY} ${QISKIT_C_PYTHON_LIBRARY})
endif()
mark_as_advanced(QISKIT_C_INCLUDE_DIR QISKIT_C_LIBRARY QISKIT_C_PYTHON_LIBRARY)
