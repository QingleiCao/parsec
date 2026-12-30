#
# Copyright (c) 2026      The University of Tennessee and The University
#                         of Tennessee Research Foundation.  All rights
#                         reserved.
#
# cmake -DPTGPP=<parsec-ptgpp> -DJDF=<file> -DMESSAGE=<regex> -P check_fatal_error.cmake
#
# parsec-ptgpp has to report the error of the JDF, to say so with its exit code,
# and to leave no file behind: make would take it for an up to date one.
get_filename_component(name "${JDF}" NAME_WE)
file(REMOVE ${name}.c ${name}.h)
execute_process(COMMAND ${PTGPP} -E -i ${JDF} -o ${name} -f ${name}
                RESULT_VARIABLE rc OUTPUT_VARIABLE output ERROR_VARIABLE output)
if(NOT output MATCHES "${MESSAGE}")
  message(FATAL_ERROR "parsec-ptgpp did not report the error:\n${output}")
endif()
if(rc EQUAL 0)
  message(FATAL_ERROR "parsec-ptgpp returned 0 after a fatal error")
endif()
if(EXISTS ${CMAKE_CURRENT_BINARY_DIR}/${name}.c OR EXISTS ${CMAKE_CURRENT_BINARY_DIR}/${name}.h)
  message(FATAL_ERROR "parsec-ptgpp left its files behind")
endif()
