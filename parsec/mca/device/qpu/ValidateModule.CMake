#
# Copyright (c) 2026      The University of Tennessee and The University
#                         of Tennessee Research Foundation.  All rights
#                         reserved.
#

# The QPU component needs nothing beyond what PaRSEC already requires: its
# mock backend runs in the process, and its adapter backend talks to a
# separate program over a socket. It is built on request only.
#
# With PARSEC_QPU_WITH_QRMI it also has the qrmi backend, which links QRMI,
# Qiskit's C library (and the libpython that one needs) and zlib. Without it
# the two files of that backend compile to nothing.

if( PARSEC_HAVE_QPU )
  set(MCA_${COMPONENT}_${MODULE} ON)
  file(GLOB MCA_${COMPONENT}_${MODULE}_SOURCES ${MCA_BASE_DIR}/${COMPONENT}/${MODULE}/[^\\.]*.c)
  set(MCA_${COMPONENT}_${MODULE}_CONSTRUCTOR "${COMPONENT}_${MODULE}_static_component")
  set_property(TARGET parsec
               APPEND PROPERTY
                      PUBLIC_HEADER_H mca/device/qpu/device_qpu.h mca/device/qpu/device_qpu_qasm.h)
  if( PARSEC_HAVE_QPU_QRMI )
    # Full paths rather than imported targets: an installed static PaRSEC
    # then names them for whoever links it, with nothing to find again.
    target_include_directories(parsec PRIVATE ${QISKIT_C_INCLUDE_DIR} ${QRMI_INCLUDE_DIR} ${ZLIB_INCLUDE_DIRS})
    target_link_libraries(parsec PRIVATE ${QRMI_LIBRARY} ${QISKIT_C_LIBRARIES} ${ZLIB_LIBRARIES})
    message(STATUS "Module ${MODULE}: with the qrmi backend (QRMI ${QRMI_LIBRARY}, Qiskit ${QISKIT_C_LIBRARY})")
  endif( PARSEC_HAVE_QPU_QRMI )
else( PARSEC_HAVE_QPU )
  message(STATUS "Module ${MODULE} not selectable: QPU support was not requested (PARSEC_DEVICE_WITH_QPU)")
  set(MCA_${COMPONENT}_${MODULE} OFF)
endif( PARSEC_HAVE_QPU )
