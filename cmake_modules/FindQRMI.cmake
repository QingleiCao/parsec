#
# Copyright (c) 2026      The University of Tennessee and The University
#                         of Tennessee Research Foundation.  All rights
#                         reserved.
#

# Find QRMI, the Quantum Resource Management Interface (qrmi.h, libqrmi),
# installed from its sources. Used by the qrmi backend of the device/qpu
# component only.
#
# Hints: QRMI_ROOT.
# Sets: QRMI_FOUND, QRMI_INCLUDE_DIR, QRMI_LIBRARY.

find_path(QRMI_INCLUDE_DIR qrmi.h
  HINTS ${QRMI_ROOT} ENV QRMI_ROOT
  PATH_SUFFIXES include)
find_library(QRMI_LIBRARY qrmi
  HINTS ${QRMI_ROOT} ENV QRMI_ROOT
  PATH_SUFFIXES lib lib64)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(QRMI REQUIRED_VARS QRMI_LIBRARY QRMI_INCLUDE_DIR)
mark_as_advanced(QRMI_INCLUDE_DIR QRMI_LIBRARY)
