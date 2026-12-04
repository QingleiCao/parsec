
include(class/Testings.cmake)
include(api/Testings.cmake)
# These tests are written in JDF, and built only with parsec-ptgpp (see
# CMakeLists.txt): a cross build without a native parsec-ptgpp has none.
if(TARGET parsec-ptgpp)
  include(runtime/Testings.cmake)
  include(collections/Testings.cmake)
  include(dsl/ptg/Testings.cmake)
endif(TARGET parsec-ptgpp)
include(dsl/dtd/Testings.cmake)
include(apps/Testings.cmake)
include(subsystem/Testings.cmake)
include(profiling/Testings.cmake)
#include(profiling-standalone/Testings.cmake)



