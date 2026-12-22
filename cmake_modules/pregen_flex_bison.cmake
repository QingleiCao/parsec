# incorrect arguments passed
if(archive AND missing)
  message(FATAL_ERROR "Wrong argument -Darchive=xyz and -Dmissing=xyz passed to script simultaneously")
endif()

# Missing tool mode: FLEX not found or BISON not found, just check that sources have not been
# tampered with, if possible (i.e., this is a git worktree)
if(missing)
  if(NOT source OR NOT srcdir)
    # Script Argument errors
    message(FATAL_ERROR "Script called incorrectly, you need to set -Dsource=xyz.l and -Dsrcdir=\${PROJECT_SOURCE_DIR}")
  endif()

  # The archive records the SHA-256 of the sources its files were generated from: refuse files
  # made from another version of the source. This also covers trees without git metadata (a
  # release tarball), where the check below cannot run.
  if(pregen_archive AND topdir)
    file(RELATIVE_PATH relsource ${topdir} ${srcdir}/${source})
    string(MAKE_C_IDENTIFIER ${relsource} checkid)   # one directory per source: checks run in parallel
    set(checkdir ${CMAKE_CURRENT_BINARY_DIR}/pregen_flex_bison_check_${checkid})
    file(REMOVE_RECURSE ${checkdir})
    file(MAKE_DIRECTORY ${checkdir})
    # An archive made before the record existed has none: then nothing matches, as for a stale one.
    execute_process(COMMAND ${CMAKE_COMMAND} -E tar xf ${pregen_archive} -- pregen_flex_bison.sha256
      WORKING_DIRECTORY ${checkdir} RESULT_VARIABLE ret OUTPUT_QUIET ERROR_QUIET)
    set(recorded "")
    if(EXISTS ${checkdir}/pregen_flex_bison.sha256)
      file(STRINGS ${checkdir}/pregen_flex_bison.sha256 lines)
      foreach(line IN LISTS lines)
        if(line MATCHES "^([0-9a-f]+)  (.+)$" AND CMAKE_MATCH_2 STREQUAL relsource)
          set(recorded ${CMAKE_MATCH_1})
        endif()
      endforeach()
    endif()
    file(REMOVE_RECURSE ${checkdir})
    file(SHA256 ${srcdir}/${source} current)
    if(NOT recorded STREQUAL current)
      message(FATAL_ERROR "The pre-generated files in ${pregen_archive} were not made from this ${relsource}: "
        "using them would build a parser of another grammar. Install bison 3 or later and flex 2.6 or later, "
        "so that the build generates them, or regenerate the archive with the target parsec_pregen_flex_bison.")
    endif()
  endif()

  execute_process(
    COMMAND git status --porcelain -- ${source}
    WORKING_DIRECTORY ${srcdir}
    RESULT_VARIABLE ret
    OUTPUT_VARIABLE stdout
    ERROR_VARIABLE stderr)
  if(ret)
    # git not found, not a worktree, etc. Assume we are not in a dev environment and just bail-out
    #message(STATUS "git status could not verify if ${source} has been modified: ${stderr}")
    return()
  endif()

  if(NOT stdout)
    # git found, version controlled file, no changes
    #message(STATUS "${source} has not been modified")
    return()
  endif()

  # git found changes, yet we do not have flex/bison, abort
  message(FATAL_ERROR "${source} has been modified: you need ${missing} to regenerate dependent files!")
endif(missing)

# Archive mode: FLEX_FOUND and BISON_FOUND, we can regenerate the bundle
if(archive)
  if(NOT srcdir OR NOT builddir OR NOT archive)
    message(FATAL_ERROR "Missing argument -Dsrcdir=xyz -Dbuilddir=xyz -Darchive=xyz.tar")
  endif()

  file(GLOB_RECURSE generated_files RELATIVE ${CMAKE_CURRENT_BINARY_DIR} "*.l.c" "*.y.c" "*.y.h")
  foreach(file IN LISTS generated_files)
    # strip out the '.[ch]' from '.[ly].[ch]'
    string(REPLACE ".l.c" ".l" source ${file})
    string(REPLACE ".y.c" ".y" source ${source})
    string(REPLACE ".y.h" ".y" source ${source})

    # Check for problems: stray files in build directory
    execute_process(
      COMMAND git ls-files --error-unmatch ${srcdir}/${source}
      WORKING_DIRECTORY ${srcdir}
      RESULT_VARIABLE ret
      OUTPUT_VARIABLE stdout
      ERROR_VARIABLE stderr
      ECHO_ERROR_VARIABLE)
    if(ret)
      # git not found, not a worktree, file not under version control, etc.
      message(FATAL_ERROR "git could not find ${source} under version control; Is this a clean git worktree and build directory (notably stray files in ${CMAKE_CURRENT_BINARY_DIR}?")
    endif()

    # Check for modifications
    execute_process(
      COMMAND git status --porcelain -- ${srcdir}/${source}
      WORKING_DIRECTORY ${srcdir}
      RESULT_VARIABLE ret
      OUTPUT_VARIABLE stdout
      ERROR_VARIABLE stderr
      ECHO_ERROR_VARIABLE)
    if(ret)
      message(FATAL_ERROR "git status could not verify if ${source} has been modified")
    endif()

    if(NOT stdout)
      # we already checked the file exists, so it means no changes
      message(STATUS "${source}: not modified")
      continue()
    endif()

    string(STRIP "${stdout}" stdout)
    if(stdout MATCHES "^R?M ")
      message(STATUS "${stdout}: modified")
      list(APPEND modified ${file})
    else()
      message(FATAL_ERROR "${stdout}: the worktree is not clean (merging/rebase in progress?; removed files in git still in build?); ABORTING; run again when merge is complete and both worktree and build dir are clean")
    endif()
  endforeach()

  if(NOT modified)
    file(RELATIVE_PATH archive_rp ${srcdir} ${archive})

    message(WARNING "No modified .y/.l files. The archive has been created (for when a dev forgot to update the archive in a prior commit). Should you -really- commit the resulting archive? You can revert changes to the worktree with `git checkout -- ${archive_rp}`")
  endif()
  # Record what each generated file was made from, for the check of the missing tool mode.
  set(manifest "")
  set(sources "")
  foreach(file IN LISTS generated_files)
    string(REGEX REPLACE "\\.(l|y)\\.[ch]$" ".\\1" source ${file})
    list(APPEND sources ${source})
  endforeach()
  list(REMOVE_DUPLICATES sources)
  list(SORT sources)
  foreach(source IN LISTS sources)
    file(SHA256 ${srcdir}/${source} hash)
    string(APPEND manifest "${hash}  ${source}\n")
  endforeach()
  file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/pregen_flex_bison.sha256 "${manifest}")
  file(ARCHIVE_CREATE
    OUTPUT ${archive}
    PATHS ${generated_files} pregen_flex_bison.sha256)
endif(archive)

