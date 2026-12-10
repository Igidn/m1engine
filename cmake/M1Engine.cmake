# Shared build helpers for the engine targets.
#
# m1engine_add_library(<target> [STATIC] SOURCES <src>... [LINK_LIBRARIES <lib>...])
#   Creates a static library, exposes the project include/ directory,
#   applies the common warning and language-standard settings, and adds
#   an m1engine::<suffix> alias when <target> starts with "m1engine_".
#   Sources passed without the SOURCES keyword are also accepted.
#   Calling it again for an existing target is a no-op.
#
# m1engine_add_test(<name> SOURCES <src>... [LINK_LIBRARIES <lib>...])
#   Creates a test executable linked against m1engine_core (when that
#   target exists) plus any LINK_LIBRARIES, and registers it with CTest.
#
# m1engine_metal_sources(<out_var> <dir>)
#   Globs *.metal under <dir> recursively with CONFIGURE_DEPENDS and
#   stores the result in <out_var> in the caller's scope. An empty
#   result is fine when no Metal sources exist yet.
#
# m1engine_apply_common(<target>)
#   Applies C++20 properties and the common warning flags to a target.

include_guard(GLOBAL)

function(m1engine_apply_common target)
    if(NOT TARGET ${target})
        message(FATAL_ERROR "m1engine_apply_common: target '${target}' does not exist")
    endif()
    set_target_properties(${target} PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        OBJCXX_STANDARD 20
        OBJCXX_STANDARD_REQUIRED ON
        OBJCXX_EXTENSIONS OFF
    )
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endfunction()

function(m1engine_add_library target)
    if(TARGET ${target})
        return()
    endif()
    cmake_parse_arguments(ARG "" "" "SOURCES;LINK_LIBRARIES" ${ARGN})
    set(_sources ${ARG_SOURCES})
    foreach(_arg IN LISTS ARG_UNPARSED_ARGUMENTS)
        if(NOT _arg STREQUAL "STATIC" AND NOT _arg STREQUAL "SHARED" AND NOT _arg STREQUAL "OBJECT")
            list(APPEND _sources ${_arg})
        endif()
    endforeach()
    if(NOT _sources)
        message(FATAL_ERROR "m1engine_add_library(${target}): no sources given")
    endif()
    add_library(${target} STATIC ${_sources})
    m1engine_apply_common(${target})
    target_include_directories(${target} PUBLIC ${PROJECT_SOURCE_DIR}/include)
    if(ARG_LINK_LIBRARIES)
        target_link_libraries(${target} PUBLIC ${ARG_LINK_LIBRARIES})
    endif()
    string(REGEX REPLACE "^m1engine_" "" _suffix "${target}")
    if(NOT _suffix STREQUAL target AND NOT TARGET m1engine::${_suffix})
        add_library(m1engine::${_suffix} ALIAS ${target})
    endif()
endfunction()

function(m1engine_add_test name)
    if(TARGET ${name})
        return()
    endif()
    cmake_parse_arguments(ARG "" "" "SOURCES;LINK_LIBRARIES" ${ARGN})
    set(_sources ${ARG_SOURCES})
    foreach(_arg IN LISTS ARG_UNPARSED_ARGUMENTS)
        list(APPEND _sources ${_arg})
    endforeach()
    if(NOT _sources)
        message(FATAL_ERROR "m1engine_add_test(${name}): no sources given")
    endif()
    add_executable(${name} ${_sources})
    m1engine_apply_common(${name})
    set(_libs ${ARG_LINK_LIBRARIES})
    if(TARGET m1engine_core)
        list(APPEND _libs m1engine_core)
    endif()
    if(_libs)
        target_link_libraries(${name} PRIVATE ${_libs})
    endif()
    add_test(NAME ${name} COMMAND ${name})
endfunction()

function(m1engine_metal_sources out_var dir)
    file(GLOB_RECURSE _metal_sources CONFIGURE_DEPENDS "${dir}/*.metal")
    set(${out_var} ${_metal_sources} PARENT_SCOPE)
endfunction()
