# Metal subsystem: device/queue/library context, pipeline registry,
# and the single engine metallib built from every kernels/*.metal file.

m1engine_add_library(m1engine_metal
    SOURCES context.mm pipelines.mm
    LINK_LIBRARIES ${METAL_FRAMEWORK} ${FOUNDATION_FRAMEWORK}
)
target_compile_options(m1engine_metal PRIVATE -fobjc-arc)

# ---------------------------------------------------------------------------
# Metallib build.
#
# Every .metal file under kernels/ (found recursively, re-globbed on
# each build via CONFIGURE_DEPENDS) is compiled to .air, then all .air
# files are linked into ONE m1engine.metallib in the build root, next
# to the executables that load it at runtime. Adding a kernel file
# needs no CMake edits.
#
# Compiler lookup order:
#   1. `xcrun -sdk macosx metal` / `metallib` (full Xcode install)
#   2. `metal` / `metallib` executables found on PATH (standalone
#      Metal toolchain installs)
# When neither is available the metallib target is skipped with a
# warning and the library still builds; MetalContext then reports the
# missing library as a MetalError at runtime.
# ---------------------------------------------------------------------------

m1engine_metal_sources(M1ENGINE_METAL_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/kernels)

if(M1ENGINE_METAL_SOURCES)
    set(_metal_command_prefix "")
    execute_process(
        COMMAND xcrun --find metal
        OUTPUT_VARIABLE _xcrun_metal_path
        ERROR_QUIET
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(_xcrun_metal_path)
        set(_metal_command_prefix xcrun -sdk macosx)
    else()
        find_program(_metal_exe NAMES metal)
        find_program(_metallib_exe NAMES metallib)
        if(_metal_exe AND _metallib_exe)
            set(_metal_command_prefix "${_metal_exe}")
            set(_metallib_command "${_metallib_exe}")
        endif()
    endif()

    if(_metal_command_prefix)
        if(NOT DEFINED _metallib_command)
            set(_metallib_command ${_metal_command_prefix} metallib)
            set(_metal_compile_command ${_metal_command_prefix} metal)
        else()
            set(_metal_compile_command ${_metal_command_prefix})
        endif()

        set(_air_dir ${CMAKE_CURRENT_BINARY_DIR}/air)
        file(MAKE_DIRECTORY ${_air_dir})

        set(_air_files "")
        foreach(_src IN LISTS M1ENGINE_METAL_SOURCES)
            get_filename_component(_name_we ${_src} NAME_WE)
            set(_air ${_air_dir}/${_name_we}.air)
            set(_depends ${_src})
            # gemv.metal and moe.metal include dequant.metal's device
            # functions; without this edge an incremental edit to
            # dequant.metal would relink stale .air files into the
            # metallib.
            if(_name_we STREQUAL "gemv" OR _name_we STREQUAL "moe")
                list(APPEND _depends ${CMAKE_CURRENT_SOURCE_DIR}/kernels/dequant.metal)
            endif()
            add_custom_command(
                OUTPUT ${_air}
                COMMAND ${_metal_compile_command} -c ${_src} -o ${_air}
                DEPENDS ${_depends}
                COMMENT "metal: ${_src}"
                VERBATIM
            )
            list(APPEND _air_files ${_air})
        endforeach()

        set(M1ENGINE_METALLIB_FILE ${CMAKE_BINARY_DIR}/m1engine.metallib CACHE INTERNAL
            "Path of the built engine metallib (consumed by test targets)")
        add_custom_command(
            OUTPUT ${M1ENGINE_METALLIB_FILE}
            COMMAND ${_metallib_command} ${_air_files} -o ${M1ENGINE_METALLIB_FILE}
            DEPENDS ${_air_files}
            COMMENT "metallib: m1engine.metallib"
            VERBATIM
        )
        add_custom_target(m1engine_metallib ALL DEPENDS ${M1ENGINE_METALLIB_FILE})
        add_dependencies(m1engine_metal m1engine_metallib)
    else()
        message(WARNING
            "m1engine: no Metal shader compiler found (looked for "
            "`xcrun metal` and `metal`/`metallib` on PATH); "
            "m1engine.metallib will not be built and Metal kernels "
            "will be unavailable at runtime.")
    endif()
    unset(_metal_command_prefix)
    unset(_xcrun_metal_path)
endif()
