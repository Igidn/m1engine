# The m1engine_core target is created by the top-level build (it also
# carries the Metal probe source). This file adds the core subsystem
# sources to that target; if the target does not exist yet, it creates
# it directly so this directory also works on its own.
if(TARGET m1engine_core)
    file(GLOB_RECURSE _core_sources CONFIGURE_DEPENDS
        ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/*.mm
    )
    if(_core_sources)
        target_sources(m1engine_core PRIVATE ${_core_sources})
    endif()
else()
    file(GLOB_RECURSE _core_sources CONFIGURE_DEPENDS
        ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/*.mm
    )
    m1engine_add_library(m1engine_core SOURCES ${_core_sources})
endif()

if(TARGET m1engine_core AND NOT TARGET m1engine::core)
    add_library(m1engine::core ALIAS m1engine_core)
endif()
