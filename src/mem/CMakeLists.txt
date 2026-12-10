# Memory subsystem library: the static Metal arena. Sources are globbed
# so additional translation units dropped into this directory are picked
# up on the next build without editing this file.
file(GLOB _mem_sources CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/*.mm
)

m1engine_add_library(m1engine_mem SOURCES ${_mem_sources}
    LINK_LIBRARIES m1engine_metal ${METAL_FRAMEWORK} ${FOUNDATION_FRAMEWORK}
)
target_compile_options(m1engine_mem PRIVATE -fobjc-arc)
