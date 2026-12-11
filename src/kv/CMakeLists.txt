# KV subsystem library: paged KV store with SSD swap. Sources are globbed
# so additional translation units dropped into this directory are picked
# up on the next build without editing this file.
file(GLOB _kv_sources CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/*.mm
)

m1engine_add_library(m1engine_kv SOURCES ${_kv_sources}
    LINK_LIBRARIES m1engine_io m1engine_mem
)
