# Model subsystem library: weight table and tensor binding. Sources are
# globbed so additional translation units dropped into this directory are
# picked up on the next build without editing this file.
file(GLOB _model_sources CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/*.mm
)

m1engine_add_library(m1engine_model SOURCES ${_model_sources}
    LINK_LIBRARIES m1engine_io m1engine_mem)
