# MoE subsystem library: expert cache and (later) routing/compute.
# Sources are globbed so additional translation units dropped into this
# directory are picked up on the next build without editing this file.
file(GLOB _moe_sources CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/*.mm
)

m1engine_add_library(m1engine_moe SOURCES ${_moe_sources}
    LINK_LIBRARIES m1engine_io m1engine_mem m1engine_metal m1engine_compute m1engine_quant ${METAL_FRAMEWORK} ${FOUNDATION_FRAMEWORK}
)
target_compile_options(m1engine_moe PRIVATE -fobjc-arc)
