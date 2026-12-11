# Quant subsystem library: block layouts and CPU reference
# dequantization. Pure C++ (no Metal headers); the Metal side lives in
# src/metal/kernels/dequant.metal and is built into the metallib by the
# metal subsystem. Sources are globbed so additional translation units
# dropped into this directory are picked up on the next build.
file(GLOB _quant_sources CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/*.mm
)

m1engine_add_library(m1engine_quant SOURCES ${_quant_sources}
    LINK_LIBRARIES m1engine_core
)
