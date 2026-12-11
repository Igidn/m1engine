# Compute subsystem library: quantized GEMV dispatch (later compute
# units land in this directory later). Sources are globbed so additional
# translation units dropped into this directory are picked up on the
# next build without editing this file. The GEMV kernels themselves
# live under src/metal/kernels and reach the metallib through the
# metal subsystem.
file(GLOB _compute_sources CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/*.mm
)

m1engine_add_library(m1engine_compute SOURCES ${_compute_sources}
    LINK_LIBRARIES m1engine_metal m1engine_quant ${METAL_FRAMEWORK} ${FOUNDATION_FRAMEWORK}
)
target_compile_options(m1engine_compute PRIVATE -fobjc-arc)
