# Attention subsystem library: QSA indexer and paged attention. Sources
# are globbed so additional translation units dropped into this
# directory are picked up on the next build without editing this file.
# The attention kernels themselves live under src/metal/kernels and
# reach the metallib through the metal subsystem.
file(GLOB _attention_sources CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/*.mm
)

m1engine_add_library(m1engine_attention SOURCES ${_attention_sources}
    LINK_LIBRARIES m1engine_kv m1engine_metal m1engine_quant ${METAL_FRAMEWORK} ${FOUNDATION_FRAMEWORK}
)
target_compile_options(m1engine_attention PRIVATE -fobjc-arc)
