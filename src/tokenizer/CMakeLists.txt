file(GLOB _tokenizer_sources CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/*.mm
)

m1engine_add_library(m1engine_tokenizer SOURCES ${_tokenizer_sources} LINK_LIBRARIES m1engine_io m1engine_core)
