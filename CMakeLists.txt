cmake_minimum_required(VERSION 3.24)

project(m1engine
    VERSION 0.1.0
    DESCRIPTION "Bare-metal Qwen4 MoE inference engine for Apple silicon"
    LANGUAGES C CXX OBJCXX
)

if(NOT APPLE)
    message(FATAL_ERROR "m1engine targets Apple silicon macOS")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_EXTENSIONS OFF)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(cmake/M1Engine.cmake)

find_library(METAL_FRAMEWORK Metal REQUIRED)
find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)

# Canonical core target: carries the Metal probe here, and the core
# subsystem sources are added by src/core/CMakeLists.txt via add_subdirectory(src).
add_library(m1engine_core STATIC
    src/metal_probe.mm
)
add_library(m1engine::core ALIAS m1engine_core)

target_include_directories(m1engine_core PUBLIC include)
m1engine_apply_common(m1engine_core)
target_compile_options(m1engine_core PRIVATE -fobjc-arc)
target_link_libraries(m1engine_core PUBLIC
    ${METAL_FRAMEWORK}
    ${FOUNDATION_FRAMEWORK}
)

add_executable(m1engine src/main.cpp)
m1engine_apply_common(m1engine)
target_link_libraries(m1engine PRIVATE m1engine_core)

enable_testing()
add_test(NAME smoke COMMAND m1engine)

add_subdirectory(src)

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt)
    add_subdirectory(tests)
endif()
