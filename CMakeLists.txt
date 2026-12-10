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

find_library(METAL_FRAMEWORK Metal REQUIRED)
find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)

add_library(m1engine_core STATIC
    src/metal_probe.mm
)

target_include_directories(m1engine_core PUBLIC include)
target_compile_options(m1engine_core PRIVATE -Wall -Wextra -Wpedantic -fobjc-arc)
target_link_libraries(m1engine_core PUBLIC
    ${METAL_FRAMEWORK}
    ${FOUNDATION_FRAMEWORK}
)

add_executable(m1engine src/main.cpp)

target_compile_options(m1engine PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(m1engine PRIVATE m1engine_core)

enable_testing()
add_test(NAME smoke COMMAND m1engine)
