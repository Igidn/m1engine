# Discover test subdirectories, each providing its own CMakeLists.txt.
file(GLOB _m1engine_test_cmakelists CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/*/CMakeLists.txt
)
foreach(_test_cmake IN LISTS _m1engine_test_cmakelists)
    get_filename_component(_test_dir "${_test_cmake}" DIRECTORY)
    get_filename_component(_test_name "${_test_dir}" NAME)
    add_subdirectory(${_test_name})
endforeach()
unset(_test_cmake)
unset(_test_dir)
unset(_test_name)
unset(_m1engine_test_cmakelists)
