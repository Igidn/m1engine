# The test source is Objective-C++ (.mm) because MetalContext is an
# ObjC++-only header; the arena borrows its device. The metallib is
# copied next to the test executable (which lands in a subdirectory)
# so the context's sibling-of-executable search finds it, as in
# tests/metal.
m1engine_add_test(test_arena
    SOURCES test_arena.mm
    LINK_LIBRARIES m1engine_mem m1engine_metal
)
if(TARGET test_arena)
    target_compile_options(test_arena PRIVATE -fobjc-arc)
    if(M1ENGINE_METALLIB_FILE)
        add_custom_command(TARGET test_arena POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${M1ENGINE_METALLIB_FILE}
                $<TARGET_FILE_DIR:test_arena>/m1engine.metallib
            COMMENT "metal: copy metallib next to test_arena"
            VERBATIM
        )
    endif()
endif()
