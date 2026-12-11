# The test source is Objective-C++ (.mm) because Arena::create needs a
# MetalContext; the metallib is copied next to the test executable (which
# lands in a subdirectory) so the context's sibling-of-executable search
# finds it, as in tests/mem.
m1engine_add_test(test_weights
    SOURCES test_weights.mm
    LINK_LIBRARIES m1engine_model m1engine_io m1engine_mem m1engine_metal
)
if(TARGET test_weights)
    target_compile_options(test_weights PRIVATE -fobjc-arc)
    if(M1ENGINE_METALLIB_FILE)
        add_custom_command(TARGET test_weights POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${M1ENGINE_METALLIB_FILE}
                $<TARGET_FILE_DIR:test_weights>/m1engine.metallib
            COMMENT "metal: copy metallib next to test_weights"
            VERBATIM
        )
    endif()
endif()
