# Quant codec tests. The test source is Objective-C++ (.mm) because the
# Metal comparison goes through MetalContext, an ObjC++-only header.
# The metallib is copied next to the test executable (which lands in a
# subdirectory) so the context's sibling-of-executable search finds it,
# as in tests/metal and tests/mem. Golden vectors are located through
# a compile definition pointing at the source-tree golden/ directory.
m1engine_add_test(test_dequant
    SOURCES test_dequant.mm
    LINK_LIBRARIES m1engine_quant m1engine_metal
)
if(TARGET test_dequant)
    target_compile_options(test_dequant PRIVATE -fobjc-arc)
    target_compile_definitions(test_dequant PRIVATE
        M1ENGINE_QUANT_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/golden"
    )
    if(M1ENGINE_METALLIB_FILE)
        add_custom_command(TARGET test_dequant POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${M1ENGINE_METALLIB_FILE}
                $<TARGET_FILE_DIR:test_dequant>/m1engine.metallib
            COMMENT "metal: copy metallib next to test_dequant"
            VERBATIM
        )
    endif()
endif()
