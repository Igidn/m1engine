# The test source is Objective-C++ (.mm) because Arena::create needs a
# MetalContext, an ObjC++-only header (same pattern as tests/mem). The
# metallib is copied next to the test executable (which lands in a
# subdirectory) so the context's sibling-of-executable search finds it.
m1engine_add_test(test_expert_cache
    SOURCES test_expert_cache.mm
    LINK_LIBRARIES m1engine_moe m1engine_io m1engine_mem m1engine_metal
)
if(TARGET test_expert_cache)
    target_compile_options(test_expert_cache PRIVATE -fobjc-arc)
    if(M1ENGINE_METALLIB_FILE)
        add_custom_command(TARGET test_expert_cache POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${M1ENGINE_METALLIB_FILE}
                $<TARGET_FILE_DIR:test_expert_cache>/m1engine.metallib
            COMMENT "metal: copy metallib next to test_expert_cache"
            VERBATIM
        )
    endif()
endif()

m1engine_add_test(test_moe
    SOURCES test_moe.mm
    LINK_LIBRARIES m1engine_moe m1engine_compute m1engine_quant m1engine_mem m1engine_metal
)
if(TARGET test_moe)
    target_compile_options(test_moe PRIVATE -fobjc-arc)
    if(M1ENGINE_METALLIB_FILE)
        add_custom_command(TARGET test_moe POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${M1ENGINE_METALLIB_FILE}
                $<TARGET_FILE_DIR:test_moe>/m1engine.metallib
            COMMENT "metal: copy metallib next to test_moe"
            VERBATIM
        )
    endif()
endif()
