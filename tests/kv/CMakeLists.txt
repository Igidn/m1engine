# The test source is Objective-C++ (.mm) because Arena::create needs a
# MetalContext, whose header is ObjC++-only; the metallib is copied next
# to the test executable so the context's sibling-of-executable search
# finds it, as in tests/mem.
m1engine_add_test(test_kv_store
    SOURCES test_kv_store.mm
    LINK_LIBRARIES m1engine_kv m1engine_mem m1engine_metal
)
if(TARGET test_kv_store)
    target_compile_options(test_kv_store PRIVATE -fobjc-arc)
    if(M1ENGINE_METALLIB_FILE)
        add_custom_command(TARGET test_kv_store POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${M1ENGINE_METALLIB_FILE}
                $<TARGET_FILE_DIR:test_kv_store>/m1engine.metallib
            COMMENT "metal: copy metallib next to test_kv_store"
            VERBATIM
        )
    endif()
endif()
