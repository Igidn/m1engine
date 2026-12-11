# QSA indexer/attention tests. The test source is Objective-C++ (.mm)
# because the public Metal headers (MetalContext, arena) require it, as
# in the compute/kv/mem tests. The metallib is copied next to the test
# executable (which lands in a subdirectory) so the context's
# sibling-of-executable search finds it.
m1engine_add_test(test_qsa
    SOURCES test_qsa.mm
    LINK_LIBRARIES m1engine_attention m1engine_kv m1engine_metal m1engine_mem m1engine_io
)
if(TARGET test_qsa)
    target_compile_options(test_qsa PRIVATE -fobjc-arc)
    if(M1ENGINE_METALLIB_FILE)
        add_custom_command(TARGET test_qsa POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${M1ENGINE_METALLIB_FILE}
                $<TARGET_FILE_DIR:test_qsa>/m1engine.metallib
            COMMENT "metal: copy metallib next to test_qsa"
            VERBATIM
        )
    endif()
endif()
