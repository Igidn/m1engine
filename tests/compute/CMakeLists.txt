# GEMV dispatch tests. The test source is Objective-C++ (.mm) because
# the public Metal headers (MetalContext, arena native buffers)
# require it, as in the quant/kv/mem tests. The metallib is copied
# next to the test executable (which lands in a subdirectory) so the
# context's sibling-of-executable search finds it.
m1engine_add_test(test_gemv
    SOURCES test_gemv.mm
    LINK_LIBRARIES m1engine_compute m1engine_quant m1engine_mem m1engine_metal
)
if(TARGET test_gemv)
    target_compile_options(test_gemv PRIVATE -fobjc-arc)
    if(M1ENGINE_METALLIB_FILE)
        add_custom_command(TARGET test_gemv POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${M1ENGINE_METALLIB_FILE}
                $<TARGET_FILE_DIR:test_gemv>/m1engine.metallib
            COMMENT "metal: copy metallib next to test_gemv"
            VERBATIM
        )
    endif()
endif()

# HC collapse / LM head test, same registration pattern as test_gemv.
m1engine_add_test(test_lmhead
    SOURCES test_lmhead.mm
    LINK_LIBRARIES m1engine_compute m1engine_quant m1engine_mem m1engine_metal
)
if(TARGET test_lmhead)
    target_compile_options(test_lmhead PRIVATE -fobjc-arc)
    if(M1ENGINE_METALLIB_FILE)
        add_custom_command(TARGET test_lmhead POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${M1ENGINE_METALLIB_FILE}
                $<TARGET_FILE_DIR:test_lmhead>/m1engine.metallib
            COMMENT "metal: copy metallib next to test_lmhead"
            VERBATIM
        )
    endif()
endif()

# DeltaNet state/step test. Same ObjC++ and metallib-copy needs as
# test_gemv above.
m1engine_add_test(test_deltanet
    SOURCES test_deltanet.mm
    LINK_LIBRARIES m1engine_compute m1engine_metal
)
if(TARGET test_deltanet)
    target_compile_options(test_deltanet PRIVATE -fobjc-arc)
    if(M1ENGINE_METALLIB_FILE)
        add_custom_command(TARGET test_deltanet POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${M1ENGINE_METALLIB_FILE}
                $<TARGET_FILE_DIR:test_deltanet>/m1engine.metallib
            COMMENT "metal: copy metallib next to test_deltanet"
            VERBATIM
        )
    endif()
endif()
