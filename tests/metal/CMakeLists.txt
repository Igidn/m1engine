# The test source is Objective-C++ (.mm) because the public Metal
# headers require it. m1engine_metal brings the include path and the
# metallib build dependency.
#
# The metallib is produced in the build root, but this executable is
# linked into a subdirectory (build/tests/metal/), so the context's
# sibling-of-executable search would miss it. Copy the metallib next
# to the test executable after linking so the first search location
# hits, exactly as it does for the m1engine executable in the root.
m1engine_add_test(test_context
    SOURCES test_context.mm
    LINK_LIBRARIES m1engine_metal
)
if(TARGET test_context)
    target_compile_options(test_context PRIVATE -fobjc-arc)
    if(M1ENGINE_METALLIB_FILE)
        add_custom_command(TARGET test_context POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${M1ENGINE_METALLIB_FILE}
                $<TARGET_FILE_DIR:test_context>/m1engine.metallib
            COMMENT "metal: copy metallib next to test_context"
            VERBATIM
        )
    endif()
endif()
