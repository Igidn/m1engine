# Add each subsystem directory that provides its own CMakeLists.txt.
# Subsystems not present yet are skipped silently.
foreach(_subsystem IN ITEMS
    core io mem sys quant metal compute moe kv attention sample model spec tokenizer engine cli
)
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${_subsystem}/CMakeLists.txt)
        add_subdirectory(${_subsystem})
    endif()
endforeach()
unset(_subsystem)
