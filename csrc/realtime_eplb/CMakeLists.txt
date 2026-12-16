# A3 kernels are loaded on demand by the realtime execution mode.
ascendc_library(realtime_eplb_kernels SHARED
    ${CMAKE_CURRENT_SOURCE_DIR}/realtime_eplb_histogram.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/realtime_eplb_solve.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/realtime_eplb_reroute.cpp)
add_library(realtime_eplb_ops SHARED realtime_eplb_binding.cpp direct_plan_binding.cpp)
target_link_directories(realtime_eplb_ops PRIVATE ${TORCH_NPU_PATH}/lib ${ASCEND_HOME_PATH}/lib64)
target_link_libraries(realtime_eplb_ops PRIVATE realtime_eplb_kernels ${TORCH_LIBRARIES} torch_npu ascendcl)
target_link_options(realtime_eplb_ops PRIVATE "-Wl,-rpath,$ORIGIN")
add_dependencies(vllm_ascend_C realtime_eplb_ops)
install(TARGETS realtime_eplb_ops realtime_eplb_kernels DESTINATION ${VLLM_ASCEND_INSTALL_PATH})

add_subdirectory(mega_moe)
