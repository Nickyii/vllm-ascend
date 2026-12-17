# Build against the installed arch22 template, never replace the system OPP.
set(_mc2 "${ASCEND_HOME_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc")
set(_mega "${_mc2}/mega_moe/op_kernel/arch22")
if(NOT EXISTS "${_mega}/mega_moe_arch22.h" OR
   NOT EXISTS "${_mc2}/common/catlass/include/catlass/catlass.hpp")
    message(STATUS "Skipping realtime MegaMoE: missing arch22 MegaMoE or Catlass headers")
    return()
endif()

include(${CMAKE_CURRENT_SOURCE_DIR}/dispatch_schedule.cmake)
ascendc_library(realtime_eplb_mega SHARED ${CMAKE_CURRENT_SOURCE_DIR}/realtime_eplb_mega_moe.cpp)
ascendc_include_directories(realtime_eplb_mega PRIVATE
    ${_eplb_schedule}
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${_mega}
    ${_mc2}/common/op_kernel
    ${_mc2}/common/catlass/include
    ${_mc2}/common
    ${_mc2}
    ${ASCEND_HOME_PATH}/include)
add_library(realtime_eplb_mega_ops SHARED mega_moe_binding.cpp)
if(_eplb_schedule)
    target_compile_definitions(realtime_eplb_mega_ops PRIVATE VLLM_ASCEND_EPLB_MIXED_SHARED=1)
endif()
target_include_directories(realtime_eplb_mega_ops PRIVATE ${_mega})
target_link_directories(realtime_eplb_mega_ops PRIVATE ${TORCH_NPU_PATH}/lib ${ASCEND_HOME_PATH}/lib64)
target_link_libraries(realtime_eplb_mega_ops PRIVATE realtime_eplb_mega ${TORCH_LIBRARIES} torch_npu ascendcl)
target_link_options(realtime_eplb_mega_ops PRIVATE "-Wl,-rpath,$ORIGIN")
add_dependencies(vllm_ascend_C realtime_eplb_mega_ops)
install(TARGETS realtime_eplb_mega_ops realtime_eplb_mega DESTINATION ${VLLM_ASCEND_INSTALL_PATH})
