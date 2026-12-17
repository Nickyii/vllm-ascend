# Only use the audited non-batched A3 receive loop. Its first EP vector
# cores pull token rows. Spare cores can transfer weights between those
# pulls and publication of the corresponding GMM readiness flags.
# Generate build-local headers. Never change the installed toolkit or OPP.
set(_entry "${_mega}/mega_moe_arch22.h")
set(_dispatch "${_mega}/mega_moe_kernel_a3.hpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_entry}" "${_dispatch}")
file(SHA256 "${_entry}" _entry_sha)
file(SHA256 "${_dispatch}" _dispatch_sha)
if(NOT _entry_sha STREQUAL "482920c646e0a9e756c1a2bbd44f6af830f071f42bda99c2fbeeca9cc75a2c4a" OR
   NOT _dispatch_sha STREQUAL "e1471deeb1f77e8ef4601066ae759dc1595ab1027a7d2c18b2ed53bdc725274a")
    message(STATUS "Realtime MegaMoE: use early transfer on unverified A3 dispatch schedule")
    return()
endif()

set(_eplb_schedule "${CMAKE_CURRENT_BINARY_DIR}/realtime_schedule")
file(MAKE_DIRECTORY "${_eplb_schedule}")
file(READ "${_entry}" entry)
file(READ "${_dispatch}" dispatch)
string(REPLACE "#include \"a2_routing_helpers.hpp\""
    "#include \"a2_routing_helpers.hpp\"\n#define VLLM_ASCEND_EPLB_DISPATCH_HOOK 1\n#include \"realtime_mega_prologue.h\""
    dispatch "${dispatch}")
string(REPLACE "uint32_t dispatchExpertBatch{1};"
    "vllm_ascend::mega::Prologue* placement{nullptr};\n        uint32_t dispatchExpertBatch{1};"
    dispatch "${dispatch}")
string(REPLACE "PullRecvExpertRows(params, groupIdx, prevGroupSum1, pingpongIdx);"
    "PullRecvExpertRows(params, groupIdx, prevGroupSum1, pingpongIdx);\n                if (params.placement) { params.placement->Transfer(groupIdx); }"
    dispatch "${dispatch}")
string(REPLACE "syncgmm1Idx++;\n\n                prevGroupSum1 += currentM;"
    "syncgmm1Idx++;\n                if (params.placement) { params.placement->Publish(groupIdx); }\n\n                prevGroupSum1 += currentM;"
    dispatch "${dispatch}")
string(REPLACE "__aicore__ inline void Process();"
    "__aicore__ inline void Process();\n    vllm_ascend::mega::Prologue* placement{nullptr};"
    entry "${entry}")
# Hide the unused trailing slot without touching the registered tensor lists.
# The logical IDs are compact and the spare is last on every rank.
string(REPLACE "    vllm_ascend::mega::Prologue* placement{nullptr};"
    [=[    vllm_ascend::mega::Prologue* placement{nullptr};
    __aicore__ inline void UsePrimaryLayout()
    {
        --expertPerRank_;
        --listLen_;
        common_.expertPerRank = expertPerRank_;
        common_.listLen = listLen_;
        common_.moeExpertNum = expertPerRank_ * epWorldSize_;
        useBatchedDispatch_ = false;
    }]=] entry "${entry}")
string(REPLACE "params.sharedExpertNum = sharedExpertNum_;"
    "params.sharedExpertNum = sharedExpertNum_;\n        params.placement = placement;"
    entry "${entry}")
if(NOT dispatch MATCHES "placement->Publish" OR NOT dispatch MATCHES "placement->Transfer" OR
   NOT entry MATCHES "params.placement = placement")
    message(FATAL_ERROR "Missing A3 realtime dispatch hooks")
endif()
# Both local core types compute the same receive total after the
# per-rank count table is published. No extra cross-core fence is needed.
foreach(_variable IN ITEMS dispatch entry)
    string(REPLACE "vllm_ascend::mega::Prologue* placement{nullptr};"
        "vllm_ascend::mega::Prologue* placement{nullptr};\n        bool balanceActivation{false};"
        ${_variable} "${${_variable}}")
endforeach()
string(REPLACE "params.placement = placement;"
    "params.placement = placement;\n        params.balanceActivation = balanceActivation;" entry "${entry}")
string(REPLACE "params.epilogueGranularity" "realtimeBoundary_" dispatch "${dispatch}")
string(REPLACE "uint16_t syncgmmIdx = 0;"
    "uint16_t syncgmmIdx = 0;\n    uint32_t realtimeBoundary_{0};" dispatch "${dispatch}")
string(REPLACE "return rounds < 1 ? 1 : rounds;"
    [=[realtimeBoundary_ = params.epilogueGranularity;
        if constexpr (!BatchedDispatch && !MASK_ROUTING) {
            if (params.balanceActivation && rounds == 1) {
                realtimeBoundary_ = vllm_ascend::mega::ActivationBoundary(
                    cumsumMM, params.EP, params.expertPerRank, params.epilogueGranularity, totalRows);
            }
        }
        return rounds < 1 ? 1 : rounds;]=] dispatch "${dispatch}")
if(NOT dispatch MATCHES "mega::ActivationBoundary" OR NOT dispatch MATCHES "uint32_t realtimeBoundary_"
   OR NOT entry MATCHES "params.balanceActivation = balanceActivation")
    message(FATAL_ERROR "No matching A3 activation schedule")
endif()
# The mapping lanes also know the final physical histogram. Feed that
# histogram into the private permute instead of counting every route twice.
include(${CMAKE_CURRENT_SOURCE_DIR}/reuse_counts.cmake)
file(WRITE "${_eplb_schedule}/mega_moe_arch22.h" "${entry}")
file(WRITE "${_eplb_schedule}/mega_moe_kernel_a3.hpp" "${dispatch}")
message(STATUS "Realtime MegaMoE: enabled A3 dispatch overlap")
