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
# A packed spare can receive most of its quota from one source. In groups
# without a local weight transfer the spare lanes share each source's
# conversion work. Keep exactly the same row offsets, including scales.
string(REPLACE [=[int32_t& pingpongIdx)
    {
        for (int32_t dstEpIdx = coreIdx; dstEpIdx < params.EP; dstEpIdx += coreNum) {]=]
    [=[int32_t& pingpongIdx)
    {
        int32_t sourceLane = coreIdx;
        int32_t stripe = 0;
        int32_t stripes = 1;
        if constexpr (std::is_same_v<ElementB, AscendC::int4b_t>) {
            if (params.placement && !params.placement->Moving(groupIdx)) {
                sourceLane = coreIdx % params.EP;
                stripe = coreIdx / params.EP;
                stripes = (coreNum + params.EP - 1 - sourceLane) / params.EP;
            }
        }
        for (int32_t dstEpIdx = sourceLane; dstEpIdx < params.EP; dstEpIdx += coreNum) {]=]
    dispatch "${dispatch}")
string(REPLACE "GM_ADDR otherRankPtr = shmem(0, dstEpIdx);"
    [=[if constexpr (std::is_same_v<ElementB, AscendC::int4b_t>) {
                    if (stripes > 1) {
                        const uint32_t first = rows * stripe / stripes;
                        rows = rows * (stripe + 1) / stripes - first;
                        if (rows == 0) { continue; }
                        rowStartInGroup += first;
                        rowStart += first;
                        rowSrc += first;
                    }
                }
                GM_ADDR otherRankPtr = shmem(0, dstEpIdx);]=] dispatch "${dispatch}")
if(NOT dispatch MATCHES "placement->Moving" OR NOT dispatch MATCHES "rowStartInGroup [+]= first")
    message(FATAL_ERROR "Missing A3 packed receive partition")
endif()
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
# The packed prefill path can hold two native routing tiles in a single
# dispatch. Use the same extent for the prologue UB layout, workspace and
# both sides of the AIC/AIV chunk loop.
string(REPLACE "return MegaMoeConfig::GetPermuteChunk(BatchedDispatch);"
    [=[if constexpr (!BatchedDispatch && std::is_same_v<ElementB, AscendC::int4b_t>) {
            return vllm_ascend::mega::kPackedChunk;
        }
        return MegaMoeConfig::GetPermuteChunk(BatchedDispatch);]=] dispatch "${dispatch}")
string(REPLACE "RunChunkPrologueCapacity<MegaMoeConfig::DEFAULT_PERMUTE_CHUNK_TOKENS, InputPadding>("
    [=[constexpr uint32_t tileRows = std::is_same_v<ElementB, AscendC::int4b_t> ?
                vllm_ascend::mega::kPackedChunk : MegaMoeConfig::DEFAULT_PERMUTE_CHUNK_TOKENS;
            RunChunkPrologueCapacity<tileRows, InputPadding>(]=] dispatch "${dispatch}")
if(NOT dispatch MATCHES "return vllm_ascend::mega::kPackedChunk;" OR NOT dispatch MATCHES "RunChunkPrologueCapacity<tileRows")
    message(FATAL_ERROR "Unrecognized packed dispatch chunk extents")
endif()
# The mapping lanes also know the final physical histogram. Feed that
# histogram into the private permute instead of counting every route twice.
include(${CMAKE_CURRENT_SOURCE_DIR}/reuse_counts.cmake)
file(WRITE "${_eplb_schedule}/mega_moe_arch22.h" "${entry}")
file(WRITE "${_eplb_schedule}/mega_moe_kernel_a3.hpp" "${dispatch}")
message(STATUS "Realtime MegaMoE: enabled A3 dispatch overlap")
