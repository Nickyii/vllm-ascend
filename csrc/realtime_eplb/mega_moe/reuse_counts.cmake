set(_permute "${_mega}/moe_permute_prologue/moe_permute_prologue.hpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_permute}")
file(SHA256 "${_permute}" _permute_sha)
if(NOT _permute_sha STREQUAL "851ff6effdf2fbf5e0426d564fa437e646fa732a1189289fcd562ec3a400a27a")
    message(STATUS "Realtime MegaMoE: retain native counting on unverified permute")
    return()
endif()

file(READ "${_permute}" permute)
string(REPLACE "#include \"../utils/const_args.hpp\""
    "#include \"utils/const_args.hpp\"\n#define VLLM_ASCEND_EPLB_PERMUTE_HOOK 1" permute "${permute}")
string(REPLACE "int64_t alignedNumExperts;"
    "int64_t alignedNumExperts;\n        GM_ADDR eplbCounts{nullptr};\n        bool compactCounts{false};" permute "${permute}")
string(REPLACE "const int64_t baseNum = numTokens / coreNum;"
    [=[if (params_.eplbCounts != nullptr) {
            const int64_t part = coreIdx > 0 ? coreIdx - 1 : 0;
            const int64_t batch = numTokens / (coreNum - 1);
            const int64_t extra = numTokens % (coreNum - 1);
            numTokensCurCore = coreIdx == 0 ? 0 : batch + (part < extra);
            tokenStartIdx = part * batch + (part < extra ? part : extra);
            tokenEndIdx = tokenStartIdx + numTokensCurCore;
            return;
        }
        const int64_t baseNum = numTokens / coreNum;]=] permute "${permute}")
string(REPLACE "    void CountAndPublishExperts("
    "#include \"realtime_permute_counts.h\"\n    CATLASS_DEVICE\n    void CountAndPublishExperts("
    permute "${permute}")
string(REPLACE "        CountAndPublishExperts(gmTopkIds,"
    [=[        if (params_.eplbCounts != nullptr) {
            LoadRealtimeCounts(gmTopkIds, gmTokenPerExpert, tokenStartIdx, numTokensCurCore, topkCopyParams);
        } else CountAndPublishExperts(gmTopkIds,]=] permute "${permute}")
# arch22 includes the A2 templates first. Load the private class before
# any of those templates can install the shared include guard.
string(REPLACE "#include \"mega_moe_kernel_a2_int8.hpp\""
    "#include \"realtime_permute.hpp\"\n#include \"mega_moe_kernel_a2_int8.hpp\"" entry "${entry}")
foreach(_variable IN ITEMS dispatch entry)
    string(REPLACE "vllm_ascend::mega::Prologue* placement{nullptr};"
        "vllm_ascend::mega::Prologue* placement{nullptr};\n        GM_ADDR eplbCounts{nullptr};"
        ${_variable} "${${_variable}}")
endforeach()
string(REPLACE "params.placement = placement;"
    "params.placement = placement;\n        params.eplbCounts = eplbCounts;" entry "${entry}")
string(REPLACE "Prologue prologue(resource, prologueParams);"
    [=[if (chunkTokens == params.problemShape.m()) {
            prologueParams.eplbCounts = params.eplbCounts;
            prologueParams.compactCounts = UseRealtimeEnds(params);
        }
        Prologue prologue(resource, prologueParams);]=] dispatch "${dispatch}")
if(NOT entry MATCHES "realtime_permute.hpp" OR NOT entry MATCHES "params.eplbCounts = eplbCounts" OR NOT dispatch MATCHES "prologueParams.eplbCounts"
   OR NOT permute MATCHES "LoadRealtimeCounts" OR NOT permute MATCHES "realtime_permute_counts.h")
    message(FATAL_ERROR "Missing an A3 realtime count reuse hook")
endif()
string(REPLACE "        BuildScatterOffsets();"
    [=[        BuildScatterOffsets();
        if (coreIdx == 0 && params_.compactCounts) {
            PublishRealtimeEnds(workspaceAddr);
        }]=] permute "${permute}")
string(REPLACE "    CATLASS_DEVICE
    void AllGatherTokenPerExpert("
    [=[#include "realtime_dispatch_boundaries.h"
    CATLASS_DEVICE
    void AllGatherTokenPerExpert(]=] dispatch "${dispatch}")
string(REPLACE "            AllGatherTokenPerExpert(params, localTokenPerExpertOffset, coreNum);"
    [=[            if (UseRealtimeEnds(params)) {
                ExchangeRealtimeEnds(params, runtimeRank);
            } else {
                AllGatherTokenPerExpert(params, localTokenPerExpertOffset, coreNum);
            }]=] dispatch "${dispatch}")
if(NOT permute MATCHES "PublishRealtimeEnds" OR NOT dispatch MATCHES "realtime_dispatch_boundaries.h"
   OR NOT permute MATCHES "bool compactCounts" OR NOT dispatch MATCHES "prologueParams.compactCounts"
   OR NOT dispatch MATCHES "ExchangeRealtimeEnds[(]params, runtimeRank")
    message(FATAL_ERROR "Unrecognized single-chunk routing exchange")
endif()
file(WRITE "${_eplb_schedule}/realtime_permute.hpp" "${permute}")
message(STATUS "Realtime MegaMoE: reusing physical counts for single-chunk permute")
