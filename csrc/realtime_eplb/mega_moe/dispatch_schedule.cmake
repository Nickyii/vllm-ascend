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
# Hide unused trailing slots without touching the registered tensor lists.
# The logical IDs are compact and all spares follow the primaries on each rank.
string(REPLACE "    vllm_ascend::mega::Prologue* placement{nullptr};"
    [=[    vllm_ascend::mega::Prologue* placement{nullptr};
    __aicore__ inline void UsePrimaryLayout(uint32_t spares)
    {
        expertPerRank_ -= spares;
        listLen_ -= spares;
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
        "vllm_ascend::mega::Prologue* placement{nullptr};\n        bool balanceActivation{false};\n        uint32_t realtimeSpares{1};"
        ${_variable} "${${_variable}}")
endforeach()
string(REPLACE "params.placement = placement;"
    "params.placement = placement;\n        params.balanceActivation = balanceActivation;\n        params.realtimeSpares = realtimeSpares;" entry "${entry}")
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
# Build the packed activation specialization before the stock include guard.
# Only the private extension gets this path. Other installed versions retain
# their original kernel and event ordering.
set(_activation "${_mega}/utils/block_epilogue_w4a8post_pertoken_swiglu.hpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_activation}")
file(SHA256 "${_activation}" _activation_sha)
if(_activation_sha STREQUAL "220db2cc4a849d5b4153c9eefc02af4c09aac7f555632580bca5274c626a62ff")
    file(READ "${_activation}" activation)
    foreach(_name gated_activation.hpp swiglu_epilogue_common.hpp get_tensor_addr.hpp)
        string(REPLACE "#include \"${_name}\"" "#include \"utils/${_name}\"" activation "${activation}")
    endforeach()
    string(REPLACE [=[uint32_t stageId)
    {
        auto& ubC = ubCList[stageId];
        auto& ubWeightAux = ubWeightAuxList[stageId];

        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>]=] [=[uint32_t stageId, bool reuseAux = false)
    {
        auto& ubC = ubCList[stageId];
        auto& ubWeightAux = ubWeightAuxList[stageId];

        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>]=] activation "${activation}")
    string(REPLACE "DataCopyPad(ubWeightAux, weightAux[tileOffset], copyParams, padParams);"
        [=[if (!reuseAux) {
            DataCopyPad(ubWeightAux, weightAux[tileOffset], copyParams, padParams);]=] activation "${activation}")
    string(REPLACE "DataCopyPad(ubWeightAux[TILE_LENGTH], weightAux[branchLength + tileOffset], copyParams, padParams);"
        [=[    DataCopyPad(ubWeightAux[TILE_LENGTH], weightAux[branchLength + tileOffset], copyParams, padParams);
        }]=] activation "${activation}")
    # Expert rows are contiguous, including the last replica. Walk the
    # table only when the source changes and retain the correction vector
    # separately for each UB stage. Do not reuse state across activations.
    string(REPLACE "    void RunScalarSwigluRows("
        [=[    void StageRoutedRow(AscendC::GlobalTensor<ElementC> const& gmC,
                        AscendC::GlobalTensor<int32_t> const& counts, __gm__ float* weights,
                        uint32_t groups, uint32_t ranks, int32_t lists, uint32_t row, uint32_t rowBase,
                        uint32_t width, uint32_t stride, uint32_t stage, uint32_t& group,
                        uint32_t& groupEnd, uint32_t& cachedGroup)
    {
        while (rowBase + row >= groupEnd && group + 1 < groups) {
            ++group;
            groupEnd += counts((ranks - 1) * groups + group);
        }
        const bool hit = cachedGroup == group;
        AscendC::GlobalTensor<float> aux;
        if (!hit) {
            auto addr = reinterpret_cast<__gm__ float*>(GetTensorAddr<float>(
                lists == 1 ? 0 : group, reinterpret_cast<GM_ADDR>(weights)));
            aux.SetGlobalBuffer(lists == 1 ? addr + group * width * 2 : addr);
            cachedGroup = group;
        }
        LoadTile(gmC[row * stride * 2], aux, width, 0, width, stride, stage, hit);
    }

    CATLASS_DEVICE
    void RunScalarSwigluRows(]=] activation "${activation}")
    # Limit loop substitutions to the routed epilogue, never shared experts.
    string(FIND "${activation}" "    void RunScalarSwigluRows(" _start)
    string(FIND "${activation}" "    // Dense shared-expert variant." _end)
    if(_start LESS 1 OR _end LESS _start)
        message(FATAL_ERROR "Missing routed W4 activation loop")
    endif()
    math(EXPR _len "${_end} - ${_start}")
    string(SUBSTRING "${activation}" 0 ${_start} _head)
    string(SUBSTRING "${activation}" ${_start} ${_len} _loop)
    string(SUBSTRING "${activation}" ${_end} -1 _tail)
    string(REPLACE "constexpr float DEFAULT_MUL_SCALE = 16.0f;"
        [=[constexpr float DEFAULT_MUL_SCALE = 16.0f;
        const bool pipeline = branchLength <= TILE_LENGTH && branchLength > 0 && tasksForIdx > 1;
        uint32_t group = 0, groupEnd = 0;
        uint32_t tags[2] = {expertPerRank, expertPerRank};
        if (pipeline) {
            groupEnd = cumsumMM((EP - 1) * expertPerRank);
            StageRoutedRow(gmC, cumsumMM, gmWeightAux, expertPerRank, EP, listLen, loopStartIdx, MOffset,
                           branchLength, gmmOutPreRowStride, 0, group, groupEnd, tags[0]);
        }]=] _loop "${_loop}")
    string(REPLACE [=[auto weightAux = GetExpertWeightAux(cumsumMM, MOffset + loopIdx, expertPerRank, EP, listLen, gmWeightAux,
                                                shapeC, weightAuxOffset);]=]
        [=[const uint32_t stage = (loopIdx - loopStartIdx) & 1;
            AscendC::GlobalTensor<float> weightAux;
            if (!pipeline) {
                weightAux = GetExpertWeightAux(cumsumMM, MOffset + loopIdx, expertPerRank, EP, listLen,
                                               gmWeightAux, shapeC, weightAuxOffset);
            }]=] _loop "${_loop}")
    string(REPLACE [=[AccumulateSwigluRowMax(gmTileC, branchLength, gmmOutPreRowStride, tileCount, perTokenScale, activationClamp,
                                   weightAux[weightAuxOffset], DEFAULT_MUL_SCALE);]=]
        [=[if (pipeline) {
                if (loopIdx + 1 < loopStartIdx + tasksForIdx) {
                    StageRoutedRow(gmC, cumsumMM, gmWeightAux, expertPerRank, EP, listLen, loopIdx + 1, MOffset,
                                   branchLength, gmmOutPreRowStride, stage ^ 1, group, groupEnd, tags[stage ^ 1]);
                }
                ResetRowAbsMax();
                ComputeLoadedTile(stage, branchLength, perTokenScale, activationClamp, DEFAULT_MUL_SCALE);
                AccumulateRowAbsMax(branchLength);
            } else {
                AccumulateSwigluRowMax(gmTileC, branchLength, gmmOutPreRowStride, tileCount, perTokenScale,
                                       activationClamp, weightAux[weightAuxOffset], DEFAULT_MUL_SCALE);
            }]=] _loop "${_loop}")
    string(REPLACE [=[WriteQuantizedSwigluRow(gmTileC, branchLength, gmmOutPreRowStride, gmTileD, tileCount, perTokenScale,
                                    activationClamp, quantMultiplier, weightAux[weightAuxOffset], DEFAULT_MUL_SCALE);]=]
        [=[if (pipeline) {
                QuantizeAndCopyTile(stage, gmTileD, branchLength, 0, branchLength, quantMultiplier);
            } else {
                WriteQuantizedSwigluRow(gmTileC, branchLength, gmmOutPreRowStride, gmTileD, tileCount, perTokenScale,
                                        activationClamp, quantMultiplier, weightAux[weightAuxOffset], DEFAULT_MUL_SCALE);
            }]=] _loop "${_loop}")
    if(NOT activation MATCHES "bool reuseAux =" OR NOT _loop MATCHES "if \\(!pipeline\\)" OR
       NOT _loop MATCHES "ComputeLoadedTile\\(stage, branchLength" OR NOT _loop MATCHES "QuantizeAndCopyTile\\(stage, gmTileD")
        message(FATAL_ERROR "Packed activation pipeline mismatch")
    endif()
    file(WRITE "${_eplb_schedule}/realtime_activation.hpp" "${_head}${_loop}${_tail}")
    string(REPLACE "#include \"mega_moe_kernel_a2_int8.hpp\""
        "#include \"realtime_activation.hpp\"\n#include \"mega_moe_kernel_a2_int8.hpp\"" entry "${entry}")
    message(STATUS "Realtime MegaMoE: streaming expert activation")
endif()
# Pipeline a large physical replica inside the W4A8 GMM1 pass. AIC publishes
# only full M tiles while GMM2 consumes the original single ready signal.
string(REPLACE "if (params.balanceActivation && rounds == 1)"
    "if (params.balanceActivation && rounds == 1 && !std::is_same_v<ElementB, AscendC::int4b_t>)" dispatch "${dispatch}")
string(REPLACE "    uint32_t nSyncSwiglu;"
    [=[    uint32_t nSyncSwiglu;
    bool splitSpare_{false};

    CATLASS_DEVICE uint32_t SparePrefix(Params const& params, uint32_t group, uint32_t tokens)
    {
        if constexpr (std::is_same_v<ElementB, AscendC::int4b_t> && !BatchedDispatch && !MASK_ROUTING) {
            constexpr uint32_t block = L1TileShape::M / GATE_UP_ROWS_PER_TOKEN;
            // The activated output reuses the input workspace. A wider
            // down-projection input would overwrite the unread suffix.
            if (params.balanceActivation && params.gmm1InputExpertSlotWidth == params.problemShape.k() &&
                group + 1 == params.expertPerRank && tokens >= 16 * block) {
                return tokens / (2 * block) * block;
            }
        }
        return 0;
    }]=] dispatch "${dispatch}")
string(REPLACE [=[uint32_t coreLoops = RunGmm1Expert(params, blockScheduler, blockMmad, groupIdx, currentM, startCoreIdx,
                                               syncGroupIdx, readyExperts, w1PrefetchRangeThisRound, gmB1,
                                               gmGroupOffsetA, gmGroupOffsetB, gmGroupOffsetC);]=]
    [=[const uint32_t leading = SparePrefix(params, groupIdx, currentM / GATE_UP_ROWS_PER_TOKEN)
                                     * GATE_UP_ROWS_PER_TOKEN;
            uint32_t coreLoops = 0;
            if (leading != 0) {
                coreLoops = RunGmm1Expert(params, blockScheduler, blockMmad, groupIdx, leading, startCoreIdx,
                    syncGroupIdx, readyExperts, w1PrefetchRangeThisRound, gmB1, gmGroupOffsetA,
                    gmGroupOffsetB, gmGroupOffsetC);
                NotifyGmm1Expert(params, blockMmad, groupIdx, syncLoopIdx, chunkIdx);
            }
            coreLoops += RunGmm1Expert(params, blockScheduler, blockMmad, groupIdx, currentM - leading,
                (startCoreIdx + coreLoops) % coreNum, syncGroupIdx, readyExperts, w1PrefetchRangeThisRound, gmB1,
                gmGroupOffsetA + leading * params.gmm1InputExpertSlotWidth, gmGroupOffsetB,
                gmGroupOffsetC + leading * params.gmmOutPreRowStride);]=] dispatch "${dispatch}")
string(REPLACE "            AccumulateSingleDequantRows(currentM, params.maxOutputSize, dequantSumTemp);"
    [=[            const uint32_t leading = SparePrefix(params, groupIdx, currentM);
            if (leading != 0) {
                splitSpare_ = true;
                dequantSum[++nSyncSwiglu] = dequantSumTemp + leading;
            }
            AccumulateSingleDequantRows(currentM, params.maxOutputSize, dequantSumTemp);]=] dispatch "${dispatch}")
string(REPLACE "        nSyncSwiglu = 0;" "        nSyncSwiglu = 0;\n        splitSpare_ = false;" dispatch "${dispatch}")
string(REPLACE [=[            AscendC::SyncAll<true>();
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(SYNCFLAGV2C + chunkIdx * PERMUTE_CHUNK_FLAG_STRIDE);
        }
    }

    template <class ActivationEpilogue>]=]
    [=[            AscendC::SyncAll<true>();
            if (!(splitSpare_ && syncIdx + 2 == nSyncSwiglu)) {
                AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(SYNCFLAGV2C + chunkIdx * PERMUTE_CHUNK_FLAG_STRIDE);
            }
        }
    }

    template <class ActivationEpilogue>]=] dispatch "${dispatch}")
if(NOT dispatch MATCHES "coreLoops \\+= RunGmm1Expert" OR NOT dispatch MATCHES "dequantSumTemp \\+ leading"
   OR NOT dispatch MATCHES "syncIdx \\+ 2 == nSyncSwiglu")
    message(FATAL_ERROR "Cannot install packed spare activation boundaries")
endif()
# A sender needs independent Cube work while spare AIVs push
# weights. Issue the busiest primary first. Preserve physical row
# ranges, the EP permutation, intermediate tensors and GMM2.
string(REPLACE "    bool splitSpare_{false};" [=[    bool splitSpare_{false};
    uint32_t leadGroup_{0};
    uint32_t leadBase_{0};
    uint32_t leadRows_{0};

    CATLASS_DEVICE uint32_t PhysicalGroup(uint32_t slot) const
    {
        return slot == 0 ? leadGroup_ : (slot <= leadGroup_ ? slot - 1 : slot);
    }

    CATLASS_DEVICE uint32_t TransferPosition(uint32_t group) const
    {
        return group == leadGroup_ ? 0 : (group < leadGroup_ ? group + 1 : group);
    }

    CATLASS_DEVICE void SelectLeadGroup(Params const& p, int64_t rounds)
    {
        leadGroup_ = 0;
        if constexpr (!BatchedDispatch && !MASK_ROUTING && !DedupOn_ &&
                      std::is_same_v<ElementB, AscendC::int4b_t>) {
            const uint32_t groups = p.expertPerRank;
            const uint32_t base = (p.EP - 1) * groups;
            if (!p.balanceActivation || rounds != 1 || groups < 3 || p.listLen != groups ||
                cumsumMM.GetValue(base + groups - 1) != 0) {
                return;
            }
            const uint32_t first = cumsumMM.GetValue(base);
            constexpr uint32_t tile = L1TileShape::M / GATE_UP_ROWS_PER_TOKEN;
            uint32_t threshold = first + 4 * tile;
            if (threshold < 8 * tile) {
                threshold = 8 * tile;
            }
            uint32_t prefix = first;
            for (uint32_t g = 1; g + p.realtimeSpares < groups; ++g) {
                const uint32_t rows = cumsumMM.GetValue(base + g);
                if (rows >= threshold) {
                    leadBase_ = prefix;
                    leadGroup_ = g;
                    leadRows_ = rows;
                    threshold = rows + 1;
                }
                prefix += rows;
            }
        }
    }]=] dispatch "${dispatch}")
string(REPLACE "return rounds < 1 ? 1 : rounds;"
    "SelectLeadGroup(params, rounds);\n        return rounds < 1 ? 1 : rounds;" dispatch "${dispatch}")
# Transfer slots are ordered by issue time. Reads and writes still use
# physical group addresses, including any cold transfer staging lanes.
string(REPLACE "!params.placement->Moving(groupIdx)" "!params.placement->Moving(TransferPosition(groupIdx))"
    dispatch "${dispatch}")
string(REPLACE "PullRecvExpertRows(params, groupIdx, prevGroupSum1, pingpongIdx);"
    [=[if (leadGroup_ != 0 && groupIdx <= leadGroup_) {
                    const uint32_t expert = PhysicalGroup(groupIdx);
                    const uint32_t firstRow = groupIdx == 0 ? leadBase_ :
                        prevGroupSum1 - cumsumMM.GetValue((params.EP - 1) * params.expertPerRank + groupIdx - 1);
                    PullRecvExpertRows(params, expert, firstRow, pingpongIdx);
                } else {
                    PullRecvExpertRows(params, groupIdx, prevGroupSum1, pingpongIdx);
                }]=] dispatch "${dispatch}")
# RunGmm1Expert waits on the issue position. Only its descriptor lookup
# uses the physical expert id. The primary list has separate tensor views.
string(REPLACE [=[int32_t arrayGroupIdx = params.listLen == 1 ? 0 : groupIdx;
        gmB1.SetGlobalBuffer]=]
    [=[int32_t arrayGroupIdx = params.listLen == 1 ? 0 : PhysicalGroup(groupIdx);
        gmB1.SetGlobalBuffer]=] dispatch "${dispatch}")
string(REPLACE "w1PrefetchRangeThisRound.Contains(groupIdx)" "w1PrefetchRangeThisRound.Contains(PhysicalGroup(groupIdx))"
    dispatch "${dispatch}")
string(REPLACE "            const uint32_t leading = SparePrefix(params, groupIdx, currentM / GATE_UP_ROWS_PER_TOKEN)"
    [=[            if (leadGroup_ != 0 && groupIdx <= leadGroup_) {
                // A contiguous prefix becomes ready one slot later until
                // the pivot. Protect the original activation boundaries.
                const uint32_t expert = PhysicalGroup(groupIdx);
                const uint32_t rows = cumsumMM.GetValue((params.EP - 1) * params.expertPerRank + expert);
                const int64_t offset = (groupIdx == 0 ? leadBase_ : preCurrentmSum - leadRows_) *
                                       GATE_UP_ROWS_PER_TOKEN;
                const uint32_t loops = RunGmm1Expert(params, blockScheduler, blockMmad, groupIdx,
                    rows * GATE_UP_ROWS_PER_TOKEN, startCoreIdx, syncGroupIdx, readyExperts,
                    w1PrefetchRangeThisRound, gmB1, offset * params.gmm1InputExpertSlotWidth,
                    0, offset * params.gmmOutPreRowStride);
                if (groupIdx != 0) {
                    NotifyGmm1Expert(params, blockMmad, groupIdx - 1, syncLoopIdx, chunkIdx);
                }
                if (groupIdx == leadGroup_) {
                    NotifyGmm1Expert(params, blockMmad, groupIdx, syncLoopIdx, chunkIdx);
                }
                preCurrentmSum += rows;
                gmGroupOffsetA = preCurrentmSum * GATE_UP_ROWS_PER_TOKEN * params.gmm1InputExpertSlotWidth;
                gmGroupOffsetC = preCurrentmSum * GATE_UP_ROWS_PER_TOKEN * params.gmmOutPreRowStride;
                startCoreIdx = (startCoreIdx + loops) % coreNum;
                continue;
            }
            const uint32_t leading = SparePrefix(params, groupIdx, currentM / GATE_UP_ROWS_PER_TOKEN)]=]
    dispatch "${dispatch}")
if(NOT dispatch MATCHES "SelectLeadGroup\\(params, rounds\\)" OR NOT dispatch MATCHES "Moving\\(TransferPosition" OR
   NOT dispatch MATCHES "0 : PhysicalGroup\\(groupIdx\\)" OR NOT dispatch MATCHES "preCurrentmSum - leadRows_" OR
   NOT dispatch MATCHES "PullRecvExpertRows\\(params, expert, firstRow")
    message(FATAL_ERROR "Cannot safely reorder primary experts")
endif()
# W4A8 GMM2 and Combine share an identical per-core tile order. Let
# each AIC publish a bounded number of Fixpipe completions per large
# expert. Its two consumers wait only for their current tile range.
string(REPLACE "    bool splitSpare_{false};" [=[    bool splitSpare_{false};
    uint32_t combineFences_{0};

    CATLASS_DEVICE uint32_t CombineSpan(Params const& p, uint32_t loops, uint32_t cubes, uint32_t group)
    {
        // Flag 9 and above belong to activation and shared experts.
        // Empty groups retain their native single completion.
        constexpr uint32_t available = SYNCFLAGC2V * CROSS_CORE_FLAG_MAX_SET_COUNT;
        uint32_t parts = 1;
        if constexpr (std::is_same_v<ElementB, AscendC::int4b_t> && !BatchedDispatch &&
                      !DedupOn_ && !MASK_ROUTING) {
            if (p.balanceActivation && loops >= 4 * cubes) {
                // Keep one notification for each later group. More costly
                // projections get finer-grained signals, up to 16 ranges.
                const uint32_t reserved = p.expertPerRank - group - 1;
                const uint32_t budget = available - reserved - combineFences_;
                const uint32_t target = loops / (2 * cubes);
                parts = target > 16 ? 16 : target;
                // Rounding the span up must leave at least one tile
                // per core in the last range, including small core counts.
                if (parts > cubes) {
                    parts = cubes;
                }
                if (parts > budget) {
                    parts = budget;
                }
            }
        }
        combineFences_ += parts;
        return (loops + parts - 1) / parts;
    }]=] dispatch "${dispatch}")
string(REPLACE "        RunGmm2Experts(params, chunkIdx, blockScheduler, blockMmad, n2, k2, lastDequantExpertNum);"
    [=[        combineFences_ = 0;
        RunGmm2Experts(params, chunkIdx, blockScheduler, blockMmad, n2, k2, lastDequantExpertNum);]=] dispatch "${dispatch}")
string(REPLACE [=[        for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += coreNum) {
            if (loopIdx + coreNum >= coreLoops) {
                syncLoopIdx = groupIdx;
            }]=]
    [=[        // Batched decode skips empty experts. Keep its original absolute
        // expert index so the consumers can still drain every flag.
        uint32_t nextFence = BatchedDispatch ? groupIdx : combineFences_;
        const uint32_t span = CombineSpan(params, coreLoops, coreNum, groupIdx);
        uint32_t end = span;
        for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += coreNum) {
            if (loopIdx + coreNum >= end || loopIdx + coreNum >= coreLoops) {
                syncLoopIdx = nextFence++;
                end += span;
            }]=] dispatch "${dispatch}")
string(REPLACE [=[            if constexpr (std::is_same_v<ElementB, AscendC::int4b_t>) {
                blockMmad.Finalize(params.expertPerRank - 1, 0);]=]
    [=[            if constexpr (std::is_same_v<ElementB, AscendC::int4b_t>) {
                blockMmad.Finalize((BatchedDispatch ? params.expertPerRank : combineFences_) - 1, 0);]=] dispatch "${dispatch}")
string(REPLACE [=[        int32_t syncLoopIdx = 0;
        uint32_t startCoreIdx = 0;
        uint32_t aicCoreNum = coreNum / AIV_PER_AIC;]=]
    [=[        combineFences_ = 0;
        int32_t syncLoopIdx = 0;
        uint32_t startCoreIdx = 0;
        uint32_t aicCoreNum = coreNum / AIV_PER_AIC;]=] dispatch "${dispatch}")
string(REPLACE [=[            for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += aicCoreNum) {
                GemmCoord blockCoord = blockScheduler.GetBlockCoord(loopIdx);
                GemmCoord actualBlockShape = blockScheduler.GetActualBlockShape(blockCoord);

                WriteCombineTile]=]
    [=[            uint32_t waitUntil = combineFences_;
            const uint32_t span = CombineSpan(params, coreLoops, aicCoreNum, groupIdx);
            uint32_t end = span;
            for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += aicCoreNum) {
                if (loopIdx >= end) {
                    ++waitUntil;
                    end += span;
                }
                GemmCoord blockCoord = blockScheduler.GetBlockCoord(loopIdx);
                GemmCoord actualBlockShape = blockScheduler.GetActualBlockShape(blockCoord);

                WriteCombineTile]=] dispatch "${dispatch}")
string(REPLACE "int32_t m0, int32_t& syncLoopIdx)"
    "int32_t m0, int32_t& syncLoopIdx, uint32_t waitUntil)" dispatch "${dispatch}")
string(REPLACE "aivSubCoreIdx, m0, syncLoopIdx);" "aivSubCoreIdx, m0, syncLoopIdx, waitUntil);" dispatch "${dispatch}")
string(REPLACE "for (; syncLoopIdx <= groupIdx; syncLoopIdx++)"
    "for (; syncLoopIdx <= waitUntil; syncLoopIdx++)" dispatch "${dispatch}")
string(REPLACE "for (; syncLoopIdx < params.expertPerRank; syncLoopIdx++)"
    "for (; syncLoopIdx < combineFences_; syncLoopIdx++)" dispatch "${dispatch}")
if(NOT dispatch MATCHES "syncLoopIdx = nextFence" OR NOT dispatch MATCHES "Finalize\\(\\(BatchedDispatch" OR
   NOT dispatch MATCHES "uint32_t waitUntil = combineFences_" OR NOT dispatch MATCHES "syncLoopIdx <= waitUntil" OR
   NOT dispatch MATCHES "syncLoopIdx, uint32_t waitUntil\\)" OR NOT dispatch MATCHES "syncLoopIdx < combineFences_")
    message(FATAL_ERROR "Cannot install matched packed GMM2 and Combine signals")
endif()
set(_swizzle "${_mc2}/common/catlass/include/catlass/gemm/block/block_swizzle.hpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_swizzle}")
file(SHA256 "${_swizzle}" _swizzle_sha)
if(_swizzle_sha STREQUAL "5de52948982dcbd074bd2e1427e541e1734a17df1570456f69066ff35dbeb05c")
# The weight tile is twice the size of the activation tile. For tall
# routed experts, let more Cube cores read the same column panel.
# The two projections retain their tile grids and combine must walk
# exactly the same tile sequence as the down projection.
string(REPLACE "    uint32_t combineFences_{0};"
    [=[    uint32_t combineFences_{0};

    CATLASS_DEVICE GemmCoord RoutedTile(Params const& p, BlockScheduler& schedule, uint32_t loop)
    {
        if constexpr (std::is_same_v<ElementB, AscendC::int4b_t> && !BatchedDispatch &&
                      !MASK_ROUTING && !DedupOn_) {
            if (p.balanceActivation && schedule.loopsMN.row() >= 8) {
                const auto& grid = schedule.loopsMN;
                if (grid.column() % 4 != 0 && grid.column() % 3 == 0) {
                    Catlass::Gemm::Block::GemmIdentityBlockSwizzle<3, 1> narrow(
                        schedule.problemShape, schedule.tileMN, grid);
                    return narrow.GetBlockCoord(loop);
                }
                Catlass::Gemm::Block::GemmIdentityBlockSwizzle<4, 1> panel(
                    schedule.problemShape, schedule.tileMN, grid);
                return panel.GetBlockCoord(loop);
            }
        }
        return schedule.GetBlockCoord(loop);
    }]=] dispatch "${dispatch}")
string(REPLACE [=[            // Compute block location
            GemmCoord blockCoord = blockScheduler.GetBlockCoord(loopIdx);]=]
    [=[            // Compute block location
            GemmCoord blockCoord = RoutedTile(params, blockScheduler, loopIdx);]=] dispatch "${dispatch}")
string(REPLACE [=[                GemmCoord blockCoord = blockScheduler.GetBlockCoord(loopIdx);
                GemmCoord actualBlockShape = blockScheduler.GetActualBlockShape(blockCoord);

                WriteCombineTile]=]
    [=[                GemmCoord blockCoord = RoutedTile(params, blockScheduler, loopIdx);
                GemmCoord actualBlockShape = blockScheduler.GetActualBlockShape(blockCoord);

                WriteCombineTile]=] dispatch "${dispatch}")
string(REGEX MATCHALL "RoutedTile\\(params, blockScheduler, loopIdx\\)" _routed_tile_sites "${dispatch}")
list(LENGTH _routed_tile_sites _num_tile_sites)
if(NOT _num_tile_sites EQUAL 3 OR NOT dispatch MATCHES "GemmCoord RoutedTile")
    message(FATAL_ERROR "Packed tile schedule must cover both projections and their Combine consumer")
endif()
endif()
# A local shared expert does not depend on placement. Release its first
# projection on Cube before solving the routed layout on the vector cores.
foreach(_field IN ITEMS entry dispatch)
    string(REPLACE "vllm_ascend::mega::Prologue* placement{nullptr};"
        "vllm_ascend::mega::Prologue* placement{nullptr};\n        vllm_ascend::mega::Prologue* pendingPlacement{nullptr};"
        ${_field} "${${_field}}")
endforeach()
string(REPLACE "params.placement = placement;"
    "params.placement = placement;\n        params.pendingPlacement = pendingPlacement;" entry "${entry}")
string(REPLACE "            PrepareSharedInput(params);"
    [=[            PrepareSharedInput(params);
            if constexpr (std::is_same_v<ElementB, AscendC::int4b_t> && std::is_same_v<SharedElementB, int8_t>) {
                if (params.pendingPlacement) {
                    params.pendingPlacement->Run();
                }
            }]=] dispatch "${dispatch}")
if(NOT entry MATCHES "params.pendingPlacement = pendingPlacement" OR NOT dispatch MATCHES "pendingPlacement->Run")
    message(FATAL_ERROR "Missing mixed shared projection overlap hooks")
endif()
# Five 256-wide K steps fit in each L1 buffer with packed INT4 operands.
# Retain the original M/N tiling and the INT8 shared projection.
string(REPLACE "    using L1TileShape ="
    [=[    static constexpr bool deepPacked = isW4A8 && !IS_A2_ && !BatchedDispatch && !MASK_ROUTING_;
    using L1TileShape =]=] entry "${entry}")
string(REPLACE "std::conditional_t<isW4A8, GemmShape<128, 256, 1024>,"
    "std::conditional_t<isW4A8, GemmShape<128, 256, deepPacked ? 1280 : 1024>," entry "${entry}")
if(NOT entry MATCHES "deepPacked . 1280 : 1024" OR NOT entry MATCHES "bool deepPacked")
    message(FATAL_ERROR "Cannot select the packed A3 projection's L1 depth")
endif()
# Both halves of the A3 V2 handshake wait for RECV_SYNC. Once it is
# consumed, the signal producers can also reduce returned token rows.
# Only the verified packed prefill path uses the wider row partition.
set(_v2_sync "${_mega}/utils/hccl_shmem.hpp")
set(_unpermute "${_mega}/unpermute/mc2_mega_moe_moe_token_unpermute.h")
set(_unpermute_tiling "${_mega}/unpermute/mc2_mega_moe_moe_token_unpermute_tiling.h")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_v2_sync}" "${_unpermute}" "${_unpermute_tiling}")
file(SHA256 "${_v2_sync}" _v2_sync_sha)
file(SHA256 "${_unpermute}" _unpermute_sha)
file(SHA256 "${_unpermute_tiling}" _unpermute_tiling_sha)
if(_v2_sync_sha STREQUAL "74fcf529374bd40bd8b9cae9f650df02963dd4a2a28eddb3993d4202211b2fd1" AND
   _unpermute_sha STREQUAL "58a076b62da76cb9d624cfa3d67820e9a18775634a559edb8ff78afb6543328a" AND
   _unpermute_tiling_sha STREQUAL "7d16ea32ad406de0928d081783d4f99d4d58352f9b98ba9981802c3b8a2be53e")
    string(REPLACE [=[                } else {
                    UnpermuteRoutedChunk(params, chunkTokens, n2, topK, tokenBase, hidden, bs, coreNum / AIV_PER_AIC,
                                         false);
                }
            }]=]
        [=[                }
            }
            if constexpr (!DedupOn_) {
                const bool fullTeam = std::is_same_v<ElementB, AscendC::int4b_t> &&
                    !MASK_ROUTING && !BatchedDispatch && params.balanceActivation && maskBufferAddr == nullptr;
                if (fullTeam || get_subblockid() != 0) {
                    if (get_subblockid() == 0) {
                        // Retire outbound status writes before reusing their UB.
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                    UnpermuteRoutedChunk(params, chunkTokens, n2, topK, tokenBase, hidden, bs,
                                         fullTeam ? coreNum : coreNum / AIV_PER_AIC, fullTeam);
                }
            }]=] dispatch "${dispatch}")
    if(NOT dispatch MATCHES "fullTeam . coreNum : coreNum / AIV_PER_AIC")
        message(FATAL_ERROR "Missing the packed post-sync unpermute hook")
    endif()
endif()
# Publish a tile-aligned prefix of the first large primary as soon as
# it is in the input buffer. Its GMM1 can run during the remaining pulls.
string(REPLACE "    uint32_t leadRows_{0};"
    [=[    uint32_t leadRows_{0};

    CATLASS_DEVICE uint32_t FirstPanelRows(Params const& p) const
    {
        constexpr uint32_t tile = L1TileShape::M / GATE_UP_ROWS_PER_TOKEN;
        constexpr uint32_t signals = SYNCFLAGC2V * CROSS_CORE_FLAG_MAX_SET_COUNT;
        if constexpr (std::is_same_v<ElementB, AscendC::int4b_t> && !BatchedDispatch &&
                      !MASK_ROUTING && !DedupOn_) {
            if (leadGroup_ != 0 && leadRows_ >= 16 * tile && p.expertPerRank + 2 <= signals &&
                p.ptrMaskBuffer == nullptr && p.gmm1InputExpertSlotWidth == p.problemShape.k()) {
                return (leadRows_ / (4 * tile)) * tile;
            }
        }
        return 0;
    }

    CATLASS_DEVICE void PullFirstPanel(Params const& p, uint32_t start, uint32_t count)
    {
        if constexpr (std::is_same_v<ElementB, AscendC::int4b_t>) {
            uint32_t row = start + count * coreIdx / coreNum;
            const uint32_t stop = start + count * (coreIdx + 1) / coreNum;
            uint32_t peer = 0;
            uint32_t limit = p.EP;
            while (peer < limit) {
                const uint32_t mid = (peer + limit) / 2;
                if (cumsumMM.GetValue(mid * p.expertPerRank + leadGroup_) <= row) {
                    peer = mid + 1;
                } else {
                    limit = mid;
                }
            }
            const int64_t k = p.problemShape.k();
            while (row < stop && peer < p.EP) {
                const uint32_t idx = peer * p.expertPerRank + leadGroup_;
                const uint32_t end = cumsumMM.GetValue(idx);
                if (row < end) {
                    const uint32_t from = peer ? cumsumMM.GetValue(idx - p.expertPerRank) : 0;
                    const uint32_t source = ubPreSumBeforeRankCache.GetValue(idx) + row - from;
                    const uint32_t next = end < stop ? end : stop;
                    AscendC::GlobalTensor<ElementABefore> remote;
                    remote.SetGlobalBuffer(reinterpret_cast<__gm__ ElementABefore*>(
                        shmem(0, peer) + peermemInfo.offsetA));
                    const int64_t out = static_cast<int64_t>(leadBase_) * p.gmm1InputExpertSlotWidth + row * k;
                    FetchAndPreprocessInt8ToInt4(out, gmPerTokenScale1[leadBase_ + row],
                                                 remote[source * (k + ALIGN_512)], next - row, k);
                    row = next;
                }
                ++peer;
            }
        }
    }]=] dispatch "${dispatch}")
string(REPLACE "                    PullRecvExpertRows(params, expert, firstRow, pingpongIdx);"
    [=[                    const uint32_t head = groupIdx == 0 ? FirstPanelRows(params) : 0;
                    if (head != 0) {
                        PullFirstPanel(params, 0, head);
                        AscendC::SyncAll<true>();
                        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(syncgmm1Idx / CROSS_CORE_FLAG_MAX_SET_COUNT);
                        ++syncgmm1Idx;
                        PullFirstPanel(params, head, leadRows_ - head);
                    } else {
                        PullRecvExpertRows(params, expert, firstRow, pingpongIdx);
                    }]=] dispatch "${dispatch}")
string(REPLACE [=[                const uint32_t loops = RunGmm1Expert(params, blockScheduler, blockMmad, groupIdx,
                    rows * GATE_UP_ROWS_PER_TOKEN, startCoreIdx, syncGroupIdx, readyExperts,
                    w1PrefetchRangeThisRound, gmB1, offset * params.gmm1InputExpertSlotWidth,
                    0, offset * params.gmmOutPreRowStride);]=]
    [=[                const uint32_t head = groupIdx == 0 ? FirstPanelRows(params) : 0;
                uint32_t loops = 0;
                if (head != 0) {
                    // The extra V2C credit is local to the prefix. Drain it
                    // even on Cube cores with no block in the first panel.
                    uint32_t firstReady = 0;
                    loops = RunGmm1Expert(params, blockScheduler, blockMmad, groupIdx,
                        head * GATE_UP_ROWS_PER_TOKEN, startCoreIdx, firstReady, readyExperts,
                        w1PrefetchRangeThisRound, gmB1, offset * params.gmm1InputExpertSlotWidth,
                        0, offset * params.gmmOutPreRowStride);
                    if (firstReady == 0) {
                        AscendC::CrossCoreWaitFlag<0x2>(syncgmmIdx / CROSS_CORE_FLAG_MAX_SET_COUNT);
                        ++syncgmmIdx;
                    }
                }
                const int64_t tail = offset + head * GATE_UP_ROWS_PER_TOKEN;
                loops += RunGmm1Expert(params, blockScheduler, blockMmad, groupIdx,
                    (rows - head) * GATE_UP_ROWS_PER_TOKEN, (startCoreIdx + loops) % coreNum,
                    syncGroupIdx, readyExperts, w1PrefetchRangeThisRound, gmB1,
                    tail * params.gmm1InputExpertSlotWidth, 0, tail * params.gmmOutPreRowStride);]=]
    dispatch "${dispatch}")
if(NOT dispatch MATCHES "PullFirstPanel\\(params, head" OR NOT dispatch MATCHES "if \\(firstReady == 0\\)" OR
   NOT dispatch MATCHES "uint32_t FirstPanelRows")
    message(FATAL_ERROR "Missing first-panel dispatch or Cube completion hook")
endif()
# The number of physical slots changes the length of the count tables.
# Keep both the routed accumulators and the following INT4 rows aligned
# independently of the number of replicas. No extra tensor is allocated.
string(REPLACE [=[            if constexpr (MASK_ROUTING) {
                workspaceOffset =
                    RoundUp<ALIGN_512>]=]
    [=[            constexpr bool packedPrefill = !BatchedDispatch && !DedupOn_ &&
                std::is_same_v<ElementB, AscendC::int4b_t>;
            if constexpr (MASK_ROUTING || packedPrefill) {
                workspaceOffset =
                    RoundUp<ALIGN_512>]=] dispatch "${dispatch}")
if(NOT dispatch MATCHES "constexpr bool packedPrefill = !BatchedDispatch")
    message(FATAL_ERROR "Missing packed prefill workspace alignment")
endif()
# Per-token scales can shift output off a 512-byte boundary on padded batches.
# Use the existing 512-byte headroom before the private transfer window.
string(REPLACE [=[                offsetD = offsetPeerPerTokenScale + perTokenScaleSize;]=]
    [=[                offsetD = offsetPeerPerTokenScale + perTokenScaleSize;
                if constexpr (!BatchedDispatch && !MASK_ROUTING && !DedupOn_ &&
                              std::is_same_v<ElementB, AscendC::int4b_t>) {
                    offsetD = RoundUp<ALIGN_512>(static_cast<uint64_t>(offsetD));
                }]=] dispatch "${dispatch}")
if(NOT dispatch MATCHES "offsetD = RoundUp<ALIGN_512>")
    message(FATAL_ERROR "Missing packed prefill peer output alignment")
endif()
file(WRITE "${_eplb_schedule}/mega_moe_arch22.h" "${entry}")
file(WRITE "${_eplb_schedule}/mega_moe_kernel_a3.hpp" "${dispatch}")
message(STATUS "Realtime MegaMoE: enabled A3 dispatch overlap")
