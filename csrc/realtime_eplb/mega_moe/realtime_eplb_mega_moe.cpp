// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
#include "kernel_operator.h"
#if defined(__CCE_AICORE__)
#include "lib/matmul_intf.h"
#define CATLASS_ARCH 2201
#define DTYPE_TOPK_WEIGHTS float
#include "mega_moe_tiling_a2a3.h"

// Direct launches do not have an ACLNN-generated tiling loader.
template <typename T>
__aicore__ inline T LoadRealtimeTiling(GM_ADDR address)
{
    T value;
    auto src = reinterpret_cast<const __gm__ uint32_t*>(address);
    auto dst = reinterpret_cast<uint32_t*>(&value);
    for (uint32_t i = 0; i < sizeof(T) / sizeof(uint32_t); ++i) {
        dst[i] = src[i];
    }
    return value;
}
#define GET_TILING_DATA_WITH_STRUCT(type, value, address) auto value = LoadRealtimeTiling<type>(address)
#include "mega_moe_arch22.h"
#undef GET_TILING_DATA_WITH_STRUCT
#include "realtime_mega_prologue.h"

template <bool Indexed, bool Packed = false, bool MixedShared = false>
__aicore__ inline void RunRealtimeMegaMoe(
    GM_ADDR context, GM_ADDR x, GM_ADDR ids, GM_ADDR weights, GM_ADDR descriptors,
    GM_ADDR mask, GM_ADDR out, GM_ADDR tokens, GM_ADDR workspace, GM_ADDR tiling,
    GM_ADDR prefill, GM_ADDR tags, uint32_t minTokens, uint64_t epoch, uint64_t offset, uint32_t slices, uint32_t spares)
{
#ifdef VLLM_ASCEND_EPLB_DISPATCH_HOOK
    // W4A8 uses the native A3 precision-compensation epilogue.
    using Weight = std::conditional_t<Packed, AscendC::int4b_t, int8_t>;
    // Shared experts receive the original activation and use INT8 weights.
    // Splitting the activation into two INT4 rows is routed-only.
    using SharedWeight = std::conditional_t<MixedShared, int8_t, Weight>;
    using Kernel = MegaMoeImpl::MegaMoe<bfloat16_t, Weight, bfloat16_t, false, false, true, false,
                                       false, SharedWeight, true, false, Indexed, Indexed>;
#else
    using Weight = std::conditional_t<Packed, AscendC::int4b_t, int8_t>;
    using Kernel = MegaMoeImpl::MegaMoe<bfloat16_t, Weight, bfloat16_t, false, false, true, false>;
#endif
    vllm_ascend::mega::Prologue plan;
    // When the local shared projection leads, both sides agree on the
    // physical stride before solve. An unused spare has a zero count.
    const bool sharedLead = MixedShared && prefill != nullptr;
    if ASCEND_IS_AIV {
        plan.packed = Packed;
        auto info = LoadRealtimeTiling<MegaMoeTilingDataQuant>(tiling);
        plan.Init(context, ids, prefill, descriptors, workspace, tags, info.common, minTokens, epoch, offset, spares);
#ifdef VLLM_ASCEND_EPLB_DISPATCH_HOOK
        plan.primaryLayout = !Indexed && !sharedLead;
        // A mapped histogram describes the whole batch. Only reuse the
        // histogram and overlap transfers if all ranks execute one chunk.
        const auto chunkRows = Packed && !info.common.useBatchedDispatch
                                   ? vllm_ascend::mega::kPackedChunk
                                   : MegaMoeConfig::GetPermuteChunk(info.common.useBatchedDispatch != 0);
        const bool singleChunk = info.common.numMaxTokensPerRank <= chunkRows;
        const bool transferOnce = Packed || info.common.recvRoundsMax == 1;
        if (singleChunk && prefill != nullptr && !info.common.useBatchedDispatch && plan.masters >= 4 &&
            plan.lanes >= 2 * plan.ranks && transferOnce) {
            plan.slices = slices < plan.masters ? slices : 0;
        }
#endif
#ifdef VLLM_ASCEND_EPLB_PERMUTE_HOOK
        // The permute table has one aligned physical histogram per non-solver AIV.
        // Budget the wider, spare-inclusive layout before Solve picks the stride.
        const uint32_t tableBytes = (plan.lanes - 1) * (plan.experts + plan.ranks * plan.spares) * sizeof(int32_t);
        if (singleChunk && !Indexed && prefill != nullptr && transferOnce && tableBytes <= 128 * 1024) {
            plan.xMask = mask;
            // Within the reserved first MiB, disjoint from route ids,
            // partial histograms, compact plan and native scratch.
            plan.shardCounts = workspace + (1 << 19);
        }
#endif
        if (!sharedLead) {
            plan.Run();
        }
    }
    Kernel op;
    bool primaryLayout = false;
#ifdef VLLM_ASCEND_EPLB_DISPATCH_HOOK
    if (sharedLead) {
        if ASCEND_IS_AIV {
            op.pendingPlacement = &plan;
        }
    } else if constexpr (!Indexed) {
        // AIC and AIV must agree on the physical stride before dispatch.
        // Reuse the completed transfer counter. All AIVs have crossed the
        // planning barrier, so the producer has already published this epoch.
        if ASCEND_IS_AIV {
            primaryLayout = plan.primaryLayout;
            if (primaryLayout && plan.lane == 0) {
                auto zero = vllm_ascend::mega::Local<int32_t>(0, 8);
                for (uint32_t i = 0; i < spares; ++i) {
                    zero.SetValue(i, 0);
                }
                vllm_ascend::mega::Fence<AscendC::HardEvent::S_MTE3>();
                EplbCopyUb2Gm(vllm_ascend::mega::Global<int32_t>(tokens)[plan.masters], zero, spares);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            if (prefill != nullptr) {
                AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(0);
            }
        }
        if ASCEND_IS_AIC {
            primaryLayout = prefill == nullptr;
            if (prefill != nullptr) {
                AscendC::CrossCoreWaitFlag<0x2>(0);
                auto counter = reinterpret_cast<__gm__ int32_t*>(workspace + (1 << 18));
                gm_dcci(counter);
                primaryLayout = *counter == 0;
            }
        }
    }
#endif
#ifdef VLLM_ASCEND_EPLB_PERMUTE_HOOK
    if ASCEND_IS_AIV {
        op.eplbCounts = plan.shardCounts;
    }
#endif
#ifdef VLLM_ASCEND_EPLB_DISPATCH_HOOK
    if ASCEND_IS_AIV {
        // Packed routing can also lend idle transfer lanes to a resident
        // replica. Keep the compact, primary-only path on the original schedule.
        if (plan.slices != 0 && (plan.fanout != 0 || plan.receive || (Packed && !primaryLayout))) {
            op.placement = &plan;
        }
    }
#endif
    constexpr uint32_t stride = vllm_ascend::mega::kDescriptorBytes;
    // Only the routed lists participate in placement. MegaMoE schedules
    // shared experts locally and combines their result using its own epilogue.
    GM_ADDR bias1 = Packed ? descriptors + 4 * stride : nullptr;
    GM_ADDR bias2 = Packed ? descriptors + 5 * stride : nullptr;
    GM_ADDR shared = descriptors + (Packed ? 6 : 4) * stride;
    op.Init(context, x, primaryLayout ? ids : workspace, weights, descriptors, descriptors + stride,
            descriptors + 2 * stride,
            descriptors + 3 * stride, bias1, bias2, mask, nullptr, shared, shared + stride,
            shared + 2 * stride, shared + 3 * stride, nullptr, nullptr, nullptr, out, tokens,
            workspace + vllm_ascend::mega::kPhaseBytes, tiling);
#ifdef VLLM_ASCEND_EPLB_DISPATCH_HOOK
    if (primaryLayout) {
        op.UsePrimaryLayout(spares);
    }
    op.realtimeSpares = spares;
    op.balanceActivation = !Indexed && prefill != nullptr && !primaryLayout;
#endif
    op.Process();
}
#endif

extern "C" __global__ __aicore__ void realtime_eplb_mega_moe(
    GM_ADDR context, GM_ADDR x, GM_ADDR ids, GM_ADDR weights, GM_ADDR descriptors,
    GM_ADDR mask, GM_ADDR out, GM_ADDR tokens, GM_ADDR workspace, GM_ADDR tiling,
    GM_ADDR prefill, GM_ADDR tags, uint32_t minTokens, uint64_t epoch, uint64_t offset, uint32_t slices, uint32_t spares)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__CCE_AICORE__)
    RunRealtimeMegaMoe<false>(context, x, ids, weights, descriptors, mask, out, tokens, workspace,
                             tiling, prefill, tags, minTokens, epoch, offset, slices, spares);
#endif
}

extern "C" __global__ __aicore__ void realtime_eplb_mega_moe_indexed(
    GM_ADDR context, GM_ADDR x, GM_ADDR ids, GM_ADDR weights, GM_ADDR descriptors,
    GM_ADDR mask, GM_ADDR out, GM_ADDR tokens, GM_ADDR workspace, GM_ADDR tiling,
    GM_ADDR prefill, GM_ADDR tags, uint32_t minTokens, uint64_t epoch, uint64_t offset, uint32_t slices, uint32_t spares)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__CCE_AICORE__)
    RunRealtimeMegaMoe<true>(context, x, ids, weights, descriptors, mask, out, tokens, workspace,
                             tiling, prefill, tags, minTokens, epoch, offset, slices, spares);
#endif
}

extern "C" __global__ __aicore__ void realtime_eplb_mega_moe_w4a8(
    GM_ADDR context, GM_ADDR x, GM_ADDR ids, GM_ADDR weights, GM_ADDR descriptors,
    GM_ADDR mask, GM_ADDR out, GM_ADDR tokens, GM_ADDR workspace, GM_ADDR tiling,
    GM_ADDR prefill, GM_ADDR tags, uint32_t minTokens, uint64_t epoch, uint64_t offset, uint32_t slices, uint32_t spares)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__CCE_AICORE__)
    RunRealtimeMegaMoe<false, true>(context, x, ids, weights, descriptors, mask, out, tokens, workspace,
                             tiling, prefill, tags, minTokens, epoch, offset, slices, spares);
#endif
}

extern "C" __global__ __aicore__ void realtime_eplb_mega_moe_w4a8_shared_int8(
    GM_ADDR context, GM_ADDR x, GM_ADDR ids, GM_ADDR weights, GM_ADDR descriptors,
    GM_ADDR mask, GM_ADDR out, GM_ADDR tokens, GM_ADDR workspace, GM_ADDR tiling,
    GM_ADDR prefill, GM_ADDR tags, uint32_t minTokens, uint64_t epoch, uint64_t offset, uint32_t slices, uint32_t spares)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__CCE_AICORE__)
    RunRealtimeMegaMoe<false, true, true>(context, x, ids, weights, descriptors, mask, out, tokens, workspace,
                             tiling, prefill, tags, minTokens, epoch, offset, slices, spares);
#endif
}

extern "C" void launch_realtime_eplb_mega_moe(
    uint32_t blocks, void* stream, uint8_t* context, uint8_t* x, uint8_t* ids, uint8_t* weights,
    uint8_t* descriptors, uint8_t* mask, uint8_t* out, uint8_t* tokens, uint8_t* workspace, uint8_t* tiling,
    uint8_t* prefill, uint8_t* tags, uint32_t minTokens, uint64_t epoch, uint64_t offset, uint32_t slices, uint32_t spares,
    uint32_t variant)
{
    if (variant == 3) {
        realtime_eplb_mega_moe_w4a8_shared_int8<<<blocks, nullptr, stream>>>(
            context, x, ids, weights, descriptors, mask, out, tokens, workspace, tiling,
            prefill, tags, minTokens, epoch, offset, slices, spares);
        return;
    }
    if (variant == 2) {
        realtime_eplb_mega_moe_w4a8<<<blocks, nullptr, stream>>>(context, x, ids, weights, descriptors,
                                                                mask, out, tokens, workspace, tiling,
                                                                prefill, tags, minTokens, epoch, offset, slices, spares);
        return;
    }
    if (variant == 1) {
        realtime_eplb_mega_moe_indexed<<<blocks, nullptr, stream>>>(context, x, ids, weights, descriptors,
                                                                   mask, out, tokens, workspace, tiling,
                                                                   prefill, tags, minTokens, epoch, offset, slices, spares);
        return;
    }
    realtime_eplb_mega_moe<<<blocks, nullptr, stream>>>(context, x, ids, weights, descriptors,
                                                       mask, out, tokens, workspace, tiling,
                                                       prefill, tags, minTokens, epoch, offset, slices, spares);
}
