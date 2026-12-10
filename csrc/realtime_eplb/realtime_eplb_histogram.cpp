/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License").
 *
 * 910 A3 / DAV_2201: 48 AIV. Split routes across the full vector die.
 */
#include "kernel_operator.h"
#include "types.h"
#include "eplb_copy.h"

namespace {

constexpr uint32_t kMaxExperts = 896;
constexpr uint32_t kRouteTile = 2048;
constexpr uint32_t kHistBlocks = 48;

class RealtimeEplbHistogram {
public:
    __aicore__ inline RealtimeEplbHistogram(AscendC::TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(__gm__ void* topkIds, __gm__ void* active, __gm__ void* localLoad,
                                uint32_t numRoutes, uint32_t numExperts, uint32_t activeLen)
    {
        numRoutes_ = numRoutes;
        numExperts_ = numExperts;
        activeLen_ = activeLen;
        // activeLen == numRoutes: one mask byte per route (old callers).
        // activeLen < numRoutes and it divides: one mask byte per token, K = routes/tokens.
        // The expert-id range check stays in this kernel, so the host does not
        // compare and AND a [tokens, topk] mask.
        tokenMask_ = activeLen_ > 0 && activeLen_ < numRoutes_ && (numRoutes_ % activeLen_) == 0;
        topkK_ = tokenMask_ ? numRoutes_ / activeLen_ : 1;
        topkGm_.SetGlobalBuffer((__gm__ int32_t*)topkIds, numRoutes);
        activeGm_.SetGlobalBuffer((__gm__ uint8_t*)active, activeLen == 0 ? 1 : activeLen);
        loadGm_.SetGlobalBuffer((__gm__ int32_t*)localLoad, numExperts);
        pipe_->InitBuffer(countBuf_, kMaxExperts * sizeof(int32_t));
        pipe_->InitBuffer(routeBuf_, kRouteTile * sizeof(int32_t));
        pipe_->InitBuffer(actBuf_, kRouteTile * sizeof(uint8_t));
    }

    __aicore__ inline void Process()
    {
        const uint32_t blockIdx = AscendC::GetBlockIdx();
        const uint32_t blockNum = AscendC::GetBlockNum();
        // Idle cores must leave the zeroed GM output untouched. A WaitFlag
        // on a pipe this core never uses does not complete, and the vector
        // watchdog then kills the rank.
        if (numRoutes_ == 0 || blockNum == 0) {
            return;
        }
        const uint32_t perCore = (numRoutes_ + blockNum - 1) / blockNum;
        const uint32_t start = blockIdx * perCore;
        if (start >= numRoutes_) {
            return;
        }
        uint32_t end = start + perCore;
        if (end > numRoutes_) {
            end = numRoutes_;
        }

        AscendC::LocalTensor<int32_t> counts = countBuf_.Get<int32_t>();
        AscendC::Duplicate(counts, 0, kMaxExperts);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        {
            auto routes = routeBuf_.Get<int32_t>();
            auto acts = actBuf_.Get<uint8_t>();
            for (uint32_t offset = start; offset < end; offset += kRouteTile) {
                uint32_t tile = end - offset;
                if (tile > kRouteTile) {
                    tile = kRouteTile;
                }
                EplbCopyGm2Ub(routes, topkGm_[offset], tile);
                uint32_t actOrigin = offset;
                uint32_t actCount = tile;
                if (tokenMask_) {
                    actOrigin = offset / topkK_;
                    uint32_t actEnd = (offset + tile + topkK_ - 1) / topkK_;
                    if (actEnd > activeLen_) {
                        actEnd = activeLen_;
                    }
                    actCount = actEnd > actOrigin ? actEnd - actOrigin : 0;
                }
                if (actCount > 0) {
                    EplbCopyU8Gm2Ub(acts, activeGm_[actOrigin], actCount);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                for (uint32_t i = 0; i < tile; ++i) {
                    const uint32_t route = offset + i;
                    bool on = false;
                    if (tokenMask_) {
                        const uint32_t tok = route / topkK_;
                        on = tok >= actOrigin && tok < actOrigin + actCount &&
                             acts.GetValue(tok - actOrigin) != 0;
                    } else if (actCount > 0) {
                        on = acts.GetValue(i) != 0;
                    }
                    if (!on) {
                        continue;
                    }
                    const int32_t expert = routes.GetValue(i);
                    if (expert < 0 || expert >= static_cast<int32_t>(numExperts_)) {
                        continue;
                    }
                    counts.SetValue(expert, counts.GetValue(expert) + 1);
                }
            }
        }
        FlushCounts(counts);
    }

private:
    __aicore__ inline void FlushCounts(const AscendC::LocalTensor<int32_t>& counts)
    {
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::SetAtomicAdd<int32_t>();
        EplbCopyUb2Gm(loadGm_, counts, numExperts_);
        AscendC::SetAtomicNone();
    }

    AscendC::TPipe* pipe_;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> countBuf_, routeBuf_, actBuf_;
    AscendC::GlobalTensor<int32_t> topkGm_;
    AscendC::GlobalTensor<uint8_t> activeGm_;
    AscendC::GlobalTensor<int32_t> loadGm_;
    uint32_t numRoutes_ = 0;
    uint32_t numExperts_ = 0;
    uint32_t activeLen_ = 0;
    uint32_t topkK_ = 1;
    bool tokenMask_ = false;
};

}  // namespace

extern "C" __global__ __aicore__ void realtime_eplb_histogram(__gm__ void* topkIds, __gm__ void* active,
                                                              __gm__ void* localLoad, uint32_t numRoutes,
                                                              uint32_t numExperts, uint32_t activeLen)
{
    AscendC::TPipe pipe;
    RealtimeEplbHistogram op(&pipe);
    op.Init(topkIds, active, localLoad, numRoutes, numExperts, activeLen);
    op.Process();
}

namespace vllm_ascend {
extern void realtime_eplb_histogram_impl(void* stream, void* topkIds, void* active, void* localLoad,
                                         uint32_t numRoutes, uint32_t numExperts, uint32_t activeLen)
{
    realtime_eplb_histogram<<<48, nullptr, stream>>>(topkIds, active, localLoad, numRoutes, numExperts, activeLen);
}
}  // namespace vllm_ascend
