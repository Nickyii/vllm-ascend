/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Deterministic logical top-k to physical IDs on A3/CANN9.1.
 * The production per-route specialization counts replicated-expert prefixes
 * independently in vector operations and applies quotas in one launch.
 * It has no cross-core barrier, polling flags or shared-scratch dependency.
 * The original48-core count /1-core prefix /48-core apply path remains the
 * fallback for other layouts and shapes.
 */
#include "kernel_operator.h"
#include "types.h"
#include "eplb_copy.h"

namespace {

constexpr uint32_t kMaxExperts = 896;
constexpr uint32_t kMaxRanks = 64;
constexpr uint32_t kRouteTile = 4096;
constexpr uint32_t kPidTile = 256;
constexpr uint32_t kRerouteBlocks = 48;
constexpr uint32_t kFusedExperts = 256;
constexpr uint32_t kFusedRanks = 16;
constexpr uint32_t kFusedPhysicalPerRank = 17;
constexpr uint32_t kFusedMaxRoutes = 8192;

__aicore__ inline void RouteRange(uint32_t numRoutes, uint32_t& start, uint32_t& end)
{
    const uint32_t blockIdx = AscendC::GetBlockIdx();
    const uint32_t perCore = (numRoutes + kRerouteBlocks - 1) / kRerouteBlocks;
    start = blockIdx * perCore;
    end = start + perCore;
    if (end > numRoutes) {
        end = numRoutes;
    }
}

class RerouteCount {
public:
    __aicore__ inline RerouteCount(AscendC::TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(__gm__ void* logicalTopk, __gm__ void* active, __gm__ void* scratch, uint32_t numRoutes,
                                uint32_t numExperts, uint32_t activeLen)
    {
        numRoutes_ = numRoutes;
        numExperts_ = numExperts;
        activeLen_ = activeLen;
        tokenMask_ = activeLen_ > 0 && activeLen_ < numRoutes_ && (numRoutes_ % activeLen_) == 0;
        topkK_ = tokenMask_ ? numRoutes_ / activeLen_ : 1;
        logicalGm_.SetGlobalBuffer((__gm__ int32_t*)logicalTopk, numRoutes);
        activeGm_.SetGlobalBuffer((__gm__ uint8_t*)active, activeLen == 0 ? 1 : activeLen);
        scratchGm_.SetGlobalBuffer((__gm__ int32_t*)scratch, kRerouteBlocks * numExperts);
        pipe_->InitBuffer(countBuf_, kMaxExperts * sizeof(int32_t));
        pipe_->InitBuffer(routeBuf_, kRouteTile * sizeof(int32_t));
        pipe_->InitBuffer(actBuf_, kRouteTile * sizeof(uint8_t));
    }

    __aicore__ inline void Process()
    {
        uint32_t start = 0;
        uint32_t end = 0;
        RouteRange(numRoutes_, start, end);
        auto counts = countBuf_.Get<int32_t>();
        if (start >= end) {
            // Prefix reads every core's scratch row. Publish zeros with a
            // vector→MTE3 copy. Do not WaitFlag a scalar pipe this core never uses.
            AscendC::Duplicate(counts, 0, kMaxExperts);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            EplbCopyUb2Gm(scratchGm_[AscendC::GetBlockIdx() * numExperts_], counts, numExperts_);
            return;
        }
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
                EplbCopyGm2Ub(routes, logicalGm_[offset], tile);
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
                        on = tok >= actOrigin && tok < actOrigin + actCount && acts.GetValue(tok - actOrigin) != 0;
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
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        EplbCopyUb2Gm(scratchGm_[AscendC::GetBlockIdx() * numExperts_], counts, numExperts_);
    }

private:
    AscendC::TPipe* pipe_;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> countBuf_, routeBuf_, actBuf_;
    AscendC::GlobalTensor<int32_t> logicalGm_, scratchGm_;
    AscendC::GlobalTensor<uint8_t> activeGm_;
    uint32_t numRoutes_ = 0;
    uint32_t numExperts_ = 0;
    uint32_t activeLen_ = 0;
    uint32_t topkK_ = 1;
    bool tokenMask_ = false;
};

class ReroutePrefix {
public:
    __aicore__ inline ReroutePrefix(AscendC::TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(__gm__ void* scratch, uint32_t numExperts)
    {
        numExperts_ = numExperts;
        scratchGm_.SetGlobalBuffer((__gm__ int32_t*)scratch, kRerouteBlocks * numExperts);
        pipe_->InitBuffer(accBuf_, kMaxExperts * sizeof(int32_t));
        pipe_->InitBuffer(tmpBuf_, kMaxExperts * sizeof(int32_t));
    }

    __aicore__ inline void Process()
    {
        if (AscendC::GetBlockIdx() != 0) {
            return;
        }
        auto acc = accBuf_.Get<int32_t>();
        auto tmp = tmpBuf_.Get<int32_t>();
        AscendC::Duplicate(acc, 0, numExperts_);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        for (uint32_t c = 0; c < kRerouteBlocks; ++c) {
            EplbCopyGm2Ub(tmp, scratchGm_[c * numExperts_], numExperts_);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            EplbCopyUb2Gm(scratchGm_[c * numExperts_], acc, numExperts_);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::Add(acc, acc, tmp, numExperts_);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        }
    }

private:
    AscendC::TPipe* pipe_;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> accBuf_, tmpBuf_;
    AscendC::GlobalTensor<int32_t> scratchGm_;
    uint32_t numExperts_ = 0;
};


// In the two-launch test alternative, apply reads immutable raw counts
// and accumulates only its own exclusive prefix in UB.
template <uint32_t implementation>
__aicore__ inline void PrepareRerouteCounters(
    AscendC::LocalTensor<int32_t> counters, AscendC::LocalTensor<int32_t> tmp,
    AscendC::LocalTensor<int32_t> routes, AscendC::LocalTensor<uint8_t> acts,
    AscendC::GlobalTensor<int32_t> logicalGm, AscendC::GlobalTensor<uint8_t> activeGm,
    AscendC::GlobalTensor<int32_t> scratchGm, uint32_t numRoutes, uint32_t numExperts,
    uint32_t activeLen)
{
    uint32_t start = 0, end = 0;
    RouteRange(numRoutes, start, end);
    if (start >= end) {
        return;
    }
    if constexpr (implementation == 0) {
        EplbCopyGm2Ub(counters, scratchGm[AscendC::GetBlockIdx() * numExperts], numExperts);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    } else {
        AscendC::Duplicate(counters, 0, numExperts);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        constexpr uint32_t kPrefixBatchRows = 8;
        const uint32_t columnStride = ((numExperts + 7) / 8) * 8;
        for (uint32_t c = 0; c < AscendC::GetBlockIdx(); c += kPrefixBatchRows) {
            const uint32_t remaining = AscendC::GetBlockIdx() - c;
            const uint32_t rows = remaining < kPrefixBatchRows ? remaining : kPrefixBatchRows;
            // Each nonaligned row is separately padded to a32-byte UB stride.
            AscendC::DataCopyExtParams params{static_cast<uint16_t>(rows),
                static_cast<uint32_t>(numExperts * sizeof(int32_t)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<int32_t> padding{false, 0, 0, 0};
            AscendC::DataCopyPad(tmp, scratchGm[c * numExperts], params, padding);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            for (uint32_t row = 0; row < rows; ++row) {
                AscendC::Add(counters, counters, tmp[row * columnStride], numExperts);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    }
}

class RerouteApply {
public:
    __aicore__ inline RerouteApply(AscendC::TPipe* pipe) : pipe_(pipe) {}

    template <uint32_t implementation = 0>
    __aicore__ inline void Init(__gm__ void* logicalTopk, __gm__ void* active, __gm__ void* nInst,
                                __gm__ void* physicalIds, __gm__ void* localAlloc, __gm__ void* physicalTopk,
                                __gm__ void* scratch, uint32_t numRoutes, uint32_t numExperts, uint32_t instStride,
                                uint32_t activeLen, uint32_t physicalPerRank)
    {
        numRoutes_ = numRoutes;
        numExperts_ = numExperts;
        columnStride_ = implementation == 0 ? kMaxExperts : ((numExperts + 7) / 8) * 8;
        instStride_ = instStride;
        activeLen_ = activeLen;
        physicalPerRank_ = physicalPerRank;
        masters_ = instStride_ == 0 ? 0 : numExperts_ / instStride_;
        tokenMask_ = activeLen_ > 0 && activeLen_ < numRoutes_ && (numRoutes_ % activeLen_) == 0;
        topkK_ = tokenMask_ ? numRoutes_ / activeLen_ : 1;
        // Scalar integer division on every route is what blew apply from ~30 µs
        // to ~140 µs. top-k and masters-per-rank are powers of two on this EP.
        topkPow2_ = topkK_ > 0 && (topkK_ & (topkK_ - 1)) == 0;
        topkShift_ = 0;
        if (topkPow2_) {
            uint32_t value = topkK_;
            while (value > 1) {
                value >>= 1;
                ++topkShift_;
            }
        }
        mastersPow2_ = masters_ > 0 && (masters_ & (masters_ - 1)) == 0;
        mastersShift_ = 0;
        mastersMask_ = 0;
        if (mastersPow2_) {
            uint32_t value = masters_;
            while (value > 1) {
                value >>= 1;
                ++mastersShift_;
            }
            mastersMask_ = static_cast<int32_t>(masters_ - 1);
        }
        nInstGm_.SetGlobalBuffer((__gm__ int32_t*)nInst, numExperts);
        logicalGm_.SetGlobalBuffer((__gm__ int32_t*)logicalTopk, numRoutes);
        activeGm_.SetGlobalBuffer((__gm__ uint8_t*)active, activeLen == 0 ? 1 : activeLen);
        pidGm_.SetGlobalBuffer((__gm__ int32_t*)physicalIds, numExperts * instStride);
        allocGm_.SetGlobalBuffer((__gm__ int32_t*)localAlloc, numExperts * instStride);
        physicalGm_.SetGlobalBuffer((__gm__ int32_t*)physicalTopk, numRoutes);
        scratchGm_.SetGlobalBuffer((__gm__ int32_t*)scratch, kRerouteBlocks * numExperts);
        pipe_->InitBuffer(counterBuf_, columnStride_ * sizeof(int32_t));
        pipe_->InitBuffer(nInstColBuf_, columnStride_ * sizeof(int32_t));
        pipe_->InitBuffer(pidColsBuf_, instStride_ * columnStride_ * sizeof(int32_t));
        pipe_->InitBuffer(allocColsBuf_, instStride_ * columnStride_ * sizeof(int32_t));
        pipe_->InitBuffer(routeBuf_, kRouteTile * sizeof(int32_t));
        pipe_->InitBuffer(actBuf_, kRouteTile * sizeof(uint8_t));
        pipe_->InitBuffer(outBuf_, kRouteTile * sizeof(int32_t));
        const uint32_t rowSize = implementation == 0 ? kPidTile * kMaxRanks :
            ((numExperts_ < kPidTile ? numExperts_ : kPidTile) * instStride_ > columnStride_ ?
             (numExperts_ < kPidTile ? numExperts_ : kPidTile) * instStride_ : columnStride_);
        const uint32_t prefixSize = implementation == 0 ? 0 : 8 * columnStride_;
        pipe_->InitBuffer(rowTmpBuf_, (rowSize > prefixSize ? rowSize : prefixSize) * sizeof(int32_t));
    }

    template <uint32_t implementation = 0>
    __aicore__ inline void Process()
    {
        uint32_t start = 0;
        uint32_t end = 0;
        RouteRange(numRoutes_, start, end);
        auto counters = counterBuf_.Get<int32_t>();
        PrepareRerouteCounters<implementation>(counters, rowTmpBuf_.Get<int32_t>(),
            routeBuf_.Get<int32_t>(), actBuf_.Get<uint8_t>(), logicalGm_, activeGm_,
            scratchGm_, numRoutes_, numExperts_, activeLen_);
        if (start >= end) {
            return;
        }
        auto pidCols = pidColsBuf_.Get<int32_t>();
        auto allocCols = allocColsBuf_.Get<int32_t>();
        auto nInstCol = nInstColBuf_.Get<int32_t>();
        EplbCopyGm2Ub(nInstCol, nInstGm_, numExperts_);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        LoadNCols(pidGm_, pidCols);
        LoadNCols(allocGm_, allocCols);
        if (start >= end) {
            return;
        }
        auto routes = routeBuf_.Get<int32_t>();
        auto acts = actBuf_.Get<uint8_t>();
        auto out = outBuf_.Get<int32_t>();
        for (uint32_t offset = start; offset < end; offset += kRouteTile) {
            uint32_t tile = end - offset;
            if (tile > kRouteTile) {
                tile = kRouteTile;
            }
            EplbCopyGm2Ub(routes, logicalGm_[offset], tile);
            uint32_t actOrigin = offset;
            uint32_t actCount = tile;
            if (tokenMask_) {
                if (topkPow2_) {
                    actOrigin = offset >> topkShift_;
                    uint32_t actEnd = (offset + tile + topkK_ - 1) >> topkShift_;
                    if (actEnd > activeLen_) {
                        actEnd = activeLen_;
                    }
                    actCount = actEnd > actOrigin ? actEnd - actOrigin : 0;
                } else {
                    actOrigin = offset / topkK_;
                    uint32_t actEnd = (offset + tile + topkK_ - 1) / topkK_;
                    if (actEnd > activeLen_) {
                        actEnd = activeLen_;
                    }
                    actCount = actEnd > actOrigin ? actEnd - actOrigin : 0;
                }
            }
            if (actCount > 0) {
                EplbCopyU8Gm2Ub(acts, activeGm_[actOrigin], actCount);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            if (tokenMask_ && actCount > 0) {
                if (topkPow2_) {
                    for (int32_t ri = static_cast<int32_t>(tile) - 1; ri >= 0; --ri) {
                        const uint32_t tok = (offset + static_cast<uint32_t>(ri)) >> topkShift_;
                        const uint32_t src = tok - actOrigin;
                        const uint8_t bit =
                            (tok >= actOrigin && src < actCount) ? acts.GetValue(src) : static_cast<uint8_t>(0);
                        acts.SetValue(static_cast<uint32_t>(ri), bit);
                    }
                } else {
                    for (int32_t ri = static_cast<int32_t>(tile) - 1; ri >= 0; --ri) {
                        const uint32_t tok = (offset + static_cast<uint32_t>(ri)) / topkK_;
                        const uint32_t src = tok - actOrigin;
                        const uint8_t bit =
                            (tok >= actOrigin && src < actCount) ? acts.GetValue(src) : static_cast<uint8_t>(0);
                        acts.SetValue(static_cast<uint32_t>(ri), bit);
                    }
                }
            }
            const int32_t expertLimit = static_cast<int32_t>(numExperts_);
            for (uint32_t i = 0; i < tile; ++i) {
                const int32_t expert = routes.GetValue(i);
                if (actCount == 0 || acts.GetValue(i) == 0 || expert < 0 || expert >= expertLimit) {
                    out.SetValue(i, expert);
                    continue;
                }
                const int32_t idx = counters.GetValue(expert);
                counters.SetValue(expert, idx + 1);
                const int32_t n = nInstCol.GetValue(expert);
                int32_t cum = 0;
                int32_t pid = pidCols.GetValue((n - 1) * columnStride_ + expert);
                for (int32_t j = 0; j < n; ++j) {
                    cum += allocCols.GetValue(j * columnStride_ + expert);
                    if (idx < cum) {
                        pid = pidCols.GetValue(j * columnStride_ + expert);
                        break;
                    }
                }
                out.SetValue(i, pid);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            EplbCopyUb2Gm(physicalGm_[offset], out, tile);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }

private:
    __aicore__ inline void LoadNCols(AscendC::GlobalTensor<int32_t>& gm, AscendC::LocalTensor<int32_t> cols)
    {
        auto rowTmp = rowTmpBuf_.Get<int32_t>();
        const uint32_t stride = instStride_;
        for (uint32_t e0 = 0; e0 < numExperts_; e0 += kPidTile) {
            uint32_t tile = numExperts_ - e0;
            if (tile > kPidTile) {
                tile = kPidTile;
            }
            EplbCopyGm2Ub(rowTmp, gm[e0 * stride], tile * stride);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            for (uint32_t ei = 0; ei < tile; ++ei) {
                const uint32_t src = ei * stride;
                for (uint32_t j = 0; j < stride; ++j) {
                    cols.SetValue(j * columnStride_ + e0 + ei, rowTmp.GetValue(src + j));
                }
            }
        }
    }

    AscendC::TPipe* pipe_;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> counterBuf_, nInstColBuf_, pidColsBuf_, allocColsBuf_;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> routeBuf_, actBuf_, outBuf_, rowTmpBuf_;
    AscendC::GlobalTensor<int32_t> logicalGm_, pidGm_, allocGm_, physicalGm_, scratchGm_, nInstGm_;
    AscendC::GlobalTensor<uint8_t> activeGm_;
    uint32_t numRoutes_ = 0;
    uint32_t numExperts_ = 0;
    uint32_t columnStride_ = kMaxExperts;
    uint32_t instStride_ = 0;
    uint32_t activeLen_ = 0;
    uint32_t physicalPerRank_ = 0;
    uint32_t masters_ = 0;
    uint32_t topkK_ = 1;
    uint32_t topkShift_ = 0;
    uint32_t mastersShift_ = 0;
    int32_t mastersMask_ = 0;
    bool tokenMask_ = false;
    bool topkPow2_ = false;
    bool mastersPow2_ = false;
};

// Per-route mask path. Kept as its own kernel so the assignment loop is
// compiled the same way as the version that ran in ~30 µs. Token-mask
// division stays in the other kernel.
class RerouteApplyFast {
public:
    __aicore__ inline RerouteApplyFast(AscendC::TPipe* pipe) : pipe_(pipe) {}

    template <uint32_t implementation = 0>
    __aicore__ inline void Init(__gm__ void* logicalTopk, __gm__ void* active, __gm__ void* nInst,
                                __gm__ void* physicalIds, __gm__ void* localAlloc, __gm__ void* physicalTopk,
                                __gm__ void* scratch, uint32_t numRoutes, uint32_t numExperts, uint32_t instStride,
                                uint32_t physicalPerRank)
    {
        numRoutes_ = numRoutes;
        numExperts_ = numExperts;
        columnStride_ = implementation == 0 ? kMaxExperts :
            (implementation == 3 ? ((numExperts + 63) / 64) * 64 : ((numExperts + 7) / 8) * 8);
        instStride_ = instStride;
        physicalPerRank_ = physicalPerRank;
        masters_ = instStride_ == 0 ? 0 : numExperts_ / instStride_;
        nInstGm_.SetGlobalBuffer((__gm__ int32_t*)nInst, numExperts);
        logicalGm_.SetGlobalBuffer((__gm__ int32_t*)logicalTopk, numRoutes);
        activeGm_.SetGlobalBuffer((__gm__ uint8_t*)active, numRoutes);
        pidGm_.SetGlobalBuffer((__gm__ int32_t*)physicalIds, numExperts * instStride);
        allocGm_.SetGlobalBuffer((__gm__ int32_t*)localAlloc, numExperts * instStride);
        physicalGm_.SetGlobalBuffer((__gm__ int32_t*)physicalTopk, numRoutes);
        scratchGm_.SetGlobalBuffer((__gm__ int32_t*)scratch, kRerouteBlocks * numExperts);
        pipe_->InitBuffer(counterBuf_, columnStride_ * sizeof(int32_t));
        pipe_->InitBuffer(nInstColBuf_, columnStride_ * sizeof(int32_t));
        pipe_->InitBuffer(pidColsBuf_, instStride_ * columnStride_ * sizeof(int32_t));
        pipe_->InitBuffer(allocColsBuf_, instStride_ * columnStride_ * sizeof(int32_t));
        pipe_->InitBuffer(routeBuf_, kRouteTile * sizeof(int32_t));
        pipe_->InitBuffer(actBuf_, kRouteTile * sizeof(uint8_t));
        pipe_->InitBuffer(outBuf_, kRouteTile * sizeof(int32_t));
        const uint32_t rowSize = implementation == 0 ? kPidTile * kMaxRanks :
            ((numExperts_ < kPidTile ? numExperts_ : kPidTile) * instStride_ > columnStride_ ?
             (numExperts_ < kPidTile ? numExperts_ : kPidTile) * instStride_ : columnStride_);
        const uint32_t prefixSize = implementation == 0 ? 0 : 8 * columnStride_;
        uint32_t tmpBytes = (rowSize > prefixSize ? rowSize : prefixSize) * sizeof(int32_t);
        if constexpr (implementation == 3) {
            constexpr uint32_t kVectorPrefixBytes = kRouteTile * sizeof(half) + 2 * kRouteTile / 8;
            if (tmpBytes < kVectorPrefixBytes) {
                tmpBytes = kVectorPrefixBytes;
            }
            pipe_->InitBuffer(hotBuf_, columnStride_ * sizeof(int32_t));
        }
        pipe_->InitBuffer(rowTmpBuf_, tmpBytes);
    }

    template <uint32_t implementation = 0>
    __aicore__ inline void Process()
    {
        uint32_t start = 0;
        uint32_t end = 0;
        RouteRange(numRoutes_, start, end);
        auto counters = counterBuf_.Get<int32_t>();
        if constexpr (implementation == 3) {
            AscendC::Duplicate(counters, 0, numExperts_);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        } else {
            PrepareRerouteCounters<implementation>(counters, rowTmpBuf_.Get<int32_t>(),
                routeBuf_.Get<int32_t>(), actBuf_.Get<uint8_t>(), logicalGm_, activeGm_,
                scratchGm_, numRoutes_, numExperts_, numRoutes_);
        }
        if (start >= end) {
            return;
        }
        auto pidCols = pidColsBuf_.Get<int32_t>();
        auto allocCols = allocColsBuf_.Get<int32_t>();
        auto nInstCol = nInstColBuf_.Get<int32_t>();
        EplbCopyGm2Ub(nInstCol, nInstGm_, numExperts_);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        // The table is [E, num_ranks], but each expert only walks n_inst columns
        // (up to16 for R=1/EP16). Transposing all ranks in scalar UB traffic was the
        // ~100 µs. Copy just the columns this step actually indexes.
        uint32_t maxCols = 1;
        uint32_t hotCount = 0;
        for (uint32_t e = 0; e < numExperts_; ++e) {
            const uint32_t n = static_cast<uint32_t>(nInstCol.GetValue(e));
            if constexpr (implementation == 3) {
                if (n > 1) {
                    hotBuf_.Get<int32_t>().SetValue(hotCount++, static_cast<int32_t>(e));
                }
            }
            if (n > maxCols) {
                maxCols = n;
            }
        }
        if (maxCols > instStride_) {
            maxCols = instStride_;
        }
        LoadNCols(pidGm_, pidCols, maxCols);
        LoadNCols(allocGm_, allocCols, maxCols);
        if constexpr (implementation == 3) {
            CountReplicatedPrefix(counters, hotCount, start);
        }
        auto masterSlot = rowTmpBuf_.Get<int32_t>();
        if (physicalPerRank_ > 0 && masters_ > 0) {
            const int32_t ppr = static_cast<int32_t>(physicalPerRank_);
            const int32_t m = static_cast<int32_t>(masters_);
            for (uint32_t e = 0; e < numExperts_; ++e) {
                const int32_t ee = static_cast<int32_t>(e);
                masterSlot.SetValue(e, (ee / m) * ppr + (ee % m));
            }
        }
        auto routes = routeBuf_.Get<int32_t>();
        auto acts = actBuf_.Get<uint8_t>();
        auto out = outBuf_.Get<int32_t>();
        const int32_t expertLimit = static_cast<int32_t>(numExperts_);
        for (uint32_t offset = start; offset < end; offset += kRouteTile) {
            uint32_t tile = end - offset;
            if (tile > kRouteTile) {
                tile = kRouteTile;
            }
            EplbCopyGm2Ub(routes, logicalGm_[offset], tile);
            EplbCopyU8Gm2Ub(acts, activeGm_[offset], tile);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            for (uint32_t i = 0; i < tile; ++i) {
                const int32_t expert = routes.GetValue(i);
                if (acts.GetValue(i) == 0 || expert < 0 || expert >= expertLimit) {
                    if (acts.GetValue(i) == 0 && physicalPerRank_ > 0 && masters_ > 0 && expert >= 0 &&
                        expert < expertLimit) {
                        out.SetValue(i, masterSlot.GetValue(expert));
                    } else {
                        out.SetValue(i, expert);
                    }
                    continue;
                }
                const int32_t idx = counters.GetValue(expert);
                counters.SetValue(expert, idx + 1);
                const int32_t n = nInstCol.GetValue(expert);
                int32_t cum = 0;
                int32_t pid = pidCols.GetValue((n - 1) * columnStride_ + expert);
                for (int32_t j = 0; j < n; ++j) {
                    cum += allocCols.GetValue(j * columnStride_ + expert);
                    if (idx < cum) {
                        pid = pidCols.GetValue(j * columnStride_ + expert);
                        break;
                    }
                }
                out.SetValue(i, pid);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            EplbCopyUb2Gm(physicalGm_[offset], out, tile);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }

private:
    // Stable per-expert prefix is only needed when n_inst>1. Count those
    // experts with exact vector equality/population count, avoiding scalar
    // traversal of every prefix route. No other core's result is consumed.
    __aicore__ inline void CountReplicatedPrefix(AscendC::LocalTensor<int32_t> counters,
                                                uint32_t hotCount, uint32_t end)
    {
        // Plan transposition consumed rowTmp on the scalar pipe. Complete
        // those reads before vector casts reuse that region.
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        auto hot = hotBuf_.Get<int32_t>();
        auto routes = routeBuf_.Get<int32_t>();
        auto acts = actBuf_.Get<uint8_t>();
        auto values = outBuf_.Get<float>();
        auto activeHalf = rowTmpBuf_.Get<half>();
        auto activeBits = rowTmpBuf_.Get<uint8_t>()[kRouteTile * sizeof(half)];
        auto expertBits = rowTmpBuf_.Get<uint8_t>()[kRouteTile * sizeof(half) + kRouteTile / 8];
        for (uint32_t offset = 0; hotCount > 0 && offset < end; offset += kRouteTile) {
            const uint32_t tile = end - offset < kRouteTile ? end - offset : kRouteTile;
            EplbCopyGm2Ub(routes, logicalGm_[offset], tile);
            EplbCopyU8Gm2Ub(acts, activeGm_[offset], tile);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            // All valid expert IDs<=895 are exactly representable as float.
            // Out-of-range int32 IDs cannot round to any valid expert ID.
            AscendC::Cast(values, routes, AscendC::RoundMode::CAST_NONE, tile);
            AscendC::Cast(activeHalf, acts, AscendC::RoundMode::CAST_NONE, tile);
            AscendC::PipeBarrier<PIPE_V>();
            // CANN9.1 CompareScalarCompute uses floor(count*sizeof(T)/256)
            // repeats. Round up to whole repeats; GatherMask below still uses
            // the exact tile, so uninitialized padding cannot affect counts.
            AscendC::CompareScalar(activeBits, activeHalf, static_cast<half>(0), AscendC::CMPMODE::NE, ((tile + 127) / 128) * 128);
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t j = 0; j < hotCount; ++j) {
                const int32_t e = hot.GetValue(j);
                AscendC::CompareScalar(expertBits, values, static_cast<float>(e), AscendC::CMPMODE::EQ, ((tile + 63) / 64) * 64);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::And(expertBits.ReinterpretCast<uint16_t>(), expertBits.ReinterpretCast<uint16_t>(),
                            activeBits.ReinterpretCast<uint16_t>(), (tile + 15) / 16);
                AscendC::PipeBarrier<PIPE_V>();
                uint64_t kept = 0;
                // One Counter-mode repeat spans tile elements. The custom
                // pattern is consumed continuously within that repeat.
                AscendC::GatherMask(routes.ReinterpretCast<float>(), values,
                    expertBits.ReinterpretCast<uint32_t>(), true, tile, {1, 1, 8, 0}, kept);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                // GatherMask's output reference is read by its implementation
                // before this explicit V->S edge. Read the device count SPR
                // here, after the instruction has completed, not that value.
                kept = static_cast<uint64_t>(AscendC::GetGatherMaskRemainCount());
                counters.SetValue(e, counters.GetValue(e) + static_cast<int32_t>(kept));
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        }
        // The temporary float/mask regions are dead; subsequent scalar master
        // construction and route processing may reuse their UB storage.
    }

    __aicore__ inline void LoadNCols(AscendC::GlobalTensor<int32_t>& gm, AscendC::LocalTensor<int32_t> cols,
                                     uint32_t maxCols)
    {
        auto rowTmp = rowTmpBuf_.Get<int32_t>();
        const uint32_t stride = instStride_;
        for (uint32_t e0 = 0; e0 < numExperts_; e0 += kPidTile) {
            uint32_t tile = numExperts_ - e0;
            if (tile > kPidTile) {
                tile = kPidTile;
            }
            EplbCopyGm2Ub(rowTmp, gm[e0 * stride], tile * stride);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            for (uint32_t ei = 0; ei < tile; ++ei) {
                const uint32_t src = ei * stride;
                for (uint32_t j = 0; j < maxCols; ++j) {
                    cols.SetValue(j * columnStride_ + e0 + ei, rowTmp.GetValue(src + j));
                }
            }
        }
    }

    AscendC::TPipe* pipe_;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> counterBuf_, nInstColBuf_, pidColsBuf_, allocColsBuf_, hotBuf_;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> routeBuf_, actBuf_, outBuf_, rowTmpBuf_;
    AscendC::GlobalTensor<int32_t> logicalGm_, pidGm_, allocGm_, physicalGm_, scratchGm_, nInstGm_;
    AscendC::GlobalTensor<uint8_t> activeGm_;
    uint32_t numRoutes_ = 0;
    uint32_t numExperts_ = 0;
    uint32_t columnStride_ = kMaxExperts;
    uint32_t instStride_ = 0;
    uint32_t physicalPerRank_ = 0;
    uint32_t masters_ = 0;
};

}  // namespace

extern "C" __global__ __aicore__ void realtime_eplb_reroute_count(__gm__ void* logicalTopk, __gm__ void* active,
                                                                 __gm__ void* scratch, uint32_t numRoutes,
                                                                 uint32_t numExperts, uint32_t activeLen)
{
    AscendC::TPipe pipe;
    RerouteCount op(&pipe);
    op.Init(logicalTopk, active, scratch, numRoutes, numExperts, activeLen);
    op.Process();
}

extern "C" __global__ __aicore__ void realtime_eplb_reroute_prefix(__gm__ void* scratch, uint32_t numExperts)
{
    AscendC::TPipe pipe;
    ReroutePrefix op(&pipe);
    op.Init(scratch, numExperts);
    op.Process();
}

extern "C" __global__ __aicore__ void realtime_eplb_reroute_fast(__gm__ void* logicalTopk, __gm__ void* active,
                                                                __gm__ void* nInst, __gm__ void* physicalIds,
                                                                __gm__ void* localAlloc, __gm__ void* physicalTopk,
                                                                __gm__ void* scratch, uint32_t numRoutes,
                                                                uint32_t numExperts, uint32_t instStride,
                                                                uint32_t physicalPerRank)
{
    (void)nInst;
    AscendC::TPipe pipe;
    RerouteApplyFast op(&pipe);
    op.Init(logicalTopk, active, nInst, physicalIds, localAlloc, physicalTopk, scratch, numRoutes, numExperts,
            instStride, physicalPerRank);
    op.Process();
}

extern "C" __global__ __aicore__ void realtime_eplb_reroute(__gm__ void* logicalTopk, __gm__ void* active,
                                                           __gm__ void* nInst, __gm__ void* physicalIds,
                                                           __gm__ void* localAlloc, __gm__ void* physicalTopk,
                                                           __gm__ void* scratch, uint32_t numRoutes,
                                                           uint32_t numExperts, uint32_t instStride, uint32_t activeLen,
                                                           uint32_t physicalPerRank)
{
    (void)nInst;
    (void)physicalPerRank;
    AscendC::TPipe pipe;
    RerouteApply op(&pipe);
    op.Init(logicalTopk, active, nInst, physicalIds, localAlloc, physicalTopk, scratch, numRoutes, numExperts,
            instStride, activeLen, physicalPerRank);
    op.Process();
}


// Read-only distributed prefix, with the preceding count launch providing
// global completion. Generic and fast apply semantics match the baseline.
extern "C" __global__ __aicore__ void realtime_eplb_reroute_prefix_apply(
    __gm__ void* logicalTopk, __gm__ void* active, __gm__ void* nInst,
    __gm__ void* physicalIds, __gm__ void* localAlloc, __gm__ void* physicalTopk,
    __gm__ void* scratch, uint32_t numRoutes, uint32_t numExperts,
    uint32_t instStride, uint32_t activeLen, uint32_t physicalPerRank)
{
    AscendC::TPipe pipe;
    if (activeLen == 0 || activeLen == numRoutes) {
        RerouteApplyFast op(&pipe);
        op.Init<1>(logicalTopk, active, nInst, physicalIds, localAlloc, physicalTopk,
                   scratch, numRoutes, numExperts, instStride, physicalPerRank);
        op.Process<1>();
    } else {
        RerouteApply op(&pipe);
        op.Init<1>(logicalTopk, active, nInst, physicalIds, localAlloc, physicalTopk,
                   scratch, numRoutes, numExperts, instStride, activeLen, physicalPerRank);
        op.Process<1>();
    }
}

extern "C" __global__ __aicore__ void realtime_eplb_reroute_vector_prefix(
    __gm__ void* logicalTopk, __gm__ void* active, __gm__ void* nInst,
    __gm__ void* physicalIds, __gm__ void* localAlloc, __gm__ void* physicalTopk,
    __gm__ void* scratch, uint32_t numRoutes, uint32_t numExperts,
    uint32_t instStride, uint32_t physicalPerRank)
{
    AscendC::TPipe pipe;
    RerouteApplyFast op(&pipe);
    op.Init<3>(logicalTopk, active, nInst, physicalIds, localAlloc, physicalTopk,
               scratch, numRoutes, numExperts, instStride, physicalPerRank);
    op.Process<3>();
}

namespace vllm_ascend {
extern void realtime_eplb_reroute_baseline_impl(void* stream, void* logicalTopk, void* active, void* nInst, void* physicalIds,
                                       void* localAlloc, void* physicalTopk, void* scratch, uint32_t numRoutes,
                                       uint32_t numExperts, uint32_t instStride, uint32_t activeLen,
                                       uint32_t physicalPerRank)
{
    realtime_eplb_reroute_count<<<48, nullptr, stream>>>(logicalTopk, active, scratch, numRoutes, numExperts,
                                                         activeLen);
    realtime_eplb_reroute_prefix<<<1, nullptr, stream>>>(scratch, numExperts);
    if (activeLen == 0 || activeLen == numRoutes) {
        realtime_eplb_reroute_fast<<<48, nullptr, stream>>>(logicalTopk, active, nInst, physicalIds, localAlloc,
                                                            physicalTopk, scratch, numRoutes, numExperts, instStride,
                                                            physicalPerRank);
    } else {
        realtime_eplb_reroute<<<48, nullptr, stream>>>(logicalTopk, active, nInst, physicalIds, localAlloc,
                                                       physicalTopk, scratch, numRoutes, numExperts, instStride,
                                                       activeLen, physicalPerRank);
    }
}

extern void realtime_eplb_reroute_impl(void* stream, void* logicalTopk, void* active, void* nInst,
    void* physicalIds, void* localAlloc, void* physicalTopk, void* scratch,
    uint32_t numRoutes, uint32_t numExperts, uint32_t instStride, uint32_t activeLen,
    uint32_t physicalPerRank)
{
    // Production shape: TP16/EP16, E256, R1, at most1024 token rows/rank.
    // No data-dependent host read or synchronization is needed to choose it.
    if (numExperts == kFusedExperts && instStride == kFusedRanks &&
        physicalPerRank == kFusedPhysicalPerRank && activeLen == numRoutes &&
        numRoutes > 0 && numRoutes <= kFusedMaxRoutes) {
        realtime_eplb_reroute_vector_prefix<<<48, nullptr, stream>>>(logicalTopk,
            active, nInst, physicalIds, localAlloc, physicalTopk, scratch,
            numRoutes, numExperts, instStride, physicalPerRank);
        return;
    }
    realtime_eplb_reroute_baseline_impl(stream, logicalTopk, active, nInst, physicalIds,
        localAlloc, physicalTopk, scratch, numRoutes, numExperts, instStride, activeLen,
        physicalPerRank);
}
}  // namespace vllm_ascend
