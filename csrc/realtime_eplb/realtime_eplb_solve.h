/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Device-side UltraEP quota planner (R=1). Search floor matches
 * placement.cu: ceilf((float)total / G * fmaxf(bt, 1.0f)).
 * Single AI Core, sequential greedy (same commit order as GPU lane 0).
 *
 * 910 A3 / DAV_2201: UB 192KB. Keep the plan in UB (master columns + compact
 * replica lists), flush dense [E,R] tables with Duplicate+DataCopyPad, never
 * flood GM SetValue/GetValue on the production path.
 */
#pragma once

#include "kernel_operator.h"
#include "types.h"
#include "eplb_copy.h"

namespace {

constexpr uint32_t kMaxRanks = 64;
constexpr uint32_t kMaxExperts = 896;
constexpr uint32_t kMaxXfer = 64;
// DAV_2201 UB 192KB. Tile [R, 256] int32 = 64KB; 64*256*4 fits with the rest
// of the working set (~90KB) still under ~160KB.
constexpr uint32_t kColTile = 256;
// A3 DataCopyPad blockCount: stay well under the ~32-row cap seen on 3510.
constexpr uint32_t kRankBatch = 16;

// The fused A3 backend uses at most 512 logical experts, 16 ranks and
// 32768 routes per source. A logical expert maps to one offset, followed
// by (exclusive local end, physical id) pairs packed into 32-bit words.
constexpr uint32_t kFusedIdBits = 16;
constexpr int32_t kFusedIdMask = (1 << kFusedIdBits) - 1;
static_assert(512 + 2 * kMaxXfer <= kMaxExperts);
static_assert(512 * 16 <= kColTile * kMaxRanks);
// First sparse-allocation specialization: the complete production input tile
// remains in colTileBuf_ until DecomposeLocal. Other shapes retain the old path.
constexpr uint32_t kSparseAllocationRanks = 16;
constexpr uint32_t kCopyAlignElements = 32 / sizeof(int32_t);

// UltraEP placement.cu:
//   smem_bs_lo = (int)ceilf((float)total_rank_load / G * fmaxf(bt, 1.0f));
// This is only the binary-search floor, not a bit-exact Python math.ceil.
__aicore__ inline int32_t CeilUltraEpLower(int32_t total, int32_t numRanks, int32_t balanceMilli)
{
    if (total < 1 || numRanks < 1) {
        return 1;
    }
    int32_t milli = balanceMilli;
    if (milli < 1000) {
        milli = 1000;
    }
    float bt = static_cast<float>(milli) * 0.001f;
    float scaled = (static_cast<float>(total) / static_cast<float>(numRanks)) * bt;
    int32_t lower = static_cast<int32_t>(scaled);
    if (scaled > static_cast<float>(lower)) {
        lower += 1;
    }
    if (lower < 1) {
        lower = 1;
    }
    return lower;
}

class RealtimeEplbSolve {
public:
    __aicore__ inline RealtimeEplbSolve(AscendC::TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(__gm__ void* loads, __gm__ void* nTransfers, __gm__ void* xferExpert,
                                __gm__ void* xferSrc, __gm__ void* xferTgt, __gm__ void* xferQuota,
                                __gm__ void* nInst, __gm__ void* physicalIds, __gm__ void* quotas,
                                __gm__ void* localAlloc, __gm__ void* rankBefore, __gm__ void* rankAfter,
                                __gm__ void* threshold, uint32_t numRanks, uint32_t numExperts,
                                uint32_t sourceRank, uint32_t balanceMilli, uint32_t minTokens,
        uint32_t numLocalRedundant)
    {
        numRanks_ = numRanks;
        numExperts_ = numExperts;
        sourceRank_ = sourceRank;
        balanceMilli_ = balanceMilli;
        minTokens_ = static_cast<int32_t>(minTokens);
        redundant_ = numLocalRedundant < 1 ? 1 : numLocalRedundant;
        masters_ = numExperts / numRanks;
        physicalPerRank_ = masters_ + redundant_;
        instStride_ = numRanks;

        loadsGm_.SetGlobalBuffer((__gm__ int32_t*)loads, numRanks * numExperts);
        nTransfersGm_.SetGlobalBuffer((__gm__ int32_t*)nTransfers, 1);
        xferExpertGm_.SetGlobalBuffer((__gm__ int32_t*)xferExpert, numRanks * redundant_);
        xferSrcGm_.SetGlobalBuffer((__gm__ int32_t*)xferSrc, numRanks * redundant_);
        xferTgtGm_.SetGlobalBuffer((__gm__ int32_t*)xferTgt, numRanks * redundant_);
        xferQuotaGm_.SetGlobalBuffer((__gm__ int32_t*)xferQuota, numRanks * redundant_);
        nInstGm_.SetGlobalBuffer((__gm__ int32_t*)nInst, numExperts);
        physicalIdsGm_.SetGlobalBuffer((__gm__ int32_t*)physicalIds, numExperts * numRanks);
        quotasGm_.SetGlobalBuffer((__gm__ int32_t*)quotas, numExperts * numRanks);
        localAllocGm_.SetGlobalBuffer((__gm__ int32_t*)localAlloc, numExperts * numRanks);
        rankBeforeGm_.SetGlobalBuffer((__gm__ int32_t*)rankBefore, numRanks);
        rankAfterGm_.SetGlobalBuffer((__gm__ int32_t*)rankAfter, numRanks);
        thresholdGm_.SetGlobalBuffer((__gm__ int32_t*)threshold, 1);

        pipe_->InitBuffer(globalBuf_, kMaxExperts * sizeof(int32_t));
        pipe_->InitBuffer(rankBuf_, kMaxRanks * sizeof(int32_t));
        pipe_->InitBuffer(excessBuf_, kMaxRanks * sizeof(int32_t));
        pipe_->InitBuffer(slackBuf_, kMaxRanks * sizeof(int32_t));
        pipe_->InitBuffer(slotBuf_, kMaxRanks * sizeof(int32_t));
        pipe_->InitBuffer(exportedBuf_, kMaxExperts * sizeof(int32_t));
        pipe_->InitBuffer(orderBuf_, kMaxRanks * sizeof(int32_t));
        pipe_->InitBuffer(expertOrderBuf_, kMaxRanks * sizeof(int32_t));
        pipe_->InitBuffer(bestEBuf_, kMaxXfer * sizeof(int32_t));
        pipe_->InitBuffer(bestSBuf_, kMaxXfer * sizeof(int32_t));
        pipe_->InitBuffer(bestTBuf_, kMaxXfer * sizeof(int32_t));
        pipe_->InitBuffer(bestQBuf_, kMaxXfer * sizeof(int32_t));
        pipe_->InitBuffer(candidateExpertIdsBuf_, kMaxXfer * sizeof(int32_t));
        pipe_->InitBuffer(workSBuf_, kMaxXfer * sizeof(int32_t));
        pipe_->InitBuffer(workTBuf_, kMaxXfer * sizeof(int32_t));
        pipe_->InitBuffer(workQBuf_, kMaxXfer * sizeof(int32_t));
        pipe_->InitBuffer(workSlotBuf_, kMaxXfer * sizeof(int32_t));
        pipe_->InitBuffer(bestSlotBuf_, kMaxXfer * sizeof(int32_t));
        pipe_->InitBuffer(occBuf_, 2 * kMaxExperts * sizeof(int32_t));
        pipe_->InitBuffer(nInstBuf_, kMaxExperts * sizeof(int32_t));
        pipe_->InitBuffer(afterBuf_, kMaxRanks * sizeof(int32_t));
        pipe_->InitBuffer(hostRemBuf_, kMaxRanks * sizeof(int32_t));
        pipe_->InitBuffer(tmp64Buf_, kMaxRanks * sizeof(int32_t));
        pipe_->InitBuffer(rowBuf_, kMaxExperts * sizeof(int32_t));
        pipe_->InitBuffer(alloc0Buf_, kMaxExperts * sizeof(int32_t));
        pipe_->InitBuffer(sortedBuf_, kMaxExperts * sizeof(int32_t));
        pipe_->InitBuffer(colTileBuf_, kMaxRanks * kColTile * sizeof(int32_t));
    }

    template <bool Fused = false>
    __aicore__ inline void Process(GM_ADDR resident = nullptr)
    {
        if (AscendC::GetBlockIdx() != 0) {
            return;
        }
        auto globalLoads = globalBuf_.Get<int32_t>();
        auto rankLoads = rankBuf_.Get<int32_t>();
        // Tiled reduction: bulk-load [R, tileN] tiles of the loads matrix with
        // the existing 2D DataCopyPad (CopyLoadsTile) and add per row while
        // the tile is in UB. Pays the MTE2 latency once per 256-expert tile
        // instead of once per rank; each expert still accumulates its rows in
        // ascending r order, so sums are bit-identical to the original loop.
        AscendC::Duplicate(globalLoads, 0, numExperts_);
        auto row = rowBuf_.Get<int32_t>();
        if constexpr (Fused) {
            // The A3 fused backend validates one aligned tile of logical experts.
            // Keep its rows in UB for the per-source replica quotas below.
            CopyLoadsTile(0, numExperts_);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            auto colTile = colTileBuf_.Get<int32_t>();
            for (uint32_t r = 0; r < numRanks_; ++r) {
                AscendC::Add(globalLoads, globalLoads, colTile[r * numExperts_], numExperts_);
            }
        } else {
            const uint32_t kFullTiles = numExperts_ / kColTile;
            for (uint32_t tile = 0; tile < kFullTiles; ++tile) {
                const uint32_t e0 = tile * kColTile;
                if (tile > 0) {
                    // Prior tile's vector Adds must finish reading colTile before
                    // the next MTE2 transfer reuses the same UB buffer (WAR).
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                }
                CopyLoadsTile(e0, kColTile);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                auto colTile = colTileBuf_.Get<int32_t>();
                for (uint32_t r = 0; r < numRanks_; ++r) {
                    AscendC::Add(globalLoads[e0], globalLoads[e0], colTile[r * kColTile], kColTile);
                }
            }
            // tail experts (E not a multiple of kColTile): per-row copy+add — a
            // packed [R, tailN] tile would leave the vector adds 32B-unaligned
            const uint32_t tailN = numExperts_ - kFullTiles * kColTile;
            if (tailN > 0) {
                const uint32_t e0 = kFullTiles * kColTile;
                for (uint32_t r = 0; r < numRanks_; ++r) {
                    EplbCopyGm2Ub(row, loadsGm_[r * numExperts_ + e0], tailN);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                    AscendC::Add(globalLoads[e0], globalLoads[e0], row, tailN);
                    // WAR barrier (same as the original loop): the next row copy
                    // must not overwrite `row` while this Add is still reading it
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                }
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        int32_t maxLoad = 0;
        int32_t fixedPeak = 0;
        auto padding = tmp64Buf_.Get<int32_t>();
        for (uint32_t r = 0; r < numRanks_; ++r) {
            int32_t sum = 0;
            const uint32_t first = r * masters_;
            bool canMove = false;
            int32_t wasted = 0;
            for (uint32_t m = 0; m < masters_; ++m) {
                const int32_t load = globalLoads.GetValue(first + m);
                sum += load;
                if constexpr (Fused) {
                    if (resident != nullptr) {
                        wasted += (-load) & (kPackedTileRows - 1);
                    }
                }
                canMove |= load > minTokens_;
            }
            if constexpr (Fused) {
                if (resident != nullptr) {
                    padding.SetValue(r, wasted);
                }
                if (!canMove && sum > fixedPeak) {
                    fixedPeak = sum;
                }
            }
            rankLoads.SetValue(r, sum);
            if (sum > maxLoad) {
                maxLoad = sum;
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
        if constexpr (!Fused) {
            EplbCopyUb2Gm(rankBeforeGm_, rankLoads, numRanks_);
        }

        int32_t total = 0;
        for (uint32_t r = 0; r < numRanks_; ++r) {
            total += rankLoads.GetValue(r);
        }
        int32_t lower = CeilUltraEpLower(total, static_cast<int32_t>(numRanks_), static_cast<int32_t>(balanceMilli_));
        if constexpr (Fused) {
            // A primary must retain a route. If a peak owner cannot export
            // anything, all probes below the peak fail and the peak itself
            // yields an empty plan. The caller only reads the count then.
            if (maxLoad <= lower || fixedPeak == maxLoad) {
                nTransfersGm_.SetValue(0, 0);
                return;
            }
        }
        int32_t upper = maxLoad;
        if (upper < lower) {
            upper = lower;
        }
        // Source-rank order depends only on rank loads: for any probe
        // threshold T, excess(T,r) = rankLoads[r] - T shares one common
        // offset T, so ordering by excess(T) desc / rank-asc ties equals
        // ordering by rankLoads desc / rank-asc ties. Sort once here instead
        // of re-sorting inside every TryThreshold probe.
        {
            auto sourceOrder = orderBuf_.Get<int32_t>();
            for (uint32_t r = 0; r < numRanks_; ++r) {
                sourceOrder.SetValue(r, static_cast<int32_t>(r));
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            SortRanksByExcess(sourceOrder, rankLoads);
        }
        if ((Fused || redundant_ == 1) && minTokens_ >= 1) {
            PrepareTargetOrder(rankLoads);
        }
        PreSortExperts<Fused>(globalLoads, lower);
        auto exported = exportedBuf_.Get<int32_t>();
        auto occ = occBuf_.Get<int32_t>();
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::Duplicate(exported, 0, kMaxExperts);
        if (redundant_ > 1 && (!Fused || minTokens_ < 1)) {
            AscendC::Duplicate(occ, 0, 2 * kMaxExperts);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

        int32_t bestThr = upper;
        int32_t bestN = 0;
        auto bestE = bestEBuf_.Get<int32_t>();
        auto bestS = bestSBuf_.Get<int32_t>();
        auto bestT = bestTBuf_.Get<int32_t>();
        auto bestQ = bestQBuf_.Get<int32_t>();
        int32_t nXfer = 0;
        // Try the UltraEP floor first (8x32 hits 913 in one probe). If it fails,
        // binary-search — do not climb 1% steps first; that wasted ~8 probes on
        // the hot-rank16 pipeline where the floor is far from feasible.
        if (TryThreshold<Fused>(lower, nXfer)) {
            bestThr = lower;
            bestN = nXfer;
            CopyXferToBest(nXfer);
        } else {
            int32_t lo = lower + 1;
            int32_t hi = upper;
            while (lo <= hi) {
                const int32_t probe = (lo + hi) / 2;
                nXfer = 0;
                if (TryThreshold<Fused>(probe, nXfer)) {
                    bestThr = probe;
                    bestN = nXfer;
                    CopyXferToBest(nXfer);
                    hi = probe - 1;
                } else {
                    lo = probe + 1;
                }
            }
        }

        if constexpr (Fused) {
            if (bestN == 0) {
                nTransfersGm_.SetValue(0, 0);
                return;
            }
        }
        auto nInst = nInstBuf_.Get<int32_t>();
        auto pid0 = rowBuf_.Get<int32_t>();
        auto quota0 = exportedBuf_.Get<int32_t>();
        auto alloc0 = alloc0Buf_.Get<int32_t>();
        AscendC::Duplicate(nInst, 1, kMaxExperts);
        AscendC::Duplicate(alloc0, 0, kMaxExperts);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        if constexpr (Fused) {
            for (int32_t i = 0; i < bestN; ++i) {
                const int32_t e = bestE.GetValue(i);
                pid0.SetValue(e, e + bestS.GetValue(i) * static_cast<int32_t>(redundant_));
            }
        } else {
            for (uint32_t e = 0; e < numExperts_; ++e) {
                pid0.SetValue(e, static_cast<int32_t>((e / masters_) * physicalPerRank_ + (e % masters_)));
            }
        }
        // quota0[e] = globalLoads[e]: vector copy instead of E scalar reads
        // (alloc0 already holds zeros from its Duplicate above). S_V barrier:
        // the search scalar-wrote this buffer (exported), the vector Add must
        // not start before those stores retire.
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::Add(quota0, globalLoads, alloc0, numExperts_);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        for (int32_t i = 0; i < bestN; ++i) {
            const int32_t expert = bestE.GetValue(i);
            nInst.SetValue(expert, nInst.GetValue(expert) + 1);
            const int32_t before = quota0.GetValue(expert);
            const int32_t after = before - bestQ.GetValue(i);
            quota0.SetValue(expert, after);
            if constexpr (Fused) {
                if (resident != nullptr) {
                    const int32_t owner = bestS.GetValue(i);
                    padding.SetValue(owner, padding.GetValue(owner) +
                                         ((-after) & (kPackedTileRows - 1)) - ((-before) & (kPackedTileRows - 1)));
                }
            }
        }

        auto replicaAlloc = workQBuf_.Get<int32_t>();
        auto bestSlot = bestSlotBuf_.Get<int32_t>();
        auto replicaPid = workSBuf_.Get<int32_t>();
        if constexpr (Fused) {
            if (resident != nullptr && bestN > 0) {
                if (redundant_ == 1) {
                    const int32_t limit = ReuseResidentTargets(resident, bestN);
                    BalancePackedRows(bestN, limit);
                } else {
                    const int32_t limit = ReuseResidentSlots(resident, bestN);
                    BalancePackedRows(bestN, limit);
                }
            }
        }
        DecomposeLocal<Fused>(nInst, pid0, quota0, alloc0, bestE, bestT, bestQ, replicaAlloc, bestN);
        for (int32_t i = 0; i < bestN; ++i) {
            replicaPid.SetValue(i, bestT.GetValue(i) * static_cast<int32_t>(physicalPerRank_) +
                                       static_cast<int32_t>(masters_) + bestSlot.GetValue(i));
            if constexpr (Fused) {
                // Keep rank IDs until source-local quota decomposition is complete.
                bestT.SetValue(i, bestT.GetValue(i) * static_cast<int32_t>(redundant_) + bestSlot.GetValue(i));
            }
        }

        auto after = afterBuf_.Get<int32_t>();
        if constexpr (!Fused) {
            AscendC::Duplicate(after, 0, numRanks_);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            for (uint32_t e = 0; e < numExperts_; ++e) {
                const int32_t rank = pid0.GetValue(e) / static_cast<int32_t>(physicalPerRank_);
                after.SetValue(rank, after.GetValue(rank) + quota0.GetValue(e));
            }
            for (int32_t i = 0; i < bestN; ++i) {
                const int32_t rank = bestT.GetValue(i);
                after.SetValue(rank, after.GetValue(rank) + bestQ.GetValue(i));
            }
        }

        uint32_t routeWords = numExperts_;
        if constexpr (Fused) {
            // Threshold search visits each expert once. All its destinations
            // are contiguous. Keep single-instance experts implicit.
            int32_t end = 0;
            for (int32_t i = 0; i < bestN; ++i) {
                const int32_t e = bestE.GetValue(i);
                if (i == 0 || e != bestE.GetValue(i - 1)) {
                    nInst.SetValue(e, static_cast<int32_t>(routeWords));
                    end = alloc0.GetValue(e);
                    nInst.SetValue(routeWords++, (end << kFusedIdBits) | pid0.GetValue(e));
                }
                end += replicaAlloc.GetValue(i);
                nInst.SetValue(routeWords++, (end << kFusedIdBits) | replicaPid.GetValue(i));
            }
        } else {
            FlushPacked(physicalIdsGm_, pid0, replicaPid, bestE, bestN);
            FlushPacked(quotasGm_, quota0, bestQ, bestE, bestN);
            FlushPacked(localAllocGm_, alloc0, replicaAlloc, bestE, bestN);
        }

        nTransfersGm_.SetValue(0, bestN);
        if constexpr (!Fused) {
            thresholdGm_.SetValue(0, bestThr);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        EplbCopyUb2Gm(nInstGm_, nInst, routeWords);
        if constexpr (!Fused) {
            EplbCopyUb2Gm(rankAfterGm_, after, numRanks_);
        }
        const uint32_t xferLen = Fused ? static_cast<uint32_t>(bestN) : redundant_ * numRanks_;
        for (uint32_t i = 0; i < xferLen; ++i) {
            if (static_cast<int32_t>(i) >= bestN) {
                bestE.SetValue(i, 0);
                bestS.SetValue(i, 0);
                bestT.SetValue(i, 0);
                bestQ.SetValue(i, 0);
                bestSlot.SetValue(i, 0);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
        EplbCopyUb2Gm(xferExpertGm_, bestE, xferLen);
        EplbCopyUb2Gm(xferSrcGm_, bestS, xferLen);
        EplbCopyUb2Gm(xferTgtGm_, bestT, xferLen);
        if constexpr (!Fused) {
            EplbCopyUb2Gm(xferQuotaGm_, bestQ, xferLen);
        }
    }

private:
    // Reuse a warm target even if its remaining room is just short of
    // the original quota. Only the second pass can return rows to the
    // owner, subject to the same peak cap and replica minimum as balancing.
    __aicore__ inline int32_t ReturnBudget(int32_t i, int32_t bound, int32_t pass)
    {
        if (pass == 0) {
            return 0;
        }
        const int32_t owner = bestSBuf_.Get<int32_t>().GetValue(i);
        const int32_t room = bound - excessBuf_.Get<int32_t>().GetValue(owner);
        const int32_t transferable = bestQBuf_.Get<int32_t>().GetValue(i) - minTokens_;
        return room < transferable ? room : transferable;
    }

    __aicore__ inline void ReturnRows(int32_t i, int32_t rows)
    {
        const int32_t owner = bestSBuf_.Get<int32_t>().GetValue(i);
        const int32_t expert = bestEBuf_.Get<int32_t>().GetValue(i);
        auto quotas = bestQBuf_.Get<int32_t>();
        auto primary = exportedBuf_.Get<int32_t>();
        auto post = excessBuf_.Get<int32_t>();
        auto padding = tmp64Buf_.Get<int32_t>();
        const int32_t before = primary.GetValue(expert);
        const int32_t after = before + rows;
        quotas.SetValue(i, quotas.GetValue(i) - rows);
        primary.SetValue(expert, after);
        post.SetValue(owner, post.GetValue(owner) + rows);
        padding.SetValue(owner, padding.GetValue(owner) +
                                    ((-after) & (kPackedTileRows - 1)) - ((-before) & (kPackedTileRows - 1)));
    }

    // Index resident slots by logical expert. Match whole quotas first,
    // then permit a bounded reduction when a warm target is nearly full.
    __aicore__ inline int32_t ReuseResidentSlots(GM_ADDR resident, int32_t count)
    {
        auto tags = afterBuf_.Get<int32_t>();
        auto first = sortedBuf_.Get<int32_t>();
        auto next = candidateExpertIdsBuf_.Get<int32_t>();
        auto occupant = workTBuf_.Get<int32_t>();
        auto slots = bestSlotBuf_.Get<int32_t>();
        auto owners = bestSBuf_.Get<int32_t>();
        auto targets = bestTBuf_.Get<int32_t>();
        auto experts = bestEBuf_.Get<int32_t>();
        auto quotas = bestQBuf_.Get<int32_t>();
        auto loads = rankBuf_.Get<int32_t>();
        auto post = excessBuf_.Get<int32_t>();
        auto used = slotBuf_.Get<int32_t>();
        auto demand = globalBuf_.Get<int32_t>();
        const int32_t capacity = numRanks_ * redundant_;
        AscendC::GlobalTensor<int32_t> saved;
        saved.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(resident));
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        AscendC::DataCopy(tags, saved, capacity);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::Duplicate(first, -1, numExperts_);
        AscendC::Duplicate(occupant, -1, capacity);
        for (uint32_t r = 0; r < numRanks_; ++r) {
            post.SetValue(r, loads.GetValue(r));
            used.SetValue(r, 0);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        for (int32_t i = 0; i < count; ++i) {
            const int32_t src = owners.GetValue(i);
            const int32_t dst = targets.GetValue(i);
            const int32_t q = quotas.GetValue(i);
            post.SetValue(src, post.GetValue(src) - q);
            post.SetValue(dst, post.GetValue(dst) + q);
            occupant.SetValue(dst * redundant_ + slots.GetValue(i), i);
        }
        int32_t peak = 0;
        for (uint32_t r = 0; r < numRanks_; ++r) {
            peak = post.GetValue(r) > peak ? post.GetValue(r) : peak;
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        for (int32_t j = capacity - 1; j >= 0; --j) {
            const int32_t e = tags.GetValue(j);
            if (e >= 0 && e < static_cast<int32_t>(numExperts_)) {
                next.SetValue(j, first.GetValue(e));
                first.SetValue(e, j);
            }
        }
        // A rank's open positions in this pass are temporary. Match the
        // actual physical slots only after all destination swaps are done.
        for (int32_t pass = 0; pass < 2; ++pass) {
            const int32_t bound = pass == 0 ? peak : peak + peak / 16;
            for (int32_t i = 0; i < count; ++i) {
                const int32_t e = experts.GetValue(i);
                const int32_t d = targets.GetValue(i);
                const int32_t q = quotas.GetValue(i);
                const int32_t origin = d * redundant_ + slots.GetValue(i);
                const int32_t head = first.GetValue(e);
                if (head < 0 || HasExpert(tags, d, e)) {
                    continue;
                }
                const int32_t room = bound + ReturnBudget(i, bound, pass);
                for (int32_t link = head; link >= 0; link = next.GetValue(link)) {
                    const int32_t r = link / redundant_;
                    if (loads.GetValue(r) > peak || HasTransfer(occupant, experts, r, e)) {
                        continue;
                    }
                    int32_t best = -1;
                    int32_t otherRows = 0;
                    for (uint32_t s = 0; s < redundant_; ++s) {
                        const int32_t pos = r * redundant_ + s;
                        const int32_t other = occupant.GetValue(pos);
                        if (other < 0) {
                            if (post.GetValue(r) + q <= room) {
                                best = pos;
                                otherRows = 0;
                                break;
                            }
                            continue;
                        }
                        if (best >= 0) {
                            continue;
                        }
                        const int32_t q2 = quotas.GetValue(other);
                        const int32_t e2 = experts.GetValue(other);
                        if (post.GetValue(r) + q - q2 > room || post.GetValue(d) + q2 - q > bound ||
                            HasExpert(tags, r, e2) || HasTransfer(occupant, experts, d, e2)) {
                            continue;
                        }
                        best = pos;
                        otherRows = q2;
                    }
                    if (best < 0) {
                        continue;
                    }
                    const int32_t other = occupant.GetValue(best);
                    if (other >= 0) {
                        targets.SetValue(other, d);
                        slots.SetValue(other, slots.GetValue(i));
                    }
                    occupant.SetValue(origin, other);
                    occupant.SetValue(best, i);
                    targets.SetValue(i, r);
                    slots.SetValue(i, best % redundant_);
                    post.SetValue(d, post.GetValue(d) + otherRows - q);
                    int32_t nextRows = post.GetValue(r) + q - otherRows;
                    if (nextRows > bound) {
                        ReturnRows(i, nextRows - bound);
                        nextRows = bound;
                    }
                    post.SetValue(r, nextRows);
                    break;
                }
            }
        }
        for (int32_t i = 0; i < count; ++i) {
            const int32_t rank = targets.GetValue(i);
            const int32_t expert = experts.GetValue(i);
            slots.SetValue(i, -1);
            for (uint32_t slot = 0; slot < redundant_; ++slot) {
                if (tags.GetValue(rank * redundant_ + slot) == expert) {
                    slots.SetValue(i, slot);
                    used.SetValue(rank, used.GetValue(rank) | (1U << slot));
                    break;
                }
            }
        }
        // Reserve all hits first. Prefer invalid rows and then the resident
        // with the least demand in the current step. No history buffer needed.
        for (int32_t i = 0; i < count; ++i) {
            if (slots.GetValue(i) >= 0) {
                continue;
            }
            const int32_t r = targets.GetValue(i);
            const uint32_t mask = used.GetValue(r);
            int32_t best = -1;
            int32_t cost = 0;
            for (uint32_t slot = 0; slot < redundant_; ++slot) {
                if ((mask & (1U << slot)) == 0) {
                    const int32_t e = tags.GetValue(r * redundant_ + slot);
                    const int32_t rows = e >= 0 && e < static_cast<int32_t>(numExperts_) ? demand.GetValue(e) : -1;
                    if (best < 0 || rows < cost) {
                        best = slot;
                        cost = rows;
                    }
                }
            }
            slots.SetValue(i, best);
            used.SetValue(r, mask | (1U << best));
        }
        return peak + peak / 16;
    }

    __aicore__ inline bool HasExpert(const AscendC::LocalTensor<int32_t>& tags, int32_t r, int32_t expert)
    {
        for (uint32_t slot = 0; slot < redundant_; ++slot) {
            if (tags.GetValue(r * redundant_ + slot) == expert) {
                return true;
            }
        }
        return false;
    }

    __aicore__ inline bool HasTransfer(const AscendC::LocalTensor<int32_t>& occupant,
                                       const AscendC::LocalTensor<int32_t>& experts, int32_t r, int32_t expert)
    {
        for (uint32_t slot = 0; slot < redundant_; ++slot) {
            const int32_t idx = occupant.GetValue(r * redundant_ + slot);
            if (idx >= 0 && experts.GetValue(idx) == expert) {
                return true;
            }
        }
        return false;
    }

    // Remap before assigning individual sources. Every EP rank uses the
    // same per-layer tags. Fill the original peak first. Remapping and
    // quota correction share one upper bound throughout.
    __aicore__ inline int32_t ReuseResidentTargets(GM_ADDR resident, int32_t count)
    {
        auto tags = afterBuf_.Get<int32_t>();
        AscendC::GlobalTensor<int32_t> saved;
        saved.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(resident));
        AscendC::DataCopy(tags, saved, numRanks_);
        auto owners = bestSBuf_.Get<int32_t>();
        auto targets = bestTBuf_.Get<int32_t>();
        auto experts = bestEBuf_.Get<int32_t>();
        auto quotas = bestQBuf_.Get<int32_t>();
        auto loads = rankBuf_.Get<int32_t>();
        auto post = excessBuf_.Get<int32_t>();
        auto occupant = slotBuf_.Get<int32_t>();
        for (uint32_t r = 0; r < numRanks_; ++r) {
            post.SetValue(r, loads.GetValue(r));
            occupant.SetValue(r, -1);
        }
        for (int32_t i = 0; i < count; ++i) {
            const int32_t owner = owners.GetValue(i);
            const int32_t target = targets.GetValue(i);
            const int32_t rows = quotas.GetValue(i);
            post.SetValue(owner, post.GetValue(owner) - rows);
            post.SetValue(target, post.GetValue(target) + rows);
            occupant.SetValue(target, i);
        }
        int32_t peak = 0;
        for (uint32_t r = 0; r < numRanks_; ++r) {
            const int32_t rows = post.GetValue(r);
            peak = rows > peak ? rows : peak;
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        for (int32_t pass = 0; pass < 2; ++pass) {
            const int32_t bound = pass == 0 ? peak : peak + peak / 16;
            for (int32_t i = 0; i < count; ++i) {
                const int32_t expert = experts.GetValue(i);
                const int32_t dest = targets.GetValue(i);
                if (tags.GetValue(dest) == expert) {
                    continue;
                }
                for (uint32_t r = 0; r < numRanks_; ++r) {
                    if (tags.GetValue(r) != expert || loads.GetValue(r) > peak) {
                        continue;
                    }
                    const int32_t excess = loads.GetValue(r) + quotas.GetValue(i) - bound;
                    if (excess > 0 && excess > ReturnBudget(i, bound, pass)) {
                        continue;
                    }
                    const int32_t other = occupant.GetValue(r);
                    if (other >= 0) {
                        if (experts.GetValue(other) == expert || loads.GetValue(dest) + quotas.GetValue(other) > bound) {
                            continue;
                        }
                        targets.SetValue(other, dest);
                    }
                    if (excess > 0) {
                        ReturnRows(i, excess);
                    }
                    // Donors start above peak and cannot be selected as receivers.
                    post.SetValue(dest, loads.GetValue(dest) + (other < 0 ? 0 : quotas.GetValue(other)));
                    post.SetValue(r, loads.GetValue(r) + quotas.GetValue(i));
                    occupant.SetValue(dest, other);
                    occupant.SetValue(r, i);
                    targets.SetValue(i, r);
                    break;
                }
            }
        }
        return peak + peak / 16;
    }

    // Two packed GMM rows represent one token in the A3 W4A8 kernel.
    static constexpr int32_t kPackedTileRows = 128 / 2;

    // Account for the unused rows of each primary's last tile.
    // Express transfer and tail costs in equivalent tile work. The weights
    // are coarse estimates from device traces, independent of EP size and K.
    // They affect only how many rows use a replica already chosen by Solve.
    __aicore__ inline void BalancePackedRows(int32_t count, int32_t limit)
    {
        constexpr int32_t tileRows = kPackedTileRows;
        constexpr int32_t setupTiles = 2;
        constexpr int32_t sendTiles = 8;
        constexpr int32_t receiveTiles = 7;
        constexpr int32_t overlapTiles = 6;
        const auto tags = afterBuf_.Get<int32_t>();
        const auto slots = bestSlotBuf_.Get<int32_t>();
        const auto owners = bestSBuf_.Get<int32_t>();
        const auto targets = bestTBuf_.Get<int32_t>();
        const auto experts = bestEBuf_.Get<int32_t>();
        auto quotas = bestQBuf_.Get<int32_t>();
        auto primary = exportedBuf_.Get<int32_t>();
        auto post = excessBuf_.Get<int32_t>();
        auto cold = slotBuf_.Get<int32_t>();
        auto padding = tmp64Buf_.Get<int32_t>();
        for (uint32_t r = 0; r < numRanks_; ++r) {
            cold.SetValue(r, 0);
        }
        for (int32_t i = 0; i < count; ++i) {
            const int32_t owner = owners.GetValue(i);
            if (tags.GetValue(targets.GetValue(i) * redundant_ + slots.GetValue(i)) != experts.GetValue(i)) {
                cold.SetValue(owner, cold.GetValue(owner) + 1);
            }
        }
        // Limit the increase in the planned peak to 1/16. Keep at least
        // one primary row and the configured minimum per selected replica.
        // Sweep in both directions to account for shared owners. Use the
        // initial projection padding as a fixed cost during these two passes.
        // DecomposeLocal can reclaim tmp64Buf_ once both passes are done.
        for (int32_t k = 0; k < count * 2; ++k) {
            const int32_t i = k < count ? k : count * 2 - k - 1;
            const int32_t src = owners.GetValue(i);
            const int32_t dst = targets.GetValue(i);
            const int32_t e = experts.GetValue(i);
            const int32_t q = quotas.GetValue(i);
            const int32_t own = primary.GetValue(e);
            const int32_t sends = cold.GetValue(src);
            const int32_t srcRows = post.GetValue(src);
            const int32_t dstRows = post.GetValue(dst);
            const int32_t write = sends == 0 ? 0 : setupTiles + sendTiles * sends;
            const int32_t read = tags.GetValue(dst * redundant_ + slots.GetValue(i)) == e ? 0 : receiveTiles * sends;
            const int32_t srcWork = srcRows + own / 4 + tileRows * write + padding.GetValue(src);
            const int32_t dstWork = dstRows + q * 3 / 8 + tileRows * (read - overlapTiles) +
                                    padding.GetValue(dst) + ((-q) & (tileRows - 1));
            // Each row changes both sides. Dampen the correction for shared
            // senders and round to a whole tile before applying the bounds.
            const int32_t gap = 3 * (srcWork - dstWork);
            const int32_t step = (gap >= 0 ? gap + 4 * tileRows : gap - 4 * tileRows) / (8 * tileRows) * tileRows +
                                 ((-q) & (tileRows - 1));
            const int32_t lower = srcRows - limit > minTokens_ - q ? srcRows - limit : minTokens_ - q;
            const int32_t upper = limit - dstRows < own - 1 ? limit - dstRows : own - 1;
            const int32_t delta = step < lower ? lower : (step > upper ? upper : step);
            primary.SetValue(e, own - delta);
            quotas.SetValue(i, q + delta);
            post.SetValue(src, srcRows - delta);
            post.SetValue(dst, dstRows + delta);
        }
    }

    __aicore__ inline void PrepareTargetOrder(const AscendC::LocalTensor<int32_t>& rankLoads)
    {
        auto sources = orderBuf_.Get<int32_t>();
        // The cursor search reuses slack UB as immutable (load asc, rank asc on ties) order.
        auto targets = slackBuf_.Get<int32_t>();
        uint32_t end = numRanks_;
        uint32_t out = 0;
        while (end > 0) {
            uint32_t begin = end - 1;
            const int32_t load = rankLoads.GetValue(sources.GetValue(begin));
            while (begin > 0 && rankLoads.GetValue(sources.GetValue(begin - 1)) == load) {
                --begin;
            }
            // Reverse whole load groups, retaining rank-ascending ties.
            for (uint32_t i = begin; i < end; ++i) {
                targets.SetValue(out++, sources.GetValue(i));
            }
            end = begin;
        }
    }

    template <bool Fused>
    __aicore__ inline void PreSortExperts(const AscendC::LocalTensor<int32_t>& globalLoads, int32_t lower)
    {
        auto sorted = sortedBuf_.Get<int32_t>();
        auto order = expertOrderBuf_.Get<int32_t>();
        auto rankLoads = rankBuf_.Get<int32_t>();
        for (uint32_t r = 0; r < numRanks_; ++r) {
            const uint32_t first = r * masters_;
            if (rankLoads.GetValue(r) <= lower) {
                continue;
            }
            uint32_t eligible = 0;
            for (uint32_t m = 0; m < masters_; ++m) {
                if constexpr (Fused) {
                    if (globalLoads.GetValue(first + m) <= minTokens_) {
                        continue;
                    }
                }
                order.SetValue(eligible++, static_cast<int32_t>(first + m));
            }
            SortExpertsByLoad(order, globalLoads, eligible);
            for (uint32_t m = 0; m < eligible; ++m) {
                sorted.SetValue(first + m, order.GetValue(m));
            }
            if constexpr (Fused) {
                if (eligible < masters_) {
                    sorted.SetValue(first + eligible, -1);
                }
            }
        }
    }

    __aicore__ inline void UndoExports(int32_t nXfer)
    {
        auto exported = exportedBuf_.Get<int32_t>();
        auto candidateExpertIds = candidateExpertIdsBuf_.Get<int32_t>();
        auto workT = workTBuf_.Get<int32_t>();
        auto occ = occBuf_.Get<int32_t>();
        for (int32_t i = 0; i < nXfer; ++i) {
            exported.SetValue(candidateExpertIds.GetValue(i), 0);
            if (redundant_ > 1) {
                const uint32_t target = static_cast<uint32_t>(workT.GetValue(i));
                const uint32_t word = static_cast<uint32_t>(candidateExpertIds.GetValue(i)) * 2 + (target >> 5);
                occ.SetValue(word, occ.GetValue(word) & ~(1u << (target & 31)));
            }
        }
    }

    __aicore__ inline void FlushPacked(AscendC::GlobalTensor<int32_t>& gm,
                                       const AscendC::LocalTensor<int32_t>& masterCol,
                                       const AscendC::LocalTensor<int32_t>& replicaVal,
                                       const AscendC::LocalTensor<int32_t>& bestE, int32_t bestN)
    {
        auto tile = colTileBuf_.Get<int32_t>();
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        for (uint32_t e0 = 0; e0 < numExperts_; e0 += kColTile) {
            uint32_t tileN = numExperts_ - e0;
            if (tileN > kColTile) {
                tileN = kColTile;
            }
            const uint32_t n = tileN * instStride_;
            uint32_t dupOff = 0;
            while (dupOff < n) {
                uint32_t chunk = n - dupOff;
                if (chunk > 16320) {
                    chunk = 16320;
                }
                AscendC::Duplicate(tile[dupOff], 0, chunk);
                dupOff += chunk;
            }
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            for (uint32_t ei = 0; ei < tileN; ++ei) {
                tile.SetValue(ei * instStride_, masterCol.GetValue(e0 + ei));
            }
            for (int32_t i = 0; i < bestN; ++i) {
                const int32_t expert = bestE.GetValue(i);
                if (expert < static_cast<int32_t>(e0) || expert >= static_cast<int32_t>(e0 + tileN)) {
                    continue;
                }
                int32_t slot = 1;
                for (int32_t k = 0; k < i; ++k) {
                    if (bestE.GetValue(k) == expert) {
                        slot += 1;
                    }
                }
                tile.SetValue(static_cast<uint32_t>(expert - static_cast<int32_t>(e0)) * instStride_ +
                                  static_cast<uint32_t>(slot),
                              replicaVal.GetValue(i));
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            EplbCopyUb2Gm(gm[e0 * instStride_], tile, n);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }
    }

    __aicore__ inline void CopyXferToBest(int32_t nXfer)
    {
        auto bestE = bestEBuf_.Get<int32_t>();
        auto bestS = bestSBuf_.Get<int32_t>();
        auto bestT = bestTBuf_.Get<int32_t>();
        auto bestQ = bestQBuf_.Get<int32_t>();
        auto bestSlot = bestSlotBuf_.Get<int32_t>();
        auto candidateExpertIds = candidateExpertIdsBuf_.Get<int32_t>();
        auto workS = workSBuf_.Get<int32_t>();
        auto workT = workTBuf_.Get<int32_t>();
        auto workQ = workQBuf_.Get<int32_t>();
        auto workSlot = workSlotBuf_.Get<int32_t>();
        for (int32_t i = 0; i < nXfer; ++i) {
            bestE.SetValue(i, candidateExpertIds.GetValue(i));
            bestS.SetValue(i, workS.GetValue(i));
            bestT.SetValue(i, workT.GetValue(i));
            bestQ.SetValue(i, workQ.GetValue(i));
            bestSlot.SetValue(i, workSlot.GetValue(i));
        }
    }

    // Merge the sorted stream of unused receivers with ranks that still
    // have both a free slot and enough spare capacity after a transfer.
    // A partially filled receiver can be selected again only for a new
    // expert. A second transfer of the same expert is possible only when
    // the previous receiver exhausted its capacity.
    __aicore__ inline bool TryThresholdMulti(int32_t threshold, int32_t& nXfer)
    {
        auto global = globalBuf_.Get<int32_t>();
        auto loads = rankBuf_.Get<int32_t>();
        auto sources = orderBuf_.Get<int32_t>();
        auto targets = slackBuf_.Get<int32_t>();
        auto sorted = sortedBuf_.Get<int32_t>();
        auto remaining = excessBuf_.Get<int32_t>();
        auto used = slotBuf_.Get<int32_t>();
        auto experts = candidateExpertIdsBuf_.Get<int32_t>();
        auto owners = workSBuf_.Get<int32_t>();
        auto receivers = workTBuf_.Get<int32_t>();
        auto amounts = workQBuf_.Get<int32_t>();
        auto slots = workSlotBuf_.Get<int32_t>();
        // The low bits break equal-slack ties in ascending rank order.
        // At most 16 * 4096 * 8 assignments are visible to this search.
        constexpr int32_t radix = static_cast<int32_t>(kMaxRanks);
        constexpr int32_t last = radix - 1;
        const int32_t minimum = minTokens_;
        uint32_t cursor = 0;
        int32_t partials = 0;
        nXfer = 0;
        for (uint32_t si = 0; si < numRanks_; ++si) {
            const int32_t src = sources.GetValue(si);
            int32_t excess = loads.GetValue(src) - threshold;
            if (excess <= 0) {
                break;
            }
            for (uint32_t ei = 0; ei < masters_ && excess > 0; ++ei) {
                const int32_t expert = sorted.GetValue(src * masters_ + ei);
                if (expert < 0) {
                    break;
                }
                int32_t available = global.GetValue(expert) - 1;
                while (available >= minimum && excess > 0) {
                    int32_t key = 0;
                    if (cursor < numRanks_) {
                        const int32_t dst = targets.GetValue(cursor);
                        const int32_t slack = threshold - loads.GetValue(dst);
                        if (slack >= minimum) {
                            key = slack * radix + last - dst;
                        }
                    }
                    int32_t slot = 0;
                    if (partials > 0 && remaining.GetValue(partials - 1) > key) {
                        key = remaining.GetValue(--partials);
                        slot = used.GetValue(last - (key & last));
                    } else if (key != 0) {
                        ++cursor;
                    } else {
                        return false;
                    }
                    const int32_t dst = last - (key & last);
                    const int32_t slack = key / radix;
                    const int32_t requested = excess > minimum ? excess : minimum;
                    const int32_t cap = available < slack ? available : slack;
                    const int32_t q = cap < requested ? cap : requested;
                    if (nXfer >= static_cast<int32_t>(kMaxXfer)) {
                        return false;
                    }
                    experts.SetValue(nXfer, expert);
                    owners.SetValue(nXfer, src);
                    receivers.SetValue(nXfer, dst);
                    amounts.SetValue(nXfer, q);
                    slots.SetValue(nXfer, slot);
                    ++nXfer;
                    available -= q;
                    excess -= q;
                    if (slot + 1 < static_cast<int32_t>(redundant_) && slack - q >= minimum) {
                        used.SetValue(dst, slot + 1);
                        key -= q * radix;
                        int32_t j = partials++;
                        while (j > 0 && remaining.GetValue(j - 1) > key) {
                            remaining.SetValue(j, remaining.GetValue(j - 1));
                            --j;
                        }
                        remaining.SetValue(j, key);
                    }
                }
            }
            if (excess > 0) {
                return false;
            }
        }
        return true;
    }

    template <bool Fused>
    __aicore__ inline bool TryThreshold(int32_t threshold, int32_t& nXfer)
    {
        if (redundant_ == 1 && minTokens_ >= 1) {
            return TryThresholdR1<Fused>(threshold, nXfer);
        }
        if constexpr (Fused) {
            if (minTokens_ >= 1) {
                return TryThresholdMulti(threshold, nXfer);
            }
        }
        auto globalLoads = globalBuf_.Get<int32_t>();
        auto rankLoads = rankBuf_.Get<int32_t>();
        auto excess = excessBuf_.Get<int32_t>();
        auto slack = slackBuf_.Get<int32_t>();
        auto slotUsed = slotBuf_.Get<int32_t>();
        auto exported = exportedBuf_.Get<int32_t>();
        auto sourceOrder = orderBuf_.Get<int32_t>();
        auto sorted = sortedBuf_.Get<int32_t>();
        auto candidateExpertIds = candidateExpertIdsBuf_.Get<int32_t>();
        auto workS = workSBuf_.Get<int32_t>();
        auto workT = workTBuf_.Get<int32_t>();
        auto workQ = workQBuf_.Get<int32_t>();
        auto workSlot = workSlotBuf_.Get<int32_t>();
        auto occ = occBuf_.Get<int32_t>();

        // sourceOrder is precomputed once in Process(): ordering by
        // excess(T) desc / rank-asc ties equals ordering by rankLoads desc /
        // rank-asc ties for every T (excess(T,r) = rankLoads[r] - T shares
        // one common offset). Only the O(R) init below runs per probe now.
        for (uint32_t r = 0; r < numRanks_; ++r) {
            const int32_t sum = rankLoads.GetValue(r);
            const int32_t ex = sum - threshold;
            excess.SetValue(r, ex > 0 ? ex : 0);
            const int32_t sl = threshold - sum;
            slack.SetValue(r, sl > 0 ? sl : 0);
            slotUsed.SetValue(r, 0);
        }
        nXfer = 0;
        for (uint32_t si = 0; si < numRanks_; ++si) {
            const int32_t source = sourceOrder.GetValue(si);
            if (excess.GetValue(source) <= 0) {
                continue;
            }
            const uint32_t first = static_cast<uint32_t>(source) * masters_;
            for (uint32_t ei = 0; ei < masters_; ++ei) {
                const int32_t expert = sorted.GetValue(first + ei);
                if constexpr (Fused) {
                    if (expert < 0) {
                        break;
                    }
                }
                while (excess.GetValue(source) > 0) {
                    const int32_t available = globalLoads.GetValue(expert) - exported.GetValue(expert) - 1;
                    if (available < minTokens_) {
                        break;
                    }
                    int32_t target = -1;
                    int32_t bestSlack = -1;
                    const uint32_t occBase = static_cast<uint32_t>(expert) * 2;
                    for (uint32_t r = 0; r < numRanks_; ++r) {
                        if (static_cast<int32_t>(r) == source || slotUsed.GetValue(r) >= redundant_ ||
                            slack.GetValue(r) < minTokens_) {
                            continue;
                        }
                        // one replica of this expert per rank at most
                        // (R=1: slotUsed already forbids a second replica, so
                        // the occupancy bitmap is pure overhead there)
                        if (redundant_ > 1) {
                            const uint32_t occWord = occBase + (r >> 5);
                            if (occ.GetValue(occWord) & (1u << (r & 31))) {
                                continue;
                            }
                        }
                        if (slack.GetValue(r) > bestSlack) {
                            bestSlack = slack.GetValue(r);
                            target = static_cast<int32_t>(r);
                        }
                    }
                    if (target < 0) {
                        break;
                    }
                    int32_t quota = available;
                    if (slack.GetValue(target) < quota) {
                        quota = slack.GetValue(target);
                    }
                    const int32_t srcExcess = excess.GetValue(source);
                    int32_t floorQ = srcExcess;
                    if (floorQ < minTokens_) {
                        floorQ = minTokens_;
                    }
                    if (floorQ < quota) {
                        quota = floorQ;
                    }
                    if (quota < minTokens_) {
                        break;
                    }
                    if (nXfer >= static_cast<int32_t>(kMaxXfer) ||
                        nXfer >= static_cast<int32_t>(redundant_ * numRanks_)) {
                        UndoExports(nXfer);
                        return false;
                    }
                    candidateExpertIds.SetValue(nXfer, expert);
                    workS.SetValue(nXfer, source);
                    workT.SetValue(nXfer, target);
                    workQ.SetValue(nXfer, quota);
                    workSlot.SetValue(nXfer, slotUsed.GetValue(target));
                    nXfer += 1;
                    slotUsed.SetValue(target, slotUsed.GetValue(target) + 1);
                    if (redundant_ > 1) {
                        occ.SetValue(occBase + (target >> 5),
                                     occ.GetValue(occBase + (target >> 5)) | (1u << (target & 31)));
                    }
                    exported.SetValue(expert, exported.GetValue(expert) + quota);
                    int32_t newExcess = srcExcess - quota;
                    if (newExcess < 0) {
                        slack.SetValue(source, slack.GetValue(source) + quota - srcExcess);
                        newExcess = 0;
                    }
                    excess.SetValue(source, newExcess);
                    slack.SetValue(target, slack.GetValue(target) - quota);
                }
                if (excess.GetValue(source) <= 0) {
                    break;
                }
            }
            if (excess.GetValue(source) > 0) {
                UndoExports(nXfer);
                return false;
            }
        }
        UndoExports(nXfer);
        return true;
    }

    template <bool Fused>
    __aicore__ inline bool TryThresholdR1(int32_t threshold, int32_t& nXfer)
    {
        auto globalLoads = globalBuf_.Get<int32_t>();
        auto rankLoads = rankBuf_.Get<int32_t>();
        auto sources = orderBuf_.Get<int32_t>();
        auto targets = slackBuf_.Get<int32_t>();
        auto sorted = sortedBuf_.Get<int32_t>();
        auto candidateExpertIds = candidateExpertIdsBuf_.Get<int32_t>();
        auto workS = workSBuf_.Get<int32_t>();
        auto workT = workTBuf_.Get<int32_t>();
        auto workQ = workQBuf_.Get<int32_t>();
        auto workSlot = workSlotBuf_.Get<int32_t>();
        const int32_t minimum = minTokens_;
        uint32_t targetCursor = 0;
        nXfer = 0;
        for (uint32_t si = 0; si < numRanks_; ++si) {
            const int32_t source = sources.GetValue(si);
            int32_t excess = rankLoads.GetValue(source) - threshold;
            if (excess <= 0) {
                continue;
            }
            const uint32_t first = static_cast<uint32_t>(source) * masters_;
            for (uint32_t ei = 0; ei < masters_; ++ei) {
                const int32_t expert = sorted.GetValue(first + ei);
                if constexpr (Fused) {
                    if (expert < 0) {
                        break;
                    }
                }
                // Every expert belongs to one source and is visited once.
                int32_t available = globalLoads.GetValue(expert) - 1;
                while (excess > 0) {
                    if (available < minimum) {
                        break;
                    }
                    if (targetCursor >= numRanks_) {
                        return false;
                    }
                    const int32_t target = targets.GetValue(targetCursor);
                    const int32_t slack = threshold - rankLoads.GetValue(target);
                    if (slack < minimum) {
                        // All later unused targets have no more initial slack.
                        return false;
                    }
                    int32_t quota = available;
                    if (slack < quota) {
                        quota = slack;
                    }
                    const int32_t floor = excess < minimum ? minimum : excess;
                    if (floor < quota) {
                        quota = floor;
                    }
                    if (nXfer >= static_cast<int32_t>(kMaxXfer) ||
                        nXfer >= static_cast<int32_t>(numRanks_)) {
                        return false;
                    }
                    candidateExpertIds.SetValue(nXfer, expert);
                    workS.SetValue(nXfer, source);
                    workT.SetValue(nXfer, target);
                    workQ.SetValue(nXfer, quota);
                    workSlot.SetValue(nXfer, 0);
                    ++nXfer;
                    ++targetCursor;
                    available -= quota;
                    excess -= quota;
                    // Overshoot only when excess < minimum: the new source
                    // slack stays < minimum and can never become eligible.
                    if (excess < 0) {
                        excess = 0;
                    }
                }
                if (excess <= 0) {
                    break;
                }
            }
            if (excess > 0) {
                return false;
            }
        }
        return true;
    }

    __aicore__ inline void SortRanksByExcess(AscendC::LocalTensor<int32_t> order,
                                             AscendC::LocalTensor<int32_t> excess)
    {
        for (uint32_t i = 0; i < numRanks_; ++i) {
            uint32_t best = i;
            for (uint32_t j = i + 1; j < numRanks_; ++j) {
                const int32_t a = excess.GetValue(order.GetValue(best));
                const int32_t b = excess.GetValue(order.GetValue(j));
                const int32_t ia = order.GetValue(best);
                const int32_t ib = order.GetValue(j);
                if (b > a || (b == a && ib < ia)) {
                    best = j;
                }
            }
            if (best != i) {
                const int32_t tmp = order.GetValue(i);
                order.SetValue(i, order.GetValue(best));
                order.SetValue(best, tmp);
            }
        }
    }

    __aicore__ inline void SortExpertsByLoad(AscendC::LocalTensor<int32_t> order,
                                             AscendC::LocalTensor<int32_t> loads, uint32_t n)
    {
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t best = i;
            for (uint32_t j = i + 1; j < n; ++j) {
                const int32_t a = loads.GetValue(order.GetValue(best));
                const int32_t b = loads.GetValue(order.GetValue(j));
                const int32_t ia = order.GetValue(best);
                const int32_t ib = order.GetValue(j);
                if (b > a || (b == a && ib < ia)) {
                    best = j;
                }
            }
            if (best != i) {
                const int32_t tmp = order.GetValue(i);
                order.SetValue(i, order.GetValue(best));
                order.SetValue(best, tmp);
            }
        }
    }

    __aicore__ inline void CopyLoadsTile(uint32_t e0, uint32_t tileN)
    {
        auto colTile = colTileBuf_.Get<int32_t>();
        // GM srcStride is bytes; UB dstStride is 32B blocks. dstStride=0
        // still rounds each UB row up to 32B, including a nonaligned tail.
        const uint32_t rowStride = (tileN + kCopyAlignElements - 1) / kCopyAlignElements * kCopyAlignElements;
        const uint32_t srcGap = (numExperts_ - tileN) * static_cast<uint32_t>(sizeof(int32_t));
        const uint32_t blockLen = tileN * static_cast<uint32_t>(sizeof(int32_t));
        for (uint32_t r0 = 0; r0 < numRanks_; r0 += kRankBatch) {
            uint32_t nR = numRanks_ - r0;
            if (nR > kRankBatch) {
                nR = kRankBatch;
            }
            AscendC::DataCopyExtParams p{static_cast<uint16_t>(nR), blockLen, srcGap, 0, 0};
            AscendC::DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
            AscendC::DataCopyPad(colTile[r0 * rowStride], loadsGm_[r0 * numExperts_ + e0], p, pad);
        }
    }

    template <bool Fused>
    __aicore__ inline void DecomposeLocal(AscendC::LocalTensor<int32_t> nInst,
                                          AscendC::LocalTensor<int32_t> pid0,
                                          AscendC::LocalTensor<int32_t> quota0,
                                          AscendC::LocalTensor<int32_t> alloc0,
                                          AscendC::LocalTensor<int32_t> bestE,
                                          AscendC::LocalTensor<int32_t> bestT,
                                          AscendC::LocalTensor<int32_t> bestQ,
                                          AscendC::LocalTensor<int32_t> replicaAlloc, int32_t bestN)
    {
        auto hostRem = hostRemBuf_.Get<int32_t>();
        auto remainders = tmp64Buf_.Get<int32_t>();
        auto colTile = colTileBuf_.Get<int32_t>();
        const bool sparseAllocation = Fused ||
                                      (numRanks_ == kSparseAllocationRanks && numExperts_ == kColTile && redundant_ == 1);
        // Fused routing emits entries only for replicated experts.
        if (sparseAllocation && !Fused) {
            // For nonnegative histogram counts, an expert with only its master
            // instance routes this source's entire count to that instance.
            // alloc0 is still zero from Process(); reuse the complete input
            // tile loaded for global reduction, before FlushPacked overwrites it.
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::Add(alloc0, colTile[sourceRank_ * numExperts_], alloc0, numExperts_);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        }
        // Fused reduction keeps every source row in one UB tile. Its
        // stride must match CopyLoadsTile(0, numExperts_) even above 256.
        const uint32_t tileWidth = Fused ? numExperts_ : kColTile;
        for (uint32_t e0 = 0; e0 < numExperts_; e0 += tileWidth) {
            uint32_t tileN = numExperts_ - e0;
            if (tileN > tileWidth) {
                tileN = tileWidth;
            }
            const uint32_t rowStride = (tileN + kCopyAlignElements - 1) / kCopyAlignElements * kCopyAlignElements;
            if (!sparseAllocation) {
                if (e0 > 0) {
                    // Complete prior tile's scalar reads before MTE2 reuse.
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
                }
                CopyLoadsTile(e0, tileN);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            }
            const uint32_t visits = sparseAllocation ? static_cast<uint32_t>(bestN) : tileN;
            for (uint32_t visit = 0; visit < visits; ++visit) {
                uint32_t ei = visit;
                if (sparseAllocation) {
                    const int32_t expert = bestE.GetValue(visit);
                    if constexpr (!Fused) {
                        bool seen = false;
                        for (uint32_t previous = 0; previous < visit; ++previous) {
                            if (bestE.GetValue(previous) == expert) {
                                seen = true;
                                break;
                            }
                        }
                        if (seen) {
                            continue;
                        }
                    }
                    ei = static_cast<uint32_t>(expert);
                }
                const uint32_t e = e0 + ei;
                const int32_t count = nInst.GetValue(e);
                if constexpr (Fused) {
                    // Search emits one consecutive run per expert. For a single
                    // replica, local rows fill first. The largest-remainder split
                    // of the other rows reduces to one nearest-integer division.
                    if (count == 2) {
                        const int32_t owner = pid0.GetValue(e) / static_cast<int32_t>(physicalPerRank_);
                        const int32_t peer = bestT.GetValue(visit);
                        const int32_t mainQuota = quota0.GetValue(e);
                        const int32_t spareQuota = bestQ.GetValue(visit);
                        const int32_t rows = colTile.GetValue(sourceRank_ * rowStride + ei);
                        int32_t main = 0;
                        if (static_cast<int32_t>(sourceRank_) == owner) {
                            main = rows < mainQuota ? rows : mainQuota;
                        } else if (static_cast<int32_t>(sourceRank_) == peer) {
                            main = rows > spareQuota ? rows - spareQuota : 0;
                        } else if (rows > 0) {
                            const int32_t a = mainQuota - colTile.GetValue(owner * rowStride + ei);
                            const int32_t b = spareQuota - colTile.GetValue(peer * rowStride + ei);
                            if (a > 0) {
                                // Exact halves go to the lower rank, as below.
                                const int32_t bias = (a + b - (owner > peer ? 1 : 0)) / 2;
                                main = b > 0 ? (rows * a + bias) / (a + b) : rows;
                            }
                        }
                        alloc0.SetValue(e, main);
                        replicaAlloc.SetValue(visit, rows - main);
                        continue;
                    }
                }
                if (count == 1) {
                    const int32_t host = pid0.GetValue(e) / static_cast<int32_t>(physicalPerRank_);
                    const int32_t q = quota0.GetValue(e);
                    const int32_t loadHost = colTile.GetValue(static_cast<uint32_t>(host) * rowStride + ei);
                    const int32_t loadSrc = colTile.GetValue(sourceRank_ * rowStride + ei);
                    int32_t localFill = loadHost;
                    if (localFill > q) {
                        localFill = q;
                    }
                    int32_t remMy = loadSrc;
                    int32_t myAlloc = 0;
                    if (host == static_cast<int32_t>(sourceRank_)) {
                        myAlloc = localFill;
                        remMy -= localFill;
                    }
                    if (remMy < 0) {
                        remMy = 0;
                    }
                    const int32_t remoteCap = q - localFill;
                    if (remMy > 0 && remoteCap > 0 && host != static_cast<int32_t>(sourceRank_)) {
                        myAlloc += remMy;
                    }
                    alloc0.SetValue(e, myAlloc);
                    continue;
                }
                for (uint32_t r = 0; r < numRanks_; ++r) {
                    hostRem.SetValue(r, colTile.GetValue(r * rowStride + ei));
                }
                int32_t hosts[kMaxRanks];
                int32_t remoteCap[kMaxRanks];
                int32_t myAlloc[kMaxRanks];
                int32_t quotasJ[kMaxRanks];
                hosts[0] = pid0.GetValue(e) / static_cast<int32_t>(physicalPerRank_);
                quotasJ[0] = quota0.GetValue(e);
                int32_t filled = 1;
                const int32_t firstTransfer = Fused ? static_cast<int32_t>(visit) : 0;
                const int32_t endTransfer = Fused ? firstTransfer + count - 1 : bestN;
                for (int32_t i = firstTransfer; i < endTransfer && filled < count; ++i) {
                    if (bestE.GetValue(i) == static_cast<int32_t>(e)) {
                        hosts[filled] = bestT.GetValue(i);
                        quotasJ[filled] = bestQ.GetValue(i);
                        filled += 1;
                    }
                }
                int32_t remMy = hostRem.GetValue(sourceRank_);
                for (int32_t j = 0; j < count; ++j) {
                    const int32_t quota = quotasJ[j];
                    int32_t localFill = hostRem.GetValue(hosts[j]);
                    if (localFill > quota) {
                        localFill = quota;
                    }
                    hostRem.SetValue(hosts[j], hostRem.GetValue(hosts[j]) - localFill);
                    remoteCap[j] = quota - localFill;
                    myAlloc[j] = 0;
                    if (hosts[j] == static_cast<int32_t>(sourceRank_)) {
                        myAlloc[j] += localFill;
                        remMy -= localFill;
                    }
                }
                if (remMy < 0) {
                    remMy = 0;
                }
                int32_t totalRemote = 0;
                for (int32_t j = 0; j < count; ++j) {
                    totalRemote += remoteCap[j];
                }
                if (remMy > 0 && totalRemote > 0) {
                    int32_t assigned = 0;
                    for (int32_t j = 0; j < count; ++j) {
                        remainders.SetValue(j, -1);
                    }
                    for (int32_t j = 0; j < count; ++j) {
                        if (hosts[j] == static_cast<int32_t>(sourceRank_) || remoteCap[j] <= 0) {
                            continue;
                        }
                        const int32_t scaled = remMy * remoteCap[j];
                        const int32_t share = scaled / totalRemote;
                        myAlloc[j] += share;
                        remainders.SetValue(j, scaled % totalRemote);
                        assigned += share;
                    }
                    int32_t leftover = remMy - assigned;
                    while (leftover > 0) {
                        int32_t best = -1;
                        for (int32_t j = 0; j < count; ++j) {
                            if (hosts[j] == static_cast<int32_t>(sourceRank_) || remainders.GetValue(j) < 0) {
                                continue;
                            }
                            if (best < 0 || remainders.GetValue(j) > remainders.GetValue(best) ||
                                (remainders.GetValue(j) == remainders.GetValue(best) &&
                                 (hosts[j] < hosts[best] || (hosts[j] == hosts[best] && j < best)))) {
                                best = j;
                            }
                        }
                        if (best < 0) {
                            break;
                        }
                        myAlloc[best] += 1;
                        remainders.SetValue(best, -1);
                        leftover -= 1;
                    }
                }
                alloc0.SetValue(e, myAlloc[0]);
                int32_t slot = 1;
                for (int32_t i = firstTransfer; i < endTransfer; ++i) {
                    if (bestE.GetValue(i) == static_cast<int32_t>(e)) {
                        replicaAlloc.SetValue(i, myAlloc[slot]);
                        slot += 1;
                    }
                }
                if constexpr (Fused) {
                    visit = static_cast<uint32_t>(endTransfer - 1);
                }
            }
        }
    }

    AscendC::TPipe* pipe_;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> globalBuf_, rankBuf_, excessBuf_, slackBuf_, slotBuf_;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> exportedBuf_, orderBuf_, expertOrderBuf_;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> bestEBuf_, bestSBuf_, bestTBuf_, bestQBuf_;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> candidateExpertIdsBuf_, workSBuf_, workTBuf_, workQBuf_;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> workSlotBuf_, bestSlotBuf_, occBuf_;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> nInstBuf_, afterBuf_;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> hostRemBuf_, tmp64Buf_, rowBuf_, alloc0Buf_, sortedBuf_, colTileBuf_;
    AscendC::GlobalTensor<int32_t> loadsGm_, nTransfersGm_, xferExpertGm_, xferSrcGm_, xferTgtGm_, xferQuotaGm_;
    AscendC::GlobalTensor<int32_t> nInstGm_, physicalIdsGm_, quotasGm_, localAllocGm_;
    AscendC::GlobalTensor<int32_t> rankBeforeGm_, rankAfterGm_, thresholdGm_;
    uint32_t numRanks_ = 0;
    uint32_t numExperts_ = 0;
    uint32_t sourceRank_ = 0;
    uint32_t balanceMilli_ = 1100;
    uint32_t masters_ = 0;
    uint32_t physicalPerRank_ = 0;
    uint32_t instStride_ = 0;
    int32_t minTokens_ = 1;
    uint32_t redundant_ = 1;
};

}  // namespace
