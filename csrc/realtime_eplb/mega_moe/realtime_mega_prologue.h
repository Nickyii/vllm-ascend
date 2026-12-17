// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
#pragma once

#include "realtime_eplb_solve.h"

namespace vllm_ascend::mega {
using namespace AscendC;

constexpr uint32_t kDescriptorBytes = 512;
constexpr uint32_t kCopyTile = 32 * 1024;
constexpr uint32_t kPhaseBytes = 1 << 20;
constexpr uint32_t kCacheLine = 64;
constexpr uint32_t kControlStride = 32;  // int32 words per transfer column
// Too few vector cores per remote target can stall an entire dispatch group.
// Keep at least eight writers per active peer on the overlap path.
constexpr uint32_t kMinPeerWriters = 8;

template <typename T>
__aicore__ inline GlobalTensor<T> Global(GM_ADDR p)
{
    GlobalTensor<T> data;
    data.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(p));
    return data;
}

template <typename T>
__aicore__ inline LocalTensor<T> Local(uint32_t offset, uint32_t size)
{
    return LocalTensor<T>(TPosition::VECCALC, offset, size);
}

template <HardEvent event>
__aicore__ inline void Fence()
{
    SetFlag<event>(EVENT_ID0);
    WaitFlag<event>(EVENT_ID0);
}

// The native A3 kernel owns both ends of its KFC window. Reserve a disjoint
// area between its activation/result payload and its tail counters. All ranks
// use an identical offset, including ranks with no active prefill tokens.
struct Prologue {
    HcclShmem<false> peers;
    uint32_t lane, lanes, rank, ranks, rows, topK, experts, masters, hidden, width;
    uint32_t begin, end, minTokens;
    uint64_t epoch, windowOffset;
    uint32_t slices{0}, fanout{0};
    bool receive{false};
    uint32_t sendExpert, sendTarget, notifyTarget, stripeId, stripeSize;
    GM_ADDR ids;
    GM_ADDR prefill;
    GM_ADDR descriptors;
    GM_ADDR partial;
    GM_ADDR mapped;
    GM_ADDR resident;
    __gm__ int32_t* count;
    __gm__ int32_t* expert;
    __gm__ int32_t* src;
    __gm__ int32_t* dst;
    __gm__ int32_t* instances;
    __gm__ int32_t* physical;
    __gm__ int32_t* allocation;

    __aicore__ inline void Init(GM_ADDR context, GM_ADDR logical, GM_ADDR active, GM_ADDR lists,
                                GM_ADDR scratch, GM_ADDR tags, const MegaMoeA2A3TilingData& t,
                                uint32_t minimum, uint64_t step, uint64_t offset)
    {
        peers.initShmem(reinterpret_cast<__gm__ Mc2Aclnn::Mc2MoeContext*>(context));
        rank = peers.Rank();
        ranks = t.worldSize;
        lane = get_block_idx() + get_subblockid() * get_block_num();
        lanes = get_block_num() * get_subblockdim();
        rows = t.M;
        topK = t.topK;
        hidden = t.K;
        width = t.N;
        masters = t.expertPerRank - 1;
        experts = masters * ranks;
        minTokens = minimum;
        epoch = step;
        windowOffset = offset;
        ids = logical;
        prefill = active;
        descriptors = lists;
        resident = tags;
        begin = rows * lane / lanes;
        end = rows * (lane + 1) / lanes;
        mapped = scratch;
        partial = scratch + (1 << 16);
        count = reinterpret_cast<__gm__ int32_t*>(scratch + (1 << 18));
        expert = count + kControlStride;
        src = expert + kControlStride;
        dst = src + kControlStride;
        instances = count + 8 * kControlStride;
        physical = instances + experts;
        allocation = physical + 2 * experts * ranks;
    }

    __aicore__ inline GM_ADDR Window(uint32_t peer)
    {
        return peers(peer) + windowOffset;
    }

    __aicore__ inline void Rendezvous(uint32_t phase)
    {
        // Dedicated epochs never advance the native MegaMoE barrier state.
        PipeBarrier<PIPE_ALL>();
        SyncAll<true>();
        if (lane < ranks) {
            uint32_t base = phase * kControlStride * kCacheLine;
            auto signal = reinterpret_cast<__gm__ int64_t*>(Window(lane) + base + rank * kCacheLine);
            auto local = reinterpret_cast<__gm__ int64_t*>(Window(rank) + base + lane * kCacheLine);
            gm_store(signal, static_cast<int64_t>(epoch));
            gm_dcci(signal);
            gm_signal_wait_until_eq_for_barrier(local, static_cast<int64_t>(epoch));
        }
        SyncAll<true>();
    }

    __aicore__ inline GM_ADDR Loads(uint32_t peer)
    {
        return Window(peer) + 2 * kControlStride * kCacheLine;
    }

    __aicore__ inline void Histogram()
    {
        auto routes = Local<int32_t>(0, 1024);
        auto masks = Local<uint8_t>(4096, 1024);
        auto histogram = Local<int32_t>(8192, experts);
        Duplicate(histogram, 0, experts);
        if (end > begin) {
            EplbCopyGm2Ub(routes, Global<int32_t>(ids)[begin * topK], (end - begin) * topK);
            EplbCopyU8Gm2Ub(masks, Global<uint8_t>(prefill)[begin], end - begin);
        }
        Fence<HardEvent::V_S>();
        Fence<HardEvent::MTE2_S>();
        for (uint32_t i = 0; i < end - begin; ++i) {
            if (masks.GetValue(i) == 0) {
                continue;
            }
            for (uint32_t k = 0; k < topK; ++k) {
                uint32_t e = routes.GetValue(i * topK + k);
                if (e < experts) {
                    histogram.SetValue(e, histogram.GetValue(e) + 1);
                }
            }
        }
        Fence<HardEvent::S_MTE3>();
        DataCopy(Global<int32_t>(partial)[lane * experts], histogram, experts);
        PipeBarrier<PIPE_ALL>();
        SyncAll<true>();
        if (lane < ranks) {
            // Each sender owns one aligned row at every destination. Reuse
            // the shard counts below to index each route within its expert.
            auto parts = Local<int32_t>(16384, lanes * experts);
            DataCopy(parts, Global<int32_t>(partial), lanes * experts);
            Fence<HardEvent::MTE2_V>();
            for (uint32_t j = 1; j < lanes; ++j) {
                Add(parts, parts, parts[j * experts], experts);
                PipeBarrier<PIPE_V>();
            }
            Fence<HardEvent::V_MTE3>();
            DataCopy(Global<int32_t>(Loads(lane))[rank * experts], parts, experts);
        }
        Rendezvous(0);
    }

    __aicore__ inline void Solve()
    {
        if (lane == 0) {
            TPipe pipe;
            RealtimeEplbSolve solver(&pipe);
            solver.Init(Loads(rank), count, expert, src, dst, dst + kControlStride, instances, physical,
                        physical + experts * ranks, allocation, dst + 2 * kControlStride, dst + 3 * kControlStride,
                        dst + 4 * kControlStride, ranks, experts, rank, 1100, minTokens, 1);
            solver.Process<true>();
            PipeBarrier<PIPE_ALL>();
            gm_dcci(count);
            pipe.Destroy();
        }
        SyncAll<true>();
    }

    __aicore__ inline void Reroute(bool balance)
    {
        if (end == begin) {
            return;
        }
        auto routes = Local<int32_t>(0, 1024);
        auto masks = Local<uint8_t>(4096, 1024);
        auto occurrence = Local<int32_t>(8192, experts);
        auto parts = Local<int32_t>(16384, lanes * experts);
        // At most one header per logical expert plus a master and
        // destination per transfer. Only multi-instance headers are used.
        const uint32_t words = experts + 2 * ranks;
        auto n = Local<int32_t>(98304, words);
        auto size = (end - begin) * topK;
        EplbCopyGm2Ub(routes, Global<int32_t>(ids)[begin * topK], size);
        if (balance) {
            EplbCopyU8Gm2Ub(masks, Global<uint8_t>(prefill)[begin], end - begin);
            if (lane > 0) {
                DataCopy(parts, Global<int32_t>(partial), lane * experts);
            }
            DataCopy(n, Global<int32_t>(reinterpret_cast<GM_ADDR>(instances)), words);
            Duplicate(occurrence, 0, experts);
            Fence<HardEvent::MTE2_V>();
            for (uint32_t i = 0; i < lane; ++i) {
                Add(occurrence, occurrence, parts[i * experts], experts);
                PipeBarrier<PIPE_V>();
            }
            Fence<HardEvent::V_S>();
        }
        Fence<HardEvent::MTE2_S>();
        for (uint32_t i = 0; i < size; ++i) {
            uint32_t e = routes.GetValue(i);
            if (e >= experts) {
                continue;
            }
            int32_t pid = e + e / masters;
            if (balance && masks.GetValue(i / topK) && n.GetValue(e) > 1) {
                int32_t pos = occurrence.GetValue(e);
                occurrence.SetValue(e, pos + 1);
                const uint32_t start = n.GetValue(e);
                for (uint32_t j = start; j < words; ++j) {
                    const int32_t entry = n.GetValue(j);
                    if (pos < (entry >> kFusedIdBits)) {
                        pid = entry & kFusedIdMask;
                        break;
                    }
                }
            }
            routes.SetValue(i, pid);
        }
        Fence<HardEvent::S_MTE3>();
        EplbCopyUb2Gm(Global<int32_t>(mapped)[begin * topK], routes, size);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void CopyRow(GM_ADDR from, GM_ADDR to, uint32_t bytes, uint32_t worker, uint32_t group)
    {
        // Alternate two UB tiles. A row can be read before the previous
        // remote write completes, but never reuse an in-flight UB tile.
        const uint32_t step = group * kCopyTile;
        uint32_t offset = worker * kCopyTile;
        if (offset >= bytes) {
            return;
        }
        auto src = Global<uint8_t>(from);
        auto dstView = Global<uint8_t>(to);
        uint32_t i = 0;
        for (; offset < bytes; offset += step, ++i) {
            auto id = (i & 1) == 0 ? EVENT_ID0 : EVENT_ID1;
            auto buf = Local<uint8_t>((i & 1) * kCopyTile, kCopyTile);
            uint32_t n = bytes - offset < kCopyTile ? bytes - offset : kCopyTile;
            if (i >= 2) {
                WaitFlag<HardEvent::MTE3_MTE2>(id);
            }
            DataCopy(buf, src[offset], n);
            SetFlag<HardEvent::MTE2_MTE3>(id);
            WaitFlag<HardEvent::MTE2_MTE3>(id);
            DataCopy(dstView[offset], buf, n);
            if (offset + 2 * step < bytes) {
                SetFlag<HardEvent::MTE3_MTE2>(id);
            }
        }
        Fence<HardEvent::MTE3_MTE2>();
    }

    __aicore__ inline void CopyExpert(uint32_t index, uint32_t peer, bool push, uint32_t worker, uint32_t group)
    {
        GM_ADDR slot = Window(peer) + kPhaseBytes;
        uint32_t sizes[4] = {hidden * width, hidden * (width / 2), width * 8, hidden * 8};
        for (uint32_t i = 0; i < 4; ++i) {
            GM_ADDR row = GetTensorAddr<uint8_t>(index, descriptors + i * kDescriptorBytes);
            CopyRow(push ? row : slot, push ? slot : row, sizes[i], worker, group);
            slot += sizes[i];
        }
    }

    __aicore__ inline void Move()
    {
        auto plan = Local<int32_t>(86016, kControlStride * 4);
        auto tags = Local<int32_t>(69632, ranks);
        auto send = Local<int32_t>(70016, ranks);
        DataCopy(tags, Global<int32_t>(resident), ranks);
        Fence<HardEvent::MTE2_S>();
        int32_t transfers = plan.GetValue(0);
        bool changed = false;
        // Solve and the pre-update tags agree across the group. Make the
        // same decision on every rank before any rank can wait for a peer.
        // Count cold sends only. This array is private to each AIV.
        uint32_t coldPerOwner[kControlStride] = {};
        for (int32_t i = 0; i < transfers; ++i) {
            int32_t e = plan.GetValue(kControlStride + i);
            uint32_t owner = plan.GetValue(2 * kControlStride + i);
            uint32_t target = plan.GetValue(3 * kControlStride + i);
            if (tags.GetValue(target) != e) {
                changed = true;
                if (slices && ++coldPerOwner[owner] * kMinPeerWriters > lanes - ranks) {
                    slices = 0;
                }
                if (owner == rank) {
                    send.SetValue(fanout++, i);
                }
                receive |= target == rank;
                tags.SetValue(target, e);
            }
        }
        if (slices != 0) {
            // Capture the plan in per-core scalars before native dispatch
            // reuses UB. Only the first EP lanes fetch per-source tokens.
            if (lane < fanout) {
                notifyTarget = plan.GetValue(3 * kControlStride + send.GetValue(lane));
            }
            if (lane >= ranks && fanout != 0) {
                const uint32_t worker = lane - ranks;
                const uint32_t link = worker % fanout;
                const uint32_t index = send.GetValue(link);
                sendExpert = plan.GetValue(kControlStride + index) % masters;
                sendTarget = plan.GetValue(3 * kControlStride + index);
                stripeId = worker / fanout;
                stripeSize = (lanes - ranks + fanout - 1 - link) / fanout;
            }
            // State is private to one stream. The next use of these tags
            // follows completion of this kernel, including the last group.
            PipeBarrier<PIPE_ALL>();
            SyncAll<true>();
            if (lane == 0 && changed) {
                Fence<HardEvent::S_MTE3>();
                DataCopy(Global<int32_t>(resident), tags, ranks);
            }
            PipeBarrier<PIPE_ALL>();
            return;
        }
        if (fanout != 0) {
            // Stripe the AIVs over outgoing links, including remainders
            // when the number of lanes is not a multiple of the fan-out.
            uint32_t link = lane % fanout;
            uint32_t index = send.GetValue(link);
            uint32_t e = plan.GetValue(kControlStride + index);
            uint32_t target = plan.GetValue(3 * kControlStride + index);
            CopyExpert(e % masters, target, true, lane / fanout, (lanes + fanout - link - 1) / fanout);
        }
        // No lane may publish updated tags before all lanes have read the
        // old vector. Release only the receivers whose weights changed.
        PipeBarrier<PIPE_ALL>();
        SyncAll<true>();
        if (lane < fanout) {
            uint32_t target = plan.GetValue(3 * kControlStride + send.GetValue(lane));
            auto flag = reinterpret_cast<__gm__ int64_t*>(Window(target) + kControlStride * kCacheLine);
            gm_store(flag, static_cast<int64_t>(epoch));
            gm_dcci(flag);
        }
        if (receive) {
            if (lane == 0) {
                auto flag = reinterpret_cast<__gm__ int64_t*>(Window(rank) + kControlStride * kCacheLine);
                gm_signal_wait_until_eq_for_barrier(flag, static_cast<int64_t>(epoch));
            }
            SyncAll<true>();
            CopyExpert(masters, rank, false, lane, lanes);
        }
        if (lane == 0 && changed) {
            Fence<HardEvent::S_MTE3>();
            DataCopy(Global<int32_t>(resident), tags, ranks);
        }
        PipeBarrier<PIPE_ALL>();
        SyncAll<true>();
    }

    // These hooks run only in the audited single-round INT8 receive
    // loop. Drain and restore its two ping-pong credits before borrowing
    // the lower 64 KiB of UB. The route tables at the UB tail stay live.
    __aicore__ inline void Transfer(uint32_t group)
    {
        if (lane < ranks) {
            return;
        }
        const bool push = fanout && group > 0 && group <= slices;
        const bool pull = receive && group == masters;
        if (!push && !pull) {
            return;
        }
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        if (push) {
            CopyExpert(sendExpert, sendTarget, true, stripeId + (group - 1) * stripeSize, stripeSize * slices);
        } else {
            auto flag = reinterpret_cast<__gm__ int64_t*>(Window(rank) + kControlStride * kCacheLine);
            gm_signal_wait_until_eq_for_barrier(flag, static_cast<int64_t>(epoch));
            CopyExpert(masters, rank, false, lane - ranks, lanes - ranks);
        }
        PipeBarrier<PIPE_ALL>();
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    }

    __aicore__ inline void Publish(uint32_t group)
    {
        // Dispatch has already synchronized all AIV writers. Every send
        // finishes before any destination is allowed to wait for its spare.
        if (group == slices && lane < fanout) {
            auto flag = reinterpret_cast<__gm__ int64_t*>(Window(notifyTarget) + kControlStride * kCacheLine);
            gm_store(flag, static_cast<int64_t>(epoch));
            gm_dcci(flag);
        }
    }

    __aicore__ inline void Run()
    {
        if (prefill == nullptr) {
            Reroute(false);
            SyncAll<true>();
            return;
        }
        Histogram();
        Solve();
        auto plan = Local<int32_t>(86016, kControlStride * 4);
        DataCopy(plan, Global<int32_t>(reinterpret_cast<GM_ADDR>(count)), kControlStride * 4);
        Fence<HardEvent::MTE2_S>();
        if (plan.GetValue(0) == 0) {
            Reroute(false);
            SyncAll<true>();
            return;
        }
        Reroute(true);
        Move();
    }
};
} // namespace vllm_ascend::mega
