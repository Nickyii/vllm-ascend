// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
#pragma once

#include "realtime_eplb_solve.h"

namespace vllm_ascend::mega {
using namespace AscendC;

constexpr uint32_t kDescriptorBytes = 512;
constexpr uint32_t kPackedChunk = 2048;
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

// Keep at least the native fraction of *rows* in the first activation
// pass. A hot leading expert can reach that budget before the nominal
// group boundary. Walk only the suffix and never postpone the original
// boundary. AIC and AIV already use this same local receive table.
template <typename Counts>
__aicore__ inline uint32_t ActivationBoundary(Counts& counts, uint32_t ranks, uint32_t groups,
                                              uint32_t nominal, uint32_t total)
{
    if (nominal < 3 || nominal >= groups || total == 0) {
        return nominal;
    }
    const uint32_t tailBudget = total * (groups - nominal);
    const uint32_t base = (ranks - 1) * groups;
    uint32_t boundary = nominal;
    uint32_t suffix = 0;
    for (uint32_t i = groups - 1; i >= 2; --i) {
        suffix += counts.GetValue(base + i);
        if (suffix * groups > tailBudget) {
            break;
        }
        if (i < boundary) {
            boundary = i;
        }
    }
    return boundary;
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
    bool packed{false};
    bool receive{false};
    bool primaryLayout{false};
    uint32_t sendExpert, sendTarget, notifyTarget, stripeId, stripeSize;
    GM_ADDR ids;
    GM_ADDR xMask{nullptr};
    GM_ADDR shardCounts{nullptr};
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
        // During balanced execution lane zero owns the sequential solver.
        // Keep the other shards live in their own UB across planning.
        const uint32_t first = active == nullptr ? 0 : 1;
        const uint32_t batch = rows / (lanes - first);
        const uint32_t extra = rows % (lanes - first);
        const uint32_t shard = lane < first ? 0 : lane - first;
        begin = shard * batch + (shard < extra ? shard : extra);
        end = lane < first ? 0 : begin + batch + (shard < extra);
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

    // Pair disjoint halves, retaining the middle row at odd lengths.
    // All rows are aligned because the number of experts is EP-aligned.
    __aicore__ inline void SumRows(const LocalTensor<int32_t>& parts, uint32_t length)
    {
        while (length > 1) {
            const uint32_t next = (length + 1) / 2;
            Add(parts, parts, parts[next * experts], (length - next) * experts);
            PipeBarrier<PIPE_V>();
            length = next;
        }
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
            SumRows(parts, lanes);
            Fence<HardEvent::V_MTE3>();
            DataCopy(Global<int32_t>(Loads(lane))[rank * experts], parts, experts);
        }
        Rendezvous(0);
    }

    __aicore__ inline void Solve()
    {
        TPipe pipe;
        RealtimeEplbSolve solver(&pipe);
        solver.Init(Loads(rank), count, expert, src, dst, dst + kControlStride, instances, physical,
                    physical + experts * ranks, allocation, dst + 2 * kControlStride, dst + 3 * kControlStride,
                    dst + 4 * kControlStride, ranks, experts, rank, 1100, minTokens, 1);
        solver.Process<true>(packed ? resident : nullptr);
        PipeBarrier<PIPE_ALL>();
        gm_dcci(count);
        pipe.Destroy();
    }

    // UB scratch for at most 64 AIV shards, 16 ranks and 512 logical
    // experts. The 16 KiB prefix offset leaves room for the route tiles.
    static constexpr uint32_t kTotals = 16384 + 64 * 512 * sizeof(int32_t);
    static constexpr uint32_t kBins = kTotals + 16 * 512 * sizeof(int32_t);
    static constexpr uint32_t kValid = kBins + 4096;
    static_assert(kValid + 1024 <= 192 * 1024);

    // The primary location never depends on Solve. Only the experts that
    // could lend at least one full quota can need a correction afterwards.
    __aicore__ inline uint32_t PrepareRoutes()
    {
        if (end == begin) {
            return 0;
        }
        auto routes = Local<int32_t>(0, 1024);
        auto masks = Local<uint8_t>(4096, 1024);
        auto pending = Local<int32_t>(12288, 1024);
        auto prefix = Local<int32_t>(16384, lanes * experts);
        auto totals = Local<int32_t>(kTotals, ranks * experts);
        auto bins = Local<int32_t>(kBins, experts + ranks);
        auto valid = Local<uint8_t>(kValid, 1024);
        if (shardCounts != nullptr) {
            Duplicate(bins, 0, experts + ranks);
            if (xMask != nullptr) {
                EplbCopyU8Gm2Ub(valid, Global<uint8_t>(xMask)[begin], end - begin);
            }
        }
        DataCopy(prefix, Global<int32_t>(partial), lane * experts);
        DataCopy(totals, Global<int32_t>(Loads(rank)), ranks * experts);
        Fence<HardEvent::MTE2_V>();
        SumRows(prefix, lane);
        SumRows(totals, ranks);
        Fence<HardEvent::V_S>();
        uint32_t size = 0;
        for (uint32_t i = 0; i < end - begin; ++i) {
            const bool active = masks.GetValue(i) != 0;
            const bool countRow = shardCounts != nullptr && (xMask == nullptr || valid.GetValue(i) != 0);
            for (uint32_t k = 0; k < topK; ++k) {
                const uint32_t pos = i * topK + k;
                const uint32_t e = routes.GetValue(pos);
                if (e >= experts) {
                    continue;
                }
                const uint32_t primary = e + e / masters;
                routes.SetValue(pos, primary);
                // Keep the original logical histogram alive until the global
                // decision. Mixed shards may have valid decode rows that did
                // not participate in placement.
                if (primaryLayout && shardCounts != nullptr && countRow != active) {
                    auto local = Local<int32_t>(8192, experts);
                    local.SetValue(e, local.GetValue(e) + (countRow ? 1 : -1));
                }
                if (countRow) {
                    bins.SetValue(primary, bins.GetValue(primary) + 1);
                }
                if (active && totals.GetValue(e) > static_cast<int32_t>(minTokens)) {
                    pending.SetValue(size++, (e << kFusedIdBits) | pos);
                }
            }
        }
        return size;
    }

    __aicore__ inline void FinishRoutes(uint32_t size)
    {
        const uint32_t width = primaryLayout ? experts : experts + ranks;
        auto bins = Local<int32_t>(kBins, experts + ranks);
        if (end == begin) {
            if (shardCounts != nullptr && lane > 0) {
                Duplicate(bins, 0, experts + ranks);
                Fence<HardEvent::V_MTE3>();
                DataCopy(Global<int32_t>(shardCounts)[(lane - 1) * width], bins, width);
                PipeBarrier<PIPE_ALL>();
            }
            return;
        }
        auto routes = Local<int32_t>(0, 1024);
        if (size != 0) {
            auto pending = Local<int32_t>(12288, 1024);
            auto prefix = Local<int32_t>(16384, lanes * experts);
            const uint32_t words = experts + 2 * ranks;
            auto table = Local<int32_t>(kTotals, words);
            DataCopy(table, Global<int32_t>(reinterpret_cast<GM_ADDR>(instances)), words);
            Fence<HardEvent::MTE2_S>();
            for (uint32_t i = 0; i < size; ++i) {
                const int32_t record = pending.GetValue(i);
                const uint32_t e = record >> kFusedIdBits;
                const uint32_t start = table.GetValue(e);
                if (start <= 1) {
                    continue;
                }
                const int32_t pos = prefix.GetValue(e);
                prefix.SetValue(e, pos + 1);
                for (uint32_t j = start; j < words; ++j) {
                    const int32_t entry = table.GetValue(j);
                    if (pos < (entry >> kFusedIdBits)) {
                        const uint32_t item = record & kFusedIdMask;
                        const uint32_t dest = entry & kFusedIdMask;
                        if (shardCounts != nullptr && j != start &&
                            (xMask == nullptr || Local<uint8_t>(kValid, 1024).GetValue(item / topK) != 0)) {
                            const uint32_t primary = routes.GetValue(item);
                            bins.SetValue(primary, bins.GetValue(primary) - 1);
                            bins.SetValue(dest, bins.GetValue(dest) + 1);
                        }
                        routes.SetValue(item, dest);
                        break;
                    }
                }
            }
        }
        Fence<HardEvent::S_MTE3>();
        if (shardCounts != nullptr) {
            auto published = primaryLayout ? Local<int32_t>(8192, experts) : bins;
            DataCopy(Global<int32_t>(shardCounts)[(lane - 1) * width], published, width);
        }
        EplbCopyUb2Gm(Global<int32_t>(mapped)[begin * topK], routes, (end - begin) * topK);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void MapPrimary()
    {
        if (end == begin) {
            return;
        }
        auto routes = Local<int32_t>(0, 1024);
        const uint32_t size = (end - begin) * topK;
        EplbCopyGm2Ub(routes, Global<int32_t>(ids)[begin * topK], size);
        Fence<HardEvent::MTE2_S>();
        for (uint32_t i = 0; i < size; ++i) {
            const uint32_t e = routes.GetValue(i);
            if (e < experts) {
                routes.SetValue(i, e + e / masters);
            }
        }
        FinishRoutes(0);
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
        // Each packed byte holds two INT4 values. The two FP32 bias
        // vectors must become visible with the weights and INT64 scales.
        const uint32_t first = packed ? hidden * width / 2 : hidden * width;
        uint32_t sizes[6] = {first, first / 2, width * 8, hidden * 8, width * 4, hidden * 4};
        for (uint32_t i = 0; i < (packed ? 6U : 4U); ++i) {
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
        // A mixed shared projection can bind the placement object before
        // Solve selects the synchronous fallback. It has no deferred copies
        // or completion signals left for the dispatch loop.
        fanout = 0;
        receive = false;
        PipeBarrier<PIPE_ALL>();
        SyncAll<true>();
    }

    // Stage a packed spare one group before use. Its token rows can then
    // use the full AIV team, including the lanes that filled the spare.
    __aicore__ inline uint32_t ReceiveGroup() const
    {
        return (packed && masters > slices + 1) ? masters - 1 : masters;
    }

    __aicore__ inline bool Moving(uint32_t group) const
    {
        return (fanout != 0 && group > 0 && group <= slices) || (receive && group == ReceiveGroup());
    }

    // Only non-token lanes borrow the low 64 KiB of UB. INT8 dispatch
    // owns two ping-pong credits across groups. INT4 preprocessing owns
    // its events inside the token lanes, so no credits exist here.
    __aicore__ inline void Transfer(uint32_t group)
    {
        if (lane < ranks || !Moving(group)) {
            return;
        }
        const bool push = group <= slices;
        if (!packed) {
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        }
        if (push) {
            CopyExpert(sendExpert, sendTarget, true, stripeId + (group - 1) * stripeSize, stripeSize * slices);
        } else {
            auto flag = reinterpret_cast<__gm__ int64_t*>(Window(rank) + kControlStride * kCacheLine);
            gm_signal_wait_until_eq_for_barrier(flag, static_cast<int64_t>(epoch));
            CopyExpert(masters, rank, false, lane - ranks, lanes - ranks);
        }
        PipeBarrier<PIPE_ALL>();
        if (!packed) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        }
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
            MapPrimary();
            SyncAll<true>();
            return;
        }
        Histogram();
        uint32_t pending = 0;
        if (lane == 0) {
            Solve();
        } else {
            pending = PrepareRoutes();
        }
        SyncAll<true>();
        auto plan = Local<int32_t>(86016, kControlStride * 4);
        DataCopy(plan, Global<int32_t>(reinterpret_cast<GM_ADDR>(count)), kControlStride * 4);
        Fence<HardEvent::MTE2_S>();
        const bool moved = plan.GetValue(0) > 0;
        primaryLayout = primaryLayout && !moved;
        FinishRoutes(moved ? pending : 0);
        if (!moved) {
            SyncAll<true>();
            return;
        }
        Move();
    }
};
} // namespace vllm_ascend::mega
