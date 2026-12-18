// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
// Included inside the verified private MoePermutePrologue class. Only
// prefill planning creates this payload. The solver lane has no token
// shard. Quantization buffers are unused at this point.
void LoadRealtimeCounts(AscendC::GlobalTensor<int32_t> const& mapped,
                        AscendC::GlobalTensor<int32_t>& counts, int64_t first, int64_t rows,
                        AscendC::DataCopyExtParams& copy)
{
    const uint32_t width = params_.alignedNumExperts;
    const uint32_t shards = coreNum - 1;
    const uint32_t before = coreIdx == 0 ? 0 : coreIdx - 1;
    // The caller caps this table at 128 KiB. Reserve the low 32 KiB
    // for topkIds and count vectors and the high 32 KiB for route caches.
    auto table = AscendC::LocalTensor<int32_t>(AscendC::TPosition::VECCALC, 32768, shards * width);
    AscendC::GlobalTensor<int32_t> bins;
    bins.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params_.eplbCounts));
    if (rows > 0) {
        AscendC::DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
        AscendC::DataCopyPad(topkIds, mapped[first * params_.numTopk], copy, pad);
    }
    AscendC::DataCopy(table, bins, shards * width);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    // Reduce the exclusive prefix and the remaining suffix separately.
    for (uint32_t part = 0; part < 2; ++part) {
        const uint32_t start = part == 0 ? 0 : before * width;
        uint32_t length = part == 0 ? before : shards - before;
        while (length > 1) {
            const uint32_t next = (length + 1) / 2;
            AscendC::Add(table[start], table[start], table[start + next * width], (length - next) * width);
            AscendC::PipeBarrier<PIPE_V>();
            length = next;
        }
    }
    if (before == 0) {
        AscendC::Duplicate<int32_t>(prefixExpertCount, 0, width);
    } else {
        AscendC::DataCopy(prefixExpertCount, table, width);
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(totalExpertCount, prefixExpertCount, table[before * width], width);
    // A compact exchange publishes the boundaries after offsets are built.
    // No reader needs this rank's full count row on that path.
    if (coreIdx == 0 && !params_.compactCounts) {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(counts, totalExpertCount, width);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

// Core zero owns no tokens. Its pre-scatter offsets are the common
// exclusive prefix. Reserve a leading zero so any receiver needs only
// group_count + 1 successive boundaries, even when its first group is 0.
CATLASS_DEVICE
void PublishRealtimeEnds(GM_ADDR workspace)
{
    const uint32_t width = params_.alignedNumExperts;
    auto ends = AscendC::LocalTensor<int32_t>(AscendC::TPosition::VECCALC, 32768, width + 8);
    AscendC::Duplicate<int32_t>(ends, 0, 8);
    AscendC::Add(ends[8], tokenPerExpertOffset, totalExpertCount, width);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::GlobalTensor<int32_t> row;
    row.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace));
    AscendC::DataCopy(row, ends, width + 8);
    AscendC::PipeBarrier<PIPE_ALL>();
}
