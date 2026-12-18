// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
// Included inside the verified private A3 MegaMoE class. This decision
// must be identical for all ranks. The layout and dispatch protocol are
// set by the communicator, never by the local number of valid tokens.
CATLASS_DEVICE
bool UseRealtimeEnds(Params const& params) const
{
    return std::is_same_v<ElementB, AscendC::int4b_t> && !DedupOn_ && !BatchedDispatch && !MASK_ROUTING &&
           params.eplbCounts != nullptr && params.ptrMaskBuffer == nullptr && params.EP <= coreNum;
}

// Only the single-chunk prefill path owns the count workspace.
// Each AIV covers one peer. Publish after the existing scatter fence:
// the packet signals availability of both offsets and token data.
CATLASS_DEVICE
void ExchangeRealtimeEnds(Params const& params, int32_t rank)
{
    const uint32_t peer = coreIdx;
    if (peer < params.EP) {
        const uint32_t groups = params.expertPerRank;
        // Eight int32 words form one DMA block. A leading zero precedes
        // expert 0. Each destination reads its left boundary as well.
        constexpr uint32_t blockWords = 32 / sizeof(int32_t);
        const uint32_t words = AlignUp(groups + 1U, blockWords);
        constexpr int32_t ready = 0x800000;
        auto packet = resource.ubBuf.template GetBufferByByte<int32_t>(0);
        auto counts = packet[words];
        auto starts = packet[2 * words];
        AscendC::GlobalTensor<int32_t> row;
        row.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspaceInfo.ptrPermuteCounts));
        AscendC::DataCopyPad(packet, row[blockWords - 1 + peer * groups],
            {1, static_cast<uint16_t>((groups + 1) * sizeof(int32_t)), 0, 0},
            {true, 0, static_cast<uint8_t>(words - groups - 1), 0});
        SyncEvent<AscendC::HardEvent::MTE2_V>();
        AscendC::Adds(packet, packet, ready, words);
        if (peer != static_cast<uint32_t>(rank)) {
            const uint64_t address = peermemInfo.offsetPeerTokenPerExpert +
                                     rank * paddedExpertNumAligned * sizeof(int32_t);
            AscendC::GlobalTensor<int32_t> remote;
            remote.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(shmem(address, peer)));
            SyncEvent<AscendC::HardEvent::V_MTE3>();
            AscendC::DataCopy(remote, packet, words);
            SyncEvent<AscendC::HardEvent::MTE3_MTE2>();
            const uint32_t base = peer * paddedExpertNumAligned;
            auto recv = reinterpret_cast<__gm__ int32_t*>(shmem() + peermemInfo.offsetPeerTokenPerExpert);
            // The mailbox starts on a 512-byte boundary. Check every
            // cache line, including the final partial line.
            for (uint32_t i = 0; i < groups + 1; i += 64 / sizeof(int32_t)) {
                gm_signal_wait_until_ne(recv + base + i, 0);
            }
            AscendC::DataCopy(packet, tokenPerExpert[base], words);
            SyncEvent<AscendC::HardEvent::MTE2_S>();
        } else {
            SyncEvent<AscendC::HardEvent::V_S>();
        }
        int32_t start = packet.GetValue(0) - ready;
        for (uint32_t g = 0; g < groups; ++g) {
            const int32_t end = packet.GetValue(g + 1) - ready;
            starts.SetValue(g, start);
            counts.SetValue(g, end - start);
            start = end;
        }
        SyncEvent<AscendC::HardEvent::S_MTE3>();
        const AscendC::DataCopyParams view{1, static_cast<uint16_t>(groups * sizeof(int32_t)), 0, 0};
        AscendC::DataCopyPad(tokenPerExpert[peer * paddedExpertNumAligned + rank * groups], counts, view);
        AscendC::DataCopyPad(preSumBeforeRank[peer * groups], starts, view);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    // All receivers have restored the original local layout before GMM.
    AscendC::SyncAll<true>();
}
