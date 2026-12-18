// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
#include <ATen/ATen.h>
#include <torch/library.h>
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "mega_moe_tiling_a2a3.h"

extern "C" void launch_realtime_eplb_mega_moe(
    uint32_t, void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
    uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint32_t, uint64_t, uint64_t, uint32_t, uint32_t, uint32_t);

namespace {
constexpr int64_t kMiB = 1024 * 1024;
constexpr int64_t kStepBytes = 512;
constexpr int64_t kListBytes = 512;
constexpr int64_t kRegularChunkRows = 2048;
constexpr int64_t kMaxTokens = 4096;
constexpr int64_t kMaxInt8Tokens = 1024;
constexpr int64_t kMaxLogical = 512;
constexpr int64_t kMaxTransfers = 64;
constexpr int64_t kMaxTopK = 8;
constexpr int64_t kIndexedMaxRoutes = 4096;
constexpr int64_t kBlockedRows = 128;

// Match arch22 MaskWorkspaceInfo. One buffer is shared across all layers.
int64_t indexed_workspace(int64_t rows, int64_t topk, int64_t ranks, int64_t slots)
{
    int64_t stride = (std::min(rows * topk, kIndexedMaxRoutes) + 127) / 128 * 128;
    int64_t recv = rows * ranks * std::min(slots, topk);
    return 3 * 512 + 4 * (recv + stride * ranks * slots);
}

// W4 routed experts with a shared INT8 projection use the verified A3
// schedule. Two FP16 accumulator rows share storage between GMM1/GMM2,
// as do the packed input and activated rows. Per-row scales are FP32.
int64_t routed_row_bytes(bool packed, int64_t shared_count, int64_t hidden, int64_t width)
{
    const int64_t stride = std::max(hidden, width);
    if (packed && shared_count > 0) {
        return 4 * stride + std::max(hidden, width / 2) + 2 * sizeof(float);
    }
    return (packed ? 6 : 4) * stride + 2 * sizeof(float);
}

// Match MegaMoeLayout.receive_budget. Retain the complete EP route table,
// but reuse a bounded projection workspace across receiver rounds.
int64_t receive_budget(int64_t capacity, int64_t topk, int64_t ranks, int64_t slots, bool packed, int64_t shared_count)
{
    const int64_t total = capacity * ranks * std::min(slots, topk);
    if (!packed || !shared_count || ranks != 16 || capacity < 1024) {
        return total;
    }
    return std::min(total, (2 * capacity * topk + kBlockedRows - 1) / kBlockedRows * kBlockedRows);
}

// The compiler and the host both use the same installed CANN A3 tiling type.
// Prepare every legal row count once. A forward only selects the table row.
at::Tensor make_tilings(int64_t capacity, int64_t k, int64_t width, int64_t ranks,
                        int64_t slots, int64_t topk, int64_t cores, int64_t shared_count,
                        int64_t shared_width, std::optional<double> clamp, bool packed, int64_t spares)
{
    static_assert(sizeof(MegaMoeTilingDataQuant) <= kStepBytes);
    TORCH_CHECK(capacity > 0 && capacity <= kMaxTokens && (ranks == 8 || ranks == 16));
    TORCH_CHECK(spares > 0 && spares <= kMaxTransfers / ranks && slots > spares &&
                slots < kListBytes / 8 && (slots - spares) * ranks <= kMaxLogical);
    TORCH_CHECK(topk >= 1 && topk <= kMaxTopK && topk <= (slots - spares) * ranks);
    TORCH_CHECK(k > 0 && k <= 16384 && k % 512 == 0 && width > 0 && width <= 32768 && width % 512 == 0);
    TORCH_CHECK(cores >= 8 && cores <= 32);
    const auto routing_lanes = cores * 2 - 1;
    TORCH_CHECK(((capacity + routing_lanes - 1) / routing_lanes) * topk <= 1024,
                "Realtime MegaMoE top-k shard exceeds the UB tile");
    TORCH_CHECK(shared_count >= 0 && shared_count <= MEGA_MOE_A3_MAX_SHARED_EXPERT_NUM);
    TORCH_CHECK((shared_count == 0 && shared_width == 0) ||
                (shared_count > 0 && shared_width > 0 && shared_width <= 32768 && shared_width % 512 == 0));
    TORCH_CHECK(!clamp || (*clamp >= 0 && *clamp <= std::numeric_limits<float>::max()));
    TORCH_CHECK(packed || capacity <= kMaxInt8Tokens);
    const bool batched = MegaMoeConfig::SupportsBatchedDispatch(
        MegaMoeConfig::Platform::A3, k, width, ranks * slots, topk, ranks, true);
    TORCH_CHECK(!batched || capacity <= kRegularChunkRows,
                "Extended prefill needs non-batched dispatch");
#ifndef VLLM_ASCEND_EPLB_MIXED_SHARED
    TORCH_CHECK(capacity <= kRegularChunkRows, "Extended prefill needs the verified A3 schedule");
#endif
    const int64_t max_routes = capacity * ranks * std::min(slots, topk);
    if (capacity > kRegularChunkRows) {
        TORCH_CHECK(2 * max_routes * std::max(k, width) <= std::numeric_limits<uint32_t>::max(),
                    "A single packed projection could overflow its row offsets");
    }
    const int64_t budget = receive_budget(capacity, topk, ranks, slots, packed, shared_count);
    TORCH_CHECK(!batched || budget == max_routes, "Bounded receive scratch requires non-batched A3 dispatch");
    const int64_t routed_bytes = 3 * kMiB + budget * routed_row_bytes(packed, shared_count, k, width) +
                                 indexed_workspace(capacity, topk, ranks, slots);
    auto table = at::zeros({capacity, kStepBytes}, at::kByte);
    for (int64_t m = 1; m <= capacity; ++m) {
        MegaMoeTilingDataQuant data{};
        auto& t = data.common;
        t.M = m;
        t.K = k;
        t.N = width;
        t.topK = topk;
        t.expertPerRank = slots;
        t.listLen = slots;
        t.worldSize = t.epWorldSize = ranks;
        t.moeExpertNum = ranks * slots;
        t.aivNum = cores * 2;
        t.dispatchQuantMode = 2;
        t.isQuantRouting = 1;
        t.activationClamp = clamp ? static_cast<float>(*clamp) : std::numeric_limits<float>::max();
        // Use the installed A3 policy with the physical expert count. Spare
        // slots participate in dispatch just like native routed experts.
        t.useBatchedDispatch = batched;
        t.numMaxTokensPerRank = capacity;
        t.sharedN = shared_count ? shared_width : width;
        t.sharedExpertNum = shared_count;
        t.sharedIsQuant = shared_count != 0;
        t.sharedWorkspaceOffset = (routed_bytes + 511) / 512 * 512;
        t.maxRecvTokenNum = max_routes;
        t.recvRoundBudget = budget;
        t.recvRoundsMax = (max_routes + budget - 1) / budget;
        std::memcpy(table.data_ptr<uint8_t>() + (m - 1) * kStepBytes, &data, sizeof(data));
    }
    return table;
}

void check_tensor(const at::Tensor& t, const at::Tensor& x, at::ScalarType dtype)
{
    TORCH_CHECK(t.device() == x.device() && t.scalar_type() == dtype && t.is_contiguous(),
                "Incompatible realtime MegaMoE tensor, expected contiguous ", dtype, " on ", x.device());
}

std::tuple<at::Tensor, at::Tensor> run(
    const at::Tensor& context, const at::Tensor& x, const at::Tensor& ids, const at::Tensor& weights,
    const at::Tensor& descriptors, const c10::optional<at::Tensor>& mask, const at::Tensor& workspace,
    const at::Tensor& tiling, const c10::optional<at::Tensor>& prefill, const at::Tensor& tags,
    int64_t min_tokens, int64_t epoch, int64_t offset, int64_t cores, int64_t slots, int64_t width,
    int64_t shared_count, int64_t shared_width, int64_t slices, int64_t spares)
{
    TORCH_CHECK(slices >= 0 && slices <= 4);
    TORCH_CHECK(x.is_privateuseone() && x.dim() == 2 && x.size(0) > 0);
    check_tensor(x, x, at::kBFloat16);
    check_tensor(ids, x, at::kInt);
    check_tensor(weights, x, at::kFloat);
    check_tensor(descriptors, x, at::kLong);
    check_tensor(workspace, x, at::kByte);
    check_tensor(tiling, x, at::kByte);
    check_tensor(tags, x, at::kInt);
    TORCH_CHECK(context.device() == x.device() && context.is_contiguous() && context.nbytes() >= 16);
    TORCH_CHECK(ids.dim() == 2 && ids.size(0) == x.size(0) && ids.sizes() == weights.sizes());
    TORCH_CHECK(ids.size(1) >= 1 && ids.size(1) <= kMaxTopK);
    TORCH_CHECK(tiling.dim() == 2 && x.size(0) <= tiling.size(0) && tiling.size(1) == kStepBytes);
    TORCH_CHECK(tiling.size(0) <= kMaxTokens && cores >= 8 && cores <= 32 && min_tokens > 0);
    // Routed weights/scales plus four shared rows. W4A8 adds two
    // routed FP32 compensation rows before the shared INT8 descriptors.
    const bool packed = descriptors.nbytes() == 10 * kListBytes;
    // The serial solver owns one AIV. The remaining lanes must hold their
    // active top-k shards in a 1024-entry UB tile and 128 KiB mapped-ID area.
    TORCH_CHECK(packed || tiling.size(0) <= kMaxInt8Tokens);
    TORCH_CHECK(((x.size(0) + cores * 2 - 2) / (cores * 2 - 1)) * ids.size(1) <= 1024);
    TORCH_CHECK(ids.nbytes() <= 128 * 1024);
    TORCH_CHECK((packed || descriptors.nbytes() == 8 * kListBytes) && slots > 1 && (slots + 1) * 8 <= kListBytes);
#ifndef VLLM_ASCEND_EPLB_MIXED_SHARED
    TORCH_CHECK(tiling.size(0) <= kRegularChunkRows);
    TORCH_CHECK(!packed || !shared_count, "Mixed shared experts require the verified A3 MegaMoE schedule");
#endif
    TORCH_CHECK(spares > 0 && spares < slots && tags.dim() == 1 && tags.numel() <= kMaxTransfers &&
                tags.numel() % spares == 0, "Invalid realtime MegaMoE slot tags");
    const int64_t ranks = tags.numel() / spares;
    TORCH_CHECK((ranks == 8 || ranks == 16) && (slots - spares) * ranks <= kMaxLogical);
    TORCH_CHECK(ids.size(1) <= (slots - spares) * ranks);
    if (tiling.size(0) > kRegularChunkRows) {
        TORCH_CHECK(!MegaMoeConfig::SupportsBatchedDispatch(
            MegaMoeConfig::Platform::A3, x.size(1), width, slots * ranks, ids.size(1), ranks, true));
    }
    const int64_t capacity = tiling.size(0) * ranks * std::min(slots, ids.size(1));
    TORCH_CHECK(shared_count >= 0 && shared_count <= MEGA_MOE_A3_MAX_SHARED_EXPERT_NUM);
    TORCH_CHECK(shared_width >= 0 && shared_width <= 32768 && (shared_count > 0) == (shared_width > 0));
    if (tiling.size(0) > kRegularChunkRows) {
        TORCH_CHECK(2 * capacity * std::max(x.size(1), width) <= std::numeric_limits<uint32_t>::max());
    }
    const int64_t budget = receive_budget(tiling.size(0), ids.size(1), ranks, slots, packed, shared_count);
    const int64_t routed = 4 * kMiB + budget * routed_row_bytes(packed, shared_count, x.size(1), width) +
                           indexed_workspace(tiling.size(0), ids.size(1), ranks, slots);
    const int64_t mask_rows = std::min(tiling.size(0), kIndexedMaxRoutes / ids.size(1));
    const int64_t bitmap = ((mask_rows + 31) / 32 * 32) * ranks * slots;
    TORCH_CHECK(offset >= 10 * kMiB + tiling.size(0) * ids.size(1) * (3 * x.size(1) + 516) + 512 + bitmap,
                "Insufficient space between indexed dispatch and realtime placement");
    int64_t required = (routed + 511) / 512 * 512;
    if (shared_count) {
        const int64_t rows = tiling.size(0), h = x.size(1), shared_rows = rows * shared_count;
        auto align = [](int64_t n) { return (n + 511) / 512 * 512; };
        required += align(shared_rows * std::max(shared_width, h) * 4) + align(shared_rows * (shared_width / 2))
                    + align(rows * h) + align(rows * 4) + align(shared_rows * 4) + align(shared_rows * h * 2);
    }
    TORCH_CHECK(workspace.numel() >= required, "Insufficient routed and shared expert workspace");
    TORCH_CHECK(offset > 0 && offset % 512 == 0 && epoch > 0);
    if (mask) {
        check_tensor(*mask, x, at::kChar);
        TORCH_CHECK(mask->numel() >= x.size(0));
    }
    if (prefill) {
        check_tensor(*prefill, x, at::kByte);
        TORCH_CHECK(prefill->numel() >= x.size(0));
    }
    auto out = at::empty_like(x);
    auto tokens = at::empty({slots}, ids.options());
    const auto current = c10_npu::getCurrentNPUStream();
    auto addr = [](const at::Tensor& t) { return static_cast<uint8_t*>(t.data_ptr()); };
    // Keep the task queue independent of Python tensor ownership. The NPU
    // allocator protects storage on this stream, including temporary casts.
    auto context_ptr = addr(context);
    auto x_ptr = addr(x);
    auto ids_ptr = addr(ids);
    auto weights_ptr = addr(weights);
    auto lists_ptr = addr(descriptors);
    auto mask_ptr = mask ? addr(*mask) : nullptr;
    auto out_ptr = addr(out);
    auto tokens_ptr = addr(tokens);
    auto workspace_ptr = addr(workspace);
    auto tiling_ptr = addr(tiling) + (x.size(0) - 1) * kStepBytes;
    auto prefill_ptr = prefill ? addr(*prefill) : nullptr;
    auto tags_ptr = addr(tags);
    // Dispatch from tensor metadata only. No readback of the actual plan.
    const bool indexed = !packed && x.size(0) >= kBlockedRows && ids.numel() <= kIndexedMaxRoutes &&
                         x.size(1) % 256 == 0 && !MegaMoeConfig::SupportsBatchedDispatch(
                             MegaMoeConfig::Platform::A3, x.size(1), width, slots * ranks,
                             ids.size(1), ranks, true);
    const uint32_t variant = packed ? (shared_count ? 3U : 2U) : static_cast<uint32_t>(indexed);
    auto submit = [=]() -> int {
        // Only the ordered PTA callback may borrow the captured stream
        // without draining the producer queue. The worker's current stream
        // need not be the stream that produced the route tensors.
        const aclrtStream stream = current.stream(false);
        launch_realtime_eplb_mega_moe(cores, stream, context_ptr, x_ptr, ids_ptr, weights_ptr, lists_ptr,
                                      mask_ptr, out_ptr, tokens_ptr, workspace_ptr, tiling_ptr, prefill_ptr,
                                      tags_ptr, min_tokens, epoch, offset, slices, spares, variant);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("realtime_eplb_mega_moe", submit);
    for (const auto* t : {&x, &ids, &weights, &descriptors, &workspace, &tiling, &tags}) {
        c10_npu::NPUCachingAllocator::recordStream(t->storage().data_ptr(), current);
    }
    if (mask) {
        c10_npu::NPUCachingAllocator::recordStream(mask->storage().data_ptr(), current);
    }
    if (prefill) {
        c10_npu::NPUCachingAllocator::recordStream(prefill->storage().data_ptr(), current);
    }
    return {out, tokens};
}
} // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, m)
{
    m.def("realtime_eplb_mega_tilings(int capacity, int k, int width, int ranks, int slots, int topk, int cores, "
          "int shared_count, int shared_width, float? clamp, bool packed=False, int spares=1) "
          "-> Tensor", &make_tilings);
    m.def("npu_realtime_eplb_mega_moe(Tensor context, Tensor x, Tensor ids, Tensor weights, Tensor descriptors, "
          "Tensor? mask, Tensor(a!) workspace, Tensor tiling, Tensor? prefill, Tensor(b!) tags, int min_tokens, "
          "int epoch, int offset, int cores, int slots, int width, int shared_count, "
          "int shared_width, int slices=1, int spares=1) -> (Tensor, Tensor)");
    m.impl("npu_realtime_eplb_mega_moe", c10::DispatchKey::PrivateUse1, &run);
}
