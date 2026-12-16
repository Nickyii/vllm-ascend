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
    uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint32_t, uint64_t, uint64_t);

namespace {
constexpr int64_t kMiB = 1024 * 1024;
constexpr int64_t kStepBytes = 512;
constexpr int64_t kListBytes = 512;
constexpr int64_t kMaxTokens = 1024;
constexpr int64_t kMaxLogical = 256;
constexpr int64_t kMaxTopK = 8;

// The compiler and the host both use the same installed CANN A3 tiling type.
// Prepare every legal row count once. A forward only selects the table row.
at::Tensor make_tilings(int64_t capacity, int64_t k, int64_t width, int64_t ranks,
                        int64_t slots, int64_t topk, int64_t cores)
{
    static_assert(sizeof(MegaMoeTilingDataQuant) <= kStepBytes);
    TORCH_CHECK(capacity > 0 && capacity <= kMaxTokens && (ranks == 8 || ranks == 16));
    TORCH_CHECK(slots > 1 && (slots - 1) * ranks <= kMaxLogical && (slots + 1) * 8 <= kListBytes);
    TORCH_CHECK(topk >= 1 && topk <= kMaxTopK && topk <= (slots - 1) * ranks);
    TORCH_CHECK(k > 0 && k <= 16384 && k % 512 == 0 && width > 0 && width <= 32768 && width % 512 == 0);
    TORCH_CHECK(cores >= 8 && cores <= 32);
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
        t.activationClamp = std::numeric_limits<float>::max();
        t.numMaxTokensPerRank = capacity;
        t.sharedN = width;
        t.maxRecvTokenNum = t.recvRoundBudget = capacity * ranks * std::min(slots, topk);
        t.recvRoundsMax = 1;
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
    int64_t min_tokens, int64_t epoch, int64_t offset, int64_t cores, int64_t slots, int64_t width)
{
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
    TORCH_CHECK(descriptors.nbytes() == 4 * kListBytes && slots > 1 && (slots + 1) * 8 <= kListBytes);
    TORCH_CHECK((tags.numel() == 8 || tags.numel() == 16) && (slots - 1) * tags.numel() <= kMaxLogical);
    const int64_t capacity = tiling.size(0) * tags.numel() * std::min(slots, ids.size(1));
    TORCH_CHECK(workspace.numel() >= 4 * kMiB + capacity * (4 * std::max(x.size(1), width) + 8));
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
    auto current = c10_npu::getCurrentNPUStream();
    auto stream = current.stream();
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
    at_npu::native::OpCommand cmd;
    cmd.Name("realtime_eplb_mega_moe");
    cmd.SetCustomHandler([=]() -> int {
        launch_realtime_eplb_mega_moe(cores, stream, context_ptr, x_ptr, ids_ptr, weights_ptr, lists_ptr,
                                      mask_ptr, out_ptr, tokens_ptr, workspace_ptr, tiling_ptr, prefill_ptr,
                                      tags_ptr, min_tokens, epoch, offset);
        return 0;
    });
    cmd.Run();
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
    m.def("realtime_eplb_mega_tilings(int capacity, int k, int width, int ranks, int slots, int topk, int cores) "
          "-> Tensor", &make_tilings);
    m.def("npu_realtime_eplb_mega_moe(Tensor context, Tensor x, Tensor ids, Tensor weights, Tensor descriptors, "
          "Tensor? mask, Tensor(a!) workspace, Tensor tiling, Tensor? prefill, Tensor(b!) tags, int min_tokens, "
          "int epoch, int offset, int cores, int slots, int width) -> (Tensor, Tensor)");
    m.impl("npu_realtime_eplb_mega_moe", c10::DispatchKey::PrivateUse1, &run);
}
