#include <ATen/ATen.h>
#include <torch/library.h>
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

namespace vllm_ascend {
extern void realtime_eplb_histogram_impl(
        void* stream,
        void* topk_ids,
        void* active,
        void* local_load,
        uint32_t num_routes,
        uint32_t num_experts,
        uint32_t active_len);

    extern void realtime_eplb_reroute_impl(
        void* stream,
        void* logical_topk,
        void* active,
        void* n_inst,
        void* physical_ids,
        void* local_alloc,
        void* physical_topk,
        void* scratch,
        uint32_t num_routes,
        uint32_t num_experts,
        uint32_t inst_stride,
        uint32_t active_len,
        uint32_t physical_per_rank);

namespace {

void keep_until_stream_done(const at::Tensor& tensor)
{
    if (!tensor.defined() || tensor.numel() == 0 || !tensor.is_privateuseone()) {
        return;
    }
    c10_npu::NPUCachingAllocator::recordStream(tensor.storage().data_ptr(), c10_npu::getCurrentNPUStream());
}

}  // namespace

at::Tensor npu_realtime_eplb_histogram(const at::Tensor& topk_ids, const at::Tensor& active, int64_t num_experts)
{
    TORCH_CHECK(topk_ids.is_privateuseone() && active.device() == topk_ids.device(), "histogram inputs must be on NPU");
    TORCH_CHECK(num_experts > 0 && num_experts <= 896 && topk_ids.numel() <= INT32_MAX,
                "Histogram shape exceeds the A3 kernel workspace");
    auto topk = topk_ids.contiguous().to(at::kInt);
    auto act = active.contiguous();
    if (act.scalar_type() != at::kByte) {
        act = act.to(at::kByte);
    }
    const bool per_route = act.numel() == topk.numel();
    const bool per_token = topk_ids.dim() == 2 && act.numel() == topk_ids.size(0) && act.numel() > 0 &&
                           topk.numel() % act.numel() == 0;
    TORCH_CHECK(per_route || per_token,
                "active must be one byte per route, or one byte per token when topk is [tokens, K]");
    at::Tensor local_load = at::zeros({num_experts}, topk.options());
    void* topk_ptr = topk.data_ptr();
    void* act_ptr = act.data_ptr();
    void* out_ptr = local_load.data_ptr();
    uint32_t num_routes = static_cast<uint32_t>(topk.numel());
    uint32_t n_exp = static_cast<uint32_t>(num_experts);
    uint32_t active_len = static_cast<uint32_t>(act.numel());
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("realtime_eplb_histogram");
    cmd.SetCustomHandler([stream, topk_ptr, act_ptr, out_ptr, num_routes, n_exp, active_len]() -> int {
        realtime_eplb_histogram_impl(stream, topk_ptr, act_ptr, out_ptr, num_routes, n_exp, active_len);
        return 0;
    });
    cmd.Run();
    keep_until_stream_done(topk);
    keep_until_stream_done(act);
    keep_until_stream_done(local_load);
    return local_load;
}

at::Tensor npu_realtime_eplb_reroute(const at::Tensor& logical_topk, const at::Tensor& active, const at::Tensor& n_inst,
                                     const at::Tensor& physical_ids, const at::Tensor& local_alloc,
                                     int64_t physical_per_rank)
{
    TORCH_CHECK(logical_topk.is_privateuseone() && active.device() == logical_topk.device() &&
                n_inst.device() == logical_topk.device() && physical_ids.device() == logical_topk.device() &&
                local_alloc.device() == logical_topk.device(), "reroute inputs must share one NPU");
    TORCH_CHECK(n_inst.dim() == 1 && n_inst.numel() > 0 && n_inst.numel() <= 896 &&
                logical_topk.numel() <= INT32_MAX, "Reroute shape exceeds the A3 kernel workspace");
    auto logical = logical_topk.contiguous().to(at::kInt);
    auto act = active.contiguous();
    if (act.scalar_type() != at::kByte) {
        act = act.to(at::kByte);
    }
    const bool per_route = act.numel() == logical.numel();
    const bool per_token = logical_topk.dim() == 2 && act.numel() == logical_topk.size(0) && act.numel() > 0 &&
                           logical.numel() % act.numel() == 0;
    TORCH_CHECK(per_route || per_token, "active must be one byte per route, or one byte per token");
    auto n_inst_i = n_inst.contiguous().to(at::kInt);
    auto pids = physical_ids.contiguous().to(at::kInt);
    auto alloc = local_alloc.contiguous().to(at::kInt);
    at::Tensor physical = at::empty_like(logical);
    constexpr int64_t kRerouteBlocks = 48;
    uint32_t num_routes = static_cast<uint32_t>(logical.numel());
    uint32_t num_experts = static_cast<uint32_t>(n_inst_i.numel());
    uint32_t active_len = static_cast<uint32_t>(act.numel());
    uint32_t ppr = static_cast<uint32_t>(physical_per_rank);
    at::Tensor scratch = at::empty({kRerouteBlocks, static_cast<int64_t>(num_experts)}, logical.options());
    void* log_ptr = logical.data_ptr();
    void* act_ptr = act.data_ptr();
    void* ni_ptr = n_inst_i.data_ptr();
    void* pid_ptr = pids.data_ptr();
    void* la_ptr = alloc.data_ptr();
    void* out_ptr = physical.data_ptr();
    void* scratch_ptr = scratch.data_ptr();
    TORCH_CHECK(pids.dim() == 2 && pids.sizes() == alloc.sizes() && pids.size(1) >= 1 && pids.size(1) <= 64,
                "physical_ids and local_alloc must share shape [experts, ranks] for up to 64 ranks");
    TORCH_CHECK(pids.size(0) == n_inst_i.numel() && alloc.size(0) == n_inst_i.numel(),
                "instance tables must match n_inst");
    uint32_t inst_stride = static_cast<uint32_t>(pids.size(1));
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("realtime_eplb_reroute");
    cmd.SetCustomHandler([stream, log_ptr, act_ptr, ni_ptr, pid_ptr, la_ptr, out_ptr, scratch_ptr, num_routes,
                          num_experts, inst_stride, active_len, ppr]() -> int {
        realtime_eplb_reroute_impl(stream, log_ptr, act_ptr, ni_ptr, pid_ptr, la_ptr, out_ptr, scratch_ptr, num_routes,
                                   num_experts, inst_stride, active_len, ppr);
        return 0;
    });
    cmd.Run();
    keep_until_stream_done(logical);
    keep_until_stream_done(act);
    keep_until_stream_done(n_inst_i);
    keep_until_stream_done(pids);
    keep_until_stream_done(alloc);
    keep_until_stream_done(physical);
    keep_until_stream_done(scratch);
    return physical.reshape_as(logical_topk);
}
}  // namespace vllm_ascend

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops)
{
    ops.def(
        "npu_realtime_eplb_histogram(Tensor topk_ids, Tensor active, int num_experts) -> Tensor");
    ops.impl("npu_realtime_eplb_histogram", c10::DispatchKey::PrivateUse1, &vllm_ascend::npu_realtime_eplb_histogram);
    ops.def(
        "npu_realtime_eplb_reroute(Tensor logical_topk, Tensor active, Tensor n_inst, Tensor physical_ids, "
        "Tensor local_alloc, int physical_per_rank = 0) -> Tensor");
    ops.impl("npu_realtime_eplb_reroute", c10::DispatchKey::PrivateUse1, &vllm_ascend::npu_realtime_eplb_reroute);
}
