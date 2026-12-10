#include <cstdint>
#include <ATen/ATen.h>
#include <torch/library.h>
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

namespace vllm_ascend {
    extern void realtime_eplb_solve_impl(
        void* stream,
        void* loads,
        void* n_transfers,
        void* xfer_expert,
        void* xfer_src,
        void* xfer_tgt,
        void* xfer_quota,
        void* n_inst,
        void* physical_ids,
        void* quotas,
        void* local_alloc,
        void* rank_before,
        void* rank_after,
        void* threshold,
        uint32_t num_ranks,
        uint32_t num_experts,
        uint32_t source_rank,
        uint32_t balance_threshold_milli,
        uint32_t min_tokens,
        uint32_t num_local_redundant);

namespace {
void keep_until_stream_done(const at::Tensor& tensor)
{
    if (!tensor.defined() || tensor.numel() == 0 || !tensor.is_privateuseone()) {
        return;
    }
    c10_npu::NPUCachingAllocator::recordStream(tensor.storage().data_ptr(), c10_npu::getCurrentNPUStream());
}

}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor,
           at::Tensor, at::Tensor, at::Tensor>
npu_realtime_eplb_solve_into_transfer_plan(const at::Tensor& loads, int64_t source_rank, double balance_threshold, int64_t min_tokens,
                        int64_t num_local_redundant, const at::Tensor& transfer_plan)
{
    TORCH_CHECK(loads.is_privateuseone() && loads.dim() == 2, "loads must be [num_ranks, num_experts] on NPU");
    auto loads_i = loads.contiguous().to(at::kInt);
    const int64_t num_ranks = loads_i.size(0);
    const int64_t num_experts = loads_i.size(1);
    TORCH_CHECK(num_ranks > 0 && num_ranks <= 64 && num_experts > 0 && num_experts <= 896 &&
                num_experts % num_ranks == 0, "Solver supports up to 896 experts divisible by up to 64 ranks");
    TORCH_CHECK(source_rank >= 0 && source_rank < num_ranks && min_tokens >= 1 && min_tokens <= INT32_MAX &&
                balance_threshold >= 1.0 && balance_threshold <= INT32_MAX / 1000.0, "invalid solver parameters");
    // Match kMaxXfer in realtime_eplb_solve.cpp: its fixed workspace is
    // flushed for all R * num_ranks entries, including unused entries.
    constexpr int64_t kRealtimeEplbMaxTransfers = 64;
    TORCH_CHECK(num_local_redundant <= kRealtimeEplbMaxTransfers / num_ranks,
                "realtime_eplb solver supports at most 64 total redundant slots (R * num_ranks)");
    const int64_t xfer_len = num_local_redundant * num_ranks;
    auto opts = loads_i.options();
    constexpr int64_t kAlignment = 32;
    TORCH_CHECK(num_local_redundant == 1 && xfer_len * sizeof(int32_t) % kAlignment == 0,
                "Direct HIXL plan requires aligned R1 solver outputs");
    constexpr int64_t kCacheLineBytes = 64;
    const int64_t stride = (transfer_plan.numel() - 1) / 3;
    TORCH_CHECK(transfer_plan.device() == loads_i.device() && transfer_plan.scalar_type() == at::kInt
                 && transfer_plan.dim() == 1 && transfer_plan.is_contiguous()
                 && stride >= xfer_len && transfer_plan.numel() == 3 * stride + 1
                 && stride * sizeof(int32_t) % kCacheLineBytes == 0
                 && reinterpret_cast<std::uintptr_t>(transfer_plan.data_ptr()) % kCacheLineBytes == 0,
                "Direct HIXL plan requires cache-line-separated int32 fields on the loads device");
    // SetValue writes the count through the scalar cache. The other three
    // fields use DMA and must never share that final cache line.
    at::Tensor xfer_expert = transfer_plan.narrow(0, 0, xfer_len);
    at::Tensor xfer_src = transfer_plan.narrow(0, stride, xfer_len);
    at::Tensor xfer_tgt = transfer_plan.narrow(0, 2 * stride, xfer_len);
    at::Tensor n_transfers = transfer_plan.narrow(0, 3 * stride, 1);
    at::Tensor xfer_quota = at::empty({xfer_len}, opts);
    at::Tensor n_inst = at::empty({num_experts}, opts);
    at::Tensor physical_ids = at::empty({num_experts, num_ranks}, opts);
    at::Tensor quotas = at::empty({num_experts, num_ranks}, opts);
    at::Tensor local_alloc = at::empty({num_experts, num_ranks}, opts);
    at::Tensor rank_before = at::empty({num_ranks}, opts);
    at::Tensor rank_after = at::empty({num_ranks}, opts);
    at::Tensor threshold = at::empty({1}, opts);
    void* loads_ptr = loads_i.data_ptr();
    void* n_xfer_ptr = n_transfers.data_ptr();
    void* xe_ptr = xfer_expert.data_ptr();
    void* xs_ptr = xfer_src.data_ptr();
    void* xt_ptr = xfer_tgt.data_ptr();
    void* xq_ptr = xfer_quota.data_ptr();
    void* ni_ptr = n_inst.data_ptr();
    void* pid_ptr = physical_ids.data_ptr();
    void* q_ptr = quotas.data_ptr();
    void* la_ptr = local_alloc.data_ptr();
    void* rb_ptr = rank_before.data_ptr();
    void* ra_ptr = rank_after.data_ptr();
    void* thr_ptr = threshold.data_ptr();
    uint32_t nr = static_cast<uint32_t>(num_ranks);
    uint32_t ne = static_cast<uint32_t>(num_experts);
    uint32_t src = static_cast<uint32_t>(source_rank);
    uint32_t milli = static_cast<uint32_t>(balance_threshold * 1000.0 + 0.5);
    uint32_t min_tok = static_cast<uint32_t>(min_tokens);
    uint32_t red = static_cast<uint32_t>(num_local_redundant);
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("realtime_eplb_solve");
    cmd.SetCustomHandler([stream, loads_ptr, n_xfer_ptr, xe_ptr, xs_ptr, xt_ptr, xq_ptr, ni_ptr, pid_ptr, q_ptr, la_ptr,
                          rb_ptr, ra_ptr, thr_ptr, nr, ne, src, milli, min_tok, red]() -> int {
        realtime_eplb_solve_impl(stream, loads_ptr, n_xfer_ptr, xe_ptr, xs_ptr, xt_ptr, xq_ptr, ni_ptr, pid_ptr, q_ptr,
                                 la_ptr, rb_ptr, ra_ptr, thr_ptr, nr, ne, src, milli, min_tok, red);
        return 0;
    });
    cmd.Run();
    keep_until_stream_done(loads_i);
    keep_until_stream_done(n_transfers);
    keep_until_stream_done(xfer_expert);
    keep_until_stream_done(xfer_src);
    keep_until_stream_done(xfer_tgt);
    keep_until_stream_done(xfer_quota);
    keep_until_stream_done(n_inst);
    keep_until_stream_done(physical_ids);
    keep_until_stream_done(quotas);
    keep_until_stream_done(local_alloc);
    keep_until_stream_done(rank_before);
    keep_until_stream_done(rank_after);
    keep_until_stream_done(threshold);
    return {n_transfers, xfer_expert, xfer_src, xfer_tgt, xfer_quota, n_inst, physical_ids, quotas, local_alloc,
            rank_before, rank_after, threshold};
}
}

TORCH_LIBRARY_FRAGMENT(_C_ascend, m)
{
    m.def("npu_realtime_eplb_solve_into_transfer_plan(Tensor loads, int source_rank, "
          "float balance_threshold, int min_tokens, int num_local_redundant, Tensor(a!) transfer_plan) -> "
          "(Tensor(a) n_transfers, Tensor(a) xfer_expert, Tensor(a) xfer_src, Tensor(a) xfer_tgt, "
          "Tensor xfer_quota, Tensor n_inst, Tensor physical_ids, Tensor quotas, Tensor local_alloc, "
          "Tensor rank_before, Tensor rank_after, Tensor threshold)");
    m.impl("npu_realtime_eplb_solve_into_transfer_plan", c10::DispatchKey::PrivateUse1,
           &vllm_ascend::npu_realtime_eplb_solve_into_transfer_plan);
}
