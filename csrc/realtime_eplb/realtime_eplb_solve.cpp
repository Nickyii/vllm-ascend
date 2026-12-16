/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 */
#include "realtime_eplb_solve.h"

extern "C" __global__ __aicore__ void realtime_eplb_solve_alloc_sparse_r1(
    __gm__ void* loads, __gm__ void* nTransfers, __gm__ void* xferExpert, __gm__ void* xferSrc,
    __gm__ void* xferTgt, __gm__ void* xferQuota, __gm__ void* nInst, __gm__ void* physicalIds,
    __gm__ void* quotas, __gm__ void* localAlloc, __gm__ void* rankBefore, __gm__ void* rankAfter,
    __gm__ void* threshold, uint32_t numRanks, uint32_t numExperts, uint32_t sourceRank,
    uint32_t balanceMilli, uint32_t minTokens, uint32_t numLocalRedundant)
{
    AscendC::TPipe pipe;
    RealtimeEplbSolve op(&pipe);
    op.Init(loads, nTransfers, xferExpert, xferSrc, xferTgt, xferQuota, nInst, physicalIds, quotas, localAlloc,
            rankBefore, rankAfter, threshold, numRanks, numExperts, sourceRank, balanceMilli, minTokens,
            numLocalRedundant);
    op.Process();
}

namespace vllm_ascend {
extern void realtime_eplb_solve_impl(void* stream, void* loads, void* nTransfers, void* xferExpert, void* xferSrc,
                                     void* xferTgt, void* xferQuota, void* nInst, void* physicalIds, void* quotas,
                                     void* localAlloc, void* rankBefore, void* rankAfter, void* threshold,
                                     uint32_t numRanks, uint32_t numExperts, uint32_t sourceRank,
                                     uint32_t balanceMilli, uint32_t minTokens, uint32_t numLocalRedundant)
{
    realtime_eplb_solve_alloc_sparse_r1<<<1, nullptr, stream>>>(loads, nTransfers, xferExpert, xferSrc, xferTgt, xferQuota, nInst,
                                                physicalIds, quotas, localAlloc, rankBefore, rankAfter, threshold,
                                                numRanks, numExperts, sourceRank, balanceMilli, minTokens,
                                                numLocalRedundant);
}
}  // namespace vllm_ascend
