# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import numpy as np
import torch

from vllm_ascend.eplb.realtime_eplb import histogram_expert_loads, solve_realtime_placement


def test_histogram_matches_bincount_fixed_shape():
    topk = torch.tensor([[0, 1, 7], [3, 3, 0], [7, 2, 2]], dtype=torch.int64)
    active = torch.tensor([[True, True, False], [True, True, True], [False, True, True]])
    got = histogram_expert_loads(topk, active, num_experts=8)
    flat = topk.reshape(-1)
    valid = active.reshape(-1) & (flat >= 0) & (flat < 8)
    expected = torch.bincount(flat[valid], minlength=8).to(torch.int32)
    torch.testing.assert_close(got, expected)
    assert tuple(got.shape) == (8,)


def test_histogram_ignores_out_of_range_ids():
    topk = torch.tensor([[0, 99], [-1, 1]], dtype=torch.int64)
    active = torch.ones_like(topk, dtype=torch.bool)
    got = histogram_expert_loads(topk, active, num_experts=4)
    expected = torch.tensor([1, 1, 0, 0], dtype=torch.int32)
    torch.testing.assert_close(got, expected)


def test_solve_reduces_rank_imbalance():
    loads = np.full((8, 32), 20, dtype=np.int64)
    loads[0, :4] = 400
    placement = solve_realtime_placement(
        loads,
        source_rank=0,
        balance_threshold=1.1,
        min_tokens_per_replica=8,
    )
    before = float(placement.rank_loads_before.max()) / max(float(placement.rank_loads_before.mean()), 1.0)
    after = float(placement.rank_loads_after.max()) / max(float(placement.rank_loads_after.mean()), 1.0)
    assert before > 1.5
    assert after < before
    assert after <= 1.15
    assert len(placement.local_allocations) == 32
    for expert, alloc in enumerate(placement.local_allocations):
        assert sum(alloc) == int(loads[0, expert])
