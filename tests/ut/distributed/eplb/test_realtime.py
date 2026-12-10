# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from concurrent.futures import Future
from unittest.mock import Mock, patch

import torch

from vllm_ascend.distributed.eplb.realtime import RealtimeEplb, _transfer_plan_stride


def test_compact_and_padded_host_plans_select_the_same_expert():
    for ranks, stride in ((8, 32), (16, 16), (24, 32), (32, 32)):
        assert _transfer_plan_stride(ranks) == stride
        assert ((2 * stride + ranks - 1) * 4) // 64 < (3 * stride * 4) // 64
        runtime = RealtimeEplb.__new__(RealtimeEplb)
        runtime.ranks, runtime.rank, runtime.masters = ranks, 1, 4
        runtime.experts, runtime.plan_stride = ranks * 4, stride
        plan = torch.full((3 * stride + 1,), -1, dtype=torch.int32)
        plan[0], plan[stride], plan[2 * stride], plan[-1] = 2, 0, 1, 1
        runtime.host_plans, runtime.resident, runtime.view_counts = [plan], [None], [6]
        runtime.comm, runtime.session = Mock(), Mock()
        runtime.reads = runtime.hits = 0
        runtime._read_plan(0, Mock())
        runtime.comm.read_spare.assert_called_once_with(0, 6, 2, 4)
        assert runtime.resident == [2]


def test_partition_excludes_padding_and_caches_only_unmasked_rows():
    runtime = RealtimeEplb.__new__(RealtimeEplb)
    runtime.mask = torch.tensor([1, 0, 1], dtype=torch.uint8)
    runtime._masks = {}
    active, flat = runtime._active(2, 2, 2, None, 2)
    assert active.tolist() == [1, 0]
    assert flat.tolist() == [1, 1, 0, 0]
    assert runtime._active(5, 2, 2, None, 2)[0].tolist() == [0, 0]
    assert runtime._active(2, 2, 2, torch.tensor([0, 1]), 2)[0].tolist() == [0, 0]
    assert runtime._active(2, 2, 2, None, 2)[0] is active


def test_dummy_dp_peer_contributes_no_routes_after_an_active_batch():
    runtime = RealtimeEplb.__new__(RealtimeEplb)
    runtime.device = torch.device("cpu")
    runtime.full = runtime.has_prefill = True
    runtime.mask = torch.ones(3, dtype=torch.uint8)
    runtime._masks = {}
    runtime._active(0, 3, 3, None, 2)
    runtime.set_batch_dummy()
    assert not runtime.full and not runtime.has_prefill
    active, routes = runtime._active(0, 3, 3, None, 2)
    assert active.sum().item() == routes.sum().item() == 0


def test_first_gmm_waits_on_device_and_the_producer_signals_after_read():
    runtime = RealtimeEplb.__new__(RealtimeEplb)
    pending = runtime.pending = Future()
    runtime.signal_stream = object()
    runtime.device = torch.device("cpu")
    event = Mock()
    with (
        patch("torch_npu.npu.ExternalEvent", return_value=event),
        patch("torch.npu.current_stream", return_value="compute"),
        patch("torch.npu.device"),
    ):
        runtime.wait_before_gmm()
        event.wait.assert_called_once_with("compute")
        event.record.assert_not_called()
        assert runtime.pending is None
        pending.set_result(None)
        event.record.assert_called_once_with(runtime.signal_stream)


def test_completed_plan_needs_no_device_wait():
    runtime = RealtimeEplb.__new__(RealtimeEplb)
    runtime.pending = Future()
    runtime.pending.set_result(None)
    with patch("torch_npu.npu.ExternalEvent") as new_event:
        runtime.wait_before_gmm()
        new_event.assert_not_called()
