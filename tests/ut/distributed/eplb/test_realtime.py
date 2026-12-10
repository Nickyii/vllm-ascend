# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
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


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("deferred", [False, True])
def test_realtime_preserves_deferred_topk(monkeypatch, enabled, deferred):
    from vllm_ascend.ops.fused_moe import routed_experts as module

    hidden, logits = torch.zeros(2, 4), torch.zeros(2, 8)
    ids = torch.tensor([[0], [4]])
    weights, loads, physical = torch.ones_like(ids), object(), ids + 1
    ready, done = object(), object()
    comm = Mock()
    comm.prepare.return_value = SimpleNamespace(
        hidden_states=hidden, router_logits=logits, mc2_mask=None, padded_hidden_states_shape=None, pertoken_scale=None
    )
    kind = module.MoECommType.ALLTOALL
    monkeypatch.setattr(module, "_EXTRA_CTX", SimpleNamespace(in_profile_run=False, moe_comm_type=kind))
    monkeypatch.setattr(module, "get_forward_context", lambda: None)
    monkeypatch.setattr(module, "get_moe_comm_method", lambda *_: comm)
    layer = SimpleNamespace(
        enable_npugraph_ex_static_kernel=False,
        quant_type=module.QuantType.NONE,
        quant_method=Mock(),
        moe_config=SimpleNamespace(is_sequence_parallel=False),
        router=SimpleNamespace(eplb_state=None),
        return_with_event=True,
        _can_route_on_owner=Mock(return_value=False),
        _select_experts=Mock(return_value=(weights, ids)),
        _select_experts_with_overlap=Mock(return_value=(weights, ids, done)),
    )
    runtime = Mock()
    if enabled:
        layer.realtime_eplb = runtime, 3
        runtime.short_allowed.return_value = True
        runtime.replicated_topk.return_value = weights, ids, loads
        runtime.route.return_value = physical, object()

    _, milestones = module.AscendRoutedExperts._forward_with_preselected_comm(
        layer, hidden, logits, None, ready if deferred else None, mega_gate=None, prequantized_mx=None
    )

    assert milestones.topk_done is (done if deferred else None)
    if deferred:
        layer._select_experts_with_overlap.assert_called_once_with(hidden, logits, False, ready)
    if enabled:
        runtime.route.assert_called_once_with(3, ids, 2, 2, False, kind, None, False, True, None if deferred else loads)
        assert layer.eplb_dispatch_counts is None
    if enabled and not deferred:
        runtime.replicated_topk.assert_called_once_with(layer, hidden, logits, None, comm.prepare_finalize)
    else:
        runtime.replicated_topk.assert_not_called()
    assert layer.quant_method.apply.call_args.kwargs["topk_ids"] is (physical if enabled else ids)
