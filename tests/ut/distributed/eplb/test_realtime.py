# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.distributed.eplb.realtime import RealtimeEplb, _transfer_plan_stride


@pytest.mark.parametrize("mode", [2, 3])
def test_realtime_mega_moe_rejects_unsupported_parallel_layouts(mode):
    from vllm_ascend.platform import _validate_realtime_eplb_config

    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            enable_expert_parallel=True,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_dbo=False,
            tensor_parallel_size=8,
            data_parallel_size=2,
            expert_placement_strategy="linear",
            eplb_config=SimpleNamespace(num_redundant_experts=16, log_balancedness=False, communicator="hixl"),
        ),
        additional_config={"enable_fused_mc2": mode},
        model_config=SimpleNamespace(enforce_eager=True, runner_type="generate"),
        speculative_config=None,
        lora_config=None,
    )
    _validate_realtime_eplb_config(config)
    parallel = config.parallel_config
    parallel.tensor_parallel_size, parallel.data_parallel_size = 4, 4
    _validate_realtime_eplb_config(config)
    parallel.tensor_parallel_size, parallel.prefill_context_parallel_size = 1, 4
    _validate_realtime_eplb_config(config)
    config.additional_config["enable_fused_mc2"] = 0
    with pytest.raises(ValueError, match="PCP"):
        _validate_realtime_eplb_config(config)
    config.additional_config["enable_fused_mc2"] = mode
    parallel.decode_context_parallel_size = 2
    with pytest.raises(ValueError, match="DCP"):
        _validate_realtime_eplb_config(config)
    parallel.decode_context_parallel_size = 1
    parallel.tensor_parallel_size, parallel.prefill_context_parallel_size, parallel.data_parallel_size = 8, 1, 2
    for count in (32, 48, 64):
        config.parallel_config.eplb_config.num_redundant_experts = count
        _validate_realtime_eplb_config(config)
    for count in (0, 15, 24, 80):
        config.parallel_config.eplb_config.num_redundant_experts = count
        with pytest.raises(ValueError, match="spare"):
            _validate_realtime_eplb_config(config)
    config.parallel_config.eplb_config.num_redundant_experts = 32
    config.additional_config["enable_fused_mc2"] = 0
    with pytest.raises(ValueError, match="HIXL"):
        _validate_realtime_eplb_config(config)
    config.additional_config["enable_fused_mc2"] = mode
    config.parallel_config.data_parallel_size = 3
    config.parallel_config.eplb_config.num_redundant_experts = 24
    with pytest.raises(ValueError, match="EP8 or EP16"):
        _validate_realtime_eplb_config(config)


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


def test_realtime_megamoe_retains_logical_ids_and_masked_sp_shards():
    runtime = RealtimeEplb.__new__(RealtimeEplb)
    runtime.fused, runtime.min_tokens, runtime.tp_rank = True, 4, 1
    runtime.one_source_group = True
    runtime._masks = {}
    runtime.set_batch_prefill_mask([5, 1], [5, 2], [0, 2], 8, "cpu")
    ids = torch.tensor([[0, 1], [3, 7], [0, 2], [4, 1]], dtype=torch.int32)
    kind = SimpleNamespace(name="FUSED_MC2")
    mask = torch.tensor([True, True, False, False])
    result, counts = runtime.route(0, ids, 4, 4, True, kind, mask, False, False, None)
    assert result is ids and counts is None
    assert runtime.active_rows.tolist() == [1, 0, 0, 0]
    runtime.set_batch_dummy()
    runtime.route(0, ids, 4, 4, True, kind, mask, True, False, None)
    assert runtime.active_rows is None
    with pytest.raises(ValueError, match="fall back"):
        runtime.route(0, ids, 4, 4, True, SimpleNamespace(name="ALLTOALL"), mask, True, False, None)


@pytest.mark.parametrize("capacity, topk", [(128, 8), (511, 8), (512, 8), (513, 8), (1024, 4), (1024, 8)])
def test_realtime_megamoe_indexed_regions_are_disjoint(capacity, topk):
    from vllm_ascend.distributed.eplb.realtime_mega_moe import MegaMoeLayout

    layout = MegaMoeLayout(16, 17, topk, 2048, 1024, capacity)
    max_recv = capacity * layout.ranks * topk
    base = 4 * 1024**2 + max_recv * (4 * layout.hidden + 8)
    for rows in {128, min(capacity, 4096 // topk)}:
        routes = ((rows * topk + 127) // 128) * 128
        indices = 4 * (max_recv + routes * layout.ranks * layout.slots)
        assert layout.workspace_bytes >= base + indices + 3 * 512
        native = 10 * 1024**2 + rows * topk * (3 * layout.hidden + 516)
        bitmap = (rows + 31) // 32 * 32 * layout.ranks * layout.slots
        assert layout.window_offset >= native + bitmap + 512
        assert layout.window_offset % 512 == 0


def test_realtime_megamoe_window_and_descriptor_limits():
    from vllm_ascend.distributed.eplb.realtime_mega_moe import MegaMoeLayout

    layout = MegaMoeLayout(8, 5, 4, 1024, 1024, 64)
    assert layout.window_offset >= 10 * 1024**2 + 64 * 4 * (3 * 1024 + 516)
    assert layout.required_window_bytes >= layout.window_offset + sum(layout.view_sizes) + 2 * 1024**2
    assert layout.workspace_bytes >= 64 * 8 * 4 * (4096 + 8)
    views = [
        [torch.empty(n // (1 if i < 2 else 8), dtype=torch.int8 if i < 2 else torch.int64) for _ in range(5)]
        for i, n in enumerate(layout.view_sizes)
    ]
    tables = layout.descriptors(views)
    for tensors, table in zip(views, tables, strict=True):
        assert table[0] == 8
        assert table[1:6] == [v.data_ptr() for v in tensors]
    views[2][-1] = views[2][-1].float()
    with pytest.raises(ValueError, match="Unexpected"):
        layout.descriptors(views)
    with pytest.raises(ValueError, match="1024"):
        MegaMoeLayout(8, 5, 4, 1024, 1024, 1025)
    with pytest.raises(ValueError, match="512"):
        MegaMoeLayout(16, 34, 4, 1024, 1024, 64)


@pytest.mark.parametrize("capacity", [1025, 1536, 2048, 2049, 3073, 4096])
def test_packed_prefill_capacity_is_separate_from_int8(capacity):
    from vllm_ascend.distributed.eplb.realtime_mega_moe import MegaMoeLayout

    shape = (16, 25, 6, 5120, 4608)
    layout = MegaMoeLayout(*shape, capacity, packed_int4=True)
    assert layout.workspace_bytes >= capacity * 16 * 6 * (6 * layout.hidden + 8)
    if capacity > 2048:
        first = MegaMoeLayout(*shape, 2048, packed_int4=True)
        delta = (capacity - first.capacity) * layout.ranks * layout.topk
        assert layout.workspace_bytes - first.workspace_bytes >= delta * (6 * layout.hidden + 8)
        shared = MegaMoeLayout(*shape, capacity, shared_count=1, shared_width=4608, packed_int4=True)
        assert shared.receive_budget == (2 * capacity * layout.topk + 127) // 128 * 128
        shared_min = capacity * (7 * layout.hidden + 2304 + 8)
        assert shared.workspace_bytes >= shared.receive_budget * (5 * layout.hidden + 8) + shared_min
        assert shared.workspace_bytes < layout.workspace_bytes // 4
    payload = capacity * layout.topk * (layout.hidden * 3 + 516)
    assert layout.window_offset >= 10 * 1024**2 + payload
    with pytest.raises(ValueError, match="1024 rows"):
        MegaMoeLayout(*shape, capacity)
    with pytest.raises(ValueError, match="overflow"):
        MegaMoeLayout(16, 25, 8, 8192, 4608, 4096, packed_int4=True)
    with pytest.raises(ValueError, match="4096 rows"):
        MegaMoeLayout(*shape, 4097, packed_int4=True)


@pytest.mark.parametrize("hidden,width", [(5120, 4608), (4096, 6144), (2048, 8192)])
@pytest.mark.parametrize("spares,shared_count", [(1, 1), (2, 1), (4, 2)])
def test_mixed_workspace_matches_packed_routes(hidden, width, spares, shared_count):
    from vllm_ascend.distributed.eplb.realtime_mega_moe import MegaMoeLayout

    def align(n):
        return (n + 511) // 512 * 512

    capacity, ranks, topk, slots = 2092, 16, 6, 24 + spares
    layout = MegaMoeLayout(
        ranks, slots, topk, hidden, width, capacity, shared_count, 4608, packed_int4=True, spares=spares
    )
    # Compute buffer sizes separately from the concrete row representation.
    rows = (2 * capacity * topk + 127) // 128 * 128
    assert rows == layout.receive_budget
    indices = 3 * 512 + 4 * (capacity * ranks * topk + 4096 * ranks * slots)
    accumulators = rows * 2 * max(hidden, width) * 2
    packed = rows * max(hidden, width // 2)
    route_limit = align(4 * 1024**2 + indices + accumulators + packed + rows * 8)
    n = capacity * shared_count
    projection = align(n * max(hidden, 4608) * 4)
    activation = align(n * 2304) + align(capacity * hidden)
    scales = align(capacity * 4) + align(n * 4)
    assert layout.workspace_bytes == route_limit + projection + activation + scales + align(n * hidden * 2)


@pytest.mark.parametrize(
    "ranks,capacity,packed,shared",
    [
        (8, 2048, True, 1),
        (16, 1023, True, 1),
        (16, 2048, True, 0),
        (16, 1024, False, 1),
        (16, 1024, True, 1),
        (16, 2048, True, 1),
        (16, 2092, True, 1),
        (16, 4096, True, 2),
    ],
)
def test_receive_budget_scope(ranks, capacity, packed, shared):
    from vllm_ascend.distributed.eplb.realtime_mega_moe import MegaMoeLayout

    layout = MegaMoeLayout(
        ranks, 26, 6, 5120, 4608, capacity, shared, 4608 if shared else 0, packed_int4=packed, spares=2
    )
    full = capacity * ranks * 6
    if ranks == 16 and packed and shared and capacity >= 1024:
        assert 12 * capacity <= layout.receive_budget < 12 * capacity + 128
        assert (full + layout.receive_budget - 1) // layout.receive_budget <= 8
        assert layout.receive_budget % 128 == 0
    else:
        assert layout.receive_budget == full


def test_packed_megamoe_spare_carries_both_compensation_vectors():
    from vllm_ascend.distributed.eplb.realtime_mega_moe import MegaMoeLayout

    layout = MegaMoeLayout(16, 25, 6, 5120, 4608, 1024, packed_int4=True)
    assert layout.workspace_bytes >= 1024 * 16 * 6 * (6 * 5120 + 8)
    assert layout.view_sizes == (11796480, 5898240, 36864, 40960, 18432, 20480)
    assert layout.required_window_bytes >= layout.window_offset + sum(layout.view_sizes) + 2 * 1024**2
    kinds = (torch.int8, torch.int8, torch.int64, torch.int64, torch.float32, torch.float32)
    views = [
        [torch.empty(n // dtype.itemsize, dtype=dtype)] * 25 for n, dtype in zip(layout.view_sizes, kinds, strict=True)
    ]
    assert len(layout.descriptors(views)) == 6
    views[-1][-1] = torch.empty(5120, dtype=torch.int32)
    with pytest.raises(ValueError, match="Unexpected MegaMoE view 5"):
        layout.descriptors(views)


def test_megamoe_dp_dummy_and_short_peers_still_enter_planning():
    runtime = RealtimeEplb.__new__(RealtimeEplb)
    runtime.fused, runtime.one_source_group, runtime.tp_rank = True, False, 1
    runtime.min_tokens, runtime._masks = 1024, {}
    ids = torch.zeros((3, 6), dtype=torch.int32)
    kind = SimpleNamespace(name="FUSED_MC2")
    runtime.set_batch_dummy()
    runtime.route(0, ids, 6, 6, False, kind, None, False, False, None)
    assert runtime.active_rows.tolist() == [0, 0, 0]
    runtime.has_prefill = True
    runtime.mask = torch.ones(5, dtype=torch.uint8)
    runtime._masks.clear()
    runtime.route(0, ids, 5, 6, False, kind, None, False, False, None)
    assert runtime.active_rows.tolist() == [1, 1, 0]
    runtime.one_source_group = True
    runtime.route(0, ids, 5, 6, False, kind, None, False, False, None)
    assert runtime.active_rows is None


@pytest.mark.parametrize("packed", [False, True])
def test_realtime_megamoe_shared_activation_and_buffer_contract(packed):
    from vllm_ascend.distributed.eplb.realtime_mega_moe import MegaMoeLayout

    # The shared expert has its own width and never occupies a routing slot.
    layout = MegaMoeLayout(16, 9, 8, 1024, 1024, 128, packed_int4=packed)
    shared = {
        "shared_l1_weights": [torch.empty(1024, 2048, dtype=torch.int8)],
        "shared_l2_weights": [torch.empty(1024, 1024, dtype=torch.int8)],
        "shared_l1_weights_sf": [torch.empty(2048, dtype=torch.int64)],
        "shared_l2_weights_sf": [torch.empty(1024, dtype=torch.int64)],
    }
    configured, views, tables = layout.bind_shared(shared, {"activation_clamp": 6.0})
    assert configured.slots == layout.slots
    assert configured.shared_count == 1 and configured.shared_width == 2048
    assert configured.activation_clamp == 6.0
    # The verified mixed path reuses one packed input row per route.
    # For this shape each shared segment already has a 512-byte stride.
    saving = layout.capacity * layout.ranks * layout.topk * layout.hidden if packed else 0
    shared_bytes = layout.capacity * (4 * 2048 + 1024 + 1024 + 4 + 4 + 2 * 1024)
    assert configured.workspace_bytes == layout.workspace_bytes - saving + shared_bytes
    assert configured.required_window_bytes == layout.required_window_bytes
    assert all(row[:2] == [8, view[0].data_ptr()] for row, view in zip(tables, views, strict=True))
    without, views, tables = layout.bind_shared({}, {"activation_clamp": None})
    assert without == layout and not views and len(tables) == 4
    with pytest.raises(ValueError, match="nonnegative"):
        layout.bind_shared(None, {"activation_clamp": -1})
    with pytest.raises(ValueError, match="SwiGLU"):
        layout.bind_shared(None, {"activation": "situglu"})
    with pytest.raises(ValueError, match="W8A8"):
        layout.bind_shared({**shared, "shared_weight1_type": 29}, {})
    with pytest.raises(ValueError, match="Missing"):
        layout.bind_shared({**shared, "shared_l1_weights_sf": None}, {})
    with pytest.raises(ValueError, match="Unexpected"):
        layout.bind_shared({**shared, "shared_l2_weights_sf": [torch.empty(512, dtype=torch.int64)]}, {})


@pytest.mark.parametrize("ranks, spares", [(8, 2), (8, 8), (16, 1), (16, 2), (16, 3), (16, 4)])
def test_mega_moe_spare_capacity(ranks, spares):
    from vllm_ascend.distributed.eplb.realtime_mega_moe import MegaMoeLayout

    layout = MegaMoeLayout(ranks, 24 + spares, 6, 5120, 4608, 1024, packed_int4=True, spares=spares)
    assert layout.masters == 24
    assert layout.required_window_bytes - layout.window_offset == (2 << 20) + spares * sum(layout.view_sizes)
    for bad in (0, 64 // ranks + 1, layout.slots):
        with pytest.raises(ValueError, match="spare"):
            MegaMoeLayout(ranks, layout.slots, 6, 5120, 4608, 1024, packed_int4=True, spares=bad)


@pytest.mark.parametrize(
    "scheduled, lengths, starts, expected",
    [
        ([1, 3, 2], [5, 20, 20], [5, 2, 18], [0, 1, 1, 1, 1, 1, 0, 0]),
        ([3, 1], [7, 11], [5, 11], [1, 1, 0, 0, 0, 0, 0, 0]),
        ([0], [16], [0], [0] * 8),
    ],
)
def test_mega_moe_uses_local_pcp_segments(scheduled, lengths, starts, expected):
    runtime = RealtimeEplb.__new__(RealtimeEplb)
    runtime.fused, runtime.min_tokens, runtime.tp_rank = True, 1024, 0
    runtime.one_source_group = False
    runtime._masks = {}
    runtime.set_batch_prefill_mask(scheduled, lengths, starts, len(expected), "cpu")
    ids = torch.zeros((len(expected), 2), dtype=torch.int32)
    kind = SimpleNamespace(name="FUSED_MC2")
    result, counts = runtime.route(0, ids, len(expected), len(expected), False, kind, None, False, False, None)
    assert result is ids and counts is None
    assert runtime.active_rows.tolist() == expected
    runtime.set_batch_dummy()
    runtime.route(0, ids, len(expected), len(expected), False, kind, None, False, False, None)
    assert runtime.active_rows.tolist() == [0] * len(expected)
