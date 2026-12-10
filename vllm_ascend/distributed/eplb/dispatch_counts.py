# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Exact dispatch metadata reuse for realtime EPLB on AllToAllV."""

from dataclasses import dataclass

import torch
from vllm.triton_utils import tl, triton


@dataclass(frozen=True, slots=True)
class EplbDispatchCounts:
    receive: torch.Tensor
    splits: torch.Tensor
    groups: torch.Tensor
    host_copy: "_PinnedSplitCopy"


class _PinnedSplitCopy:
    def __init__(self, ranks: int):
        self.host = torch.empty((2, ranks), dtype=torch.int64, pin_memory=True)
        self.produced = torch.npu.Event()
        self.copied = torch.npu.Event()

    def enqueue(self, splits: torch.Tensor, stream: torch.npu.Stream):
        self.produced.record(torch.npu.current_stream())
        with torch.npu.stream(stream):
            stream.wait_event(self.produced)
            self.host.copy_(splits, non_blocking=True)
            self.copied.record(stream)
            splits.record_stream(stream)

    def consume(self):
        # AllToAllV takes split sizes on the host. Wait only for this copy
        # after the caller has already submitted permutation and quantization.
        self.copied.synchronize()
        # The host slots are reused by this layer. The exchange and combine
        # own their metadata independently of that pinned buffer.
        return self.host.numpy().copy()


@triton.jit
def realtime_eplb_dispatch_counts(
    loads,
    transfer_count,
    transfer_ids,
    transfer_targets,
    copies,
    placement,
    quotas,
    receive,
    local_alloc,
    send,
    groups,
    rank,
    R: tl.constexpr,
    M: tl.constexpr,
    P: tl.constexpr,
):
    block = tl.program_id(0)
    axes = tl.arange(0, R)
    if block == P:
        # The native reroute uses exact per-source allocations. Move each
        # replica quota away from its master rank and into the target rank.
        count = tl.load(transfer_count).to(tl.int32)
        targets = tl.load(transfer_targets + axes, axes < count, -1).to(tl.int32)
        experts = tl.load(transfer_ids + axes, axes < count, 0).to(tl.int32)
        pids = tl.load(placement + experts[:, None] * R + axes[None, :])
        those_copies = tl.load(copies + experts).to(tl.int32)
        match = (pids == targets[:, None] * P + M) & (axes[None, :] < those_copies[:, None])
        quota = tl.load(local_alloc + experts[:, None] * R + axes[None, :])
        moved = tl.sum(tl.where(match, quota, 0), 1)
        owners = experts // M
        owner_delta = tl.sum(tl.where(axes[:, None] == owners[None, :], moved[None, :], 0), 1)
        target_delta = tl.sum(tl.where(axes[:, None] == targets[None, :], moved[None, :], 0), 1)
        ex = tl.arange(0, M)
        logical = axes[:, None] * M + ex[None, :]
        base_counts = tl.load(loads + rank * (R * M) + logical)
        tl.store(send + axes, tl.sum(base_counts, 1) - owner_delta + target_delta)
        return

    # Reproduce the solver's source-local preference and largest-remainder
    # rounding for the current rank's physical slots, including its spare.
    physical = rank * P + block
    owner = rank
    slot = block
    if slot < M:
        expert = owner * M + slot
    else:
        count = tl.load(transfer_count).to(tl.int32)
        targets = tl.load(transfer_targets + axes, axes < count, -1).to(tl.int32)
        ids = tl.load(transfer_ids + axes, axes < count, -1).to(tl.int32)
        expert = tl.max(tl.where(targets == owner, ids, -1), 0)

    if expert < 0:
        values = tl.full((R,), 0, tl.int32)
    else:
        count = tl.load(copies + expert).to(tl.int32)
        demand = tl.load(loads + axes * (M * R) + expert).to(tl.int32)
        if count == 1:
            values = demand
        else:
            positions = tl.load(placement + expert * R + axes, axes < count, -1).to(tl.int32)
            quota = tl.load(quotas + expert * R + axes, axes < count, 0).to(tl.int32)
            local_slot = positions == physical
            destinations = tl.where(axes < count, positions // P, 0)
            direct = tl.minimum(quota, tl.load(loads + destinations * (M * R) + expert).to(tl.int32))
            capacity = quota - direct
            left = demand - tl.sum(tl.where(axes[:, None] == destinations[None, :], direct[None, :], 0), 1)
            pool = tl.maximum(tl.sum(capacity, 0), 1)
            product = left[:, None] * capacity[None, :]
            assigned = product // pool
            residue = product % pool
            bonus_count = left - tl.sum(assigned, 1)
            my_capacity = tl.sum(tl.where(local_slot, capacity, 0), 0)
            my_direct = tl.sum(tl.where(local_slot, direct, 0), 0)
            my_product = left * my_capacity
            my_assigned = my_product // pool
            my_residue = my_product % pool
            tie_first = destinations < owner
            earlier = (residue > my_residue[:, None]) | ((residue == my_residue[:, None]) & tie_first[None, :])
            eligible = (capacity[None, :] > 0) & (axes[:, None] != destinations[None, :])
            preceding = tl.sum((earlier & eligible).to(tl.int32), 1)
            bonus = (my_capacity > 0) & (axes != owner) & (preceding < bonus_count)
            values = my_assigned + bonus.to(tl.int32) + tl.where(axes == owner, my_direct, 0)

    tl.store(receive + axes * P + slot, values)
    tl.store(groups + slot, tl.sum(values, 0))


@triton.jit
def realtime_eplb_pack_dispatch_splits(receive, send, packed, R: tl.constexpr, P: tl.constexpr, SLOTS: tl.constexpr):
    peers = tl.arange(0, R)
    experts = tl.arange(0, SLOTS)
    local = tl.load(receive + peers[:, None] * P + experts[None, :], experts[None, :] < P, 0)
    tl.store(packed + peers, tl.load(send + peers))
    tl.store(packed + R + peers, tl.sum(local, 1))


def _make_dispatch_counts(loads, outputs, rank, host_copy, copy_stream, ranks, masters, slots):
    assert loads.is_contiguous() and loads.dtype == torch.int32
    device = loads.device
    receive = torch.empty((ranks, slots), dtype=torch.int32, device=device)
    send = torch.empty(ranks, dtype=torch.int32, device=device)
    groups = torch.empty(slots, dtype=torch.int64, device=device)
    splits = torch.empty((2, ranks), dtype=torch.int64, device=device)
    realtime_eplb_dispatch_counts[(slots + 1,)](
        loads,
        outputs[0],
        outputs[1],
        outputs[3],
        outputs[5],
        outputs[6],
        outputs[7],
        receive,
        outputs[8],
        send,
        groups,
        rank,
        ranks,
        masters,
        slots,
    )
    realtime_eplb_pack_dispatch_splits[(1,)](receive, send, splits, ranks, slots, triton.next_power_of_2(slots))
    host_copy.enqueue(splits, copy_stream)
    return EplbDispatchCounts(receive, splits, groups, host_copy)


@triton.jit
def realtime_eplb_master_only_dispatch(
    loads,
    ids,
    mapped,
    receive,
    groups,
    splits,
    size,
    rank,
    R: tl.constexpr,
    M: tl.constexpr,
    P: tl.constexpr,
    TILE: tl.constexpr,
):
    block = tl.program_id(0)
    if block == 0:
        peers = tl.arange(0, R)
        experts = tl.arange(0, M)
        incoming = tl.load(loads + peers[:, None] * (R * M) + rank * M + experts[None, :])
        outgoing = tl.load(loads + rank * (R * M) + peers[:, None] * M + experts[None, :])
        tl.store(receive + peers[:, None] * P + experts[None, :], incoming)
        tl.store(receive + peers * P + M, 0)
        tl.store(groups + experts, tl.sum(incoming, axis=0))
        tl.store(groups + M, 0)
        tl.store(splits + peers, tl.sum(outgoing, axis=1))
        tl.store(splits + R + peers, tl.sum(incoming, axis=1))
    else:
        offset = (block - 1) * TILE + tl.arange(0, TILE)
        logical = tl.load(ids + offset, offset < size, -1)
        physical = logical // M * P + logical % M
        tl.store(mapped + offset, tl.where(logical >= 0, physical, logical), offset < size)


@triton.jit
def realtime_eplb_full_source_histogram(
    ids, matrix, rows, R: tl.constexpr, E: tl.constexpr, K: tl.constexpr, ROUTES: tl.constexpr
):
    source = tl.program_id(0)
    base = rows // R
    extra = rows % R
    begin = source * base + tl.minimum(source, extra)
    length = (base + (source < extra).to(tl.int32)) * K
    route = tl.arange(0, ROUTES)
    offset = tl.minimum(route, length - 1)
    raw = tl.load(ids + begin * K + offset, route < length, 0)
    valid = (raw >= 0) & (raw < E)
    expert = tl.where(valid, raw, 0)
    count = tl.histogram(expert, E, mask=(route < length) & valid)
    tl.store(matrix + source * E + tl.arange(0, E), count)


def full_source_histogram(ids, ranks, experts):
    rows, topk = ids.shape
    assert rows >= ranks > 1 and not experts & (experts - 1)
    matrix = torch.empty((ranks, experts), dtype=torch.int32, device=ids.device)
    # The collective-free dispatch reuses the same source order as tensor_split.
    tile = triton.next_power_of_2(triton.cdiv(rows, ranks) * topk)
    realtime_eplb_full_source_histogram[(ranks,)](
        ids.to(torch.int32).contiguous(),
        matrix,
        rows,
        ranks,
        experts,
        topk,
        tile,
    )
    return matrix


class EplbDispatchCountReuse:
    """Own the copy stream and each layer's pinned splits buffer."""

    @classmethod
    def for_layout(cls, rank, ranks, logical_experts, physical_slots, layer_count):
        masters, remainder = divmod(logical_experts, ranks)
        # This kernel reads the native single-spare placement/transfer ABI.
        # Both tl.arange tile widths must be powers of two.
        if remainder or masters <= 0 or physical_slots - masters != 1 or ranks & (ranks - 1) or masters & (masters - 1):
            return None
        return cls(rank, ranks, masters, physical_slots, layer_count)

    def __init__(self, rank, ranks, masters, slots, layer_count):
        self.rank = rank
        self.ranks = ranks
        self.masters = masters
        self.slots = slots
        self.copy_stream = None
        self.layer_copies = [None] * layer_count

    def enqueue(self, loads, outputs, layer_index):
        if self.copy_stream is None:
            self.copy_stream = torch.npu.Stream()
        host_copy = self.layer_copies[layer_index]
        if host_copy is None:
            host_copy = self.layer_copies[layer_index] = _PinnedSplitCopy(self.ranks)
        return _make_dispatch_counts(
            loads,
            outputs,
            self.rank,
            host_copy,
            self.copy_stream,
            self.ranks,
            self.masters,
            self.slots,
        )

    def enqueue_master_only(self, loads, ids, layer_index):
        if self.copy_stream is None:
            self.copy_stream = torch.npu.Stream()
        host_copy = self.layer_copies[layer_index]
        if host_copy is None:
            host_copy = self.layer_copies[layer_index] = _PinnedSplitCopy(self.ranks)
        mapped = torch.empty_like(ids)
        receive = torch.empty((self.ranks, self.slots), dtype=torch.int32, device=loads.device)
        groups = torch.empty(self.slots, dtype=torch.int64, device=loads.device)
        splits = torch.empty((2, self.ranks), dtype=torch.int64, device=loads.device)
        tile = 256
        realtime_eplb_master_only_dispatch[(1 + triton.cdiv(ids.numel(), tile),)](
            loads,
            ids,
            mapped,
            receive,
            groups,
            splits,
            ids.numel(),
            self.rank,
            self.ranks,
            self.masters,
            self.slots,
            tile,
        )
        host_copy.enqueue(splits, self.copy_stream)
        return mapped, EplbDispatchCounts(receive, splits, groups, host_copy)
