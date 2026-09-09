#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
#
"""Synchronous exact-load expert replication for eager prefill.

Naive Python baseline of UltraEP's quota planner: scatter_add histogram,
then every EP rank solves locally. Quota decomposition only fills this
rank's row (E x C), matching UltraEP's rank_quota_prefix — not a 64 x E
allocation table.
"""

from __future__ import annotations

import ctypes
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from vllm.logger import logger
from vllm.v1.utils import record_function_or_nullcontext

from vllm_ascend.distributed.parallel_state import get_realtime_eplb_group
from vllm_ascend.eplb.adaptor.vllm_adaptor import EPLB_EXPERT_WEIGHT_NAMES
from vllm_ascend.quantization.quant_type import QuantType

_RT_EPLB_DEBUG = os.environ.get("REALTIME_EPLB_DEBUG", "0") == "1"
_CPP_SOLVE_LIB = None
_CPP_SOLVE_ANNOUNCED = False
_CPP_SOLVE_FLAGS: tuple[bool, bool] | None = None
_CPP_MAX_RANKS = 64
_CPP_MAX_EXPERTS = 896
_CPP_MAX_XFER = 64
# R=1: at most master + one replica per expert, packed into this buffer.
_CPP_MAX_PACKED = _CPP_MAX_EXPERTS * 2
_CPP_BUFS: _CppSolveBufs | None = None


@dataclass
class _CppSolveBufs:
    n_transfers: ctypes.c_int
    threshold: ctypes.c_int
    xfer_expert: np.ndarray
    xfer_src: np.ndarray
    xfer_tgt: np.ndarray
    xfer_quota: np.ndarray
    n_inst: np.ndarray
    physical_ids: np.ndarray
    quotas: np.ndarray
    local_alloc: np.ndarray
    rank_before: np.ndarray
    rank_after: np.ndarray


@dataclass(frozen=True)
class ReplicaTransfer:
    logical_expert: int
    source_rank: int
    target_rank: int
    quota: int


@dataclass
class RealtimePlacement:
    transfers: tuple[ReplicaTransfer, ...]
    physical_ids: list[list[int]]
    quotas: list[list[int]]
    local_allocations: list[list[int]]
    rank_loads_before: np.ndarray
    rank_loads_after: np.ndarray
    threshold: int


def _try_threshold(
    global_loads: np.ndarray,
    *,
    num_ranks: int,
    masters_per_rank: int,
    threshold: int,
    min_tokens_per_replica: int,
) -> tuple[ReplicaTransfer, ...] | None:
    rank_loads = global_loads.reshape(num_ranks, masters_per_rank).sum(axis=1, dtype=np.int64)
    excess = np.maximum(rank_loads - threshold, 0)
    slack = np.maximum(threshold - rank_loads, 0)
    slot_used = np.zeros(num_ranks, dtype=np.bool_)
    exported = np.zeros(global_loads.shape[0], dtype=np.int64)
    transfers: list[ReplicaTransfer] = []

    source_order = sorted(range(num_ranks), key=lambda rank: (-int(excess[rank]), rank))
    for source_rank in source_order:
        if excess[source_rank] <= 0:
            continue
        first_expert = source_rank * masters_per_rank
        experts = range(first_expert, first_expert + masters_per_rank)
        expert_order = sorted(experts, key=lambda expert: (-int(global_loads[expert]), expert))

        for expert in expert_order:
            while excess[source_rank] > 0:
                available = int(global_loads[expert] - exported[expert] - 1)
                if available < min_tokens_per_replica:
                    break

                # R=1: slot_used already forbids a second replica on a rank.
                eligible = (slack >= min_tokens_per_replica) & (~slot_used)
                eligible[source_rank] = False
                if not bool(eligible.any()):
                    break
                # Highest slack, then lowest rank (np.argmax tie-breaks left).
                target_rank = int(np.where(eligible, slack, -1).argmax())
                quota = min(available, int(slack[target_rank]), max(int(excess[source_rank]), min_tokens_per_replica))
                if quota < min_tokens_per_replica:
                    break

                transfers.append(
                    ReplicaTransfer(
                        logical_expert=expert,
                        source_rank=source_rank,
                        target_rank=target_rank,
                        quota=quota,
                    )
                )
                slot_used[target_rank] = True
                exported[expert] += quota
                source_excess = int(excess[source_rank])
                excess[source_rank] = max(source_excess - quota, 0)
                if quota > source_excess:
                    slack[source_rank] += quota - source_excess
                slack[target_rank] -= quota

            if excess[source_rank] <= 0:
                break

        if excess[source_rank] > 0:
            return None

    return tuple(transfers)


def _decompose_local_allocations(
    loads_per_rank: np.ndarray,
    physical_ids: list[list[int]],
    quotas: list[list[int]],
    *,
    source_rank: int,
    physical_per_rank: int,
) -> list[list[int]]:
    """This rank's source→instance counts. UltraEP locality + proportional residual.

    Reads the full (R, E) load matrix and per-expert quotas; writes only
    ``[E][C]`` for ``source_rank``. Does not build a 64 x E allocation table.
    """
    num_experts = loads_per_rank.shape[1]
    local: list[list[int]] = []
    for expert in range(num_experts):
        inst_quotas = quotas[expert]
        hosts = [physical_id // physical_per_rank for physical_id in physical_ids[expert]]
        count = len(inst_quotas)
        host_remaining = loads_per_rank[:, expert].astype(np.int64, copy=True)
        remote_cap = [0] * count
        my_alloc = [0] * count
        my_load = int(host_remaining[source_rank])
        rem_my = my_load

        for inst_idx, host_rank in enumerate(hosts):
            quota = int(inst_quotas[inst_idx])
            local_fill = min(int(host_remaining[host_rank]), quota)
            host_remaining[host_rank] -= local_fill
            remote_cap[inst_idx] = quota - local_fill
            if host_rank == source_rank:
                my_alloc[inst_idx] += local_fill
                rem_my -= local_fill
        rem_my = max(rem_my, 0)

        total_remote = sum(remote_cap)
        if rem_my > 0 and total_remote > 0:
            assigned = 0
            remainders = [-1] * count
            for inst_idx in range(count):
                if hosts[inst_idx] == source_rank or remote_cap[inst_idx] <= 0:
                    continue
                scaled = rem_my * remote_cap[inst_idx]
                share = scaled // total_remote
                my_alloc[inst_idx] += share
                remainders[inst_idx] = scaled % total_remote
                assigned += share
            leftover = rem_my - assigned
            while leftover > 0:
                best_idx = -1
                for inst_idx in range(count):
                    if hosts[inst_idx] == source_rank or remainders[inst_idx] < 0:
                        continue
                    if best_idx < 0 or remainders[inst_idx] > remainders[best_idx] or (
                        remainders[inst_idx] == remainders[best_idx]
                        and (
                            hosts[inst_idx] < hosts[best_idx]
                            or (hosts[inst_idx] == hosts[best_idx] and inst_idx < best_idx)
                        )
                    ):
                        best_idx = inst_idx
                if best_idx < 0:
                    break
                my_alloc[best_idx] += 1
                remainders[best_idx] = -1
                leftover -= 1
        if sum(my_alloc) != my_load:
            raise RuntimeError(
                f"local quota split mismatch expert={expert} rank={source_rank} "
                f"alloc={sum(my_alloc)} load={my_load}"
            )
        local.append(my_alloc)
    return local


def _cpp_solve_lib():
    global _CPP_SOLVE_LIB
    if _CPP_SOLVE_LIB is not None:
        return _CPP_SOLVE_LIB
    path = os.environ.get("REALTIME_EPLB_CPP_SOLVE_SO", "").strip()
    if not path:
        repo = Path(__file__).resolve().parents[2]
        path = str(repo / "tests/ut/eplb/libsolve_realtime_placement.so")
    lib = ctypes.CDLL(path)
    lib.solve_realtime_placement_c.restype = ctypes.c_int
    lib.solve_realtime_placement_c.argtypes = [
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int),
    ]
    _CPP_SOLVE_LIB = lib
    return lib


def _cpp_bufs() -> _CppSolveBufs:
    global _CPP_BUFS
    if _CPP_BUFS is None:
        _CPP_BUFS = _CppSolveBufs(
            n_transfers=ctypes.c_int(0),
            threshold=ctypes.c_int(0),
            xfer_expert=np.zeros(_CPP_MAX_XFER, dtype=np.int32),
            xfer_src=np.zeros(_CPP_MAX_XFER, dtype=np.int32),
            xfer_tgt=np.zeros(_CPP_MAX_XFER, dtype=np.int32),
            xfer_quota=np.zeros(_CPP_MAX_XFER, dtype=np.int64),
            n_inst=np.zeros(_CPP_MAX_EXPERTS, dtype=np.int32),
            physical_ids=np.zeros(_CPP_MAX_PACKED, dtype=np.int32),
            quotas=np.zeros(_CPP_MAX_PACKED, dtype=np.int64),
            local_alloc=np.zeros(_CPP_MAX_PACKED, dtype=np.int64),
            rank_before=np.zeros(_CPP_MAX_RANKS, dtype=np.int64),
            rank_after=np.zeros(_CPP_MAX_RANKS, dtype=np.int64),
        )
    return _CPP_BUFS


def _solve_realtime_placement_cpp(
    loads_per_rank: np.ndarray,
    *,
    source_rank: int,
    balance_threshold: float,
    min_tokens_per_replica: int,
) -> RealtimePlacement:
    loads = np.ascontiguousarray(loads_per_rank, dtype=np.int64)
    num_ranks, num_experts = loads.shape
    if num_ranks > _CPP_MAX_RANKS or num_experts > _CPP_MAX_EXPERTS:
        raise ValueError(f"C++ solve supports at most {_CPP_MAX_RANKS}x{_CPP_MAX_EXPERTS}")
    bufs = _cpp_bufs()
    bufs.n_transfers.value = 0
    bufs.threshold.value = 0
    rc = _cpp_solve_lib().solve_realtime_placement_c(
        loads.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        num_ranks,
        num_experts,
        source_rank,
        float(balance_threshold),
        int(min_tokens_per_replica),
        ctypes.byref(bufs.n_transfers),
        bufs.xfer_expert.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        bufs.xfer_src.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        bufs.xfer_tgt.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        bufs.xfer_quota.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        bufs.n_inst.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        bufs.physical_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        bufs.quotas.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        bufs.local_alloc.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        bufs.rank_before.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        bufs.rank_after.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ctypes.byref(bufs.threshold),
    )
    if rc != 0:
        raise RuntimeError(f"C++ realtime solve failed rc={rc}")
    n_xfer = int(bufs.n_transfers.value)
    transfers = tuple(
        ReplicaTransfer(
            logical_expert=int(bufs.xfer_expert[i]),
            source_rank=int(bufs.xfer_src[i]),
            target_rank=int(bufs.xfer_tgt[i]),
            quota=int(bufs.xfer_quota[i]),
        )
        for i in range(n_xfer)
    )
    physical: list[list[int]] = []
    quota_lists: list[list[int]] = []
    local: list[list[int]] = []
    cursor = 0
    for count in bufs.n_inst[:num_experts].tolist():
        count = int(count)
        physical.append(bufs.physical_ids[cursor : cursor + count].tolist())
        quota_lists.append(bufs.quotas[cursor : cursor + count].tolist())
        local.append(bufs.local_alloc[cursor : cursor + count].tolist())
        cursor += count
    return RealtimePlacement(
        transfers=transfers,
        physical_ids=physical,
        quotas=quota_lists,
        local_allocations=local,
        rank_loads_before=bufs.rank_before[:num_ranks].copy(),
        rank_loads_after=bufs.rank_after[:num_ranks].copy(),
        threshold=int(bufs.threshold.value),
    )


def _cpp_solve_flags() -> tuple[bool, bool]:
    """EngineCore/worker spawn can drop non-config env; prefer eplb_config."""
    global _CPP_SOLVE_FLAGS
    if _CPP_SOLVE_FLAGS is not None:
        return _CPP_SOLVE_FLAGS
    env_on = os.environ.get("REALTIME_EPLB_CPP_SOLVE", "0") == "1"
    cfg_on = False
    try:
        from vllm_ascend.ascend_config import get_ascend_config

        cfg_on = bool(get_ascend_config().eplb_config.realtime_cpp_solve)
    except Exception:
        pass
    _CPP_SOLVE_FLAGS = (env_on, cfg_on)
    return _CPP_SOLVE_FLAGS


def solve_realtime_placement(
    loads_per_rank: np.ndarray,
    *,
    source_rank: int,
    balance_threshold: float,
    min_tokens_per_replica: int,
) -> RealtimePlacement:
    """Solve fixed-master R=1 placement and source-local routing allocations."""
    if loads_per_rank.ndim != 2:
        raise ValueError(f"loads_per_rank must be 2-D, got {loads_per_rank.shape}")
    env_on, cfg_on = _cpp_solve_flags()
    use_cpp = env_on or cfg_on
    global _CPP_SOLVE_ANNOUNCED
    if not _CPP_SOLVE_ANNOUNCED and source_rank == 0:
        logger.info(
            "realtime_eplb solver=%s env_cpp=%s cfg_cpp=%s so=%s",
            "cpp" if use_cpp else "python",
            env_on,
            cfg_on,
            os.environ.get("REALTIME_EPLB_CPP_SOLVE_SO", "") or "<default>",
        )
        _CPP_SOLVE_ANNOUNCED = True
    if use_cpp:
        return _solve_realtime_placement_cpp(
            loads_per_rank,
            source_rank=source_rank,
            balance_threshold=balance_threshold,
            min_tokens_per_replica=min_tokens_per_replica,
        )
    num_ranks, num_experts = loads_per_rank.shape
    if num_experts % num_ranks != 0:
        raise ValueError(f"num_experts must be divisible by num_ranks; got {num_experts=} {num_ranks=}")
    masters_per_rank = num_experts // num_ranks
    physical_per_rank = masters_per_rank + 1
    global_loads = loads_per_rank.sum(axis=0, dtype=np.int64)
    rank_loads_before = global_loads.reshape(num_ranks, masters_per_rank).sum(axis=1, dtype=np.int64)

    lower = int(math.ceil(float(rank_loads_before.sum()) / num_ranks * max(balance_threshold, 1.0)))
    upper = max(int(rank_loads_before.max(initial=0)), lower)
    best_threshold = upper
    best_transfers: tuple[ReplicaTransfer, ...] = ()
    lo, hi = lower, upper
    while lo <= hi:
        probe = (lo + hi) // 2
        transfers = _try_threshold(
            global_loads,
            num_ranks=num_ranks,
            masters_per_rank=masters_per_rank,
            threshold=probe,
            min_tokens_per_replica=min_tokens_per_replica,
        )
        if transfers is None:
            lo = probe + 1
        else:
            best_threshold = probe
            best_transfers = transfers
            hi = probe - 1

    physical_ids: list[list[int]] = [
        [(expert // masters_per_rank) * physical_per_rank + expert % masters_per_rank]
        for expert in range(num_experts)
    ]
    quotas: list[list[int]] = [[int(global_loads[expert])] for expert in range(num_experts)]
    for transfer in best_transfers:
        physical_ids[transfer.logical_expert].append(
            transfer.target_rank * physical_per_rank + masters_per_rank
        )
        quotas[transfer.logical_expert][0] -= transfer.quota
        quotas[transfer.logical_expert].append(transfer.quota)

    local_allocations = _decompose_local_allocations(
        loads_per_rank,
        physical_ids,
        quotas,
        source_rank=source_rank,
        physical_per_rank=physical_per_rank,
    )

    rank_loads_after = np.zeros(num_ranks, dtype=np.int64)
    for expert, expert_quotas in enumerate(quotas):
        for physical_id, quota in zip(physical_ids[expert], expert_quotas):
            rank_loads_after[physical_id // physical_per_rank] += quota

    return RealtimePlacement(
        transfers=best_transfers,
        physical_ids=physical_ids,
        quotas=quotas,
        local_allocations=local_allocations,
        rank_loads_before=rank_loads_before,
        rank_loads_after=rank_loads_after,
        threshold=best_threshold,
    )


def histogram_expert_loads(
    topk_ids: torch.Tensor,
    active: torch.Tensor,
    num_experts: int,
) -> torch.Tensor:
    """Fixed-shape [num_experts] counts. Invalid / inactive routes contribute 0."""
    flat = topk_ids.reshape(-1).to(torch.int64)
    valid = active.reshape(-1) & (flat >= 0) & (flat < num_experts)
    idx = flat.clamp(0, num_experts - 1)
    contrib = valid.to(torch.int32)
    local_load = torch.zeros(num_experts, dtype=torch.int32, device=flat.device)
    local_load.scatter_add_(0, idx, contrib)
    return local_load


class RealtimeEplbManager:
    """Per-layer synchronous realtime EPLB manager."""

    def __init__(
        self,
        *,
        layer_id: int,
        num_experts: int,
        balance_threshold: float,
        min_tokens_per_replica: int,
        log_interval: int,
    ):
        self.layer_id = layer_id
        self.num_experts = num_experts
        self.balance_threshold = balance_threshold
        self.min_tokens_per_replica = min_tokens_per_replica
        self.log_interval = log_interval
        self.iteration = 0
        self.group = get_realtime_eplb_group()
        self.rank = self.group.rank_in_group
        self.world_size = self.group.world_size
        if num_experts % self.world_size != 0:
            raise ValueError(f"realtime_eplb requires divisible experts; got {num_experts=} {self.world_size=}")
        self.masters_per_rank = num_experts // self.world_size
        self.physical_per_rank = self.masters_per_rank + 1

    def _active_route_mask(
        self,
        topk_ids: torch.Tensor,
        mc2_mask: torch.Tensor | None,
        prefill_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        valid = (topk_ids >= 0) & (topk_ids < self.num_experts)
        if prefill_mask is None:
            return torch.zeros_like(valid, dtype=torch.bool)
        valid = valid & prefill_mask[: topk_ids.shape[0]].to(torch.bool).unsqueeze(1)
        if mc2_mask is not None:
            token_mask = mc2_mask[: topk_ids.shape[0]].to(torch.bool)
            valid = valid & token_mask.unsqueeze(1)
        return valid

    def _dbg(self, phase: str, **fields) -> None:
        if not _RT_EPLB_DEBUG:
            return
        extra = " ".join(f"{key}={value}" for key, value in fields.items())
        logger.warning(
            "[rt_eplb] phase=%s ep=%s layer=%s iter=%s %s",
            phase,
            self.rank,
            self.layer_id,
            self.iteration,
            extra,
        )

    def _gather_loads(self, topk_ids: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        if _RT_EPLB_DEBUG:
            if topk_ids.is_npu:
                torch.npu.synchronize()
            n_active = int(active.reshape(-1).to(dtype=torch.int32).sum().item())
            self._dbg(
                "pre_hist",
                tok=int(topk_ids.shape[0]),
                route=int(topk_ids.numel()),
                active=n_active,
            )
            if n_active == 0:
                logger.warning(
                    "[rt_eplb] empty_active ep=%s layer=%s iter=%s tok=%s",
                    self.rank,
                    self.layer_id,
                    self.iteration,
                    int(topk_ids.shape[0]),
                )
        with record_function_or_nullcontext("RealtimeEPLB histogram"):
            local_load = histogram_expert_loads(topk_ids, active, self.num_experts)
        self._dbg("pre_gather", hist=tuple(local_load.shape))
        with record_function_or_nullcontext("RealtimeEPLB load allgather"):
            gathered = self.group.all_gather(local_load, dim=0).reshape(self.world_size, self.num_experts)
        self._dbg("post_gather")
        return gathered

    def _sync_weights(self, layer: torch.nn.Module, placement: RealtimePlacement) -> tuple[int, int, float]:
        """Copy replica weights. p2p_ms is this rank's DMA, not an EP barrier.

        `wait()` only completes the host request. One `synchronize` after it
        includes HCCL DMA on this device. Skip ranks return 0. Critical path
        is max(p2p_ms) across ranks for the same layer/iteration — do not
        insert a 64-rank barrier just to measure.
        """
        weight_key = (QuantType.W4A8, False)
        tensor_names = EPLB_EXPERT_WEIGHT_NAMES[weight_key]
        ops: list[dist.P2POp] = []
        outbound_bytes = 0
        inbound_bytes = 0
        for transfer in sorted(
            placement.transfers,
            key=lambda item: (item.logical_expert, item.source_rank, item.target_rank),
        ):
            source_local = transfer.logical_expert % self.masters_per_rank
            for tensor_name in tensor_names:
                tensors = getattr(layer, tensor_name)
                if self.rank == transfer.source_rank:
                    outbound_bytes += tensors[source_local].numel() * tensors[source_local].element_size()
                    ops.append(
                        dist.P2POp(
                            dist.isend,
                            tensors[source_local],
                            self.group.ranks[transfer.target_rank],
                            group=self.group.device_group,
                        )
                    )
                elif self.rank == transfer.target_rank:
                    inbound_bytes += tensors[self.masters_per_rank].numel() * tensors[self.masters_per_rank].element_size()
                    ops.append(
                        dist.P2POp(
                            dist.irecv,
                            tensors[self.masters_per_rank],
                            self.group.ranks[transfer.source_rank],
                            group=self.group.device_group,
                        )
                    )
        if not ops:
            self._dbg("skip_p2p", xfer=len(placement.transfers))
            return outbound_bytes, inbound_bytes, 0.0
        # Drop leftover hist/allgather so they are not billed to the copy.
        torch.npu.synchronize()
        started = time.perf_counter()
        self._dbg("pre_p2p", xfer=len(placement.transfers), ops=len(ops))
        with record_function_or_nullcontext("RealtimeEPLB weight P2P wait"):
            for request in dist.batch_isend_irecv(ops):
                request.wait()
            torch.npu.synchronize()
        self._dbg("post_p2p", xfer=len(placement.transfers))
        return outbound_bytes, inbound_bytes, (time.perf_counter() - started) * 1000

    def _reroute(
        self,
        logical_topk_ids: torch.Tensor,
        active: torch.Tensor,
        placement: RealtimePlacement,
    ) -> torch.Tensor:
        with record_function_or_nullcontext("RealtimeEPLB quota reroute"):
            flat_logical = logical_topk_ids.reshape(-1)
            valid_logical = (flat_logical >= 0) & (flat_logical < self.num_experts)
            master_physical = (
                torch.div(flat_logical.clamp(0, self.num_experts - 1), self.masters_per_rank, rounding_mode="floor")
                * self.physical_per_rank
                + torch.remainder(flat_logical.clamp(0, self.num_experts - 1), self.masters_per_rank)
            )
            flat_physical = torch.where(valid_logical, master_physical, flat_logical).to(logical_topk_ids.dtype)

            active_positions = torch.nonzero(active.reshape(-1), as_tuple=False).flatten()
            active_ids = flat_logical[active_positions].to(torch.int64)
            ordinal = torch.arange(active_ids.numel(), dtype=torch.int64, device=active_ids.device)
            # Unique composite keys preserve row-major order within each
            # expert without relying on backend support for stable argsort.
            order = torch.argsort(active_ids * (active_ids.numel() + 1) + ordinal)

            destination_ids: list[int] = []
            destination_counts: list[int] = []
            for expert in range(self.num_experts):
                for physical_id, count in zip(
                    placement.physical_ids[expert],
                    placement.local_allocations[expert],
                ):
                    if count > 0:
                        destination_ids.append(physical_id)
                        destination_counts.append(count)

            ids_tensor = torch.tensor(
                destination_ids,
                dtype=logical_topk_ids.dtype,
                device=logical_topk_ids.device,
            )
            counts_tensor = torch.tensor(destination_counts, dtype=torch.int64, device=logical_topk_ids.device)
            sorted_destinations = torch.repeat_interleave(ids_tensor, counts_tensor)
            if sorted_destinations.numel() != active_positions.numel():
                raise RuntimeError(
                    "realtime reroute allocation mismatch: "
                    f"destinations={sorted_destinations.numel()} active={active_positions.numel()}"
                )
            destinations = torch.empty_like(sorted_destinations)
            destinations[order] = sorted_destinations
            flat_physical[active_positions] = destinations
            return flat_physical.reshape_as(logical_topk_ids)

    def update_and_reroute(
        self,
        layer: torch.nn.Module,
        logical_topk_ids: torch.Tensor,
        mc2_mask: torch.Tensor | None,
        prefill_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        started = time.perf_counter()
        active = self._active_route_mask(logical_topk_ids, mc2_mask, prefill_mask)
        t0 = time.perf_counter()
        loads_per_rank = self._gather_loads(logical_topk_ids, active)
        if loads_per_rank.is_npu:
            torch.npu.synchronize()
        gather_ms = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        host_loads = loads_per_rank.cpu().numpy()
        d2h_ms = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        with record_function_or_nullcontext("RealtimeEPLB CPU quota solve"):
            placement = solve_realtime_placement(
                host_loads,
                source_rank=self.rank,
                balance_threshold=self.balance_threshold,
                min_tokens_per_replica=self.min_tokens_per_replica,
            )
        solve_ms = (time.perf_counter() - t0) * 1000
        outbound_bytes, inbound_bytes, p2p_ms = self._sync_weights(layer, placement)
        t0 = time.perf_counter()
        physical_topk_ids = self._reroute(logical_topk_ids, active, placement)
        reroute_ms = (time.perf_counter() - t0) * 1000

        self.iteration += 1
        # Only EP rank 0 logs. All 64 ranks writing the same line contended the
        # per-node log file; shuffle/force-balance have no such burst.
        if self.log_interval > 0 and self.rank == 0 and self.iteration % self.log_interval == 0:
            before_mean = max(float(placement.rank_loads_before.mean()), 1.0)
            after_mean = max(float(placement.rank_loads_after.mean()), 1.0)
            copy_bytes = max(outbound_bytes, inbound_bytes)
            hccs_bound_ms = copy_bytes / 140e9 * 1000.0
            env_on, cfg_on = _cpp_solve_flags()
            logger.info(
                "[realtime_eplb] solver=%s layer=%d iteration=%d replicas=%d threshold=%d "
                "rank_imbalance=%.4f->%.4f local_outbound_bytes=%d local_inbound_bytes=%d "
                "host_ms=%.3f gather_ms=%.3f d2h_ms=%.3f solve_ms=%.3f p2p_ms=%.3f "
                "hccs_bound_ms=%.3f reroute_ms=%.3f",
                "cpp" if (env_on or cfg_on) else "python",
                self.layer_id,
                self.iteration,
                len(placement.transfers),
                placement.threshold,
                float(placement.rank_loads_before.max(initial=0)) / before_mean,
                float(placement.rank_loads_after.max(initial=0)) / after_mean,
                outbound_bytes,
                inbound_bytes,
                (time.perf_counter() - started) * 1000,
                gather_ms,
                d2h_ms,
                solve_ms,
                p2p_ms,
                hccs_bound_ms,
                reroute_ms,
            )
        return physical_topk_ids
