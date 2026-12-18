# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Current-prefill routing against fixed primary experts and per-layer spare rows."""

import os
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from vllm.distributed import get_ep_group, get_tp_group
from vllm.logger import logger

from vllm_ascend.distributed.eplb.dispatch_counts import EplbDispatchCountReuse, full_source_histogram
from vllm_ascend.distributed.eplb.eplb_communicator import AscendHixlEplbCommunicator, _HixlSession


def _transfer_plan_stride(ranks: int) -> int:
    # The scalar transfer count and MTE3 vector writes must use separate
    # 64-byte cache lines. Keep already aligned int32 rows compact and use
    # the validated 128-byte spacing when a row ends inside a line.
    cache_line_words = 64 // 4
    padded_words = 128 // 4
    if ranks % cache_line_words == 0:
        return ranks
    return ((ranks + padded_words - 1) // padded_words) * padded_words


class _RealtimeHixl(AscendHixlEplbCommunicator):
    """Use registered primary rows as READ sources and the local spare as destination."""

    def _local_send_meta(self):
        self.local_rows = super()._local_send_meta()
        return self.local_rows

    def read_spare(self, layer, views, expert, masters):
        session = self._require_session()
        owner, slot = divmod(expert, masters)
        descriptors = []
        for i in range(views):
            local, size = self.local_rows[layer, i]
            remote, stride = self._remote_send_meta[owner][layer, i]
            if size != stride:
                raise RuntimeError("Peer expert row size changed")
            descriptors.append((local[masters], remote[slot], size))
        session._start_transfers({owner: descriptors})
        session._wait_for_transfers(session._requests)


class RealtimeEplb:
    @classmethod
    def from_model(cls, model, model_config, options):
        from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts

        layers = [layer for layer in model.modules() if isinstance(layer, AscendRoutedExperts)]
        group = get_ep_group()
        experts = model_config.get_num_experts()
        ranks = group.world_size
        if not layers or not 0 < experts <= 896 or not 0 < ranks <= 64 or experts % ranks or ranks % 8:
            raise ValueError(f"Unsupported realtime kernel layout: {experts} experts over {ranks} ranks")
        masters = experts // ranks
        slots = layers[0].local_num_experts
        for layer in layers:
            if slots <= masters or layer.local_num_experts != slots or layer.moe_config.num_logical_experts != experts:
                raise ValueError("Realtime EPLB requires uniform, contiguous per-rank primaries and spare slots")
            if layer.quant_type.name not in ("W4A8", "W8A8") or layer.mix_placement:
                raise ValueError("Realtime EPLB requires separate W4A8 or W8A8 routed expert storage")
        return cls(group, layers, experts, options)

    def __init__(self, group, layers, experts, options):
        self.group = group
        self.ranks = group.world_size
        self.rank = group.rank_in_group
        tp = get_tp_group()
        if not set(tp.ranks).issubset(group.ranks):
            raise ValueError("Realtime EPLB requires the token source TP group to be contained in its EP group")
        self.tp_size, self.tp_rank = tp.world_size, tp.rank_in_group
        self.one_source_group = tuple(tp.ranks) == tuple(group.ranks)
        self.experts = experts
        self.masters = experts // self.ranks
        self.slots = layers[0].local_num_experts
        self.min_tokens = options.min_replica_tokens
        self.histogram_max = options.full_histogram_max_tokens
        # An EP collective can only be replaced when every peer uses the same input batch.
        from vllm_ascend.ascend_config import get_ascend_config, is_mega_moe_supported

        self.fused = bool(get_ascend_config().enable_fused_mc2)
        if self.fused:
            from vllm_ascend.distributed.parallel_state import get_mc2_group

            start = self.rank // self.tp_size * self.tp_size
            if (
                not is_mega_moe_supported()
                or tuple(group.ranks) != tuple(get_mc2_group().ranks)
                or tuple(tp.ranks) != tuple(group.ranks[start : start + self.tp_size])
            ):
                raise ValueError("Realtime MegaMoE requires aligned TP subgroups in the ordered EP/MC2 group")
            formats = {layer.quant_type.name for layer in layers}
            if len(formats) != 1 or not formats <= {"W8A8", "W4A8"}:
                raise ValueError("Realtime MegaMoE requires a uniform A3 W8A8 or W4A8 routed expert layout")
            self.packed_int4 = formats == {"W4A8"}
        self.counts = (
            EplbDispatchCountReuse.for_layout(self.rank, self.ranks, experts, self.slots, len(layers))
            if self.one_source_group and not self.fused
            else None
        )
        self.mask = None
        self.full = False
        self.has_prefill = False
        self._masks = {}
        self.pending: Future | None = None
        self.resident = [None] * len(layers)
        self.device = torch.device("npu", torch.npu.current_device())
        self.mega = None
        self.active_rows = None
        if not self.fused:
            if self.slots != self.masters + 1:
                raise ValueError("The separate HIXL transfer-plan kernel requires one spare per EP rank")
            self._init_transfers(group, layers)
        for index, layer in enumerate(layers):
            # Physical mapping is owned by one backend only.
            layer.router.eplb_state = None
            layer.realtime_eplb = (self, index)
        logger.info(
            "Realtime EPLB ready rank=%d layers=%d experts=%d slots/rank=%d backend=%s",
            self.rank,
            len(layers),
            self.experts,
            self.slots,
            "mega_moe" if self.fused else "hixl",
        )

    def _init_transfers(self, group, layers):
        library = Path(__file__).resolve().parents[2] / "librealtime_eplb_ops.so"
        if not library.is_file():
            raise RuntimeError("Realtime EPLB requires the A3 native kernels from the vLLM-Ascend build")
        torch.ops.load_library(str(library))
        views = [tuple(layer.get_expert_weights()) for layer in layers]
        self.plan_stride = _transfer_plan_stride(self.ranks)
        words = 3 * self.plan_stride + 1
        self.plans = [torch.empty(words, dtype=torch.int32, device=self.device) for _ in layers]
        self.host_plans = [torch.empty(words, dtype=torch.int32, pin_memory=True) for _ in layers]
        self.copy_stream = torch.npu.Stream()
        self.signal_stream = torch.npu.Stream()
        self.comm = _RealtimeHixl(group.cpu_group, views, views[0])
        self.session = _HixlSession(group.cpu_group)
        self.session.initialize({"target": self.comm})
        self.view_counts = [len(view) for view in views]
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="eplb-read")
        self.reads = self.hits = self.solves = 0

    def set_batch_prefill_mask(self, scheduled, prompt_len, computed, padded, device):
        mask = np.zeros(padded, dtype=np.uint8)
        cursor = 0
        count = 0
        for n, end, previous in zip(scheduled, prompt_len, computed, strict=True):
            n = int(n)
            take = min(n, max(0, int(end) - int(previous)))
            mask[cursor : cursor + take] = 1
            cursor += n
            count += take
        self.has_prefill = count > 0
        self.full = padded > 0 and count == padded
        self.mask = torch.from_numpy(mask).to(device, non_blocking=True) if self.has_prefill else None
        self._masks.clear()

    def set_batch_dummy(self):
        self.has_prefill = self.full = False
        self.mask = None
        self._masks.clear()

    def short_allowed(self, layer, comm_type, profile):
        from vllm_ascend.ops.fused_moe.router.fused_topk_router import AscendFusedTopKRouter
        from vllm_ascend.ops.fused_moe.router.grouped_topk_router import AscendGroupedTopKRouter

        r = layer.router
        return (
            not profile
            and self.full
            and self.counts is not None
            and self.mask.numel() < self.min_tokens
            and comm_type.name == "ALLTOALL"
            and not layer.moe_config.is_sequence_parallel
            and type(r) in (AscendGroupedTopKRouter, AscendFusedTopKRouter)
            and getattr(r, "tid2eid", None) is None
            and getattr(r, "bias_vl", None) is None
            and not getattr(r, "num_fused_shared_experts", 0)
        )

    def replicated_topk(self, layer, hidden, logits, input_ids, prepare):
        rows = self.mask.numel()
        if self.experts & (self.experts - 1) or not self.ranks <= rows <= self.histogram_max:
            return None
        if (
            prepare.tp_size != self.ranks
            or prepare.tp_rank != self.rank
            or hidden.shape[0] != rows
            or logits.shape != (rows, self.experts)
        ):
            return None
        weights, ids = layer._select_experts(hidden, logits, False, input_ids)
        loads = full_source_histogram(ids, self.ranks, self.experts)
        base, extra = divmod(rows, self.ranks)
        first = self.rank * base + min(self.rank, extra)
        size = base + (self.rank < extra)
        return weights.narrow(0, first, size), ids.narrow(0, first, size), loads

    def _active(self, offset, valid, rows, mask, k):
        key = offset, valid, rows, k
        if mask is None and key in self._masks:
            return self._masks[key]
        active = (
            self.mask[offset : offset + min(valid, rows)]
            if self.mask is not None
            else torch.zeros(rows, dtype=torch.uint8, device=self.device)
        )
        if rows > active.numel():
            active = torch.nn.functional.pad(active, (0, rows - active.numel()))
        if mask is not None:
            active = (active.bool() & mask[:rows].bool()).to(torch.uint8)
        pair = active, active.repeat_interleave(k)
        if mask is None:
            self._masks[key] = pair
        return pair

    def route(self, layer_index, ids, source_rows, padded_rows, is_sp, kind, mask, profile, short, full_loads):
        if self.fused:
            if kind.name != "FUSED_MC2":
                raise ValueError("Realtime MegaMoE cannot fall back to a separate dispatch")
            self.active_rows = None
            # A different DP group can have prefill even during our dummy
            # forward. Enter the same device barriers with an empty mask and
            # leave the global minimum check to the solver in that case.
            local = not profile and self.has_prefill
            if not self.one_source_group or (local and self.mask.numel() >= self.min_tokens):
                size = source_rows if is_sp else ids.shape[0]
                key = ("mega", size, ids.shape[0])
                if key not in self._masks:
                    start = self.tp_rank * size
                    active = (
                        self.mask[start : start + size]
                        if local
                        else torch.zeros(ids.shape[0], device=ids.device, dtype=torch.uint8)
                    )
                    if active.numel() < ids.shape[0]:
                        active = torch.nn.functional.pad(active, (0, ids.shape[0] - active.numel()))
                    if mask is not None:
                        active = active & mask[: ids.shape[0]].to(torch.uint8)
                    self._masks[key] = active
                self.active_rows = self._masks[key]
            return ids, None
        # An idle DP peer still receives tokens from active peers and must enter their EP collectives.
        if profile or (self.one_source_group and not self.has_prefill):
            return ids + torch.div(ids, self.masters, rounding_mode="floor"), None
        if kind.name not in ("MC2", "ALLTOALL"):
            raise ValueError(f"Unsupported realtime prefill dispatch {kind.name}")
        if self.pending is not None:
            raise RuntimeError("The previous expert computation did not consume its weight dependency")
        if is_sp:
            first, size = self.tp_rank * source_rows, source_rows
        else:
            q, extra = divmod(padded_rows, self.tp_size)
            first, size = self.tp_rank * q + min(self.tp_rank, extra), q + (self.tp_rank < extra)
        logical = ids.to(torch.int32).contiguous()
        active, route_mask = self._active(first, size, ids.shape[0], mask, ids.shape[1])
        ops = torch.ops._C_ascend
        loads = full_loads
        if loads is None:
            histogram = ops.npu_realtime_eplb_histogram(logical, active, self.experts)
            loads = self.group.all_gather(histogram, dim=0).reshape(self.ranks, self.experts)
        count_rows = source_rows * self.ranks if is_sp else padded_rows
        use_counts = (
            self.counts is not None
            and kind.name == "ALLTOALL"
            and self.full
            and count_rows == self.mask.numel()
            and mask is None
        )
        if short and use_counts:
            mapped, counts = self.counts.enqueue_master_only(loads, logical, layer_index)
            return mapped.to(ids.dtype), counts
        if full_loads is not None:
            raise RuntimeError("Full-source counts require the master-only route")
        outputs = ops.npu_realtime_eplb_solve_into_transfer_plan(
            loads, self.rank, 1.1, self.min_tokens, self.slots - self.masters, self.plans[layer_index]
        )
        self.solves += 1
        produced = torch.npu.current_stream().record_event()
        with torch.npu.stream(self.copy_stream):
            self.copy_stream.wait_event(produced)
            self.host_plans[layer_index].copy_(self.plans[layer_index], non_blocking=True)
            copied = self.copy_stream.record_event()
        self.pending = self.worker.submit(self._read_plan, layer_index, copied)
        counts = self.counts.enqueue(loads, outputs, layer_index) if use_counts else None
        mapped = ops.npu_realtime_eplb_reroute(logical, route_mask, outputs[5], outputs[6], outputs[8], self.slots)
        return mapped.to(ids.dtype), counts

    def _read_plan(self, layer, copied):
        self.session._set_hixl_context()
        copied.synchronize()
        plan = self.host_plans[layer].numpy()
        count = int(plan[-1])
        if not 0 <= count <= self.ranks:
            raise RuntimeError(f"Invalid realtime transfer count {count}")
        seen = False
        for index in range(count):
            target = int(plan[2 * self.plan_stride + index])
            if target != self.rank:
                continue
            expert = int(plan[index])
            source = int(plan[self.plan_stride + index])
            if seen or not 0 <= expert < self.experts or source != expert // self.masters or source == target:
                raise RuntimeError("Invalid realtime expert transfer descriptor")
            seen = True
            if self.resident[layer] == expert:
                self.hits += 1
                continue
            self.resident[layer] = None
            self.comm.read_spare(layer, self.view_counts[layer], expert, self.masters)
            self.resident[layer] = expert
            self.reads += 1

    def wait_before_gmm(self):
        future, self.pending = self.pending, None
        if future is None:
            return
        if future.done():
            future.result()
            return
        # A normal unrecorded event is already complete. ExternalEvent allows
        # a device wait to be submitted before the producer records the event.
        import torch_npu

        ready = torch_npu.npu.ExternalEvent()
        ready.wait(torch.npu.current_stream())
        future.add_done_callback(lambda finished: self._publish_read(finished, ready))

    def _publish_read(self, finished, ready):
        try:
            finished.result()
            with torch.npu.device(self.device):
                ready.record(self.signal_stream)
        except BaseException:
            # A wait is already queued. Releasing it would consume a partial
            # weight row, while a callback exception alone would strand the
            # waiting stream. Let the executor observe this worker's failure.
            logger.exception("Realtime EPLB could not publish a completed expert READ")
            os._exit(1)

    def apply_mega_moe(self, index, sym, x, ids, weights, mask, views, shared=None, activation=None):
        if not self.fused:
            raise RuntimeError("A standalone EPLB plan cannot be consumed by MegaMoE")
        if self.mega is None:
            from vllm_ascend.distributed.eplb.realtime_mega_moe import MegaMoeExecution, MegaMoeLayout

            layout = MegaMoeLayout(
                self.ranks,
                self.slots,
                ids.shape[1],
                x.shape[1],
                views[2][0].numel(),
                sym.num_max_tokens_per_rank,
                packed_int4=self.packed_int4,
                spares=self.slots - self.masters,
            )
            self.mega = MegaMoeExecution(layout, len(self.resident), self.min_tokens, self.device)
            logger.info(
                "Realtime MegaMoE mixed kernel rank=%d layout=%s window=%d shared_experts=%d",
                self.rank,
                layout,
                sym.ccl_buffer_size,
                len(shared["shared_l1_weights"]) if shared else 0,
            )
        return self.mega.run(index, sym, x, ids, weights, mask, self.active_rows, views, shared, activation)

    def close(self):
        if self.fused:
            self.mega = None
            return
        self.worker.shutdown(wait=True)
        try:
            self.wait_before_gmm()
        finally:
            self.session.close()
        logger.info(
            "Realtime EPLB rank=%d solves=%d reads=%d resident_hits=%d", self.rank, self.solves, self.reads, self.hits
        )
