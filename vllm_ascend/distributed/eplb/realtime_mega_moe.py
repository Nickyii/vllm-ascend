# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Direct A3 MegaMoE launch with an on-device realtime placement prologue."""

from dataclasses import dataclass, replace
from pathlib import Path

import torch

_MIB = 1 << 20
_LIST_BYTES = 512
_INDEXED_MAX_ROUTES = 4096
_PACKED_CHUNK_ROWS = 4096


@dataclass(frozen=True)
class MegaMoeLayout:
    ranks: int
    slots: int
    topk: int
    hidden: int
    width: int  # gate and up projection together
    capacity: int
    shared_count: int = 0
    shared_width: int = 0
    activation_clamp: float | None = None
    packed_int4: bool = False
    spares: int = 1

    @property
    def masters(self):
        return self.slots - self.spares

    def __post_init__(self):
        if not 1 <= self.spares < self.slots or self.spares * self.ranks > 64:
            raise ValueError("Expected at least one primary per rank and 1 to 64 spare slots across the EP group")
        if self.ranks not in (8, 16) or not 2 <= self.slots <= 63 or self.ranks * self.masters > 512:
            raise ValueError("A3 realtime MegaMoE supports EP8/16 and up to 512 logical experts")
        capacity_limit = _PACKED_CHUNK_ROWS if self.packed_int4 else 1024
        if not 1 <= self.topk <= min(8, self.ranks * self.masters) or not 1 <= self.capacity <= capacity_limit:
            raise ValueError(f"A3 realtime MegaMoE requires top-k <= 8 and at most {capacity_limit} rows per rank")
        if self.hidden % 512 or self.width % 512 or not 0 < self.hidden <= 16384 or not 0 < self.width <= 32768:
            raise ValueError("Realtime MegaMoE requires aligned projection sizes")

        max_routes = self.capacity * self.ranks * min(self.slots, self.topk)
        if self.capacity > 2048 and 2 * max_routes * max(self.hidden, self.width) >= 2**32:
            raise ValueError("A single packed projection could overflow its row offsets")
        if self.activation_clamp is not None and not 0 <= self.activation_clamp <= torch.finfo(torch.float32).max:
            raise ValueError("SwiGLU activation clamp must be a nonnegative finite float")
        if not 0 <= self.shared_count <= 2 or (self.shared_count == 0) != (self.shared_width == 0):
            raise ValueError("Expected zero to two A3 shared experts and a matching projection width")
        if self.shared_width % 512 or not 0 <= self.shared_width <= 32768:
            raise ValueError("Expected an aligned shared W8A8 projection width")

    @property
    def receive_budget(self):
        # Limit mixed A3 EP16 scratch to two average rank loads. Overflow is
        # consumed in the native receive loop, including decode and padding.
        total = self.capacity * self.ranks * min(self.slots, self.topk)
        if not self.packed_int4 or not self.shared_count or self.ranks != 16 or self.capacity < 1024:
            return total
        return min(total, (2 * self.capacity * self.topk + 127) // 128 * 128)

    @property
    def workspace_bytes(self):
        max_routes = self.capacity * self.ranks * min(self.slots, self.topk)

        def align(n):
            return (n + 511) // 512 * 512

        # Mask routing adds an inverse map and per-source expanded indices.
        stride = (min(self.capacity * self.topk, _INDEXED_MAX_ROUTES) + 127) // 128 * 128
        indexed = 3 * 512 + 4 * (max_routes + stride * self.ranks * self.slots)
        # Match routed_row_bytes in the A3 binding. The verified mixed path
        # reuses the packed input row for the down-projection input.
        stride = max(self.hidden, self.width)
        if self.packed_int4 and self.shared_count:
            row_bytes = 4 * stride + max(self.hidden, self.width // 2) + 8
        else:
            row_bytes = (6 if self.packed_int4 else 4) * stride + 8
        routed = align(4 * _MIB + self.receive_budget * row_bytes + indexed)
        if not self.shared_count:
            return routed
        # A3 INT8 pair reuses the larger accumulator for GMM1 and GMM2.
        m, h, w = self.capacity, self.hidden, self.shared_width
        rows = m * self.shared_count
        segments = (rows * max(h, w) * 4, rows * (w // 2), m * h, m * 4, rows * 4, rows * h * 2)
        return routed + sum(align(n) for n in segments)

    @property
    def window_offset(self):
        # The arch22 non-deduplicated INT8 layout grows from the head:
        # reserved area, quantized activations, per-token scales and BF16 output.
        payload = self.capacity * self.topk * (self.hidden * 3 + 512 + 4)
        rows = min(self.capacity, _INDEXED_MAX_ROUTES // self.topk)
        bitmap = (rows + 31) // 32 * 32 * self.ranks * self.slots
        return (10 * _MIB + payload + 512 + bitmap + 511) // 512 * 512

    @property
    def view_sizes(self):
        h, w = self.hidden, self.width
        if self.packed_int4:
            return h * w // 2, h * w // 4, w * 8, h * 8, w * 4, h * 4
        return h * w, h * (w // 2), w * 8, h * 8

    @property
    def required_window_bytes(self):
        # 1 MiB for EPLB control and histograms, followed by disjoint staging rows for the spare slots.
        # Leave the last MiB to CANN's rank counters and per-core barriers.
        return self.window_offset + self.spares * sum(self.view_sizes) + 2 * _MIB

    @staticmethod
    def _lists(views, sizes, slots):
        address_rows = []
        for index, (group, size) in enumerate(zip(views, sizes, strict=True)):
            if len(group) != slots:
                raise ValueError("Expected one tensor per physical expert, including the spare")
            dtype = (torch.int8, torch.int8, torch.int64, torch.int64, torch.float32, torch.float32)[index]
            addresses = []
            for tensor in group:
                if tensor.dtype != dtype or tensor.nbytes != size or not tensor.is_contiguous():
                    raise ValueError(f"Unexpected MegaMoE view {index}, expected {size} bytes of {dtype}")
                addresses.append(tensor.data_ptr())
            # Tensor-list ABI: first word is a byte offset to the pointer array.
            address_rows.append([8, *addresses, *([0] * (_LIST_BYTES // 8 - 1 - slots))])
        return address_rows

    def descriptors(self, views):
        return self._lists(views, self.view_sizes, self.slots)

    def bind_shared(self, shared, activation):
        activation = activation or {}
        if set(activation) - {"activation", "activation_clamp"} or activation.get("activation", "swiglu") != "swiglu":
            raise ValueError("Realtime MegaMoE requires SwiGLU with an optional clamp")
        clamp = activation.get("activation_clamp")
        if not shared:
            return replace(self, activation_clamp=clamp), (), [[0] * (_LIST_BYTES // 8) for _ in range(4)]
        keys = ("shared_l1_weights", "shared_l2_weights", "shared_l1_weights_sf", "shared_l2_weights_sf")
        views = tuple(shared.get(key) for key in keys)
        if not all(isinstance(group, (list, tuple)) and group for group in views):
            raise ValueError("Missing shared expert weights or scales")
        types = ("shared_expert_quant_out_dtype", "shared_weight1_type", "shared_weight2_type")
        if any(shared.get(key) not in (None, 258) for key in types):
            raise ValueError("Shared experts require the A3 W8A8 descriptor family")
        h, w = self.hidden, views[2][0].numel()
        layout = replace(self, shared_count=len(views[0]), shared_width=w, activation_clamp=clamp)
        tables = self._lists(views, (h * w, h * (w // 2), w * 8, h * 8), layout.shared_count)
        return layout, views, tables


class MegaMoeExecution:
    """One stream-ordered workspace shared by the model's routed layers."""

    # Stripe transfers across four primary groups. A zero override is
    # reserved for the matched early-transfer control in device tests.
    def __init__(self, layout, layers, min_tokens, device, library=None, *, transfer_slices=4):
        path = library or Path(__file__).resolve().parents[2] / "librealtime_eplb_mega_ops.so"
        if not Path(path).is_file():
            raise RuntimeError("Build realtime MegaMoE against a CANN installation with arch22 MegaMoE headers")
        torch.ops.load_library(str(path))
        self.layout = layout
        self.min_tokens = min_tokens
        self.transfer_slices = transfer_slices
        self.device = device
        self.cores = int(torch.npu.get_device_properties(device).cube_core_num)
        self.tilings = {}
        self.layers = [None] * layers
        self.workspace = None
        self.tags = torch.full((layers, layout.ranks * layout.spares), -1, device=device, dtype=torch.int32)
        self.descriptors = [None] * layers
        self.views = [None] * layers
        self.epoch = 0

    def _register(self, index, views, shared, activation):
        layout, shared_views, shared_lists = self.layout.bind_shared(shared, activation)
        tables = layout.descriptors(views) + shared_lists
        if any(tensor.device != self.device for group in (*views, *shared_views) for tensor in group):
            raise ValueError("All expert views must be on the local NPU")
        if layout not in self.tilings:
            self.tilings[layout] = torch.ops._C_ascend.realtime_eplb_mega_tilings(
                layout.capacity,
                layout.hidden,
                layout.width,
                layout.ranks,
                layout.slots,
                layout.topk,
                self.cores,
                layout.shared_count,
                layout.shared_width,
                layout.activation_clamp,
                layout.packed_int4,
                layout.spares,
            ).to(self.device)
        if self.workspace is None or self.workspace.numel() < layout.workspace_bytes:
            self.workspace = torch.empty(layout.workspace_bytes, device=self.device, dtype=torch.uint8)
        self.views[index] = (views, shared_views)
        self.descriptors[index] = torch.tensor(tables, device=self.device, dtype=torch.int64)
        self.layers[index] = (layout, self.tilings[layout])

    def run(self, index, sym, x, ids, weights, mask, active, views, shared=None, activation=None):
        if sym.ccl_buffer_size < self.layout.required_window_bytes:
            raise ValueError(f"MegaMoE needs a KFC window of at least {self.layout.required_window_bytes} bytes")
        if x.shape[1] != self.layout.hidden or ids.shape != (x.shape[0], self.layout.topk):
            raise ValueError("Realtime MegaMoE input differs from the registered projection shape")
        if self.layers[index] is None:
            self._register(index, views, shared, activation)
        layout, tiling = self.layers[index]
        self.epoch += 1
        return torch.ops._C_ascend.npu_realtime_eplb_mega_moe(
            sym.context,
            x,
            ids.to(torch.int32).contiguous(),
            weights.to(torch.float32).contiguous(),
            self.descriptors[index],
            mask,
            self.workspace,
            tiling,
            active,
            self.tags[index],
            self.min_tokens,
            self.epoch,
            layout.window_offset,
            self.cores,
            layout.slots,
            layout.width,
            layout.shared_count,
            layout.shared_width,
            self.transfer_slices,
            layout.spares,
        )
