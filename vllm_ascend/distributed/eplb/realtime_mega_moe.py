# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Direct A3 MegaMoE launch with an on-device realtime placement prologue."""

from dataclasses import dataclass
from pathlib import Path

import torch

_MIB = 1 << 20
_LIST_BYTES = 512


@dataclass(frozen=True)
class MegaMoeLayout:
    ranks: int
    slots: int
    topk: int
    hidden: int
    width: int  # gate and up projection together
    capacity: int

    def __post_init__(self):
        if self.ranks not in (8, 16) or self.slots < 2 or self.ranks * (self.slots - 1) > 256:
            raise ValueError("A3 realtime MegaMoE supports EP8/16 and up to 256 logical experts")
        if not 1 <= self.topk <= min(8, self.ranks * (self.slots - 1)) or not 1 <= self.capacity <= 1024:
            raise ValueError("A3 realtime MegaMoE requires top-k <= 8 and at most 1024 rows per rank")
        if self.hidden % 512 or self.width % 512 or not 0 < self.hidden <= 16384 or not 0 < self.width <= 32768:
            raise ValueError("Realtime MegaMoE requires aligned W8A8 projection sizes")

    @property
    def workspace_bytes(self):
        max_routes = self.capacity * self.ranks * min(self.slots, self.topk)
        return 4 * _MIB + max_routes * (4 * max(self.hidden, self.width) + 8)

    @property
    def window_offset(self):
        # The arch22 non-deduplicated INT8 layout grows from the head:
        # reserved area, quantized activations, per-token scales and BF16 output.
        payload = self.capacity * self.topk * (self.hidden * 3 + 512 + 4)
        return (10 * _MIB + payload + 511) // 512 * 512

    @property
    def view_sizes(self):
        h, w = self.hidden, self.width
        return h * w, h * (w // 2), w * 8, h * 8

    @property
    def required_window_bytes(self):
        # 1 MiB for EPLB control and histograms, followed by one staged expert.
        # Leave the last MiB to CANN's rank counters and per-core barriers.
        return self.window_offset + sum(self.view_sizes) + 2 * _MIB

    def descriptors(self, views):
        address_rows = []
        for index, (group, size) in enumerate(zip(views, self.view_sizes, strict=True)):
            if len(group) != self.slots:
                raise ValueError("Expected one tensor per physical expert, including the spare")
            dtype = torch.int8 if index < 2 else torch.int64
            addresses = []
            for tensor in group:
                if tensor.dtype != dtype or tensor.nbytes != size or not tensor.is_contiguous():
                    raise ValueError(f"Unexpected MegaMoE view {index} for {self}")
                addresses.append(tensor.data_ptr())
            # Tensor-list ABI: first word is a byte offset to the pointer array.
            address_rows.append([8, *addresses, *([0] * (_LIST_BYTES // 8 - 1 - self.slots))])
        return address_rows


class MegaMoeExecution:
    """One stream-ordered workspace shared by the model's routed layers."""

    def __init__(self, layout, layers, min_tokens, device, library=None):
        path = library or Path(__file__).resolve().parents[2] / "librealtime_eplb_mega_ops.so"
        if not Path(path).is_file():
            raise RuntimeError("Build realtime MegaMoE against a CANN installation with arch22 MegaMoE headers")
        torch.ops.load_library(str(path))
        self.layout = layout
        self.min_tokens = min_tokens
        self.device = device
        self.cores = int(torch.npu.get_device_properties(device).cube_core_num)
        self.tiling = torch.ops._C_ascend.realtime_eplb_mega_tilings(
            layout.capacity, layout.hidden, layout.width, layout.ranks, layout.slots, layout.topk, self.cores
        ).to(device)
        self.workspace = torch.empty(layout.workspace_bytes, device=device, dtype=torch.uint8)
        self.tags = torch.full((layers, layout.ranks), -1, device=device, dtype=torch.int32)
        self.descriptors = [None] * layers
        self.views = [None] * layers
        self.epoch = 0

    def run(self, index, sym, x, ids, weights, mask, active, views):
        layout = self.layout
        if sym.ccl_buffer_size < layout.required_window_bytes:
            raise ValueError(f"MegaMoE needs a KFC window of at least {layout.required_window_bytes} bytes")
        if x.shape[1] != layout.hidden or ids.shape != (x.shape[0], layout.topk):
            raise ValueError("Realtime MegaMoE input differs from the registered projection shape")
        if self.descriptors[index] is None:
            # Hold the views for as long as their device addresses may be read.
            self.views[index] = views
            self.descriptors[index] = torch.tensor(layout.descriptors(views), device=self.device, dtype=torch.int64)
        self.epoch += 1
        return torch.ops._C_ascend.npu_realtime_eplb_mega_moe(
            sym.context,
            x,
            ids.to(torch.int32).contiguous(),
            weights.to(torch.float32).contiguous(),
            self.descriptors[index],
            mask,
            self.workspace,
            self.tiling,
            active,
            self.tags[index],
            self.min_tokens,
            self.epoch,
            layout.window_offset,
            self.cores,
            layout.slots,
            layout.width,
        )
