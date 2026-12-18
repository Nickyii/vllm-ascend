# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Numerical EP test. Run with torchrun on one A3 supernode, one process per device."""

import argparse
import hashlib
import json
import os
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu
from cann_ops_transformer.ops import get_symm_buffer_for_mega_moe, mega_moe

from vllm_ascend.distributed.eplb import realtime_mega_moe as runtime_module
from vllm_ascend.distributed.eplb.realtime_mega_moe import MegaMoeExecution, MegaMoeLayout


def make_views(shape, rank, device):
    generator = torch.Generator().manual_seed(rank + 1)
    parts = []
    for dims in ((shape.hidden, shape.width), (shape.width // 2, shape.hidden)):
        if shape.packed_int4:
            packed = (shape.slots, dims[0], dims[1] // 2)
            raw = torch.randint(-128, 128, packed, generator=generator, dtype=torch.int8)
        else:
            raw = torch.randint(-4, 5, (shape.slots, *dims), generator=generator, dtype=torch.int8)
        raw[-shape.spares :].zero_()
        parts.append([torch_npu.npu_format_cast(w.to(device), 29) for w in raw])
    for n in (shape.width, shape.hidden):
        raw = torch.rand((shape.slots, n), generator=generator).mul_(0.002).add_(0.005)
        raw[-shape.spares :].zero_()
        parts.append(list(raw.view(torch.int32).long().to(device).unbind(0)))
    if shape.packed_int4:
        for n in (shape.width, shape.hidden):
            bias = torch.randn((shape.slots, n), generator=generator)
            bias[-shape.spares :].zero_()
            parts.append(list(bias.to(device).unbind(0)))
    return tuple(parts)


def row_digest(views, index):
    # Compare both projections, scales and any precision compensation.
    # The diagnostic runs outside all timing and profiling intervals.
    digest = hashlib.sha256()
    for column in views:
        digest.update(column[index].cpu().contiguous().numpy())
    return digest.hexdigest()


def logical_ids(m, rank, layout, hot):
    # A single hot expert, plus distinct round-robin background routes.
    experts = layout.ranks * layout.masters
    rows = torch.arange(m)[:, None] + m * rank
    if hot == -101:
        # Leave the last rank empty. Each of the first top-k owners gets
        # one extra route per cycle. They can export distinct experts to
        # the same destination without duplicating an expert on a token.
        period = layout.ranks * layout.topk
        position = (rows * layout.topk + torch.arange(layout.topk)) % period
        return (position % (layout.ranks - 1) * layout.masters).int()
    if hot == -100:
        # Several equally busy experts at one source require two or more
        # distinct expert replicas on the same destination rank.
        return ((rows * layout.topk + torch.arange(layout.topk)) % layout.masters).int()
    if hot == -1:
        return ((rows + torch.arange(layout.topk)) % experts).int()
    if hot < -1:
        generator = torch.Generator().manual_seed(m * rank + 1)
        values = torch.rand((m, experts), generator=generator)
        # Four different owner ranks, with intermediate load skew.
        values[:, : 4 * layout.masters : layout.masters] += -hot * 0.05
        return values.topk(layout.topk, dim=-1).indices.int()
    rest = (rows * 7 + torch.arange(layout.topk - 1)) % (experts - 1)
    return torch.cat((torch.full_like(rows, hot), rest + (rest >= hot)), dim=1).int()


def prefill_rows(m, case, rank, world):
    active = torch.ones(m, dtype=torch.bool)
    if case in {"padded", "padded_primary"} and rank == world - 1:
        active[-15:] = False
    if case in {"mixed", "mixed_primary"}:
        # Simulate a decode-only peer plus interleaved decode and prefill.
        active[::5] = False
        if rank == world - 1:
            active.zero_()
    return active


def remap_resident_hosts(result, tags, layout, minimum):
    n = int(result[0].item())
    experts, targets, quotas = [result[k].cpu().flatten().tolist()[:n] for k in (1, 3, 4)]
    old = targets.copy()
    owners = result[2].cpu().flatten().tolist()[:n]
    loads = result[9].cpu().flatten().tolist()
    peak = int(result[10].max().item())
    donors = result[10].cpu().flatten().tolist()
    for phase, bound in enumerate((peak, peak + peak // 16)):
        for i, expert in enumerate(experts):
            current = targets[i]
            if tags[current] == expert:
                continue
            for alt in range(layout.ranks):
                if tags[alt] != expert or loads[alt] > peak:
                    continue
                transferred = min(quotas[i], bound - loads[alt])
                restored = quotas[i] - transferred
                if restored and (not phase or transferred < minimum or donors[owners[i]] + restored > bound):
                    continue
                if alt in targets:
                    j = targets.index(alt)
                    if experts[j] == expert or loads[current] + quotas[j] > bound:
                        continue
                    targets[j] = current
                donors[owners[i]] += restored
                quotas[i] = transferred
                targets[i] = alt
                break
    assert len(set(targets)) == n
    before_hits = sum(tags[r] == e for r, e in zip(old, experts, strict=True))
    assert sum(tags[r] == e for r, e in zip(targets, experts, strict=True)) >= before_hits
    after = loads.copy()
    for src, dst, rows in zip(owners, targets, quotas, strict=True):
        assert src != dst
        after[src] -= rows
        after[dst] += rows
    assert max(after) <= peak + peak // 16
    return owners, experts, targets, quotas, after


def packed_quota_reference(loads, layout, rank, result, tags, minimum):
    """Apply the bounded cost correction and independently apportion whole rows per source."""
    owners, experts, targets, quotas, after = remap_resident_hosts(result, tags, layout, minimum)
    primary = loads.sum(0).tolist()
    cold = [0] * layout.ranks
    masters = layout.masters
    for src, e, dst, rows in zip(owners, experts, targets, quotas, strict=True):
        primary[e] -= rows
        cold[src] += int(tags[dst] != e)
    peak = int(result[10].max().item())
    limit = peak + peak // 16
    pads = [sum((-n) % 64 for n in primary[start : start + masters]) for start in range(0, len(primary), masters)]
    for i in list(range(len(experts))) + list(reversed(range(len(experts)))):
        s, e, d = owners[i], experts[i], targets[i]
        a = after[s] + (128 + 512 * cold[s] if cold[s] else 0) + primary[e] // 4 + pads[s]
        b = after[d] + quotas[i] * 3 // 8 - 384 + (448 * cold[s] if tags[d] != e else 0) + pads[d] + (-quotas[i]) % 64
        step = ((3 * abs(a - b) + 256) // 512) * (64 if a >= b else -64) + (-quotas[i]) % 64
        delta = min(
            limit - after[d],
            primary[e] - 1,
            max(step, after[s] - limit, minimum - quotas[i]),
        )
        primary[e] -= delta
        quotas[i] += delta
        after[s] -= delta
        after[d] += delta
        assert primary[e] > 0 and quotas[i] >= minimum and max(after) <= limit
    assert sum(primary) + sum(quotas) == int(loads.sum())
    return apportion(loads, layout, rank, primary, experts, targets, quotas, [0] * len(targets))


def apportion(loads, layout, rank, primary, experts, targets, quotas, spare_ids):
    masters = layout.masters
    expected = torch.zeros((loads.shape[1], layout.ranks * layout.slots), dtype=torch.int64)
    for e, rows in enumerate(loads[rank].tolist()):
        owner = e // masters
        indexes = [j for j, v in enumerate(experts) if v == e]
        ranks = [owner] + [targets[j] for j in indexes]
        places = [e + owner * layout.spares] + [targets[j] * layout.slots + masters + spare_ids[j] for j in indexes]
        if not indexes:
            expected[e, places[0]] = rows
            continue
        qs = [primary[e]] + [quotas[j] for j in indexes]
        caps = [q - min(q, int(loads[r, e])) for r, q in zip(ranks, qs, strict=True)]
        local = min(qs[ranks.index(rank)], rows) if rank in ranks else 0
        left = rows - local
        if local:
            expected[e, places[ranks.index(rank)]] = local
        if left > 0:
            total = sum(caps)
            used = 0
            eligible = []
            for j, c in enumerate(caps):
                if not c or ranks[j] == rank:
                    continue
                v, rem = divmod(left * c, total)
                expected[e, places[j]] += v
                eligible.append((-rem, ranks[j], j))
                used += v
            for _, _, j in sorted(eligible)[: left - used]:
                expected[e, places[j]] += 1
        assert int(expected[e].sum()) == rows
    return expected


def multi_slot_reference(loads, layout, rank, tags, minimum):
    """Independent CPU threshold search, hit-first placement and source quotas."""
    m, r = layout.masters, layout.spares
    totals = loads.sum(0).tolist()
    before = [sum(totals[i : i + m]) for i in range(0, len(totals), m)]
    peers = range(layout.ranks)

    def solve(limit):
        slack = [max(0, limit - value) for value in before]
        occupied = [set() for _ in peers]
        transfers = []
        for src in sorted(peers, key=lambda s: (-before[s], s)):
            excess = before[src] - limit
            if excess <= 0:
                continue
            for e in sorted(range(src * m, (src + 1) * m), key=lambda idx: (-totals[idx], idx)):
                available = totals[e] - 1
                while available >= minimum and excess > 0:
                    candidates = [
                        t
                        for t in peers
                        if t != src and slack[t] >= minimum and len(occupied[t]) < r and e not in occupied[t]
                    ]
                    if not candidates:
                        break
                    dst = max(candidates, key=lambda t: slack[t])
                    quota = min(available, slack[dst], max(minimum, excess))
                    transfers.append((e, dst, quota))
                    occupied[dst].add(e)
                    slack[dst] -= quota
                    excess -= quota
                    available -= quota
                if excess <= 0:
                    slack[src] -= excess
                    break
            if excess > 0:
                return None
        return transfers

    lower = max(1, int(torch.ceil(torch.tensor(sum(before) / layout.ranks) * 1.1)))
    upper = max(before)
    plan = solve(lower)
    if plan is None:
        lower += 1
        plan = []
        while lower <= upper:
            mid = (lower + upper) // 2
            proposal = solve(mid)
            if proposal is None:
                lower = mid + 1
            else:
                plan = proposal
                upper = mid - 1

    primary = totals.copy()
    after = before.copy()
    seats = [[None] * r for _ in peers]
    slots = []
    owners, experts, targets, quotas = [], [], [], []
    for idx, (e, d, q) in enumerate(plan):
        s = e // m
        owners.append(s)
        experts.append(e)
        targets.append(d)
        quotas.append(q)
        after[s] -= q
        after[d] += q
        primary[e] -= q
        slots.append(seats[d].index(None))
        seats[d][slots[-1]] = idx
    if not layout.packed_int4:
        return apportion(loads, layout, rank, primary, experts, targets, quotas, slots)

    resident = [tags[d * r : (d + 1) * r] for d in peers]
    peak = max(after)
    limit = peak + peak // 16
    for phase, bound in enumerate((peak, limit)):
        for i, e in enumerate(experts):
            d, q = targets[i], quotas[i]
            if e in resident[d]:
                continue
            for alt in peers:
                if e not in resident[alt] or before[alt] > peak:
                    continue
                if any(j is not None and experts[j] == e for j in seats[alt]):
                    continue
                slack = min(q - minimum, bound - after[owners[i]]) if phase else 0
                if None in seats[alt] and after[alt] + q - slack <= bound:
                    pos = seats[alt].index(None)
                else:
                    pos = None
                    for k, j in enumerate(seats[alt]):
                        if j is None or experts[j] in resident[alt]:
                            continue
                        if after[alt] + q - quotas[j] - slack > bound or after[d] + quotas[j] - q > bound:
                            continue
                        if not any(t is not None and experts[t] == experts[j] for t in seats[d]):
                            pos = k
                            break
                    if pos is None:
                        continue
                j = seats[alt][pos]
                delta = q
                if j is not None:
                    targets[j], slots[j] = d, slots[i]
                    delta -= quotas[j]
                seats[d][slots[i]], seats[alt][pos] = j, i
                targets[i], slots[i] = alt, pos
                restored = max(0, after[alt] + delta - bound)
                assert restored <= slack
                after[alt] += delta - restored
                after[d] -= delta
                after[owners[i]] += restored
                primary[e] += restored
                quotas[i] -= restored
                break
    used = [set() for _ in peers]
    hit = [e in resident[d] for e, d in zip(experts, targets, strict=True)]
    cold = [0] * layout.ranks
    for i, dst in enumerate(targets):
        if hit[i]:
            slots[i] = resident[dst].index(experts[i])
            used[dst].add(slots[i])
        else:
            cold[owners[i]] += 1
    for i, dst in enumerate(targets):
        if not hit[i]:
            values = resident[dst]
            free = [k for k in range(r) if k not in used[dst]]
            slots[i] = min(free, key=lambda k: totals[values[k]] if values[k] >= 0 else -1)
            used[dst].add(slots[i])
    masters = layout.masters
    pads = [sum((-n) % 64 for n in primary[start : start + masters]) for start in range(0, len(primary), masters)]
    for i in list(range(len(experts))) + list(reversed(range(len(experts)))):
        s, e, d = owners[i], experts[i], targets[i]
        a = after[s] + (128 + 512 * cold[s] if cold[s] else 0) + primary[e] // 4 + pads[s]
        b = after[d] + quotas[i] * 3 // 8 - 384 + (448 * cold[s] if not hit[i] else 0) + pads[d] + (-quotas[i]) % 64
        step = ((3 * abs(a - b) + 256) // 512) * (64 if a >= b else -64) + (-quotas[i]) % 64
        delta = min(
            limit - after[d],
            primary[e] - 1,
            max(step, after[s] - limit, minimum - quotas[i]),
        )
        primary[e] -= delta
        quotas[i] += delta
        after[s] -= delta
        after[d] += delta
        assert primary[e] > 0 and quotas[i] >= minimum and max(after) <= limit
    assert sum(primary) + sum(quotas) == int(loads.sum())
    return apportion(loads, layout, rank, primary, experts, targets, quotas, slots)


def check_quota(m, layout, device, case, hot, valid, routed, logical, rank, previous, minimum):
    loads = []
    masters = layout.masters
    for peer in range(layout.ranks):
        ids = logical_ids(m, peer, layout, hot)
        ids = ids[prefill_rows(m, case, peer, layout.ranks)]
        loads.append(torch.bincount(ids.flatten(), minlength=masters * layout.ranks))
    loads = torch.stack(loads).int()
    destinations = layout.ranks * layout.slots
    counts = torch.bincount(
        (logical[valid] * destinations + routed[valid]).flatten(), minlength=loads.shape[1] * destinations
    ).view(loads.shape[1], destinations)
    if layout.spares > 1:
        expected = multi_slot_reference(loads, layout, rank, previous.tolist(), minimum)
        return int((expected != counts).sum())
    loads = loads.to(device)
    stride = layout.ranks if layout.ranks % 16 == 0 else 32
    plan = torch.empty(3 * stride + 1, dtype=torch.int32, device=device)
    result = torch.ops._C_ascend.npu_realtime_eplb_solve_into_transfer_plan(loads, rank, 1.1, minimum, 1, plan)
    n = result[5].cpu().flatten()
    hosts = result[6].cpu()
    local = result[8].cpu()
    if layout.packed_int4:
        expected = packed_quota_reference(loads.cpu(), layout, rank, result, previous.tolist(), minimum)
        return int((expected != counts).sum())
    expected = torch.zeros_like(counts)
    selected = torch.arange(layout.ranks)[None, :] < n[:, None]
    expected.scatter_add_(1, hosts.long(), local.long() * selected)
    return int((expected != counts).sum())


def measure(impl, sym, x, logical, scores, mask, active, views, group):
    def elapsed(cold, balance=True):
        times = []
        for _ in range(9):
            if cold:
                impl.tags.fill_(-1)
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
            impl.run(0, sym, x, logical, scores, mask, active if balance else None, views)
            end.record()
            times.append((start, end))
        torch.npu.synchronize()
        return [round(s.elapsed_time(e) * 1000, 2) for s, e in times]

    # Diagnostic layer timings only, outside the serving benchmark.
    dist.barrier(group)
    return {"miss_us": elapsed(True), "hit_us": elapsed(False), "primary_us": elapsed(False, False)}


def measure_native_controls(sym, compact_sym, x, logical, primary, scores, mask, views, reference, counts):
    """Time the installed kernel with and without the spare, on the same logical routes."""
    plain = tuple([*column[:-1]] for column in views)

    def launch(buffer, routed, weights):
        return mega_moe(
            x,
            routed,
            scores,
            weights[0],
            weights[1],
            buffer,
            l1_weights_sf=weights[2],
            l2_weights_sf=weights[3],
            x_active_mask=mask,
            weight1_type=258,
            weight2_type=258,
        )

    controls = {"native_us": (compact_sym, logical, plain), "native_spare_us": (sym, primary, views)}
    times = {name: [] for name in controls}
    for parameters in controls.values():
        y, bins = launch(*parameters)
        torch.testing.assert_close(y, reference, rtol=0, atol=0)
        torch.testing.assert_close(bins, counts[: bins.numel()], rtol=0, atol=0)
    torch.npu.synchronize()
    dist.barrier(sym.group)
    for index in range(12):
        for name in controls if index % 2 == 0 else reversed(controls):
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
            launch(*controls[name])
            end.record()
            times[name].append((start, end))
    torch.npu.synchronize()
    return {name: [round(a.elapsed_time(b) * 1000, 2) for a, b in events] for name, events in times.items()}


def compare_schedules(impl, sym, x, ids, scores, mask, active, views, group, profile_dir=None, repetitions=12):
    """Matched miss/hit samples. Keep reset and result transfers outside the events."""
    rank = dist.get_rank(group)
    options = (0, 1, 2, 4)
    previous = impl.transfer_slices
    runs = []
    reference = None
    expected_digest = None
    for slices in options:
        impl.transfer_slices = slices
        # A tag reset alone leaves valid bytes for the next schedule.
        for column in views:
            for row in column[-impl.layout.spares :]:
                row.zero_()
        impl.tags[0].fill_(-1)
        y, counts = impl.run(0, sym, x, ids, scores, mask, active, views)
        actual = (y.cpu(), counts.cpu(), impl.tags[0].cpu())
        num_spares = impl.layout.spares
        active_tags = actual[2][rank * num_spares : (rank + 1) * num_spares]
        if any(active_tags >= 0):
            digest = [row_digest(views, i - num_spares) for i, tag in enumerate(active_tags) if tag >= 0]
            if reference is None:
                expected_digest = digest
            else:
                assert digest == expected_digest
        if reference is None:
            reference = actual
        else:
            for result, expected in zip(actual, reference, strict=True):
                torch.testing.assert_close(result, expected, rtol=0, atol=0)

    def one(slices, cold):
        impl.transfer_slices = slices
        if cold:
            impl.tags[0].fill_(-1)
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        impl.run(0, sym, x, ids, scores, mask, active, views)
        end.record()
        runs.append((slices, cold, start, end))

    dist.barrier(group)
    for rep in range(repetitions):
        # Rotate the starting schedule, reverse direction on alternate cycles.
        order = options[rep % len(options) :] + options[: rep % len(options)]
        for slices in order if rep % 2 == 0 else reversed(order):
            one(slices, True)
            one(slices, False)
    torch.npu.synchronize()
    measurements = [(s, cold, round(a.elapsed_time(b) * 1000, 2)) for s, cold, a, b in runs]
    if profile_dir:
        torch.npu.synchronize()
        dist.barrier(group)
        trace = nullcontext()
        if rank == 0:
            profiler = torch_npu.profiler
            trace = profiler.profile(
                activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
                on_trace_ready=profiler.tensorboard_trace_handler(profile_dir),
                record_shapes=False,
                with_stack=False,
            )
        with trace:
            dist.barrier(group)
            for _ in range(4):
                for slices in options:
                    one(slices, True)
                    one(slices, False)
            torch.npu.synchronize()
        dist.barrier(group)
    impl.transfer_slices = previous
    return measurements


def check_mixed_workspace(impl, index, sym, x, scores, mask, views, shared, activation):
    """Send every route to rank 0 with an exact-sized workspace, including guard checks."""
    layout = impl.layers[index][0]
    rows = layout.capacity
    assert rows == x.size(0) and layout.topk <= layout.masters
    ids = torch.arange(layout.topk, dtype=torch.int32).expand(rows, -1).contiguous().to(x.device)
    ref, counts = mega_moe(
        x,
        ids,
        scores,
        views[0],
        views[1],
        sym,
        l1_weights_sf=views[2],
        l2_weights_sf=views[3],
        l1_bias=views[4],
        l2_bias=views[5],
        weight1_type=285,
        weight2_type=285,
        x_active_mask=mask,
        **shared,
        **activation,
    )
    # Keep all input tokens, but disable redistribution to hit the receive bound.
    active = torch.zeros(rows, device=x.device, dtype=torch.uint8)
    size, guard = layout.workspace_bytes, 4096
    impl.workspace = None
    buf = torch.empty(size + 2 * guard, dtype=torch.uint8, device=x.device)
    impl.workspace = buf[guard : guard + size]
    projections = rows * layout.shared_count
    h, w = layout.hidden, layout.shared_width
    shared_sizes = (
        4 * projections * max(h, w),
        projections * (w // 2),
        rows * h,
        4 * rows,
        4 * projections,
        2 * projections * h,
    )
    start = guard + size - sum((n + 511) // 512 * 512 for n in shared_sizes)
    fences = (buf[:guard], buf[start - guard : start], buf[-guard:])
    for fence in fences:
        fence.fill_(165)
    out, received = impl.run(index, sym, x, ids, scores, mask, active, views, shared, activation)
    torch.npu.synchronize()
    assert impl.workspace.data_ptr() == buf[guard:].data_ptr()
    assert all(bool((fence.cpu() == 165).all()) for fence in fences)
    assert int(received.sum().item()) == (rows * layout.topk * layout.ranks if dist.get_rank() == 0 else 0)
    torch.testing.assert_close(counts.long(), received.long(), rtol=0, atol=0)
    torch.testing.assert_close(ref, out, rtol=0, atol=0)
    if dist.get_rank() == 0:
        print("MIXED_WORKSPACE_CHECK", size, rows * layout.topk * layout.ranks, flush=True)

    if layout.receive_budget >= rows * layout.topk * layout.ranks:
        return
    # Decode-like rows fill rank 1. Routes from the active rows choose rank 0
    # and force a cold spare onto rank 1, consumed only in a late round.
    logical = ids + layout.masters
    logical[::4] = ids[::4]
    physical = logical + logical // layout.masters * layout.spares
    active[::4] = 1
    impl.tags[index].fill_(-1)
    reference, _ = mega_moe(
        x,
        physical,
        scores,
        views[0],
        views[1],
        sym,
        l1_weights_sf=views[2],
        l2_weights_sf=views[3],
        l1_bias=views[4],
        l2_bias=views[5],
        weight1_type=285,
        weight2_type=285,
        x_active_mask=mask,
        **shared,
        **activation,
    )
    for cold in (True, False):
        got, loads = impl.run(index, sym, x, logical, scores, mask, active, views, shared, activation)
        torch.npu.synchronize()
        assert all(bool((fence.cpu() == 165).all()) for fence in fences)
        torch.testing.assert_close(got, reference, rtol=0, atol=0)
        routed = impl.workspace[: logical.numel() * 4].view(torch.int32).cpu().view_as(logical)
        total = torch.bincount(routed.flatten(), minlength=layout.slots * layout.ranks).int().to(x.device)
        dist.all_reduce(total)
        expected = total.view(layout.ranks, layout.slots).cpu()
        rank = dist.get_rank()
        assert torch.equal(expected[rank], loads.cpu().int())
        assert int(expected[1].sum()) > layout.receive_budget
        assert int(expected[1, layout.masters :].sum()) > 0
        assert torch.equal(routed[active.cpu() == 0], physical.cpu()[active.cpu() == 0])
        if rank == 0:
            print(
                "MIXED_OVERFLOW_CHECK",
                cold,
                layout.receive_budget,
                int(expected[1].sum()),
                int(expected[1, layout.masters :].sum()),
                flush=True,
            )


def main():
    """Check the native result, then validate routing, quotas and the resident row on all peers."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--packed-int4", action="store_true")
    parser.add_argument("--spares", type=int, default=1, help="Physical replica slots per EP rank")
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument("--ablate", action="store_true")
    parser.add_argument("--native-controls", action="store_true", help="Time native compact and spare layouts")
    parser.add_argument("--profile-dir")
    parser.add_argument("--profile-case", choices=("hit", "light", "multi", "heavy"), default="multi")
    parser.add_argument("--repetitions", type=int, default=12, help="Paired schedule samples per load pattern")
    parser.add_argument("--min-tokens", type=int, default=1024, help="Minimum rows assigned to a replica")
    parser.add_argument("--wide-prefill", action="store_true", help="Exercise W4A8 across the 1024-row boundary")
    parser.add_argument("--full-slot-check", action="store_true", help="Exercise every spare on one EP16 rank")
    parser.add_argument("--extended-prefill", type=int, nargs="?", const=4096, help="Extended W4A8 local row capacity")
    parser.add_argument("--batch-sweep", action="store_true", help="Also measure partially filled prefill batches")
    parser.add_argument("--shape", type=int, nargs=3, metavar=("EXPERTS", "HIDDEN", "WIDTH"), default=(128, 4096, 3072))
    args = parser.parse_args()
    if args.extended_prefill:
        args.wide_prefill = True
    if args.wide_prefill and not args.packed_int4:
        parser.error("--wide-prefill requires --packed-int4")
    if args.spares != 1 and args.native_controls:
        parser.error("The compact native control requires one spare per rank")
    if args.packed_int4 and args.native_controls:
        parser.error("The indexed native controls require W8A8 routed experts")
    if args.min_tokens < 1:
        parser.error("--min-tokens must be positive")
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    torch.npu.config.allow_internal_format = True
    device = torch.device("npu", rank)
    dist.init_process_group("hccl")
    group = dist.new_group(backend="hccl")
    group._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
    world = dist.get_world_size()
    experts, hidden, width = args.shape
    assert experts % world == 0
    capacity = args.extended_prefill or (2048 if args.wide_prefill else 1024)
    layout = MegaMoeLayout(
        world,
        experts // world + args.spares,
        args.topk,
        hidden,
        width,
        capacity,
        packed_int4=args.packed_int4,
        spares=args.spares,
    )
    sym = get_symm_buffer_for_mega_moe(
        group,
        layout.slots * world,
        layout.capacity,
        layout.topk,
        layout.hidden,
        layout.width // 2,
        dispatch_quant_mode=2,
        dispatch_quant_out_dtype=258,
    )
    if rank == 0:
        print("context", sym.ccl_buffer_size, sym.context.shape, sym.context.dtype, flush=True)
    compact_sym = None
    if args.native_controls:
        compact_group = dist.new_group(backend="hccl")
        compact_group._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
        compact_sym = get_symm_buffer_for_mega_moe(
            compact_group,
            experts,
            layout.capacity,
            layout.topk,
            layout.hidden,
            layout.width // 2,
            dispatch_quant_mode=2,
            dispatch_quant_out_dtype=258,
        )
    impl = MegaMoeExecution(layout, 7, args.min_tokens, device)
    torch.ops.load_library(str(Path(runtime_module.__file__).resolve().parents[2] / "librealtime_eplb_ops.so"))
    views = make_views(layout, rank, device)
    if rank == 0:
        print("ready", impl.cores, layout, flush=True)
    masters = layout.masters
    cases = [
        ("primary", 33, 0, False),
        ("cold", 512, 0, True),
        ("hit", 512, 0, True),
        ("replace", 512, masters, True),
        ("padded", capacity, 3, True),
        ("mixed", 1537 if args.wide_prefill else 512, 11, True),
        ("under_minimum", 61, 0, True),
        ("even", capacity, -1, True),
        ("light", 1536 if args.wide_prefill else 1024, -2, True),
        ("multi", capacity, -6, True),
        ("heavy", capacity, -12, True),
    ]
    if layout.spares > 1 and masters >= layout.topk:
        cases.extend([("slots", capacity, -100, True), ("slots_hit", capacity, -100, True)])
    if args.batch_sweep:
        # Compact primary-only dispatch must preserve decode and padding
        # counts when there is no placement but the global prefill mask is set.
        cases.extend([("mixed_primary", 1024, -1, True), ("padded_primary", 1024, -1, True)])
        # Keep the same logical layer, skew generator and weights for the
        # small and large local batches. Layer zero owns the routed views.
        sizes = (1024, 1025, 1792) if args.wide_prefill else (256, 768, 1024)
        if args.extended_prefill:
            sizes = (2048, 2049, min(capacity, 3073))
        cases.extend(
            (f"sweep_{label}_{rows}", rows, bias, True)
            for label, bias in (("light", -2), ("multi", -6))
            for rows in sizes
        )
    cases.extend(
        [
            ("clamped", 512, 0, True),
            ("shared", 512, 0, True),
            ("shared_independent", 512, masters, True),
            ("shared_pair", 512, 0, True),
        ]
    )
    if layout.packed_int4:
        cases.extend([("shared_prefill", capacity, 0, True), ("shared_decode", 33, 0, False)])
    if args.full_slot_check:
        if world != 16 or layout.topk != 6 or capacity < 2048 or args.min_tokens != 1024:
            parser.error("--full-slot-check uses EP16, top-k 6, 2048 rows and the default transfer minimum")
        cases = [("slots", 2048, -101, True), ("slots_hit", 2048, -101, True)]
    for case, m, hot, prefill in cases:
        # A physical layer owns its own spare. Do not alias rows in this test.
        if case == "clamped" or case.startswith("shared"):
            views = make_views(layout, rank, device)
        gen = torch.Generator().manual_seed(100 + rank)
        x = torch.randn((m, layout.hidden), generator=gen).bfloat16().to(device)
        ids = logical_ids(m, rank, layout, hot)
        logical = ids.to(device)
        primary = (ids + ids // masters * layout.spares).to(device)
        scores = torch.rand((m, layout.topk), generator=gen).softmax(-1).to(device)
        mask = torch.ones(m, dtype=torch.int8)
        if case in {"padded", "padded_primary"} and rank == world - 1:
            mask[-15:] = 0
        mask = mask.to(device)
        selected = prefill_rows(m, case, rank, world)
        active = selected.to(device=device, dtype=torch.uint8) if prefill else None
        shared = {}
        activation = {}
        index = 0
        if case == "clamped":
            index = 1
            activation = {"activation_clamp": 0.5}
        if case.startswith("shared"):
            index = {
                "shared": 2,
                "shared_independent": 3,
                "shared_pair": 4,
                "shared_prefill": 5,
                "shared_decode": 6,
            }[case]
            count = 2 if case == "shared_pair" else 1
            width = 1024 if layout.width != 1024 else 2048
            shape = replace(
                layout,
                width=width if case == "shared_independent" else layout.width,
                slots=count + 1,
                spares=1,
                capacity=min(layout.capacity, 1024),
                packed_int4=False,
            )
            if layout.packed_int4:
                activation = {"activation_clamp": 10.0}
            local = make_views(shape, rank + world, device)
            shared = dict(
                shared_l1_weights=local[0][:count],
                shared_l2_weights=local[1][:count],
                shared_l1_weights_sf=local[2][:count],
                shared_l2_weights_sf=local[3][:count],
                shared_weight1_type=258,
                shared_weight2_type=258,
                shared_expert_quant_out_dtype=258,
            )
        if rank == 0:
            print("native", case, flush=True)
        ref, ref_counts = mega_moe(
            x,
            primary,
            scores,
            views[0],
            views[1],
            sym,
            l1_weights_sf=views[2],
            l2_weights_sf=views[3],
            x_active_mask=mask,
            l1_bias=views[4] if layout.packed_int4 else None,
            l2_bias=views[5] if layout.packed_int4 else None,
            weight1_type=285 if layout.packed_int4 else 258,
            weight2_type=285 if layout.packed_int4 else 258,
            **shared,
            **activation,
        )
        torch.npu.synchronize()
        if rank == 0:
            print("mixed", case, flush=True)
        previous = impl.tags[index].cpu()
        out, tokens = impl.run(index, sym, x, logical, scores, mask, active, views, shared, activation)
        torch.npu.synchronize()
        routed = impl.workspace[: m * layout.topk * 4].view(torch.int32).cpu().reshape(ids.shape)
        tags = impl.tags[index].cpu()
        valid = mask.cpu().bool()
        hosts = routed[valid] // layout.slots
        slots = routed[valid] % layout.slots
        ticket = hosts * layout.spares + (slots - masters).clamp_min(0)
        inverse = torch.where(slots >= masters, tags[ticket.long()], hosts * masters + slots)
        local_tags = tags[rank * layout.spares : (rank + 1) * layout.spares]
        digests = [row_digest(views, masters + i) if tag >= 0 else None for i, tag in enumerate(local_tags)]
        err = (out.cpu().float()[valid] - ref.cpu().float()[valid]).abs()
        expected = torch.bincount(routed[valid].flatten(), minlength=world * layout.slots).int().to(device)
        dist.all_reduce(expected)
        expected = expected.view(world, layout.slots)[rank].cpu()
        decode = valid & ~selected
        checks = {
            "case": case,
            "rank": rank,
            "mapped_wrong": int((inverse != ids[valid]).sum()),
            "decode_moved": int((routed[decode] != primary.cpu()[decode]).sum()),
            "count_errors": int((tokens.cpu() != expected).sum()),
            "routes": int((slots >= masters).sum()),
            "tags": tags.tolist(),
            "resident_sha256": digests[0],
            "spare_sha256": digests,
            "source_sha256": {
                e: row_digest(views, e % masters) for e in set(tags.tolist()) if e >= 0 and e // masters == rank
            },
            "nonfinite": int((~torch.isfinite(err)).sum()),
            "max_abs": err.max().item(),
            "mean_abs": err.mean().item(),
            "output_max": ref.cpu().float()[valid].abs().max().item(),
            "before": ref_counts.cpu().tolist(),
            "after": tokens.cpu().tolist(),
        }
        if prefill:
            checks["quota_errors"] = check_quota(
                m, layout, device, case, hot, selected, routed, ids, rank, previous, impl.min_tokens
            )
        if case in {"hit", "even", "light", "multi", "heavy"} or case.startswith("sweep_"):
            checks.update(measure(impl, sym, x, logical, scores, mask, active, views, group))
            if compact_sym is not None:
                checks.update(
                    measure_native_controls(sym, compact_sym, x, logical, primary, scores, mask, views, ref, ref_counts)
                )
        if args.ablate and case in {"hit", "light", "multi", "heavy"}:
            checks["pipeline_us"] = compare_schedules(
                impl,
                sym,
                x,
                logical,
                scores,
                mask,
                active,
                views,
                group,
                args.profile_dir if case == args.profile_case else None,
                args.repetitions,
            )
        results = [None] * world
        dist.all_gather_object(results, checks)
        if rank == 0:
            print(json.dumps(results), flush=True)
        assert all(r["mapped_wrong"] == 0 and r["nonfinite"] == 0 for r in results)
        assert all(r["count_errors"] == 0 and r["decode_moved"] == 0 for r in results)
        assert all(r["max_abs"] <= 0.01 * max(0.1, r["output_max"]) for r in results)
        assert all(r.get("quota_errors", 0) == 0 for r in results)
        assert all(r["tags"] == results[0]["tags"] for r in results)
        for target, expert in enumerate(results[0]["tags"]):
            if expert >= 0:
                dst, slot = divmod(target, layout.spares)
                assert results[dst]["spare_sha256"][slot] == results[expert // masters]["source_sha256"][expert]
        if args.full_slot_check:
            assert all(n > 0 for n in results[-1]["after"][masters:])
        elif case in {"slots", "slots_hit"}:
            assert any(sum(n > 0 for n in row["after"][masters:]) >= 2 for row in results)
        if case == "slots_hit":
            assert torch.equal(tags, previous)
        assert sum(sum(r["before"]) for r in results) == sum(sum(r["after"]) for r in results)
        expect_replica = prefill and case not in {"even", "under_minimum", "mixed_primary", "padded_primary"}
        if not case.startswith("sweep_"):
            assert (sum(r["routes"] for r in results) > 0) == expect_replica
        if case == "shared_prefill" and args.extended_prefill and masters >= layout.topk:
            check_mixed_workspace(impl, index, sym, x, scores, mask, views, shared, activation)
    dist.barrier()
    if rank == 0:
        print("EP_PROBE_OK", flush=True)
    if compact_sym is not None:
        compact_sym.destroy()
    sym.destroy()
    dist.destroy_process_group(group)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
