# Expert Parallelism Load Balancer (EPLB)

## Feature Introduction

Expert balancing for MoE (Mixture of Experts) models in LLM (Large Language Model) serving is essential for optimal performance.
Dynamically rearranging experts during inference can negatively impact TTFT (Time To First Token) and TPOT (Time Per Output Token), as it requires global synchronization pauses that stall all in-flight requests.
Our solution aims to minimize the impact of these pauses. EPLB feature provides the following benefits:

- Reduced Latency: Dynamically balances expert loads to minimize TTFT and TPOT by distributing workloads evenly across experts.
- Adaptive Scaling: Automatically adjusts to workload fluctuations while maintaining stable performance.

### Usage Scenarios

EPLB is not recommended in the following scenarios because the load-balancing benefit may not offset its runtime overhead:

- P node workloads with input sequences shorter than `1024` tokens.
- D node workloads where the number of experts per die is `> 8` (`> 16` on 950DT Products), or where the per-die load is below `128` tokens.

!!!WARNING

    Meeting the above conditions may lead to performance degradation.
    When there are around 8 experts per die, the EPLB benefit may be comparable to its overhead. Benchmark the actual workload and enable EPLB only after confirming a performance gain.

vLLM Ascend uses the upstream vLLM EPLB controller, configuration, load window,
asynchronous worker, and rearrangement lifecycle. Ascend adds the STAIR policy
(the default policy on Ascend), the HIXL and Gloo movement adapters, and the
`load_collection_phase` extension.

### Realtime placement inside CANN MegaMoE on Atlas A3

This experimental path uses the current prefill batch and keeps primary experts fixed.
The router still computes logical top-k IDs and scores. A single mixed AIC/AIV
kernel then computes per-source histograms, exchanges them through the MC2 group,
selects replicas, allocates per-source quotas and maps logical IDs to physical slots.
It runs the installed A3 MegaMoE dispatch, both expert projections, activation and
combine in that same launch. The selection of logical experts and their scores is
unchanged.

The EPLB setting `num_redundant_experts` is the total spare count for
one layer across the EP group. Divide it by the EP size to get the
number of spare slots per rank. With EP16, 16 and 32 reserve one and
two slots per rank respectively. The fused backend requires an equal
positive count on all ranks and supports up to 64 slots across the
group. The standalone HIXL backend requires one slot per rank.

When a rank can hold several replicas, the threshold search merges
two sets of receivers. It visits unused ranks in ascending load order
and reinserts partially filled ranks by remaining capacity. Equal
capacities prefer the lower rank. An expert needs another destination
only after the current receiver is full.

Each slot has its own resident tag, staging area and completion flag.
Weights and scales stay in that layer's slots across steps. The planner
can send different experts to the same rank, with at most one active copy of a
given expert per rank. A matching tag avoids a new transfer. Decode rows
use primary experts. Padding contributes no prefill load. The plan stays
on the device and the fused backend does not start an HIXL worker.

One vector core plans the placement while the other cores prepare primary
indices and shard prefixes. Only experts that can export a replica quota
need a second look. For those experts, a compact table gives the cumulative
quota and physical destination of each instance. The kernel corrects the
affected assignments before starting dispatch.

The verified A3 W8A8 backend chooses an indexed dispatch path for non-batched
calls with at least 128 rows and at most 4096 top-k entries per rank. It
reserves the native bitmap and inverse maps separately from replica staging.
For ordinary single-chunk W8A8 and W4A8 dispatch, the mapping cores pass
corrected physical counts to permute when the table fits in 128 KiB of UB.
Each non-solver AIV contributes one row of INT32 counts, including spare
slots. If no replica receives work, dispatch and GMM use the primary stride.
A device flag hands this decision to the matrix cores. Resident weights
stay available for the next step.

In the verified single-round, non-batched A3 dispatch loop, the first EP
vector cores pull tokens from the source ranks. After dispatch releases the
first primary group to GMM1, the remaining vector cores stripe both weight
matrices, their scales and any compensation vectors across the next four
groups. They write directly to the target rank's peer window. The sender
publishes the transfer epoch after the last stripe passes the dispatch
barrier. Only a rank that needs a new spare waits for this epoch.
W4A8 stages the incoming weights during the last primary group when it
follows all send stripes. Otherwise the receiver stages them during the spare
group. In both cases the weights are ready before GMM1 uses that spare.

In W4A8 groups without a local transfer, the other vector cores also pull
tokens and convert INT8 rows to INT4. They partition each source rank's rows
into disjoint intervals and apply the same offsets to the token scales.
This retains the physical row order even when one source supplies most of a
replica's quota. The kernel uses the existing AIV barriers and AIV-to-AIC readiness flags.
It does not launch a second stream or synchronize the host for each layer.

When replicas are active on the ordinary W8A8 path, both core types already
have the same per-expert receive counts. A rank can start its first activation
pass once the leading experts account for the native target fraction of rows.
The first pass never starts later in the expert list than the native group
boundary. This adjustment changes neither placement nor token quotas.

The build checks the installed template digests and generates private headers
in the build directory. It leaves the system CANN installation unchanged.
Other compatible template revisions, batched or multi-round dispatch, fewer
than five primary experts per rank, and layouts with fewer than twice as many
vector cores as ranks use the early-transfer schedule. A sender needs at least
eight available vector cores per cold destination to overlap its transfers.
Every rank counts the same outstanding sends from the placement plan and
resident tags. If any sender falls short, the entire group transfers before
dispatch for this invocation. Resident hits consume no transfer budget.
This avoids holding up a dispatch barrier behind one heavily loaded sender.
The early schedule also provides the control for the device test.

Build vLLM Ascend against an A3 CANN installation that includes the arch22
MegaMoE and Catlass headers. The build creates `realtime_eplb_mega_ops` alongside
the standalone realtime operators. The operator depends on the installed CANN
device templates and tiling layout. Rebuild against the target CANN version and
run the numerical check before serving.

The following example uses a single TP group over 16 ranks and sequence parallelism.

```bash
vllm serve "$MODEL" \
    --tensor-parallel-size 16 --enable-expert-parallel --enforce-eager \
    --max-num-batched-tokens 16384 --quantization ascend --enable-eplb \
    --eplb-config '{"num_redundant_experts":16,"communicator":"hixl"}' \
    --additional-config '{"enable_flashcomm1":true,"enable_fused_mc2":2,"eplb_config":{"mode":"realtime"}}'
```

The communicator value satisfies the EPLB configuration contract. Set
`enable_fused_mc2` to `0` for standalone realtime EPLB. Both MegaMoE modes
move replicas through the peer window. Mode `2` runs the shared expert
separately. Mode `3` also fuses eligible local shared experts. For tensor
parallelism, set `enable_shared_expert_dp` to `true` so each rank has the
complete shared weights. The existing shared expert checks still apply.
Confirm the number of attached experts in the realtime kernel initialization
log before comparing modes. For a native MegaMoE reference, keep the same
MegaMoE mode, disable EPLB and remove both EPLB configuration sections.

The fused implementation requires eager execution, matching ordered EP and
MC2 groups, linear placement, BF16 activations and SwiGLU with an optional
nonnegative clamp. TP groups must be contiguous ordered subgroups of EP.
For DP2 with TP8, an 8192-token scheduler budget per DP group requires
1024 rows per rank. A 16384-token budget requires 2048 rows per rank on
the packed path. A peer with no local prefill contributes a zero mask so
all EP ranks participate in the same placement barriers and apply the
global token threshold.

With prefill context parallelism (PCP), the EP group spans DP, PCP and
TP. On 16 devices, DP4 with TP4 and DP4 with PCP4 and TP1 both form
one EP16 group. Only the fused backend supports PCP. It builds the
prefill mask from local segments after PCP partitioning and reordering.
Use the per-rank capacity reported by MegaMoE when sizing the workspace.
The PCP capacity includes room for replicated queries and chunk padding.

Routed weights use NZ storage with packed INT64 scales. W4A8 additionally
requires two FP32 compensation vectors. The six views share one completion
epoch. INT4 preprocessing owns its events within the token-pulling cores,
so the transfer cores skip the INT8 dispatch ping-pong handshake. W4A8
retains the native precision-compensation epilogue.
In mode `3`, both W8A8 and W4A8 routed experts can run alongside up to two
local W8A8 shared experts with a separate projection width. Shared experts
read the original input and use their own INT8 weights, scales and workspace.
They do not consume a routing slot or enter the placement histogram. Mixed
W4A8/W8A8 execution requires the verified A3 dispatch schedule. Rebuild the
operator and the host binding together when upgrading.

During mixed W4A8/W8A8 prefill, the vector cores prepare the shared input
and signal the Cube cores to start the local projection. The vector cores
can then plan the routed experts while that projection runs. Both paths
use the physical slot stride, with a zero count for an unused spare.
When a source has too many cold destinations for the available transfer
lanes, placement finishes the copies before dispatch and clears the
pending send and receive state.

On the non-batched A3 packed route, the matrix kernels stage five 256-wide
K slices in each L1 buffer. This keeps the M and N tiles unchanged and
leaves the INT8 shared projection on its original schedule.
On verified A3 kernels without a rank mask, both vector subblocks have
observed the same receive completion before unpermute. During packed
prefill, both then process disjoint token rows. If the protocol or row
partition headers differ, only the original consumer subblocks run it.

When a large primary expert is scheduled first, dispatch can publish a
tile-aligned prefix of its input. Cube starts the first projection while
the vector cores fetch and unpack the rest of that expert. Each Cube
core consumes the prefix signal exactly once, even when it has no tiles
in that prefix. Activation readiness still follows the original expert
boundaries.

The first primary and the final spare use split projections only when the
input workspace stride equals the hidden size. If the down projection
needs a wider input, both use whole experts so activation cannot overwrite
unread input rows.

The layout accepts EP8 or EP16, up to 512 logical experts, at most 63
physical experts per rank including spares, and top-k up to 8. The hidden size and combined gate/up
widths must be multiples of 512. W8A8 supports up to 1024 rows per rank.
The non-batched A3 W4A8 schedule supports up to 4096 rows per rank
when each routing core can hold its top-k shard and projection offsets
fit in 32 bits. The binding checks these limits before launch. Check
available KV cache capacity after allocating spare rows and workspace.
The numerical test below exercises EP16.

On this W4A8 path, the permute prologue, dispatch, GMM and combine
use the same chunk capacity. This lets a single placement cover the
whole prefill chunk. The operator keeps the complete route table for
the chunk and can overlap weight transfers with dispatch.

On EP16 with W4A8 routed experts and W8A8 shared experts, a local capacity
of at least 1024 rows enables a smaller projection workspace. Each receive
round can hold up to twice the configured local row capacity times top-k,
rounded up to 128 rows and capped at the full route count. If a rank receives
more rows, it reuses the projection buffers over multiple rounds. All rounds
use the same placement. Subsequent rounds reuse the weights loaded
for the first round. The temporary storage limit never drops a route.

In single-chunk W4A8 prefill, each sender already knows where each
physical expert's rows start and end after permutation. For an eligible
dispatch, the sender publishes only the boundaries for the receiving
rank after the scatter fence. A rank with `P` local slots receives
`P + 1` consecutive offsets per sender, padded to a 32-byte DMA block.
Each adjacent pair gives the start and count for one slot. The receiver
restores the usual tables before the first projection. Batched dispatch,
rank masking, deduplication and layouts without reusable counts retain
the native exchange.

On the audited A3 packed prefill schedule, a large spare can signal
activation after the first tile-aligned half of its gate/up projection.
Both halves share a single completion signal to the down projection.
For activation rows that fit in one UB tile, the vector cores prefetch
the next row and reuse the current expert's compensation vector in each
ping-pong buffer. Longer rows use the original tiled loop. CMake checks the
toolkit headers before generating these private specializations in the build
directory. Installed CANN headers and the native operator stay unchanged.

A rank with no routed rows in its spare slot can pull a busy primary
first. On the non-batched single-round W4A8 path, the vector and Cube
cores select the same expert from the receive counts. Pull and gate/up
projection use the new issue order but write to the original row ranges.
Activation is released only when the corresponding contiguous prefix is
ready. This gives weight transfers more work to overlap without changing
the order of the down projection or the logical routes.

On the same packed prefill path, the weight tile occupies twice the
space of the activation tile. For projections with at least eight tile
rows, neighboring Cube cores visit a narrower panel of weight columns.
They share four tile columns, or three when the grid divides evenly
by three but not four. Gate/up and down projections keep their original
tile sizes. Combine follows the down projection's tile order. Other
CATLASS swizzle revisions retain the native order.

On the non-batched A3 W4A8 prefill path, large down projections can
publish partial results to Combine. Each Cube core signals when its
Fixpipe writes for a tile range are complete. The two vector consumers
can return that range while the Cube works on the next one. Both sides
derive the boundaries from the same tile order. Splitting starts at
four waves of tiles and targets one notification per two waves. Each
expert can use at most 16 notifications, bounded by the Cube core count
and the remaining flag budget. Each later expert retains at least one
notification. Batched decode keeps its original expert numbering even
when empty experts are skipped.

On A3, the W4A8 projection packs two rows per token. Each 128-row tile
therefore covers 64 tokens. The planner counts unused rows in the final
tile of each primary as it accumulates load. It updates the estimate
after allocating replicas, then checks for resident copies. It tries
idle slots and destination swaps within the planned peak first. A
second pass allows up to 1/16 above that original peak. If a resident
copy cannot take its full quota, the owner can keep some rows. Both
ranks must stay within this limit and the replica must still receive
the configured minimum. Both passes preserve existing hits.

With several slots per rank, the W4A8 planner
reserves local matches, then fills empty slots and replaces unused
copies in order of increasing current demand. It recomputes quotas for
the current batch even when all selected copies are resident.

The planner then revisits each split in forward and reverse order to
account for replicas sharing an owner. It estimates time from padded
work, pending sends, weight residency and late projection work, using
empirical coefficients. It favors full tiles while keeping at least one
row on the primary and the configured minimum on each replica. Placement
and quota adjustment share the same peak limit. Local rows are assigned
first, then the remaining quota is apportioned by source. When an expert
has exactly one replica, the two-way split uses one rounded division with
ties going to the lower rank. This applies even when each rank has room
for several replicas. Integer rounding can shift the realized peak slightly.
The planner preserves logical top-k choices and reuses device scratch
space without adding a host wait or a weight slot.

```bash
torchrun --nproc-per-node=16 tests/e2e/nightly/single_node/ops/test_realtime_mega_moe.py
```

For packed W4A8, append `--packed-int4 --shape 384 5120 4608 --topk 6` to
the command. This tests the compensation vectors as well as both packed
weight matrices and their scales. It checks fused INT8 shared experts with
equal and different projection widths, two shared experts, a full prefill
chunk and a decode-only batch.

To test the wider workspace stride, append these arguments to the base command

```bash
--packed-int4 --shape 384 2048 6144 --topk 6 --wide-prefill --batch-sweep
```

For two slots per rank and a local capacity above 2048, append
`--packed-int4 --shape 384 5120 4608 --topk 6 --wide-prefill --extended-prefill 2092 --spares 2`
to the base command. The device test checks concurrent transfers into
different slots on one rank and reuse of those slots on a later call.
Replace `--extended-prefill 2092` with `--extended-prefill 4096` to exercise the
upper bound. The mixed EP16 checks exercise a heavily skewed receiver
with cold and resident weights. They compare valid rows and per-expert
counts with native MegaMoE.

To drive every spare on the same receiver, append
`--packed-int4 --shape 384 5120 4608 --topk 6 --wide-prefill --spares 4 --full-slot-check`
to the base command. This EP16 test leaves the last rank without primary
traffic and distributes extra routes across six other ranks. The test checks
that every spare on the last rank receives routes, verifies the weights
against their owners, then repeats the call with the resident weights.
Use `--spares 3` to exercise three concurrent spares.

The check compares valid outputs with native MegaMoE. The multi-slot
reference reconstructs placement, quotas and per-source rounding on
CPU. It checks the unique assignment of each receiving slot and the
resident weights. The single-slot tests also check standalone Solve. Use
`--min-tokens` to set the minimum replica quota for this test (default
1024). The test checks the complete resident weights
and scales against the owner. Cases cover uniform and skewed loads, cache hits,
replacement, mixed prefill and decode, padding, activation clamping and shared
experts. Use the same command with `--ablate` to compare early transfers with
one, two and four transfer stripes. Each variant starts with a cleared spare
for the numerical check. Timed samples alternate forced misses with resident
hits. Add `--profile-dir /tmp/realtime-mega-profile` for a separate rank-zero
trace of the four-owner case. For a single hot expert with multiple targets,
use `--profile-case hit`. Set `--repetitions` to increase the default 12 pairs
per load pattern. To change the layout, pass `--shape EXPERTS HIDDEN GATE_UP_WIDTH`.
Use `--batch-sweep` to compare 256, 768 and 1024 rows per rank with two
synthetic load distributions. Use `--packed-int4 --wide-prefill --batch-sweep`
to cover the first row beyond 1024, partial chunks, padding, mixed decode
and prefill, and full 2048-row groups. The primary-only control skips placement in
the same kernel and retains the allocated storage. Add `--native-controls`
to compare the installed operator with and without an allocated spare on
identical routes. The controls create separate communication groups and
check their outputs and per-expert counts before timing.

Measure the target serving workload separately. Cold transfers and placement
can outweigh the compute savings when expert work is small or evenly spread.

### Constraints and Limitations

#### Models

EPLB applies only to MoE models that support expert parallelism and whose MoE
quantization method exposes a complete expert-weight movement layout. Support
also depends on the selected model runner and hardware generation.

The model-level validation uses Qwen3-30B-A3B W8A8 with asynchronous EPLB. Validate accuracy and performance with the target model, topology, and
traffic before production deployment.

!!!IMPORTANT

    A2 does not support redundant experts. On A2, `num_redundant_experts` must be set to `0`. Examples in this page that use a non-zero `num_redundant_experts` apply only to hardware that supports redundant experts, such as A3 or 950PR&950DT Products.

#### Weight Formats

The following table summarizes the code paths supported by EPLB. W8A8 is covered by an in-repository model-level regression test that runs on Ascend NPUs (`tests/e2e/pull_request/four_card/test_qwen3_mrv2_eplb.py`). Other enabled formats have not undergone the same level of validation and must be validated with the target model and hardware configuration before production deployment.

| Weight format | EPLB | Notes |
| --- | --- | --- |
| BF16 / FP16 | Enabled | Uses the unquantized expert weights and biases. |
| W8A8 / W8A8 Dynamic | Enabled | Uses persistent per-expert weight and scale tensors. |
| W4A8 | Enabled | Uses persistent per-expert weight, scale, and scale-bias tensors. |
| W4A4 MXFP | Enabled | 950PR&950DT Products; keeps native ND expert tensors. |
| W8A8 MXFP | Enabled | 950PR&950DT Products; keeps native ND expert tensors. |
| W4A8 MXFP | Enabled | 950PR&950DT Products; moves per-expert MXFP4 weight lists in NZ layout (scales stay ND). |
| FP8 (block-wise) | Rejected | The expert-weight layout does not support EPLB movement; startup fails with `EPLB is not supported ...`. |
| W4A16 | Rejected | The expert-weight layout does not support EPLB movement; startup fails with `EPLB is not supported ...`. |
| W4A16 MXFP | Rejected | The expert-weight layout does not support EPLB movement; startup fails with `EPLB is not supported ...`. |

"Rejected" means startup fails before serving: the quantization method does not
declare EPLB support (`supports_eplb = False`). This rejection is independent
of hardware generation.

## Feature Usage

### Asynchronous EPLB

Enable expert parallelism and upstream EPLB. Ascend selects the STAIR policy
by default and automatically uses the HIXL communicator when it is available
on every EPLB rank, falling back to Gloo otherwise. Movement is asynchronous
only.

The STAIR defaults do not require tuning; see
[Tuning Suggestions](#tuning-suggestions) for the advanced STAIR parameters.
A minimal production configuration only needs the redundant-expert budget:

```bash
vllm serve Qwen/Qwen3-30B-A3B \
  --tensor-parallel-size 16 \
  --enable-expert-parallel \
  --enable-eplb \
  --eplb-config.num_redundant_experts 16
```

For short benchmark or accuracy-validation runs where you want quicker load
feedback instead of production stability, shrink the load window and the
rearrangement interval together (for example to `200`). These values
increase rearrangement frequency; do not use them as production defaults:

```bash
vllm serve Qwen/Qwen3-30B-A3B \
  --tensor-parallel-size 16 \
  --enable-expert-parallel \
  --enable-eplb \
  --eplb-config.window_size 200 \
  --eplb-config.step_interval 200 \
  --eplb-config.num_redundant_experts 16
```

vllm-ascend uses the upstream `EPLBConfig` fields:

| Parameter | Required | Value range | Default | Description |
| --- | --- | --- | --- | --- |
| `window_size` | No | positive integer | `1000` | Number of recent steps used for expert-load recording. |
| `step_interval` | No | positive integer | `3000` | Interval between expert rearrangements. If it exceeds `window_size`, only the last `window_size` steps of metrics are used. |
| `num_redundant_experts` | No | non-negative integer | `0` | Number of redundant physical experts. Must be `0` on A2. `(num_experts + num_redundant_experts)` must be divisible by the expert-parallel size. |
| `use_async` | No | `true` / `false` | `true` | Ascend always runs EPLB asynchronously. `false` is normalized to `true` with a warning. |
| `policy` | No | `stair`, `default` | `stair` on Ascend | Select `stair` for the Ascend policy or `default` for upstream-policy comparison experiments. |
| `log_balancedness` | No | `true` / `false` | `false` | Log expert balancedness metrics. Incurs extra communication; recommended to leave disabled and only enable it temporarily when debugging. Do not set it in production configuration. |
| `log_balancedness_interval` | No | positive integer | `1` | Interval between balancedness log entries. Only relevant when `log_balancedness` is explicitly enabled for debugging. |
| `communicator` | No | `hixl`, `torch_gloo`, unset | Auto (`None`) on Ascend | Leave unset to use HIXL when available and Gloo otherwise; set `hixl` or `torch_gloo` to select a backend explicitly. |

Every field is optional: the engine starts with the defaults. Why the examples
above deviate from them, and when to do the same:

- `num_redundant_experts`: the default `0` means no redundancy, so EPLB can
  only shuffle whole experts between ranks. For production, budget a small
  hot-expert reserve that keeps `(num_experts + num_redundant_experts)`
  divisible by the expert-parallel size — for example `16` for
  Qwen3-30B-A3B with EP 16, which gives every rank one spare expert slot.
- `window_size` / `step_interval`: keep the `1000` / `3000` defaults in
  production. The `200` / `200` values in the validation example exist only
  to shorten the feedback loop of short benchmark or accuracy runs; they
  increase rearrangement frequency and trade stability for faster response.

These fields may also be passed together as JSON through `--eplb-config`.
Keep upstream fields in `--eplb-config`; Ascend EPLB fields under
`additional_config.eplb_config` are `load_collection_phase`, `mode`,
`expert_placement_path`, and `stair_config`.

Ascend extends the upstream `policy` field without adding a second selector.
For example, use `--eplb-config.policy default` to run the upstream policy;
omit it or set it to `stair` to run STAIR.

### Static Deployment Import

`eplb_config.mode="static"` loads expert weights directly into the physical
slots specified by a `version: 1` placement snapshot JSON during checkpoint
loading, then keeps fixed expert-replica routing without EPLB communicators,
staging buffers, or weight migration. Runtime load recording is skipped by
default and only runs on scheduled logging steps when `log_balancedness=true`
is enabled in `--eplb-config`. `--enable-eplb` is still required because it
controls the router and expert slot allocation.

```bash
vllm serve Qwen/Qwen3-30B-A3B \
  --tensor-parallel-size 8 \
  --enable-expert-parallel \
  --enable-eplb \
  --eplb-config '{"num_redundant_experts":16}' \
  --additional-config '{"eplb_config":{"mode":"static","expert_placement_path":"/data/eplb/placement.json"}}'
```

Constraints:

- `expert_placement_path` is required and must point to a `.json` placement
  snapshot with `version: 1`, `ep_size`, `target` (`num_logical_experts`,
  `num_redundant_experts`, `physical_to_logical_map`), and optional `draft`.
- Global rank 0 reads the file, broadcasts it across PP and EP groups, and
  every rank validates `ep_size`, logical/redundant expert counts, and whole-model
  MoE layer counts (slicing layers per PP stage when `pipeline_parallel_size > 1`)
  before loading checkpoint weights.
- A registered MoE draft that enables EPLB is loaded from the `draft` entry of
  the same snapshot.
- `load_collection_phase` may remain set and is ignored in `static` mode.

#### EPLB Communicator Selection

Automatic selection requires the same HIXL binding class on every EPLB rank:
each rank resolves either the official `hixl` Python package distributed with
CANN HIXL or vllm_ascend's ctypes binding, which drives the local toolkit
libraries directly (`libcann_hixl.so`, for CANN distributions that ship the
library without the package). The ranks reach a group-wide consensus at
startup; if any rank has no usable HIXL binding, or the binding classes
differ between ranks, the whole group falls back to `torch_gloo` CPU staging
and the decision is logged.

STAIR leaves both per-rank and cross-node migration limits unrestricted by
default (`-1`) so that HIXL can use the available bandwidth. When the
communicator falls back to Gloo automatically, Ascend clamps only the limits
you have not set explicitly to `1` to avoid excessive CPU-staged transfers,
and logs the clamp; explicitly configured values are kept (for example
`cross_node_transfer_limit: 0` still forbids cross-node migrations) with a
warning. Explicitly setting `torch_gloo` or `hixl` also keeps your configured
limits untouched.

HIXL requires the CANN HIXL runtime and working device connectivity on every
EPLB rank. HIXL initialization or runtime failures fail fast instead of
falling back mid-flight, because ranks may disagree on transfer progress.

#### EPLB Load Collection Phase

`load_collection_phase` is an EPLB field under
`additional_config.eplb_config`. It controls which batch phases contribute to
the load window when the STAIR policy is active; it has no effect with
`--eplb-config.policy default`, and it does not disable routing or MoE
computation for non-matching batches.

| Value | Behavior | Typical use |
| --- | --- | --- |
| `all` | Collect load from every batch. This is the default. | General and mixed workloads. |
| `prefill` | Collect only from batches containing at least one prefill request. | Optimize prefill balance and TTFT. |
| `decode` | Collect only from batches containing decode requests and no prefill request. | Optimize decode balance and TPOT. |

Additional rules:

- A value other than `all` requires `--enable-eplb`.
- Phase-filtered collection is not supported with data parallelism
  (`data_parallel_size > 1`) yet. Such deployments force the value back to
  `all` with a startup warning.
- Classification is performed once per batch. A batch containing any prefill
  request is classified entirely as prefill; otherwise it is decode. On
  disaggregated decode nodes, requests that recompute a prompt tail segment
  are not counted as prefill, so such batches are classified as decode.
- A batch that does not match `load_collection_phase` contributes zero load
  but still advances the shared EPLB window. This keeps load-window slots,
  scheduling, and communication aligned across data-parallel ranks.
- If no rank has recorded fresh load since the last rearrangement (for
  example, `prefill` is selected but traffic is pure decode), the next
  rearrangement is skipped instead of running on an empty window.

For example, to collect only prefill load:

```bash
vllm serve Qwen/Qwen3-30B-A3B \
  --enable-expert-parallel \
  --enable-eplb \
  --additional-config '{"eplb_config":{"load_collection_phase":"prefill"}}'
```

#### Placement Export

Set `eplb_config.expert_placement_path` (for example,
`--additional-config '{"eplb_config":{"expert_placement_path":"/tmp/expert_placement.json"}}'`)
to atomically export the best committed expert placement on global rank 0's
host. Before the first rearrangement, EPLB records the initial placement's
observed per-step peak-to-mean rank-load ratio without writing to disk; before
each subsequent rearrangement, global rank 0 updates the file only when the
active committed placement achieves a strictly lower observed peak-to-mean
ratio (requiring at least two rearrangement intervals in calibration runs).
Pipeline parallelism and speculative MoE drafts with EPLB enabled are supported.

#### EPLB Constraints

vllm-ascend supports asynchronous EPLB only and normalizes `use_async=false` to
asynchronous movement. It rejects:

- elastic expert parallelism,
- communicators other than Gloo and HIXL,
- weight offload and prefetch: enabling EPLB with `cpu_offload_gb > 0` or
  `offload_group_size > 0` raises a configuration error.

Validate the target model, topology, graph mode, and traffic independently
before production use.

## Performance Ceiling Analysis (enable_force_eplb)

`enable_force_eplb` is an analysis-only switch that forces a deterministic
round-robin expert routing instead of the real MoE router output. It gives every
expert-parallel rank a synthetic, perfectly balanced token distribution, so you can
measure the performance upper bound (ceiling) of the expert-parallel / EPLB path
under ideal load balance.

!!!WARNING

    `enable_force_eplb` replaces the real routing result, so model results and
    **accuracy are invalid**. It is **not for production** and must not be used for
    correctness or accuracy validation.

- Enable it through `additional_config`: `--additional-config '{"enable_force_eplb": true}'`.
- It requires expert parallelism and a MoE model; `num_logical_experts` must be divisible by the expert-parallel size.
- See [`enable_force_eplb`](../configuration/additional_config.md) for the full parameter reference.

## Tuning Suggestions

The default STAIR policy already covers general workloads; change the
advanced parameters below only after measuring a specific need. They live
under `additional_config.eplb_config.stair_config`. Numeric fields must not
be booleans, and each field is range checked at startup.

| Parameter | Default | Range | Description |
| --- | --- | --- | --- |
| `load_window_bins` | `64` | 2–256 | Maximum chronological bins used to compress the upstream EPLB load window. |
| `load_risk_quantile` | `0.75` | (0.5, 1.0) exclusive | One-sided standard-normal quantile converted to a z-score for mean-plus-deviation expert and rank risk. |
| `relative_balance_threshold` | `0.95` | (0, 1] | Rebalance when current balance divided by the last committed balance is at or below this value. |
| `absolute_balance_threshold` | `0.90` | (0, 1] | Rebalance when current balance is at or below this value. |
| `rank_transfer_limit` | `-1` | -1 or positive | Maximum outgoing and incoming expert transfers for each rank in one layer plan. `-1` removes the limit. |
| `cross_node_transfer_limit` | `-1` | -1 or non-negative | Maximum outgoing and incoming cross-node expert transfers for each node in one layer plan. `-1` removes the limit; `0` disables cross-node transfers. |
| `replica_search_num_stages` | `4` | 1–8 | Number of risk-ordered expert groups handled by the FlashTree-style replica search. |
| `replica_search_radius` | `8` | 0–32 | Maximum distance from the greedy extra-replica budget explored at each search stage. |
| `replica_search_beam_size` | `64` | 1–128 | Maximum unique replica-count candidates kept after each search stage. |
| `placement_search_backtrack_limit` | `32` | 0–64 | Maximum feasible-branch reversals while constrained LPT places one candidate. `0` disables them. |

Example:

```bash
vllm serve Qwen/Qwen3-30B-A3B \
  --enable-expert-parallel \
  --enable-eplb \
  --additional-config '{"eplb_config":{"stair_config":{"rank_transfer_limit":2,"cross_node_transfer_limit":0}}}'
```

Balance is the reciprocal of the mean max-to-average rank-load ratio; STAIR
rebalances a layer only when the hysteresis gates above fire, so lowering
`step_interval` alone does not force continuous movement.

## Critical Considerations

1. Parameter Tuning:
    - Tune `window_size` and `step_interval` against the target workload.
    - `num_redundant_experts` must make `(num_experts +
      num_redundant_experts)` divisible by the expert-parallel size.

2. Hardware Requirements:
    - Ensure that all NPUs have identical memory capacity and compute capabilities.
    - Network bandwidth must support expert redistribution traffic (≥ 10 Gbit/s recommended).
    - shm needs to be mounted for container.

3. Monitoring & Validation:
    - Temporarily enable `--eplb-config.log_balancedness true` to log
      `EPLB step: ... balancedness=...` per window sample, and check
      `Ascend async EPLB cycle committed` lines for the per-cycle movement
      summary (`mean ... -> ...`, changed layers, transfer counts).
    - Use vLLM monitor to detect imbalances during runtime.
    - Always verify expert map JSON structure before loading (validate with jq or similar tools).
