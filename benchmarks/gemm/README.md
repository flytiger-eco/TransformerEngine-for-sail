# RTC Grouped GEMM: HGTX Tag Extraction and Replay Guide

Every TE grouped GEMM launch carries an HGTX tag (PPU's NVTX equivalent) and,
optionally, a TFLOPS / tensor-core utilization annotation. This document
explains how to collect and extract these tags, and how to turn a single
collected tag line back into a runnable replay.

Components:

| Component | Location | Purpose |
|---|---|---|
| C++ instrumentation | `transformer_engine/common/gemm/te_profiling_interface.h` | tag assembly, HGTX ranges, TFLOPS timing |
| Launch sites | `cutlass_grouped_gemm_rtc.cu` / `cutlass_grouped_gemm_ppu.cuh` / `cublaslt_gemm.cu` | wrap the three backends' launches |
| Replay tool | `benchmarks/gemm/replay_tag.py` | tag line -> runnable harness |
| Sample | `benchmarks/gemm/uneven_m_demo.py` | generates an uneven-m tag |

## V900 replay

Use a PPU SDK that supports NVRTC `sm_90a` and set `NVTE_CUDA_ARCHS=90`.
With `PPU_SDK` or `PPU_HOME` set, the Python build initializes the pinned
`3rdparty/cutlass3` submodule for V900. This requires SSH access to
`btv1.7-libs/cutlass3`. Normal recursive checkouts skip this private dependency.
For a direct CMake build, initialize it explicitly from the repository root.

```bash
git submodule update --init --checkout -- 3rdparty/cutlass3
```

V900 RTC uses the pinned CUTLASS 1.7 headers together with the TE overlay.
Keep the ACTLIZE submodule in place for the overlay and SM80/SM89 builds.
To use a separate checkout, set `NVTE_V900_CUTLASS_DIR` to its root before
configuring CMake. Clear an earlier override with `-UNVTE_V900_CUTLASS_DIR`
and unset the environment variable to return to the pinned version.

On a V900 PPU, run these commands from the TE checkout. Each invocation uses
a fresh process so that backend selection and RTC caches are independent.

```bash
python benchmarks/gemm/benchmark_v900_rtc.py check checks
python benchmarks/gemm/benchmark_v900_rtc.py rtc bf16.csv
python benchmarks/gemm/benchmark_v900_rtc.py cublas cublas.csv
python benchmarks/gemm/benchmark_v900_rtc.py mxfp8 mxfp8.csv
```

The first 12 cases come from `grouped_gemm_rtc_ci_cases.txt`. The last four
use the token counts of cases 1, 4, 7 and 10 as the wgrad reduction lengths.
The CSV reports TE layouts (TN forward, NN dgrad, NT wgrad). Check mode
verifies BF16 list and GroupedTensor launches with the profiler. The timed
modes exercise the list API, including scale swizzling but excluding MXFP8
quantization, JIT and reference computation. Each expert is checked against
FP32. MXFP8 E4M3 uses 32-aligned token counts, reported next to the original
counts. Compare MXFP8 runs with the same padding.

The V900 RTC path uses pipelined TMA for BF16, FP16 and aligned E4M3
MXFP8 operands. Dgrad and wgrad reuse a stream-local K-major packing of
columnwise MXFP8 data across output tiles. Mixed formats and allocations
without stream-ordered scratch space can use the in-kernel transpose.
Set `NVTE_GG_FORCE_TILE=M,N,K,stages` to
experiment with supported geometries. K is 64 for BF16/FP16 and 128 for
MXFP8. A historical SM89 tag's tile and four-column expansion do not apply
to V900. Graph capture and unsupported operand layouts retain the existing
fallback policy.

### Dense BF16 and MXFP8 on V900

On V900 (BT 1.7), PyTorch `general_gemm` automatically submits eligible
unfused BF16 and MXFP8 dense calls to the RTC list backend as one group.
TN, NN and NT cover forward, dgrad and wgrad. The list API handles scale
swizzling and uses a workspace local to the calling CUDA stream. Only the
matrix views passed to RTC are flattened. Non-unit alpha or beta values use an
FP32 temporary so that BF16 outputs are rounded after scaling.

The existing `NVTE_USE_CUTLASS_GROUPED_GEMM` and
`NVTE_USE_CUTLASS_GROUPED_GEMM_RTC` switches apply to dense calls as well.
Leave both unset for automatic selection or set both to 1 and use
`NVTE_FORCE_RTC_NO_FALLBACK=1` for strict validation. Setting either backend
switch to 0 restores regular TE dispatch. Use strict RTC for V900 MXFP8
training because the vendor BLAS backward path has known limitations.
Fused BF16 calls, unsupported BF16 strides or alignment, and BF16 graph
capture keep regular TE dispatch. MXFP8 RTC requires eager execution,
unfused outputs and a reduction dimension divisible by 32.

For a single E4M3 × E4M3 projection with a non-accumulating BF16 output,
V900 can pass the output and scale addresses directly to the RTC kernel.
The kernel name contains `_dmx_`. This path requires an aligned four-stage
TMA tile, a complete output grid, K divisible by 256 and an eligible grid
shape. It is selected automatically. A forced tile keeps regular dispatch.

| Kernel marker | Schedule |
| --- | --- |
| `_vec3_dmx_` | Process complete tiles in row clusters. |
| `_vec4_dmx_` | Split K on the last incomplete wave, which may span the entire output. |
| `_vec8_dmx_` | Distribute four narrow weight-gradient tiles over seven workers. |
| `_vec9_dmx_` | Share A between warpgroups and partition the output along N. |

The two split-K schedules use stream-ordered FP32 scratch and a separate
merge kernel. They sum fragments in K order before rounding to BF16.
Different FP32 reduction orders can change the last bits of the result.
When benchmarking, include the pack and merge kernels in the call time.
The main kernel's tensor utilization measures only that launch.

```bash
python -m pytest -q tests/pytorch/test_v900_dense_gemm.py
```

### Fused MXFP8 operand preparation on V900

For eligible BF16 training operands, MegaMoE processes a 32 × 32
tile per warp. It computes independent 32-value scales for both axes and
writes E4M3 data, the quantized transpose and their RTC scale panels in one
launch. Each expert has its own transpose and scale boundaries. Backward
reuses the packed operands with TN grouped GEMMs.

The following switches default to 1 on eligible paths. Set them before
the forward pass. Rebuild both the TE common library and PyTorch extension
when installing the kernels.

| Switch | What setting it to 0 disables |
| --- | --- |
| `NVTE_MOE_MX_QUANT_TRANSPOSE` | Fused activation and gradient packing for MegaMoE, including the weight batching below. |
| `NVTE_MOE_MX_MULTI_WEIGHT` | Batching 2–32 uniform, contiguous BF16 expert matrices per projection. |
| `NVTE_V900_MX_PACKED_PROJECTION` | Packing uniform MXFP8 output projection groups and running them together. |
| `NVTE_V900_MX_GROUP_QUANTIZE` | V900 dispatch for public grouped BF16 to MXFP8 E4M3 casts. |

The fused MegaMoE path expects at most 32 experts with 128-aligned padded sizes
and feature dimensions. Weight inputs can have independent allocations.
The projection path also requires 128-aligned token and per-group matrix
dimensions. Inputs outside these constraints retain the existing dispatch.
The public `MXFP8Quantizer.multi_quantize` interface is unchanged.

The public `group_quantize` path uses the same warp reductions for rowwise,
columnwise and dual casts. Both data buffers keep their original matrix
order. Scales may be plain or GEMM-swizzled. Groups can have different
128-aligned row counts, including zero, and must share a 128-aligned width.
This path also handles more than 32 groups. It requires 16-byte aligned
buffers and 32-bit element indices. Other dtypes, varying widths and casts
fused with an activation or bias reduction keep the generic dispatch.

Both paths can use `v900_stream_mxfp8` for contiguous, 128-aligned inputs
with at least 20 × 1024² elements. It requires explicit expert sizes, both
outputs and GEMM-swizzled scales. A block prefetches two adjacent 64 × 64
BF16 tiles and looks up the expert once. The MegaMoE path uses `ldmatrix`
to transpose the columnwise data in shared memory.

Compare paired CUDA graph replays using the same inputs. The default timing
includes computing the offsets from the expert sizes. Use
`--precompute-offsets` for the cast alone or `--plain` for unswizzled scales.

```bash
python benchmarks/benchmark_v900_group_quantize.py
python benchmarks/benchmark_v900_group_quantize.py --rows 132608 --cols 3584 3072 --groups 14 --modes both
python benchmarks/benchmark_v900_group_quantize.py --groups 6 --ragged --cols 2304 4608 5120
python -m pytest -q tests/pytorch/test_v900_group_quantize.py
```

When comparing timings, include both quantization and GEMM in forward,
dgrad and wgrad. Use the same padded expert counts in both runs. The
dense and grouped V900 tests can be run from the repository root.

```bash
python -m pytest -q tests/pytorch/test_mxfp8_mega_moe_v900.py tests/pytorch/test_v900_dense_gemm.py
```

### FP32 weight gradients and index selection on V900

The following options are off by default in TE. Rebuild the common
library and update the RTC overlay headers together. Use a fresh RTC
cache after changing the headers.

- `NVTE_V900_MAIN_GRAD=1` lets eligible dense, packed projection and
  expert GEMMs add to an existing MCore FP32 `main_grad`. The weight must
  be trainable BF16 and the gradient must be contiguous, 16-byte aligned,
  on the same device and have the same shape. This requires MCore's
  `grad_added_to_main_grad` hook. Disable it for ordinary autograd gradients.
- `NVTE_V900_MX_DW_K48=1` enables a separate RTC variant for E4M3 MXFP8
  operands and FP32 output. It uses 256 × 128 full tiles, four stages and
  K48 + K48 + K32 per 128-element panel. The descriptor setup uses the
  actual reduction length of each expert. The scheduling heuristic
  considers this path at K ≥ 1,024. Search for `_dual_m_vec12` or `_dual_m_vec13`
  in the kernel name. Rounding can differ from the default K32 implementation.
  Both paths support in-place FP32 reduction when alpha and beta are 1.
- `NVTE_V900_INDEXER=1` fuses ReLU, FP32 weighting and reduction over
  32 heads for 2,048 or 4,096 keys. The separate `v900_indexer.select`
  helper requires `deep_select`. Megatron can opt in for hard Top-512
  selection. Equal scores use the lowest eligible positions first and
  invalid entries produce -1. The differentiable loss still uses the
  original query, key and weight tensors.

```bash
python -m pytest -q tests/pytorch/test_grouped_gemm_rtc.py -k 'v900_mxfp8 or v900_short_wgrad_dispatch'
python -m pytest -q tests/pytorch/test_v900_dense_gemm.py -k 'indexer or main_grad'
```

### MegaMoE

Use `transformer_engine.pytorch.mxfp8_mega_moe` for eager V900 MXFP8
training. Its arguments follow `bf16_mega_moe` and both input activations
and master weights are BF16. Hidden and intermediate dimensions must be
positive multiples of 128. The six projections quantize along their own
reduction axes in groups of 32 values. By default, forward saves columnwise quantized
weights for the two input gradients. Without a weight cache, the quantized
copies live for one autograd graph. Activations and
output gradients are rounded to BF16, routing probabilities stay in FP32.
On eligible peer groups it reuses the expert routing workspace. Local and
other process groups use the regular routing and restore operations.

```bash
python -m pytest -q tests/pytorch/test_mxfp8_mega_moe_v900.py
```

#### BF16 pull and local MXFP8 quantization on V900 EP8

On one V900 node, all eight ranks must have the same token count, matching
model dimensions, contiguous 16-byte aligned BF16 weights and peer access
through the symmetric memory workspace. The following shapes use the fused
training implementation with `NVTE_MOE_EP8_FUSED=1` (the default).

| Model | H | I | Top-K | Local experts | Minimum tokens per rank | Call option |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| DeepSeek V4.1 Flash | 5120 | 2304 | 6 | 48, 24, 12, 6 or 1 | 1024 | `clamp_value=10.0` |
| Kimi K3 | 3584 | 3072 | 16 | 112, 56, 28 or 14 | 2048 | `activation="k3"` |
| Qwen4-Max | 8192 | 2048 | 10 | 96, 48, 24 or 12 | 2048 | Unclamped SwiGLU |

The first four counts in each row correspond to EP8, EP16, EP32 and EP64.
The training replay runs on eight ranks in all cases. Each source supplies
8192 tokens and samples distinct experts from the eight physical owners.
This preserves the expected rows per expert. Inter-node traffic, routing
skew from a trained router and shared experts are outside this experiment.

Run the paired test from the checkout with the V900 extension and RTC include
paths configured. Use a fresh output file for each run.

```bash
export NVTE_USE_CUTLASS_GROUPED_GEMM=1 NVTE_USE_CUTLASS_GROUPED_GEMM_RTC=1
export NVTE_FORCE_RTC_NO_FALLBACK=1 NVTE_DEEPGEMM_BACKEND=0
export NVTE_MOE_EP8_FUSED=1 NVTE_V900_MX_GROUP_QUANTIZE=1
export NVTE_V900_MOE_NN=1 NVTE_V900_MOE_FWD_K48=1 NVTE_V900_MOE_DX_K48=1
export NVTE_V900_MOE_FWD_DX_K48=0 NVTE_V900_MOE_EARLY_ROUTE=1
export NVTE_V900_MOE_DW_K48=1
torchrun --standalone --nproc-per-node=8 benchmarks/gemm/benchmark_v900_moe_8k.py \
    --seeds 73 9129 --repeat 2 --output train.jsonl
```

Both paths start with identical BF16 inputs, BF16 master weights and FP32
probabilities. They cache both MXFP8 weight orientations before timing and
produce BF16 weight gradients. The DeepEP reference performs dispatch,
stable local permutation, TE quantization and six grouped GEMMs, activation,
inverse permutation and combine. It splits local groups above 64 to respect
the quantizer limit. Each ABBA block uses device events around forward and
backward. Each raw sample records the maximum over ranks of forward, backward
and the independent start-to-end interval in milliseconds. Report the total
time reduction as `1 - median(te_total) / median(base_total)`.

For FP32 weight gradient accumulation, add `--accumulate`, set
`NVTE_V900_MAIN_GRAD=1` and use a new JSONL path. This uses independent
FP32 buffers on both sides, checks the first accumulated result and excludes
optimizer work. Set `NVTE_V900_MX_DW_K48=1` for eligible standalone grouped
dW calls. Set `NVTE_V900_MOE_DW_K48=0` to keep both fused dW reductions
on K32 independently of the standalone setting. Add `--check-cache`
to repeat the numerical checks on a cache hit before timing. With
`--accumulate` this verifies two successive adds into each FP32 buffer.

K3 accepts per-expert weights or two stacked tensors. Its dedicated weight
packer handles 112 local experts in one projection. The 32-expert limit in
the operand preparation section applies only to the generic multi-weight
quantizer. K3 uses the activation
`4*tanh(gate/4)*sigmoid(gate)*25*tanh(up/25)`. It requires the supported
EP8 layout. Other SwiGLU shapes retain TE's general routing implementation.

* Each rank publishes BF16 X or dY in token order. Each expert owner gathers
  a 32-row strip into shared memory, pads missing rows with zeros and quantizes
  the two axes independently. Both orientations use E4M3 with one E8M0 scale
  per 32 elements along their own reduction dimension. Grouping after routing
  gives dW the original BF16 values for each group of expert tokens.
* `mx_weight_nt` packs both K-contiguous weight orientations from each BF16
  master tile. Dgrad uses the separately scaled transposed weights. An optional
  per-layer `weight_cache` dictionary reuses the packs across microbatches.
  Clear it at optimizer steps and after alias writes that bypass version tracking.
* Set `NVTE_V900_MOE_NN=1` on all ranks for the listed EP8 workloads with
  multiple local experts. All ranks must agree. Autograd saves the
  selected layout until backward. NN uses two forward kernels and two to five
  backward kernels. K3 uses 140 CTAs for both directions with 14 local
  experts. With 112 experts, NN forward and the separate dX suffix
  use 140 CTAs. The other projection launches use 141 CTAs.
  All use lane-ordered B scales. Each pull stages 32 rows, quantizing the
  previous row while fetching the next. DeepSeek splits H=5120 into two
  independent 2560-column stripes to fit shared memory and assigns 33 CTAs
  to overlap subsequent pulls with FC1 in batches of 12 panels of 256 rows.
  Its FC2 producer follows the consumer ring across tiles because K=2304 uses
  18 stages. Qwen4-Max uses four 2048-column stripes and 20 panels per
  batch by default. With `NVTE_V900_MOE_ALL_K48=1` it uses 12 panels for X
  and 15 for dY. It dedicates 45 CTAs to pulling X and 61 to pulling dY.
  Starting with the second batch, Qwen rotates the first task among those
  workers so the same CTAs do not always take the extra stripes.
  Only DeepSeek applies the hard clamp and its derivatives.
* The Qwen and DeepSeek NN paths interleave eight stripes of each
  expert's complete 32-row groups at 3072 or more source slots per
  local expert on average. At 8192 tokens per rank, Qwen with 96 or
  48 local experts and DeepSeek with 24 also use this order.
  A rank-specific rotation spreads simultaneous transfers across
  peers. The last partial group stays in place. This preserves the MXFP8
  groups and can change FP32 accumulation order for the weight gradients.
* In the NN forward pass, `nvte_mega_moe_fwd` overlaps the next X pull with
  FC1 and the weighted activation. The two FC1 projections share a CTA.
  The 512-thread CTA assigns eight warps to the current matrix pair and
  seven to the previous activation. Warp 8 refills the four-stage ring
  independently. Each activation warp holds its rounded values in registers
  and transposes two 32-by-16 halves using the same 1 KiB scratch space.
  Pull CTAs join FC1 through a shared queue. The target fraction of
  dynamic work is 6% on K3 with at least 56 local experts, 12% on other
  K3 shapes, 8% on DeepSeek and 17% on Qwen. The static portion rounds
  down to whole waves of compute CTAs.
  With `NVTE_V900_MOE_ALL_K48=1` and 96 local Qwen experts, FC1
  checks whether the last 128 rows of a panel are all padding. In
  that case, both warpgroups share one M128 input. One computes gate
  and the other computes up. They zero the unused half of the saved
  BF16 outputs. For six panels per static wave, adjacent panels swap
  every two waves to spread the shorter tasks across CTAs.
  With `NVTE_V900_MOE_ALL_K48=1`, two neighboring lanes quantize each
  group of 32 X values and each writes 16 adjacent bytes to the SW128
  panel. Qwen splits the four scale stores between the two lanes for
  both X and dY.
  Each column still has 32 elements per scale. The stream then launches
  the 384-thread `nvte_mega_moe_fwd_fc2` to write
  the original BF16 return slots. In all-K48 mode Qwen uses M128 x N256
  tickets for FC2, with an 8% dynamic tail for 1-48 local experts, 48%
  at 96 local experts and 12% otherwise. Two adjacent W2 panels share
  the same A panel. Each warp writes a single 512-byte stripe per row
  and skips entirely padded M128 halves. Warp 8 refills the same four
  stages, sharing a 288-thread ticket barrier with warps 0-7. The two
  consumer groups use 208 registers per thread. The producer group
  drops to 88 before the three helper warps leave the loop.
  Other FC2 shapes retain M256 x N128. After the peer barrier each source
  sums those slots in Top-K order with FP32 accumulators. On these NN
  shapes the local sum assigns each warp a 512-byte BF16 stripe, using
  the original combine for unaligned buffers. The owner retains
  columnwise X and activation operands for the weight gradients.
* With both NN weight packs current, `NVTE_V900_MOE_EARLY_ROUTE=1`
  (default) lets the GPU start the next projection while the host reads
  the routing summary. It still constructs fresh counts, routes and
  probabilities for each call. The allocation covers the local slot
  count rounded up to 256 plus one 256-row panel per expert. The device
  checks all eight padded owner sizes, participation, shape agreement,
  invalid IDs and dropped slots before pushing or computing. The physical
  pitch stays fixed while the active range can change each call.
  A cache miss on any rank, a dropped slot or excess demand selects the
  ordinary route path for the entire group. Invalid IDs still raise.
  Set the switch to 0 to disable early submission.
* In the NN backward pass, `nvte_mega_moe_bwd` pulls dY, then distributes
  activation gradient work across dH, dW2 and dX. K3 uses 40 pull CTAs
  for batches of 15 panels, or 20 panels on the combined EP32/64
  dX-only mixed K path. DeepSeek uses 60 pull CTAs and batches of
  15 panels with `NVTE_V900_MOE_ALL_K48=1`, or 18 panels otherwise.
  dH uses separate TMA and consumer code paths on K3 and DeepSeek
  and on Qwen when dH runs in a separate launch. The first nine warps
  synchronize on a named barrier while three warps work on the activation.
  At two or more batches, dH can consume each first-batch panel once
  all stripes of its eight 32-row groups have arrived. K3, DeepSeek and
  Qwen need 8, 16 and 32 arrivals per panel. In dX-only mixed K mode, the main kernel computes
  the first part of dX while three helper warps finish activation gradients.
  The 288-thread `nvte_mega_moe_bwd_dx` then processes the last
  `floor(0.47 * panels)` panels on Qwen and `floor(0.39 * panels)`
  elsewhere by default. If the static schedule covers the prefix, the dH
  helpers take up to 32% of the panels on Qwen and 25% elsewhere. With
  `NVTE_V900_MOE_ALL_K48=1`, DeepSeek uses 21% for the dH prefix.
  When dH, dW2 and the dX prefix share a launch in this mode, DeepSeek
  uses a 36% dX suffix. In this combined launch, dH releases
  the last input stage after the MMA wait, before writing its BF16 output.
  Split Qwen in this mode uses a 35% dH prefix and a 56% dX suffix.
  Qwen dH loads the next pair of K128 scales one step early. Its third
  scale buffer occupies 3072 bytes of unused shared memory before the
  work counter. The four data stages and the total shared memory
  allocation stay unchanged.
  In all-K48 mode K3 FC1 transposes two 16x32 activation tiles per
  warp through the existing 1 KiB scratch area. It preserves the
  strided columns and scale layout read by dW2. Standalone
  DeepSeek dH allocates 192 registers per consumer and 120 per producer.
  In all-K48 mode the three helper warps in each CTA of the dX prefix
  divide the remaining activation gradients in a grid-stride loop.
  Each warp owns a 32-row by 32-column tile across all 1024-channel
  groups, including its routing gradient partials. The dH and dW2
  helpers keep their dynamic queues because they start at different times.
  Qwen also keeps the dynamic queue for the dX prefix when accumulating
  into FP32 in the combined dH, dW2 and dX kernel.
  Both dX launches use the same stream and the original tensor strides
  with separate work counters. In dX-only mixed K mode, each dX launch
  reserves a 4% dynamic tail on Qwen and DeepSeek. K3 uses 24% for the
  prefix and 8% for the suffix.
  In dX-only mixed K mode the EP8 and EP16 local shapes separate dH,
  dW2 with activation backward, and the dX prefix into three launches
  on that stream. The two stream boundaries replace grid barriers.
  EP32 and EP64 keep the combined launch.
  For split all-K48 backward without early ring release, aligned FP32
  dW1 accumulation uses ordinary bulk stores for its single-writer stripes.
  dW2 retains volatile bulk stores.
  Once all peers have scattered dX, the peer barrier
  releases the staged dY buffer. In `nvte_mega_moe_bwd_wgrad` two helper
  warps return dP through that buffer while one sums the source dX slots
  in FP32 in the original Top-K order. The source clones dP after the next peer barrier.
  For Qwen EP8 with all-K48 and FP32 dW1 bulk stores, warp 9 sums dX
  in aligned 512-byte stripes, loading up to three top-k slots at a time.
  Unaligned buffers retain the per-lane load and store path.
  If any rank has dropped slots, every rank uses the original gradient
  return path to keep those slots zero.
  dW1 and split dW2 skip an all-padding final K128 block. By default
  a zero-byte TMA stage then returns the cursor to an even slot.
  For all-K48 FP32 dW1 on K3 and Qwen EP8, skip that empty stage.
  Two spare scale pairs above the warp scratch cover odd starting slots.
  The consumer chooses the half by the K index within the tile. No extra
  shared memory is requested. The FP32 store selection is unchanged.
  For split BF16 weight gradients with K48 enabled, the epilogue transposes
  pairs in registers. Eight neighboring lanes write a contiguous 128-byte
  segment directly to the gradient tensor. Qwen also uses this store
  for BF16 dW1 with combined backward when all-K48 is enabled.
  With 12 local experts, both consumer groups release the final input
  slot before the store.
  The other combined reductions and FP32 accumulation retain their stores.
  Eligible MCore weights support in-place FP32 `main_grad` accumulation.
  The launcher validates the destination intervals separately for dW1
  and dW2 on every call. For disjoint, 512-byte aligned rows a warp can
  read eight rows of the old gradient, transpose two 8-by-64 halves in
  its existing 544-word scratch, then update each full row once.
  In split backward without early release, dW2 loads its first four rows
  per warp while the last MMA batch drains. In all-K48 mode, eligible
  FP32 dW2 updates then prefetch the next 8 x 64 half-tile during the
  transpose and write each 256-byte half-row with a volatile bulk store.
  Eligible all-K48 dW1 calls load the first four rows over the first
  two K128 issues. A single real K128 loads all four rows before the
  final wait. With all-K48 disabled, dW1 uses the late loads on
  Qwen and DeepSeek only.
  With whole-row dW1 or either whole-row K3 projection, the split
  dW1 kernel grants its two consumer groups 208 registers per thread
  and its producer group 88, except for all-K48 DeepSeek with early
  release off, which uses 224 and 56.
  In split all-K48 FP32 dW2 with bulk updates enabled, warp 8 issues
  TMA loads and warps 9-11 process the middle activation queue. The
  consumer/producer register quotas are 184/136 on K3, 192/120 on
  DeepSeek and 200/104 on Qwen. BF16, combined launches and dW2
  without bulk updates keep the original allocation. BF16 dW1 uses
  192 registers per consumer and 120 per producer for all three shapes.
  Both projections use this path for K3 with 112 or 14 local experts,
  Qwen with 96, 24 or 12, and DeepSeek with 48, 24, 12 or 6. K3 with 56 or
  28 experts uses it for dW2 only, and Qwen with 48 for dW1 only. The two-bit mask is
  part of the RTC cache key. A shared or offset destination disables
  the optimization only for the affected projection.
  Other cases use row-wise atomic adds or a 2D TMA add per 16-by-32
  FP32 strip of dW1. K3 uses one map for 28 or more stacked experts.
  Qwen (48 or more) and DeepSeek (24 or more) can use a per-expert
  map table keyed by device, stream, shape and output addresses.
  K3 with 56 experts and Qwen with 48 specialize the map path when
  a descriptor is available. The launcher skips unused map creation
  on the whole-row path and disables table construction during capture.
  With 56 K3, 12/24/48 Qwen or 6/12 DeepSeek experts, the FP32 dW1 and
  dW2 consumers release the last stage after the final MMA wait, so the
  producer can fill all four stages during writeback.
  An owner with no routed rows still joins the peer barrier and combines
  its local tokens.
* Other supported layouts keep a single main launch in each direction.
  The six K-major GEMMs use shared/shared MMA with four internal TMA stages.
  The default instruction width is K32.
  `NVTE_V900_MOE_FWD_DX_K48=1` opts the projections into 48 + 48 + 32 for
  each K128 panel. If unset it inherits `NVTE_V900_MX_FWD_DX_K48`. The fused
  dW defaults to K32. For K3 or NN, `NVTE_V900_MOE_FWD_K48` overrides the setting
  for forward alone. Leave it unset to preserve the joint setting. The K48
  instruction order may change rounding. Scale groups stay at 32 values.
  For K3 or NN, set `NVTE_V900_MOE_DX_K48=1` with the joint setting disabled
  to use mixed K for dX while dH stays on K32. For NN, the independent
  `NVTE_V900_MOE_DW_K48=1` setting selects 48 + 48 + 32 in dW1 and in
  BF16 dW2. In dX-only mixed K mode it also selects this sequence for
  FP32 dW2 on the combined Qwen and DeepSeek EP32/64 paths. FP32 dW2
  keeps K32 on K3 and in the split schedule.
  It preserves K32 scaling and the original handling of partial panels.
  To run all six NN GEMMs with the 48 + 48 + 32 sequence, set
  `NVTE_V900_MOE_ALL_K48=1`. This optional switch overrides the individual
  instruction settings for NN only. It keeps the separate dX suffix and
  the split dH/dW2/dX prefix on short reductions, including when accumulating
  FP32 gradients. K32 scale groups and weight packs are unchanged. Measure
  the full step on the target workload before opting in.
  Enable the same options on all eight ranks.

The old two-stage source quantizer, scale-transfer controls and separate
activation repacks have been removed. The independent RTC GroupedTensor
backend still supports `NVTE_V900_MX_DW_K48=1` for eligible FP32 dW calls.
For six groups, average K at least 12,288 and output shapes 4608 × 5120 or
5120 × 2304, it issues the B scales early (vector mode 13). Set
`NVTE_V900_MOE_DW_EARLY_B=0` to select mode 12 for those calls.

The V900 NN path uses the PPU 1.7 AIU tensor load with cache policy 2 for
the B operand of all six GEMMs. Projection weights use an unswizzled map
over the prepacked 128-byte rows. DeepSeek and Qwen save X and the
activation as contiguous SW128 panels during columnwise quantization.
During FC1, each NN activation helper reuses the expert bounds for its
256-row panel and reads four aligned FP32 routing probabilities at once.
For K3 with all-K48, FC2 interleaves eight stripes within each expert
when there are at least 16 padded panels per local expert on average.
Other modes keep the 32-panel threshold.

Qwen all-K48 NN forward prefetches the first wave of the next X stripe
during the current row drain. The temporary FC1 and FC2 inputs group
the K128 packets of each M256 and M128 panel respectively. A short
FC1 ticket still uses the M256 stride. With 96 local experts, an
entirely padded upper M128 needs no X quantization, column packing
or destination pointers. FC1 and FC2 skip this half, and dW1 trims
the same K128. The drain still prefetches the next stripe. The SW128
permutation, scale pitches and workspace size stay the same.
Keep the switches fixed throughout the call on all ranks.

For Qwen all-K48 NN forward with up to 48 local experts, FC2 signals
readiness once per pair of K128 panels. It retains a separate release
per panel and targets an 8% dynamic tail.

In all-K48 NN backward, DeepSeek and Qwen prefetch the first wave
of the next 32-row dY stripe during the current row drain. Only
registers span the column pass.
The shared tile is reused after the CTA barrier.
Their packed BF16 reductions use maxNum through the final shuffle, then
clear any all-NaN halves before converting scales to E8M0.

With 96 local Qwen experts, split all-K48 backward skips dY packing
for empty upper M128 panels. Each dH warpgroup handles 64 rows of the
remaining half with the same K128 ring and scale offsets. The activation
pass clears the matching dZ rows, exponents and probability partials.
dX retains its full M256 schedule and skips the zero destinations.
Both weight gradients already omit these empty K128 tails.

The saved activation layout is independent of the K48 switches. K3 uses strided dW
input maps with hardware SW128. Two consecutive CTAs work on adjacent 256-row tiles
sharing a B panel for K3 BF16 dW1 and the split K3 BF16 dW2 by default.
Qwen dW2 also pairs rows in dX-only mixed K mode for both BF16 and FP32.
With `NVTE_V900_MOE_ALL_K48=1`, both K3 weight gradients and Qwen dW2
traverse consecutive N panels of a single 256-row A tile. Qwen FP32 dW2
retains paired rows for short reductions (48 or 96 local experts).
This scheduling choice
preserves the reduction order within each output tile.
The Python launcher and RTC header must agree on these maps.

Deploy matching Python modules and RTC headers on all ranks. Use the V900
CUTLASS 1.7 checkout with the full TE overlay and a fresh RTC cache.
The first call compiles the modules in process with the SDK NVRTC compiler.

```bash
export NVTE_USE_CUTLASS_GROUPED_GEMM=1 NVTE_USE_CUTLASS_GROUPED_GEMM_RTC=1
export NVTE_MOE_EP8_FUSED=1 NVTE_V900_MAIN_GRAD=1
export NVTE_V900_MOE_NN=1 NVTE_V900_MOE_FWD_DX_K48=0 NVTE_V900_MOE_FWD_K48=1
export NVTE_V900_MOE_DX_K48=1 NVTE_V900_MOE_EARLY_ROUTE=1
export NVTE_V900_MOE_DW_K48=1
python -m pytest -q --noconftest tests/pytorch/test_v900_moe_layout.py tests/pytorch/test_v900_bf16_pull.py
torchrun --standalone --nproc-per-node=8 -m pytest -q --noconftest \
  tests/pytorch/test_mxfp8_mega_moe_v900.py
```

#### Fixed-token K3 replay

With 14 local experts, EP8 preserves the per-device token count, Top-16
reduction width and expected rows per expert of EP64 with 896 experts.
Run the CPU audit and tests before the 8-rank device replay.

```bash
python benchmarks/gemm/ep64_routes.py --world 8 32 --tokens 4096 8192
python -m pytest -q --noconftest benchmarks/gemm/test_ep64_routes.py
torchrun --standalone --nproc-per-node=8 benchmarks/gemm/benchmark_v900_ep64.py \
  --overlay "$NVTE_CUTLASS3_INCLUDE_DIR" "$NVTE_CUTLASS3_INCLUDE_DIR" \
  --grids 140 140 --fwd-k48 1 --tokens 4096 8192 --seeds 73 9129 \
  --warmup 4 --steps 12 --rounds 2 --out paired.jsonl
```

Use complete include directories containing `nvte/v900_moe.hpp` and
matching Python modules with 14-expert support. Both overlays must implement
the same entry points and peer-barrier protocol as the Python launcher.
For a comparison with a single-launch revision such as `cab4c58d`, load
that revision's Python launcher and headers together. The example above
isolates the forward instruction choice within the current revision.
The first overlay supplies the numerical reference. The benchmark compares outputs, dX, dP and both
dWs before reversing the order of the warmed-up variants. Each JSONL block
stores the route hash, expert counts, maximum rank error and maximum rank
event times in ms for forward, backward and total. Use a fresh output file.
`--fwd-k48 1` enables forward-only K48 on the second overlay. Use two
identical overlay paths and `--grids 140 140` to isolate this option.
`--accumulate` also compares two microbatches with FP32 main gradients.
The event intervals exclude synthetic ID generation and initial weight
packing. They include route construction, activation quantization, peer
transfers, synchronization and output reduction. With two seeds, two ABBA
rounds and 12 steps per block, each variant contributes 96 timings per size.
Compute total throughput gain from the median of the measured total events
as `100 * (baseline_ms / candidate_ms - 1)`. Report the two token counts
separately. The overlay test compares TE variants. A DeepEP + DeepGEMM
comparison also needs the external training baseline and its cached weights.

#### R7.9b paired reference results

On one V900P node the external reference used DeepEP with DeepGEMM
`4bf6f71e4b136b76a48ac25a088fc0646fa36639`, per-expert NN forward
and input gradients, and grouped TN weight gradients. Use the switches
above on every rank. Keep one W1/W2 cache per layer and per side.
The external replay warms up each block, executes ABBA twice for each
seed and size, and checks for exactly eight weight packs per rank on
each side over the four fresh parameter pairs. It uses a separate event
for each end-to-end interval. Medians for the two phases need not add
up to the median of the full step.

| Tokens per rank | Phase | Reference P50 ms | TE P50 ms | Throughput gain | TE P90 ms | TE TFU |
|---|---|---:|---:|---:|---:|---:|
| 4096 | Forward | 5.7229 | 4.0821 | 40.20% | 4.1423 | 40.52% |
| 4096 | Backward | 8.9533 | 6.8778 | 30.18% | 6.9661 | 48.10% |
| 4096 | Full step | 14.6456 | 10.9701 | 33.50% | 11.1809 | 45.23% |
| 8192 | Forward | 10.6510 | 7.8709 | 35.32% | 8.0240 | 42.03% |
| 8192 | Backward | 17.1237 | 13.3531 | 28.24% | 13.6138 | 49.55% |
| 8192 | Full step | 27.7511 | 21.2382 | 30.67% | 21.5506 | 46.73% |

TFU counts unpadded useful work at 2617.344 TFLOP/s per device. The
forward FLOP count is `6 * tokens * 16 * 3584 * 3072`. Backward counts
twice that amount. The fixed R5.1 reference medians of 14.68165 and
27.79764 ms give full-step gains of 33.83% and 30.89% respectively.
An independent repeat measured 10.9822 and 21.2906 ms, gains of 33.52%
and 30.74% over the corresponding paired baselines. The 8K backward
phase remains below a 30% gain.

The largest relative error against the external reference was 0.002573
across output, dX, dP, dW1 and dW2. Against `cab4c58d`, only dX changed
in the folded and random-route comparisons, including FP32 accumulation.
The largest absolute difference was 0.00048828125. Use
`NVTE_V900_MOE_DX_K48=0` to retain K32 dX with the joint switch off.

#### K3 training smoke run

For the separate end-to-end check, use the same K3 training image, K48
peak convention and optimizer on both sides. The adapter consumes
MCore's pre-quantized weight orientations and refreshes the SW128 layout
once per layer per optimizer step. The timed training step includes
this conversion. The training baseline uses DeepGEMM `7ea224fa` and
NCCL-EP, so its gain is separate from the single-layer table.

The 12-block run used 9 KDA and 3 MLA blocks, AttnRes 16, 112 experts,
Top-16, TP1/PP1/EP8, 8192 tokens, global batch 256, GA32, Muon,
FP8 parameter gathering and no activation recomputation. With synthetic
data and forced balanced routing, run five steps per side, average
steps 2 and 3, and profile step 4. The original and optimized times were
31.48575 and 28.92900 s. K48 MFU rose from 28.33% to 30.83% (+2.50
percentage points). Step throughput rose 8.84%. Peak allocated memory
on rank 0 rose from 172.03 to 183.39 GB.

Each rank ran 1920 forwards and backwards, with 120 weight conversions
and 1860 accepted early forwards. On the traced rank the five projection,
gradient and combine kernels each ran 384 times in step 4. No step was
skipped or reported NaN. This short run does not establish convergence.

The EP32 audit remaps a token's remote destination ranks injectively,
retaining host locality, rank groups and local expert indices. EP8
represents each virtual host by a single device. Colliding local indices
are reassigned within that device, so peer reuse differs from EP64. The
V900 kernel reads every selected slot. EP8 has no inter-host traffic.
The audit cannot predict inter-host latency. Use `--route random` in the
replay for the direct 112-expert control.

#### DeepSeek V4.1 EP8 backward

For six local experts, the single warp that reduces dX can finish later
than the two dW1 compute groups. Unroll all six slot loads so that the
compiler can schedule independent loads together. Each lane still sums
the same eight elements in FP32 in slot order. K3 keeps its four-way
unroll. No extra work buffer or cross-warp reduction is needed.

Use the external paired reference above with DeepEP 2.2.0+5a4d717
(54 SMs) and the same DeepGEMM revision. Each V900P rank owns six of 48
experts. Use H=5120, I=2304, Top-6 and a clamp of 10. For each seed
(73 and 9129) plus rank, take the six largest of 48 normal scores per
token and normalize their sigmoid weights. Enable NN, early routing,
forward K48 and dX-only K48. Leave joint K48 off. For FP32 accumulation,
set `NVTE_V900_MAIN_GRAD=1` and provide contiguous FP32 main gradients on
both sides. Also compare two consecutive backward calls before timing.

| Weight gradient | Tokens per rank | Reference BWD ms | TE BWD ms | BWD gain | TE BWD TFU | Full step gain |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 4096 | 4.6208 | 3.1770 | 45.44% | 41.84% | 50.22% |
| BF16 | 8192 | 8.7500 | 6.1333 | 42.66% | 43.34% | 47.67% |
| FP32 main_grad | 4096 | 5.0177 | 3.5044 | 43.18% | 37.93% | 48.78% |
| FP32 main_grad | 8192 | 8.8476 | 6.4570 | 37.02% | 41.17% | 44.14% |

Each P50 pools four independent eight-device runs across two hosts,
96 events per run per side. Each event uses the slowest rank. Both
implementations cache both weight orientations before timing. The smallest
per-run backward gain was 36.94%. Useful backward operations per rank
are `12 * tokens * 6 * 5120 * 2304`. The maximum relative L2 error over
Y, dX, dP and both weight gradients was below 0.002042.

---

## 1. Prerequisites

- Build gate: when CMake finds `<PPU_SDK>/targets/x86_64-linux/include/hgtx3/hgToolsExt.h`
  it defines `NVTE_ENABLE_HGTX` for the 3 instrumented TUs; without the SDK
  every entry point compiles to a no-op.
- After rebuilding, deploy (the Python runtime loads the repo-root .so, not
  the build/cmake one):

```bash
cmake --build build/cmake -j16 --target transformer_engine
cp build/cmake/libtransformer_engine.so .
```

- PPU SM89 selects the backend automatically. To reproduce a particular arm,
  replay pins CUTLASS or cuBLAS for the recorded layout and checks the emitted tag.

## 2. Environment Switches (export before the process starts)

| Switch | Effect |
|---|---|
| `PPU_LIB_PERF_INSTRUMENT=1` | push/pop an HGTX range around every launch (domain `tengine`) |
| `PPU_LIB_SHOW_PARAMS=1` | print one `[TE] --format=...` full tag line to stdout per launch |
| `PPU_LIB_TFLOPS=1` | CUDA-event timing; right after the case range pops, a short `[TE-TFLOPS]` range plus a stdout line |

Notes:

- Switches are read once at first use -- they must be set **before the
  process starts**; changing them mid-run has no effect.
- `SHOW_PARAMS` alone works too (pure stdout, no HGTX events emitted).
- `TFLOPS=1` calls `cudaEventSynchronize` on the pop side, so it is a
  **profiling-only** switch; never use it for throughput measurement. Do NOT
  enable it during acu capture (kernel replay would double-count the replayed
  passes into the event elapsed).

## 3. The Two Tag Carriers and Their Semantics

### 3.1 Full stdout line (`SHOW_PARAMS=1`, most complete)

```
[TE] --format=GroupedGemmRtc,data_type:bf16,groups:8,layout:NT,m:[256,512,1024,2048,512,1024,256,4096],n:1536,k:2096,tile:256x256x64s3,accumulate:0,gpu:0
```

| Field | Meaning |
|---|---|
| op | `GroupedGemmRtc` (NVRTC CUTLASS) / `GroupedGemmPpu` (statically compiled) / `GroupedGemmCublas` (per-group fallback) |
| data_type | A/B data type (accumulator type shows up in the hggc kernel name, e.g. `acc_fp32`) |
| groups | number of groups G |
| layout | **RTC arm**: fwd=`NT`, dgrad=`NN`, wgrad=`TN`; **cuBLAS arm**: the caller's transa/transb |
| m | uniform across groups -> scalar (`m:2048` means every group); uneven -> `m:[...]`, one value per group, **i.e. DeepGemm's distribution field** |
| n / k | group-shared output / contraction dims |
| tile | the RTC tile `{M}x{N}x{K}s{stages}` actually picked (reproducible via `NVTE_GG_FORCE_TILE=M,N,K,stages`) |
| accumulate | whether C accumulates (beta != 0) |
| gpu | device id |

TFLOPS line (with `TFLOPS=1`):

```
[TE-TFLOPS] op=GroupedGemmRtc flops=2.110e+11 time_us=736.3 tflops=286.55 peak=415.30 util=69.0%
```

Peak table: SM80(810E)=139.2, SM89(890M)=415.3 TFLOPS (selected automatically
from the compute capability); other devices report `peak=n/a`.

### 3.2 HGTX range text (goes into traces / asysrep / acu)

```
TE_GroupedGemmRtc_bf16_g16_NT_m2048_n1536_k2096_gpu0
```

Character set is restricted to `[A-Za-z0-9_]` so acu filters need no escaping.
**Limitation: when the per-group m values differ, the range name collapses to
the first group** (`m256` above is only m_splits[0]); the full distribution
exists only in the stdout line. When replaying uneven-m cases from production,
always run with `SHOW_PARAMS=1` and `tee` the stdout to a file.

## 4. Collection and Extraction

### 4.1 asys timeline (tags + kernels, full picture)

```bash
NVTE_USE_CUTLASS_GROUPED_GEMM=1 PPU_LIB_PERF_INSTRUMENT=1 PPU_LIB_TFLOPS=1 \
  PPU_LIB_SHOW_PARAMS=1 \
  /usr/local/PPU_SDK/asight/bin/asys profile -t hgtx,hggc -o out python3 app.py
/usr/local/PPU_SDK/asight/bin/asys export -f true out.asysrep   # -> out.sqlite
```

Three common extractions (read the `.asysrep` directly; `-o <file>` writes
csv/txt/xlsx):

```bash
# (1) every range summarized (including each [TE-TFLOPS] annotation; the
#     text column may be truncated)
asys stats -r hgtx_sum out.asysrep

# (2) kernels grouped by tag (tag <-> kernel <-> timing; the core report;
#     regex keeps only the given tag)
asys stats -r "hgtx_kern_sum:range-include=TE_GroupedGemmRtc" out.asysrep

# (3) the tag's projection on the GPU timeline (GPU active time vs the host
#     range duration)
asys stats -r "hgtx_ppu_proj_sum:rows=8" out.asysrep
```

For full message texts or custom statistics, query the sqlite export:

```sql
SELECT start, end, text FROM HGTX_EVENTS;                     -- ranges + TFLOPS, full text
SELECT s.value, k.start, k.end                                -- kernel real name + duration(ns)
  FROM HGPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName;
```

Full rule list: `asys stats --help-reports none <file>`. asys has **no kernel
filter**; `--filter-hgtx 'tag@tengine[/idx]'` narrows any report to the time
window of one range instance.

### 4.2 acu (per-kernel metrics, tag/kernel filterable)

```bash
# filter by kernel name + full metric set (-s skips the first N matching
# launches, -c collects that many)
NVTE_USE_CUTLASS_GROUPED_GEMM=1 \
  acu --profile=on -k regex:nvte_grouped_gemm3 --set full -s 3 -c 1 -o rep python3 app.py
acu --import rep.acurep --page raw --csv-file rep_raw.csv
# TFU headline = cu__we_pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed
```

## 5. End-to-End Cases: deep-M Collect -> Extract -> Replay

### Case 1: collect + TFLOPS annotation + extract (g16, MPE=2048, K=2096, N=1536, bf16 fwd)

Harness (`GroupedLinear(g, k, n)` + `m_splits`; copy as-is):

```python
import torch, transformer_engine.pytorch as te
g, k, n, mpe = 16, 2096, 1536, 2048
net = te.GroupedLinear(g, k, n, bias=False, params_dtype=torch.bfloat16).cuda()
x = torch.randn(mpe * g, k, dtype=torch.bfloat16, device="cuda")
splits = torch.tensor([mpe] * g, dtype=torch.int32, device="cuda")
for _ in range(5):
    y = net(x, splits); torch.cuda.synchronize()
```

Measured output (two lines per launch):

```
[TE] --format=GroupedGemmRtc,data_type:bf16,groups:16,layout:NT,m:2048,n:1536,k:2096,tile:256x256x64s3,accumulate:0,gpu:0
[TE-TFLOPS] op=GroupedGemmRtc flops=2.110e+11 time_us=736.3 tflops=286.55 peak=415.30 util=69.0%
```

Measured extraction (`hgtx_kern_sum`):

```
HGTX Range: tengine:TE_GroupedGemmRtc_bf16_g16_NT_m2048_n1536_k2096_gpu0
Kernel:     nvte_grouped_gemm3_bf16_bf16_bf16_acc_fp32_LA_RM_LB_CM_LC_RM_sm89_tb256x256x64_s3_Cbf16
5 instances  avg 730.2us  med 730.1us  StdDev 0.7us
```

acu `--set full` cross-check: TFU=**70.0%**, occupancy 25% (Reg 248/thread,
waves=1), DRAM 13.8% -- consistent with the TFLOPS annotation (69.0%, event
timing). The kernel name is self-describing: `LA_RM_LB_CM_LC_RM` = fwd operand
layout (dgrad=`LA_RM_LB_RM_LC_RM`, wgrad=`LA_CM_LB_RM_LC_RM`),
`tb256x256x64_s3` = tile/stages, `Cbf16` = output type.

### Case 2: generating an uneven-m tag

```bash
NVTE_USE_CUTLASS_GROUPED_GEMM=1 PPU_LIB_SHOW_PARAMS=1 \
  python3 benchmarks/gemm/uneven_m_demo.py
# [TE] --format=GroupedGemmRtc,data_type:bf16,groups:8,layout:NT,m:[256,512,1024,2048,512,1024,256,4096],n:1536,k:2096,tile:256x256x64s3,accumulate:0,gpu:0
```

### Case 3: one-line tag -> replay

```bash
python3 benchmarks/gemm/replay_tag.py --tag "[TE] --format=GroupedGemmRtc,data_type:bf16,groups:8,layout:NT,m:[256,512,1024,2048,512,1024,256,4096],n:1536,k:2096,tile:256x256x64s3,accumulate:0,gpu:0"
```

Tool behavior:

- parses the tag (scalar `m` is expanded to all G groups; `m:[...]` is used
  as `m_splits` verbatim) and assembles the `GroupedLinear(g, k, n)` harness;
- sets `NVTE_USE_CUTLASS_GROUPED_GEMM=1` automatically when
  `op=GroupedGemmRtc`;
- converts the tag's tile into `NVTE_GG_FORCE_TILE=M,N,K,stages` to pin it
  (`--no-force-tile` disables; adaptive selection is deterministic for the
  same shape, so an unpinned replay picks the same tile anyway);
- **echoes the live tag at the end** -- diff it field-by-field against the
  input; a mismatch means the shape is wrong (e.g. a missing RTC switch shows
  up as `GroupedGemmCublas,layout:TN`, immediately visible).

Measured: both the uneven-m and the uniform-m (`m:2048` scalar) tags echo
back **character-identical**.

Layout vs replay form:

| tag layout | business form | replay | echoed lines per iteration |
|---|---|---|---|
| `NT` | fwd | forward | 1 |
| `NN` | dgrad | `backward()` | 2: dgrad(NN) + wgrad(TN) |
| `TN` | wgrad | same (compare the 2nd line) | 2 |

### Case 4: production capture -> batch replay loop

```bash
# 1) capture: tags to a file (joinable with the asysrep by tag)
PPU_LIB_SHOW_PARAMS=1 NVTE_USE_CUTLASS_GROUPED_GEMM=1 \
  python3 train.py 2>&1 | tee run_tags.txt
grep --line-buffered '^\[TE\]' run_tags.txt > tags.txt

# 2) batch replay (one process per line so FORCE_TILE-style state cannot leak)
while IFS= read -r line; do
  python3 benchmarks/gemm/replay_tag.py --tag "$line" --warmup 2 --iters 3
done < tags.txt

# 3) verify: the replay process's echoed tag must match the input; wrap the
#    replay in acu (same -k regex) and compare Kernel Name character-identical
#    plus Grid/Block -- that proves launch equivalence.
```

## 6. Known Limitations

- **The asight timeline does not render instantaneous markers**: the TFLOPS
  annotation is therefore implemented as a short PushPop range immediately
  after the case range (visible in the GUI, addressable by
  `acu --hgtx-include`).
- **Uneven m exists only on stdout**: the trace file alone is not enough to
  replay an uneven-m case (see section 3.2).
- `column=` args with bracketed names (e.g. `Avg (ns)`) fail to parse in
  `hgtx_*` reports; slice columns via sqlite instead.
- Replay does not support `fp8` data_type or `accumulate=1` (GroupedLinear
  does not expose them; the tool warns).
- `TFLOPS=1` and acu capture are mutually exclusive (section 2).

## 7. Local Reference Artifacts (not committed)

`profile/hgtx_tflops_asys/`: `mpe2048_asys.asysrep` / `mpe2048_acu.acurep`
(the report pair of case 1 in section 5), `uneven_m_asys.asysrep` (the trace
of case 2), `cmds.txt` (every command), `smoke_grouped_linear.py` /
`grouped_gemm_mpe2048_k2096_n1536.py` (harnesses).

## 8. BF16 MegaMoE and DeepEP forward replay

The two-rank benchmark maps the eight-expert NT tag with `m=[4490,4490,4490,4490,4490,4490,4489,4489]`, `n=1024`, and `k=2048` to the first SwiGLU projection. Each SM89 PPU owns eight experts and supplies 17,959 tokens with top-k two, H=2,048 and I=512. Half the routes cross the peer link.

After workspace setup, the public BF16 forward issues three kernels per rank:

1. **Pre-dispatch** builds per-expert lists of source slots and routing weights, records inverse slot indices and stages the inputs needed by the peer.
2. **L1** uses persistent copy CTAs to fetch 256-row tiles from both sources. Each tile signals readiness independently. Compute CTAs project gate and up together, apply weighted SwiGLU and write BF16 activations. Copy CTAs join the compute queue after their last tile.
3. **L2** projects FC2 directly into the expert owner's symmetric buffer. For this shape, once 1,024 output columns are ready on both owners, 15 CTAs fetch and sum their two routes in FP32 while the other 24 project the remaining columns.

After queuing both layers, the host checks the collective pre-dispatch status to surface invalid IDs. The route lists, readiness signals and FC2 results stay on device. First use and workspace growth run a collective allocation and a second pre-dispatch. Other shapes, precisions and topologies can use the existing bulk, generic peer or all-to-all implementations. The backward pass recomputes activations.

```bash
PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 \
    benchmarks/gemm/benchmark_mega_moe_deepep.py --expect-three-kernels --deep-ep-sms 39 \
    --route-variants 3 --warmup 8 --rounds 10 --iters 12 --output /tmp/mega-moe-deepep.json
```

The benchmark verifies the three physical GPU launches and compares BF16 outputs with DeepEP and an independent reference. It alternates method order and route maps, recording event and synchronized wall times for the slower rank. DeepEP V2 uses all 39 CUs for the sequential baseline. Its SM89 JIT needs PCCL's CUDA-compatible device headers in `$EP_PCCL_ROOT_DIR/include_cuda`. Use `--automatic-rtc` to exercise the installation's dispatch settings or `--deepep-implementation legacy` with Megatron-LM on `PYTHONPATH` to measure the legacy dispatcher.

On two pairs of 39-CU SM89 PPUs (PyTorch 2.10.0 and DeepEP 2.2.0), three seeds gave 1.521–1.531 ms for the three-kernel path and 1.831–1.834 ms for DeepEP. This reduced median forward latency by 16.4–17.0%. BF16 outputs matched elementwise for all nine routing tables on both ranks.

## 9. MegaMoE backward on captured grouped GEMM shapes

`benchmark_mega_moe_backward_tags.py` runs the owner-local MegaMoE gradient stages with the full per-expert row distribution from each tag. For RTC, NN records dgrad and TN records wgrad. The script also replays accumulating cuBLAS NT wgrad and derives the two adjoints of each RTC NT forward capture. The CSV keeps the source line, original backend and layout, expert splits, operation, and whether the case was captured directly or derived.

```bash
tag=gg_tags_20261118-174428.txt
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PWD" python benchmarks/gemm/benchmark_mega_moe_backward_tags.py \
    "$tag" --backend megamoe --output /tmp/mega-grads.csv
```

Use `--backend tag` to replay the original backend and recorded tile of each directly captured backward GEMM. Use `--backend legacy` to compile the original MegaMoE dgrad and wgrad kernels from `--legacy-revision` and reproduce their launch geometry. Each stage uses identical seeded BF16 operands across backends. The comparison tests every expert against sampled full-length FP32 dot products and measures repeated CUDA-event intervals after warmup. MegaMoE traces also check the optimized gradient kernel identity.

The 179-line capture contains 66 direct dgrads, 24 direct wgrads and 89 forward tags. Including both adjoints of each forward tag gives 268 cases. The capture records only operand precision for its 14 accumulating wgrads. Replaying those with both BF16 and FP32 destinations gives 282 measurements. For accumulating wgrad, the legacy comparison adds the old BF16 result into the destination, and the original cuBLAS comparison uses beta=1 directly. Use `--line N` for a single tag or `--shards N --shard I` to distribute the cases over independent processes.

To time the public two-rank backward, select which projection each forward tag represents. The benchmark generates a seeded top-2 route map that reproduces the exact row counts at each expert owner. It verifies the full input, probability and parameter gradients against independent per-expert FP32 math with the operator's BF16 rounding. The CUDA event interval covers dispatch, FC1 recomputation, SwiGLU backward, both dgrads, both wgrads and returning source gradients. The JSON also records kernel names, start times, durations and stream IDs for each rank.

```bash
PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 \
    benchmarks/gemm/benchmark_mega_moe_backward.py --tag-file gg_tags_20261118-174428.txt \
    --cases 26:fc1 29:fc1 151:fc2 1:fc1 --output /tmp/megamoe-ep2-backward.json
```

On the 39-CU SM89 PPU, the median single-stage dgrad time over 155 cases went from 32.393 ms to 0.542 ms compared with MegaMoE at `91a4ee48`. Across 127 wgrad cases it went from 28.064 ms to 0.510 ms. Against each captured backend, 65/66 dgrads beat the recorded RTC tile (median 1.34×), and 5/10 wgrads beat RTC (median 1.00×). All 14 accumulating wgrads beat cuBLAS with both BF16 and FP32 destinations (median 1.51× and 1.52×). The largest regression against the captured backend was line 12 dgrad, 0.334 ms versus 0.278 ms. ACU measured 70.56% / 72.17% TFU for FC1 dgrad / wgrad and 72.42% / 61.89% for FC2 on line 26.

The full two-rank backward medians for lines 26, 29, 151 and 1 were 3.231, 2.640, 7.568 and 1.621 ms respectively, down from 116.762, 78.796, 309.846 and 50.981 ms. With identical owner kernels, the complete P2P backward including overlap was 1.90–2.28× faster than the collective variant. With the same two-CU reservation for P2P, overlapping the return with wgrad reduced total backward time by 0.8–6.2% compared with a serialized return. Kineto measured 215–818 µs of return/wgrad overlap across the eight rank/case pairs.

## 10. BF16 EP8 / top-k eight forward replay

`benchmark_mega_moe_ep8.py` compares full dispatch, expert computation and combine on eight peer-accessible SM89 PPUs. The default case has 64 experts (eight per rank), 2,048 received rows per expert, H=3,584 and I=3,072. FC1 is 3,584 -> 6,144, weighted SwiGLU reduces to 3,072, and FC2 is 3,072 -> 3,584. Each rank supplies 2,048 tokens and each token selects eight distinct experts. Random route maps preserve exactly 256 rows from every source to every expert, giving 87.5% remote routes.

The EP8 fused path extends the three-kernel protocol in section 8 to eight source ranks and up to eight routes per token. L1 packs each input tile once, uses 256x256x64 GEMMs with three pipeline stages, and applies weighted SwiGLU in its epilogue. L2 overlaps the second projection partition with first-partition return and reduction. Expert tails are zero-padded to 256 rows. The final reduction preserves route order, accumulates in FP32, and stores BF16 once.

On eight 39-CU ZW-M890P PPUs with ICN64 connectivity, PyTorch 2.11 and PCCL 2.2.0, the measured complete-forward latencies were:

| Seed | DeepEP V2 + RTC grouped GEMM | Fused MegaMoE, tuned |
|---|---:|---:|
| 73 | 4.228080 ms | 4.680850 ms |
| 991 | 4.229800 ms | 4.681490 ms |
| 5741 | 4.229700 ms | 4.685250 ms |
| Pooled median | 4.229145 ms | 4.683245 ms |

Each seed restarts all eight ranks and uses three route maps, eight warmups and ten alternating AB/BA rounds of twelve forwards per implementation. The table pools 360 samples per implementation, taking the slowest rank for every sample. Timing excludes initialization, RTC compilation, workspace growth and reference calculations. Profiler collection is disabled for these measurements. Pooled p10/p90 were 4.219/4.252 ms for DeepEP and 4.668/4.711 ms for MegaMoE.

The previous generic EP8 peer path took 147.909 ms on the same case, so the tuned fused path is 31.58x faster. It remains 10.74% slower than DeepEP. The earlier DeepEP baseline was 4.229195 ms, consistent with the new measurement. The generic path uses 16x64x32 tiles with repeated weight requests and synchronous K-loop loads; FC1 requests each source input again for each of 48 output tiles. Those source-level request counts do not measure actual ICN or HBM traffic because caches can serve repeated requests.

The selected partition uses eight copy CTAs, four combine CTAs and batches four route loads before accumulating in the original order. Defaults remain eight copy CTAs, fifteen combine CTAs and one route per batch. A short sweep gave 4.970 ms with defaults and 4.690 ms with the selected settings; sixteen copy CTAs, only two combine CTAs, or serial combine did not improve this case. These are case-specific tuning results, not universal settings.

With a built Transformer Engine and a compatible DeepEP V2 installation, run from the repository root:

```bash
for seed in 73 991 5741; do
  PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=1 \
    NVTE_MOE_EP8_FUSED=1 NVTE_MOE_FUSED_COPY_SMS=8 \
    NVTE_MOE_FUSED_COMBINE_SMS=4 NVTE_MOE_FUSED_ROUTE_BATCH=4 \
    python -m torch.distributed.run --standalone --nproc-per-node=8 \
    benchmarks/gemm/benchmark_mega_moe_ep8.py --seed "$seed" \
    --route-variants 3 --warmup 8 --rounds 10 --iters 12 \
    --output "/tmp/mega-moe-ep8-${seed}.json"
done
```

The benchmark enables the RTC grouped GEMM backend and uses 39 CUs for DeepEP by default. DeepEP's SM89 JIT also needs the PCCL CUDA-compatible headers described in section 8. Add `--profile` to collect kernel identities outside the timed loop. Set `NVTE_MOE_EP8_FUSED=0` to replay the generic EP8 peer path.

All 72 rank/map/seed checks passed the independent FP32 reference with BF16 storage rounding. Maximum relative L2 was 0.001403459 for MegaMoE versus reference, 0.002536992 for DeepEP versus reference, and 0.002278959 between implementations; maximum absolute error was 0.015625. The outputs need not match elementwise: this DeepEP configuration pre-reduces routes belonging to the same owner into BF16 before return, whereas MegaMoE returns each route and performs one ordered FP32 top-k sum.

Seven EP8 checks also passed under both default and tuned settings: unbalanced source/expert counts, empty sources, skipped/duplicate/zero-weight routes, owners with no expert rows, capacity growth and cross-stream reuse. Their maximum relative L2 was 0.000388306 and maximum absolute error was 0.0078125. The existing EP2 fused-forward and bulk-transport tests both passed, including backward, fallback, and workspace transitions.

The fused public path admits EP2/EP8, BF16, top-k one through eight, H and I divisible by 256, at most sixteen local experts, and aligned contiguous expert weights. At least one rank must supply 2,048 tokens; other sources may be empty. All peers must pass the IPC, cooperative-launch and device capability checks. Other inputs retain their existing fallback behavior. The selected case reserves about 1.6724 GiB of workspace per rank for the worst route imbalance; that reservation is larger than the balanced case's actual owner row count.

## 11. EP8 training with saved SwiGLU activations

The balanced BF16 case in section 10 has 2,048 source tokens per rank and 2,048 rows per expert. The training replay uses 64 experts, top-k eight, FC1 [6144,3584] and FC2 [3584,3072]. It checks the output, input gradient, routing-weight gradient and both lists of expert weight gradients before timing. The DeepEP training baseline uses non-expanded dispatch, local grouping and the cached handle for backward dispatch and gradient return. Both saved-activation implementations use the same activation derivative. For each expert projection the DeepEP baseline uses TE RTC GroupGEMM with the GroupedLinear layouts TN for forward, NN for dgrad and NT for wgrad.

The following historical comparison used MegaMoE gradient GEMMs in the DeepEP backward pass. On eight ICN64-connected SM89 PPUs, three warmups and eight timed iterations gave these median latencies in ms. Each sample takes the maximum across ranks for its interval. The total measures forward plus backward in one iteration.

| Training path | Forward | Backward | Total |
| --- | ---: | ---: | ---: |
| MegaMoE, saved activations | 8.615 | 11.905 | 20.522 |
| MegaMoE, FC1 recompute | 4.834 | 14.183 | 19.005 |
| DeepEP, RTC forward and MegaMoE dgrad/wgrad | 5.036 | 8.241 | 13.267 |

Saving the activations reduced backward by 2.278 ms. Forward took 3.781 ms longer, increasing the total by 1.518 ms. The saved path retained 592 MiB per owner for packed input, gate/up, weighted BF16 activation and unweighted FP32 activation, excluding route metadata, workspace and temporaries. The backward profile contained one pull dgrad, one activation derivative, one scatter dgrad and two local weight-gradient GEMMs.

With the dependencies from section 8, run from the repository root.

```bash
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=1 \
  NVTE_MOE_FUSED_COPY_SMS=8 NVTE_MOE_FUSED_COMBINE_SMS=4 NVTE_MOE_FUSED_ROUTE_BATCH=4 \
  python -m torch.distributed.run --standalone --nproc-per-node=8 \
  benchmarks/gemm/benchmark_mega_moe_ep8_training.py --include-recompute --profile
```

## Capturing and replaying a distributed MegaMoE call

Enable `NVTE_MOE_CAPTURE_TAG=routes` for eager capture. Each source rank emits
one self-contained line per call, both to stdout and as its forward NVTX range.
The readable prefix includes EP rank, group size, local token count, top-k,
local expert count, dtype and FC1/FC2 input/output widths. For example,
`[TE] --format=MegaMoE,v:2,call:demo/0/0/0.1/3,rank:1,ep:2,dtype:torch.bfloat16,t:2048,topk:2,groups:8,fc1:3584x6144,fc2:3072x3584,...`
illustrates the prefix; replay needs the complete lines.

The readable `m_src` vector counts valid slots from this source to each global expert.
Summing these vectors gives the logical M of each expert GEMM before tile
padding; replay includes this sum as `rows_per_global_expert`.

The payload encodes every global expert ID in source-token and top-k slot order,
including duplicate experts, -1 slots and empty source ranks. IDs use 1, 2 or 4
bytes depending on expert count, then zlib and URL-safe base64. In `routes`
mode, a bit mask preserves zero routing weights; replay sets each other weight
to 1/top-k. Choose `NVTE_MOE_CAPTURE_TAG=exact` to include lossless FP32
routing weights. Both modes preserve tensor shapes, strides, alignment and
gradient requirements, and regenerate hidden states, parameters and upstream
gradients from the replay seed.

Use one run label across workers, unique for each capture session. The call key
combines this label (default: torchrun rendezvous ID), restart count, process
group name, ordered global ranks and a group-local invocation counter. Enable
capture at the same call boundary on participating ranks and retain their call
order. Capture copies local routing data to CPU and adds no distributed
collectives. For timing runs, unset the capture variable. Compiled and fake
tensor execution bypass collection.

Full per-token strings can exceed a profiler UI's display limit or a shared
pipe's atomic write size. Use separate worker stdout logs, e.g.:

```bash
export NVTE_MOE_CAPTURE_TAG=routes NVTE_MOE_CAPTURE_RUN=demo
torchrun --standalone --nproc-per-node=8 --log-dir ./run-logs --redirects 3 train.py
find ./run-logs -name stdout.log -exec grep -hF '[TE] --format=MegaMoE,' {} + > run.tags
cut -d, -f3 run.tags | sort -u
unset NVTE_MOE_CAPTURE_TAG
# Substitute a call value listed above. Omit --call for a single invocation.
torchrun --standalone --nproc-per-node=8 benchmarks/gemm/replay_mega_moe.py \
  run.tags --call 'demo/0/0/0.1.2.3.4.5.6.7/0' --output step.json
```

Collect the stdout files from every host for a multi-node group. Replay maps
the EP ranks onto the new workers, checks completeness, and compares outputs
and requested gradients against TE's all-to-all transport. Timing JSON reports
rank-max forward, backward and total CUDA-event samples and medians. The
reader also accepts previously captured v1 manifests and their original shards.

For the Qwen EP16 training capture, start one torchrun agent on each of two
eight-PPU hosts in the same ICN fabric. Use the same PyTorch build on both
hosts. Set `NODE_RANK` to 0 and 1 respectively and `MASTER_ADDR` to the
first host's reachable address. The opt-in uses cross-host CUDA symmetric
memory for expert inputs and output slots.

```bash
export NVTE_MOE_EP16_FUSED=1
torchrun --nnodes=2 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  benchmarks/gemm/replay_mega_moe.py \
  qa/L0_pytorch_mega_moe_rtc/tags/qwen35-ep16-r5-call0.tags \
  --profile-ep16-path --output qwen-ep16.json
# Run on rank zero's host after torchrun exits.
python qa/L0_pytorch_mega_moe_rtc/verify_ep16.py qwen-ep16.json
```

The two-node Qwen CI job measures merge-base MegaMoE, PR MegaMoE and DeepEP with TE RTC
GroupGEMM on the same 16 PPUs and route capture. The second sweep reverses their order.
The baseline uses the path selected by its own wheel. The report records how many
baseline ranks executed all-to-all in each direction.
Each backend runs five warmups and twenty timed replays per sweep. The PR report
includes single-layer forward, backward and total latency, plus a chart for the
six kernel stages using the same profiling convention as the single-node gate.
The `qwen-ep16-rank-paths` artifact contains the timing samples, rank-path
verification and plotted data.

The single-node 890P gate replays Megatron EP8, DeepSeek-V4.1 calls 0 and 1,
and Qwen35B-A3B call 3. It runs each BF16 distributed tag through merge-base MegaMoE, PR MegaMoE, and DeepEP intranode dispatch/combine with
the PR wheel's RTC grouped GEMMs. The second sweep reverses the three-way order.
The four middle arms of each single-node case share one PR-wheel process group.
Each arm restores the capture and seed, checks the reference, and performs its own warmup and timing.
Use `--backend deepep` on the same replay command to measure DeepEP separately.
For a source with zero tokens, its DeepEP adapter pads one all-dropped row and
trims the result. This padding is timed and sends no expert rows.
The Actions job summary and the artifact's `comparison.md` list forward,
backward and total latency in milliseconds. Each `stages-<case>.png` plots all three implementations across six kernel stages.
The report records the merge-base SHA and shows both baseline / PR and DeepEP / PR latency ratios.
Each profiling step repeats the same captured invocation four times. Stage values sum
rank-local kernel durations, take the maximum across ranks, then average three steps.
The raw reports include matched device kernel names for each stage. DeepEP / PR above 1 means PR
MegaMoE is faster. The 5% regression check compares MegaMoE head with base. The checked-in Megatron example has 64 experts, H=3584,
I=3072 and eight source tags. To add a model case, place its `.tags` under
`qa/L0_pytorch_mega_moe_rtc/tags/` or `MEGA_MOE_CI_CAPTURES` (default
`/mnt/wl_nas/te-ci/mega-moe/captures`) and add a line with EP size, filename,
call key and a unique model/call label to `qa/L0_pytorch_mega_moe_rtc/cases.txt`. Numerical failures
block the job. Manual and perf/refactor runs also enforce a 5% total latency
regression threshold.
