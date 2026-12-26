# MLA Optimization Patterns

Choose a rewrite by the computation it preserves.

- **Attention** · [attention layout](#llima-nchw-attention), [head packing](#attention-head-pack-merge),
  [RMSNorm](#rmsnorm-fusion-preservation), [cross-attention keys and values](#cross-attention-kv-hoisting).
- **Projections** · [parallel branches](#parallel-projection-fusion), [flattened features](#flattened-feature-projection),
  [constant affine layers](#constant-affine-fold).
- **Layout** · [4D tensors](#rank4-nchw-canonicalization), [redundant transforms](#layout-noop-elimination),
  [singleton reductions](#singleton-reduction-specialization), [DepthToSpace](#reshape-shuffle-to-depthtospace),
  [shift stacks](#sequential-shift-stack).
- **Other patterns** · [static controls](#static-control-fold-and-prune), [binary masks](#binary-mask-simplification),
  [softmax readout](#centred-softmax-readout), [finite domains](#finite-domain-subgraph-externalization),
  [static lookups](#large-static-lookup-offload).

## `llima-nchw-attention`

- **Match:** Attention with Q `[B,D,H,Q]`, K/V `[B,D,H,L]`, scores
  `[B,L,H,Q]`, an additive broadcast-compatible mask, and optional GQA. Require
  `H` to be divisible by the KV-head count and preserve scaling, RoPE, cache,
  soft-capping, head order, and mask semantics.
- **Rewrite:** Use:

  ```text
  Einsum("nchw,nchq->nqhw")
  Add(mask)
  Softmax(axis=1)
  Einsum("nchw,nqhc->nqhw")
  Split(axis=2) -> Concat(axis=1) -> [B,H*D,1,Q]
  ```

  Expand GQA heads with `Split`/repeated `Concat` when it
  produces the same ordering.
- **Guards:** Do not rewrite attention with different normalization, head
  mapping, mask domain, cache semantics, or output ordering. Preserve chunked
  reductions required for long contexts.

## `attention-head-pack-merge`

- **Match:** A static, proven mapping between packed channels `[B,H*D,1,L]` and
  explicit heads `[B,D,H,L]`, with uniform head sizes and no intermediate
  fan-out.
- **Rewrite:** Replace head-packing or merging `Reshape/Transpose` operations
  with channel-axis `Split/Concat`, preserving exact head order.
- **Guards:** Do not infer head order from shapes alone or rewrite dynamic,
  interleaved, grouped, or permuted heads.

## `rank4-nchw-canonicalization`

- **Match:** A connected rank-1/2/3 activation region whose logical dimensions
  and every operator, axis, broadcast constant, weight, pad, and boundary can be
  mapped statically to `[N,C,H,W]`.
- **Rewrite:** Convert the whole region to NCHW. Remap permutations, weights,
  constants, pads, slices, splits, concatenations, Softmax, and reductions. A
  common sequence mapping is `[B,L,C] -> [B,C,1,L]`; add boundary adapters when
  the public contract remains unchanged.
- **Guards:** Never treat this as an isolated "add dimensions" rewrite. Stop at
  dynamic ranks, ambiguous axes, unsupported mappings, or unauthorized public
  layout changes.

## `parallel-projection-fusion`

- **Match:** At least two constant-weight `MatMul/Gemm + optional bias` or 1x1
  convolutions sharing one input, dtype, spatial interpretation, convolution
  attributes, and quantization boundary. Output channel counts must be static.
- **Rewrite:** Concatenate weights and biases in branch order on the output
  channel axis, run one 1x1 Conv, then split by the original channel counts. Use
  zero bias for a missing branch only when dtype-exact.
- **Guards:** Apply before quantization unless QDQ contracts are compatible. Do
  not fuse different groups, strides, pads, dilations, precision requirements,
  or branch-specific activations.

## `flattened-feature-projection`

- **Match:** A speech encoder flattens the channels and frequency bins of each
  frame and applies the same linear projection to every frame.
- **Rewrite:** For input `[batch, C, time, F]` and flattened index `c * F + f`,
  reshape the linear weights from `[out, C * F]` to `[out, C, 1, F]`. Apply a
  convolution with the original bias, unit stride and no padding. Its kernel
  spans the frequency axis. Remove the singleton frequency axis and transpose
  the result to `[batch, time, out]`.
- **Guards:** Check the flatten order with distinct values in each channel and
  bin. If the index is `f * C + c`, reshape the weights to `[out, F, C]` and
  transpose the last two axes before adding the singleton axis. Keep the
  original operation if it mixes time steps. Compare the valid rows of
  full and padded clips with the original model. Across all rewrites,
  Cohere Transcribe 2.0 Nano's conversion measured a maximum absolute
  difference of 0.00262 in the encoder's output keys and values.

## `constant-affine-fold`

- **Match:** A constant-weight `MatMul/Gemm + optional bias` or 1x1 Conv whose only
  consumer is a constant scalar `Mul` or a second constant-weight linear layer. The
  same fold applies to a constant low-rank branch `scale * B(A x)` added to such a
  layer's output, as a low-rank adapter for an alternate output mode adds, and to a
  constant vector `v` added to the input of a linear layer or an LSTM.
- **Rewrite:** Fold the scalar into the weights and bias, as for a residual branch scaled
  by 0.5. For two linear layers, use one layer with weight `W2 @ W1` and bias
  `W2 @ b1 + b2`. For a low-rank branch, use weight `W + scale * B @ A`, reshaped to the
  weight's shape for a 1x1 Conv. For an input vector, add `W @ v` to the bias, which is
  `bias_ih` for an LSTM. Compute each fold in float64 and cast back. A fold made in the
  checkpoint before export leaves the graph with the base model's operators. Fluid
  Speech Pro's clean mode folds its adapter this way.
- **Guards:** Fold only a pure linear chain, with no activation, normalization, or
  quantization boundary between the layers. Fold an input vector only when it is added
  to the input at every step. Check the folded graph against the original
  before compiling.

## `rmsnorm-fusion-preservation`

- **Match:** Channel-axis RMSNorm with static 4D input, reduction axis 1,
  `keepdims=1`, positive constant epsilon, weight `[1,C,1,1]`, no mean
  subtraction or beta, and single-purpose intermediates.
- **Rewrite:** Preserve AFE's recognized form:

  ```text
  Mul(x,x) -> ReduceMean(axis=1, keepdims=1) -> Add(epsilon)
           -> Sqrt -> Div(x, root) -> Mul(weight)
  ```

  Use `quantize_compile.py --no-simplify` when simplification changes it before
  AFE import. [Composite patterns](composite_patterns.md#rmsnorm-onnx-opset-22-and-earlier)
  lists the fusion requirements and how to verify the fused `RMSNormOp`.
- **Guards:** Do not classify LayerNorm, mean-centered normalization, different
  reduction axes, or nonconstant epsilon as RMSNorm.

## `static-control-fold-and-prune`

- **Match:** `Shape`, `Gather`, `Unsqueeze`, `Squeeze`, arithmetic, or
  concatenation control nodes depending only on initializers and dimensions
  proven static for the exported contract.
- **Rewrite:** Evaluate them with the model's ONNX opset semantics, replace their
  results with correctly typed initializers or attributes, and remove dead nodes
  and unused initializers.
- **Guards:** Preserve runtime inputs, symbolic dimensions, and values that can
  vary across supported input shapes.

## `layout-noop-elimination`

- **Match:** `Identity`; a reshape with identical inferred input/output shape;
  singleton-only `Reshape -> Transpose`; an inverse permutation pair; or a
  dominated equivalent layout conversion. Prove element order and inspect every
  fan-out.
- **Rewrite:** Bypass redundant nodes and reconnect consumers while preserving
  required graph-output names.
- **Guards:** Equal element count is insufficient. Preserve changes to ordering,
  broadcast rank, symbolic behavior, quantization boundaries, or layouts seen by
  another consumer.

## `singleton-reduction-specialization`

- **Match:** A reduction with known normalized axes where at least one reduced
  dimension is statically one and removing it is an identity for that operator
  and dtype.
- **Rewrite:** Remove singleton axes from the reduction. If none remain, use an
  identity or reshape that preserves the original `keepdims` output shape.
- **Guards:** Do not specialize symbolic dimensions or change dtype, NaN, Inf,
  or empty-tensor behavior.

## `binary-mask-simplification`

- **Match:** One of:

  1. `Where(Equal(mask, 0), 0, data)` with a numeric `{0,1}` mask.
  2. `Where(..., -inf, score)` immediately before Softmax, with at least one
     unmasked element in every row and no other consumer of the masked logits.

- **Rewrite:** For variant 1, use `data * mask`. For variant 2, use an equivalent
  arithmetic/additive mask with a finite value the activation format can hold.
  Float32's finite minimum rounds to minus infinity in BF16, so use a moderate
  value such as -10000 there.
- **Guards:** Preserve comparison polarity and broadcasting. Reject nonbinary,
  inverted, probabilistic, NaN-bearing, or transformed masks; all-masked
  Softmax rows; and paths that mix positions.
  For variant 1, keep `Where` unless every masked-out `data` element is proven finite:
  `Where` returns 0 there, and `0 * inf` or `0 * NaN` is NaN.
  For variant 2, keep `Where` unless every unmasked score is proven far enough above the
  mask value that a masked position still gets probability 0. An unmasked score at the
  mask value ties with the masked ones and takes a share of their probability.

## `reshape-shuffle-to-depthtospace`

- **Match:** A static `Reshape -> Transpose -> Reshape` with exact ONNX
  `DepthToSpace` element order for block size `r` and `DCR` or `CRD` mode. Input
  is `[N,C*r*r,H,W]`, and the shuffle has no internal fan-out.
- **Rewrite:** Replace it with `DepthToSpace(blocksize=r, mode=...)`. If the next
  Conv previously consumed flattened `[C,H*r]` channels, keep the expanded
  height and reshape constant weights `[O,C*H*r,Kw] -> [O,C,H*r,Kw]`, using a
  2D kernel spanning that height. With `r=6` and four output channels:

  ```text
  [N,144,1,T] -> DepthToSpace(r=6, CRD) -> [N,4,6,6T]
  [O,24,7] weights -> [O,4,6,7]
  ```

- **Guards:** Prove mode and ordering with unique index values. Reject dynamic or
  indivisible shapes, fan-out, or convolution folding that changes padding,
  grouping, dilation, or boundary behavior.

## `sequential-shift-stack`

- **Match:** Many shifted copies of one feature map, each used once, such as a stereo cost
  volume that multiplies the left features with the right features moved by every disparity.
  The shifts are constant and evenly spaced.
- **Rewrite:** Make each copy from the one before it with a depthwise convolution whose
  kernel is one-hot, so it moves the features by one step and fills with zeros:

  ```text
  shifted[0] = right
  shifted[d] = Conv(shifted[d-1], kernel=[1,0,0], pads=[0,1,0,1], group=C)
  ```

  Do not slice every copy from one padded tensor. The Model Compiler runs all slices of a
  tensor right after it, so all copies exist at once, and those that do not fit on chip go
  through DRAM. A `DEBUG` compile log lists each tensor's `live_range` and whether it is in
  `L1`, `L2` or `DRAM`. For 48 shifts of a `[1,24,136,240]` tensor in LightStereo-S
  `w8a8_mixed`, a DevKit ran 72.4 FPS with two slices and a `Concat` per shift, 73.3 FPS with
  one slice per shift, and 86.9 FPS with the convolutions. LightStereo-M rose from 66.4 to
  78.6 FPS and LightStereo-L from 46.0 to 51.4 FPS.
- **Guards:** The zero fill must match the original's border. In INT8 every step can round
  again, so compare task accuracy. The `w8a8_mixed` loss against FP32 went from 4.5% to 5.2%
  for LightStereo-S, 4.0% to 3.9% for M and 4.3% to 4.5% for L. The `w16a16` accuracy of S
  and M did not change.

## `centred-softmax-readout`

- **Match:** A regression that averages positions by their softmax probabilities, such as a
  stereo model's disparity, followed by a weighted upsampling of the result.
- **Rewrite:** BF16 keeps 8 significant bits, so it rounds a value of 50 to a step of 0.25,
  and a BF16 softmax sums to 1 only approximately. Compute the value once, compute what
  rounding took from it, and upsample only small differences:

  ```text
  coarse     = sum(p[i] * position[i])
  residual   = (sum(p[i] * position[i]) - coarse) - coarse * (sum(p[i]) - 1)
  correction = sum(w[k] * (coarse[k] - coarse[centre] + residual[k]))
  output     = nearest_upsample(coarse) + correction
  ```

  Compute each difference inside one convolution, `sum(p[i] * position[i]) - coarse`
  included. Its inputs are then summed before the result is rounded to BF16. On a DevKit, the
  `w16a16` loss against FP32 fell from 5.2% to 2.2% for LightStereo-S and from 5.9% to 2.0%
  for LightStereo-M, and throughput fell by 2% to 3%.
- **Guards:** The upsampling weights must sum to 1. Keep the weights of these convolutions
  BF16: one kernel holds both the largest position and -1, which one INT8 scale cannot
  represent. The correction is large at depth edges, so its gain is smaller there.

## `finite-domain-subgraph-externalization`

- **Match:** Timestep, RoPE, schedule, or similar deterministic preprocessing
  whose complete legal runtime domain is finite and independent of activations
  or hidden state. Exact output dtype, shape, order, and branch behavior must be
  known, and table storage/transfer must be preferable to the subgraph.
- **Rewrite:** Probe the original ONNX for every legal state, store the output
  bank outside the model, replace the subgraph outputs with compact inputs,
  update the host to select and pack them, then prune the dead graph.
- **Guards:** Reject continuous, unbounded, data-dependent, or incompletely
  enumerated domains. Prove apparently shared branches equal for every state and
  include the runtime consumer when changing the input contract.

## `large-static-lookup-offload`

- **Match:** Large constant embedding/codebook tables used by deterministic
  integer lookup preprocessing. The host must reproduce indices, offsets,
  padding, invalid-index behavior, combination order, dtype, and layout exactly;
  the resulting dense activation must be a practical model boundary.
- **Rewrite:** Remove lookup tables and lookup-only ancestors from ONNX, expose
  the dense activation as an input, perform lookup and packing on the host, and
  bind the exact table/checkpoint version to the compiled runtime package.
- **Guards:** Reject trainable or mutable tables, device-state-dependent lookups,
  or cases where transfer cost outweighs the removed graph/storage. Include the
  runtime consumer because this changes the model contract.

## `cross-attention-kv-hoisting`

- **Match:** An encoder-decoder model whose compiled encoder feeds a decoder that runs
  elsewhere, one token per call, such as a speech recognizer with a CPU decoder. Each
  decoder layer projects the same encoder output to cross-attention keys and values,
  optionally through a shared linear bridge and a per-head key norm.
- **Rewrite:** End the compiled encoder with every layer's keys and values, concatenated
  on the channel axis, and give the decoder step that tensor as an input. Fold a
  bias-free bridge into each key and value weight with `constant-affine-fold`, and keep
  the key norm after its projection, on the channel axis of a `[1, head size, heads,
  rows]` tensor ([RMSNorm](composite_patterns.md#rmsnorm-onnx-opset-22-and-earlier)).
- **Guards:** The decoder must read the keys and values unchanged for every token of the
  clip. Sum the key and value projection widths across all layers to get the output
  width. Check the transfer size per clip and mask padded encoder rows in the
  decoder's cross-attention bias. Preserve the order when unpacking the
  result. Cohere Transcribe 2.0 Nano returns `[1, 438, 8192]` with each
  layer's keys followed by its values (4 layers × 2 projections × 1024).
  Only the audio projections are shared across tokens. The query still
  depends on the token being decoded.

## `rank-forms-by-cycle-estimate`

- **Match:** Several graph forms compute the same result and you need the fastest one, with or
  without a DevKit.
- **Rewrite:** Export the smallest part that differs, such as one decoder layer, compile each
  form, and read the `*_mla_stats.yaml` inside its MPK. It gives the first and last clock
  cycle the compiler expects for each layer. Add up the differences: a thousand cycles are
  1 µs on a 1 GHz MLA.
- **Guards:** Compare forms of one graph only. Five RT-DETRv2-L builds took 1.1 to
  1.5 times their estimate on an 8 GB DevKit, so confirm a close choice there.

## `grid-sample-point-layout`

- **Match:** A BF16 GridSample whose points can take more than one grid shape, such as 300
  queries with 4 points each.
- **Rewrite:** Keep one row per query and one column per point, `[heads, 300, 4, 2]`. Sample
  each map once, concatenate the samples on the point axis, and apply the attention weights
  once. The estimated time grows with the area of the map: for the same 1,200 points in each
  of eight heads, 141 µs on a 20x20 map, 412 µs on 40x40, and 1,009 µs on 80x80.
- **Guards:** On Model Compiler 3.0.1.0, a `40x30` grid took 12% to 42% longer than `300x4`,
  and `4x300`, `8x150`, and `1x1200` grids stopped the compiler. Weighting each map's samples
  before adding them took 4% longer for one RT-DETRv2-L decoder layer on a DevKit.
  One GridSample per head on that head's channels was estimated at 3,949 µs for the same layer,
  against 2,175 µs with the heads as the batch.
  GridSample computes each sampled position in BF16 from the first row and column. In the
  compiler's quantized execution on the host, positions on an 80x80 map were off by 0.04 cells
  on average up to column 32, and by 0.14 from column 64 on.

## `bf16-coordinate-table`

- **Match:** A BF16 `Sigmoid` or `Tanh` whose result is a position, such as the box centers a
  detection decoder samples its feature maps at.
- **Rewrite:** Replace it with a table of straight segments, `Linear -> Clip(0, 1) -> Linear`.
  The first layer gives the share of each segment that the input covers, `(x - start) / width`.
  The second adds the segments' heights. The MLA adds the products of a linear layer in float32,
  so only the result is rounded. Choose widths that are powers of two, and round each height to
  BF16 after subtracting the heights before it, so that rounding does not add up. For `Sigmoid`,
  43 segments on each side of zero worked: one of 1/4, then 1/8 wide up to 4, 1/4 up to 5.5,
  1/2 up to 7, and 1, 2 and 2 up to 12. When a GridSample reads the position, let the table
  return it in [-1, 1], where BF16 is most precise in the middle of the map.
- **Guards:** On a DevKit with Model Compiler 3.0.1.0, `Sigmoid` of values between -5 and 5 was
  off by up to 0.0052, which is 3.3 pixels of 640. Its mean error was 0.0017 above zero and
  0.0004 below, so positions in the right and lower half suffer most. The table above was off
  by up to 0.0012 when it returned [-1, 1]. It raised the COCO mAP of four W16A16 RT-DETRv2
  builds by 0.010 to 0.011, which was most of their loss against FP32, at the same speed.
  BF16 alone rounds a value between 0.5 and 1 by up to 0.0020, so a table that returns [0, 1]
  gains less. `Tanh` is as inaccurate as `Sigmoid` on the DevKit, although the compiler's
  quantized execution on the host shows a fifth of that error. Score the converted graph in
  FP32 too, because the table approximates the curve.

## `keep-erf-gelu`

- **Match:** A BF16 GELU that the exporter wrote as `x * (1 + Erf(x / sqrt(2))) * 0.5`.
- **Rewrite:** None. The compiler runs it as one GELU. Leave it as exported, and do not replace
  it with the tanh form or with `x * Sigmoid(...)` to gain speed or precision.
- **Guards:** On Model Compiler 3.0.1.0, 409,600 values between -6 and 6 took an estimated
  35,000 cycles with `Erf` and 58,000 with the tanh form written as `x * Sigmoid(...)`. In the
  compiler's quantized execution on the host, the largest error against exact GELU was 0.021
  and 0.019, which is BF16 rounding in both.
