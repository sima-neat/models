# MLA Optimization Patterns

Choose a rewrite by the computation it preserves.

- **Attention** · [attention layout](#llima-nchw-attention), [grouped query heads](#grouped-query-token-axis),
  [long sequences](#attention-query-split), [head packing](#attention-head-pack-merge), [RMSNorm](#rmsnorm-fusion-preservation),
  [cross-attention keys and values](#cross-attention-kv-hoisting),
  [keys and values between components](#stacked-key-value-interface).
- **Projections** · [parallel branches](#parallel-projection-fusion), [flattened features](#flattened-feature-projection),
  [constant affine layers](#constant-affine-fold).
- **Layout** · [4D tensors](#rank4-nchw-canonicalization), [redundant transforms](#layout-noop-elimination),
  [singleton reductions](#singleton-reduction-specialization), [DepthToSpace](#reshape-shuffle-to-depthtospace),
  [shift stacks](#sequential-shift-stack).
- **Recurrence** · [Gated DeltaNet](#gated-delta-net-without-a-loop).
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

  Expand GQA heads with [`grouped-query-token-axis`](#grouped-query-token-axis).
- **Guards:** Do not rewrite attention with different normalization, head
  mapping, mask domain, cache semantics, or output ordering. Preserve chunked
  reductions required for long contexts.

## `grouped-query-token-axis`

- **Match:** Attention where `G` query heads read each key and value head (GQA), so the graph
  repeats every key and value head `G` times before the scores.
- **Rewrite:** Keep `[B,D,KV heads,L]` keys and values, and put the `G` query heads of each key
  side by side on the query token axis:

  ```text
  Q [B,D,KV heads,G*Q]    scores [B,L,KV heads,G*Q]    attended [B,D,KV heads,G*Q]
  ```

  Reorder the rows of the query projection's weights so that the first query head of every key comes
  first, then the second of every key. The query heads then need only a `Split` and a `Concat`.
  Reorder the columns of the output projection the same way. Repeat the query's rotary
  embedding, and every part of the mask that depends on the query token, `G` times on the
  query axis. With Model Compiler 3.0.1.0 on a DevKit, the MLA time of two `w8a16` decoder layers
  with 15 query and 5 key heads fell from 0.62 to 0.57 ms over 177 tokens, and from 0.91 to 0.87 ms
  for a 50-token decoder that also reads those 177 keys.
- **Guards:** The result is exact, so the float graph must match the original within float32
  rounding. Do not use it when each query head has its own key head.

## `attention-query-split`

- **Match:** Attention with 1,024 or more query tokens, such as a vision encoder's on a 512x512
  image with 16x16 patches.
- **Rewrite:** Split the query on its token axis, let each part attend to all keys and values, and
  concatenate the results on the token axis. The result is exact. With Model Compiler 3.0.1.0, 12
  heads and 1,024 tokens, one `w8a16` attention block took 1.65 M simulated cycles in 4 parts of 256
  queries and 1.82 M unsplit. Both reached cosine 0.99999 against ONNX Runtime on a DevKit.
- **Guards:** Compile one block both ways and compare the cycles, because the best size depends on
  the heads, their width and the token count. Do not split the keys: each query's softmax needs
  all of them.

## `attention-head-pack-merge`

- **Match:** A static, proven mapping between packed channels `[B,H*D,1,L]` and
  explicit heads `[B,D,H,L]`, with uniform head sizes and no intermediate
  fan-out.
- **Rewrite:** Replace head-packing or merging `Reshape/Transpose` operations
  with channel-axis `Split/Concat`, preserving exact head order.
- **Head sizes that are not a multiple of 16:** Splitting, multiplying and joining
  such heads is slow on the MLA. Pad each head to the next multiple of 16 with zero
  rows in the Q, K and V projections' weights and biases, and with zero columns in
  the output projection's weights. The result does not change as long as the
  softmax scale stays `1/sqrt` of the original head size. Project the attended
  heads with one `[heads, 1]` convolution instead of joining them: reshape its
  weights from `[out, H*D]` to `[out, H, D]`, transpose them to `[out, D, H]` and
  add a last axis of 1. With Model Compiler 3.0.1.0, both changes cut one `w8a16`
  SigLIP layer with 16 heads of 72 channels over 256 tokens from 1.41 to 0.99 million
  simulated cycles.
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
- **Measure:** Compile one layer both ways, because the joined convolution can be
  slower or fail to compile. After a LayerNorm over 1,024 tokens of width 768, one joined
  `w8a16` projection stopped Model Compiler 3.0.1.0 with `Simulation has detected a failure`,
  and three separate ones compiled. MLA time on a DevKit with `w8a16` and per-token rounding:

  | Projections | Tokens | Joined | Separate |
  |---|---|---|---|
  | Two gated feed-forward branches, 2,048 to 6,144 channels, in one decoder layer | 208 | 2.07 ms | 1.42 ms |
  | Q, K and V of the same layer, 2,048 to 4,096 channels in all | 208 | 1.42 ms | 1.43 ms |
  | Q, K and V in two decoder layers | 177 | 0.56 ms | 0.54 ms |
  | Q, K and V, 1,024 to 3,072 channels, in one encoder layer | 256 | 1.33 ms | 1.33 ms |
  | Q, K and V, 1,536 channels each, in two decoder blocks, one of which reads 128 other tokens | 41 | 1.44 ms | 1.34 ms |
  | K and V, 2,048 to 1,536 channels each, for 16 decoder blocks, in one program with four encoder layers | 80 or 128 | 9.92 ms | 9.92 ms |

  Compare variants on a DevKit. The last `end_cycle` of `*_mla_stats.yaml` in the MPK
  is simulated and can be too low. At 1 GHz, the separate decoder layer took 3% longer
  than simulated, the encoder layer 23%, and the two blocks with 41 tokens 83%. For the
  last row, the simulator predicted 3% less time with joined convolutions, and the DevKit
  showed none.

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
  `keepdims=1`, positive constant epsilon, constant weight `[1,C,1,1]`, no mean
  subtraction or beta, and single-purpose intermediates. A norm without that
  weight needs [one of ones](composite_patterns.md#rmsnorm-onnx-opset-22-and-earlier).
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

## `gated-delta-net-without-a-loop`

- **Match:** A Gated DeltaNet layer, the linear attention of Qwen3-Next and Qwen3.5, over a
  fixed number of tokens. At token `t` each head decays its state and corrects it:

  ```text
  S = exp(a_t) * S
  S = S + k_t * b_t * (v_t - k_t S)
  out_t = q_t S
  ```

- **Rewrite:** The corrections `u_t = b_t * (v_t - k_t S)` depend on each other only through
  earlier tokens. For a chunk of tokens they solve `(I - A) u = r`, with `A` strictly lower
  triangular.

  1. Cut the tokens into chunks of 64 and put the chunks on the head axis, so that everything
     but the state runs for all chunks at once.
  2. Get the decay between two tokens from `Exp` of a `MatMul` with a constant triangular
     matrix, in place of `CumSum`.
  3. Invert `I - A` by halves, `[[P,0],[C,Q]]^-1 = [[P^-1,0],[-Q^-1 C P^-1,Q^-1]]`, both halves
     in one `MatMul`. At 4 tokens the series `I + A + A^2 + A^3` is exact.
  4. Carry the state `[1,D,heads,D]` from chunk to chunk with `MatMul`.

  A graph of four Qwen3.5 0.8B layers, three of them Gated DeltaNets, over 512 tokens compiles
  to one ELF in `w8a16` and takes 10.9 ms of MLA time on a DevKit, against ONNX Runtime with a
  cosine of 0.9999 on the hidden state.
- **Guards:** Tokens before the first used one must be exact zeros, because the layer takes no
  mask. Compare the float graph with a loop over the tokens. An input shorter than one chunk
  needs zeros after its last token, up to a power of two.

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
- **Compiled reader:** The same move helps a compiled component that runs several times per
  request on an unchanged context, such as an action expert in every denoising step. Return
  the keys and values as `[1, head size, heads, rows]` tensors with a few layers in each.
  A `w8a16` action expert with 32 blocks, 16 of them cross-attention, runs four steps per
  request. Without the 16 pairs of projections it also fitted one program instead of two.
  On a DevKit with Neat 0.6.2 and the MLA at 1 GHz, the actions were bit-identical:

  | Keys and values | LLM, MLA time | One step, MLA time | One step through Neat | Request |
  |---|---|---|---|---|
  | Computed in every step | 28.9 ms | 24.7 ms | 27.2 ms | 194.1 ms |
  | From the LLM, 8 tensors with two blocks each | 31.6 ms | 20.0 ms | 22.4 ms | 178.1 ms |
  | From the LLM, 16 tensors with one block each | 31.9 ms | not measured | 21.9 ms | 177.0 ms |

  GR00T N1.6's action expert, with the same layout and Neat 0.7.0's development build, went from
  245.7 to 231.5 ms per request. `Model.benchmark` makes a buffer for every input, and Neat takes
  at most 16, so it fails on a component with more inputs, such as the one in the last row. See
  [how many layers share a tensor](#stacked-key-value-interface).

## `stacked-key-value-interface`

- **Match:** One compiled component returns the keys and values of several layers, and another
  component reads them, perhaps many times, such as in every denoising step.
- **Rewrite:** Put a few layers into each tensor, with the heads as attention reads them:
  `[1, head width, rows, tokens]` in the graph and `[1, rows, tokens, head width]` in the package.
  For two layers, the rows are the first layer's key heads, its value heads, then the second layer's.
  The reader splits axis 2 and needs no other reshaping.

  Two costs decide how many layers share a tensor. The reader copies every layer out of a larger
  tensor in every run, and Neat spends time on every input and output tensor. For a `w8a16` LLM with
  16 layers, 177 tokens and 5 key heads of width 64, and an action expert that reads its keys and
  values in ten steps per request, on a DevKit with Neat 0.6.2 and the MLA at 1 GHz:

  | Keys and values, in the package | Expert's inputs | Expert's MLA time | One step through Neat | Request | CPU time |
  |---|---|---|---|---|---|
  | One tensor for all keys, one for all values, `[1, 16, 177, 320]` | 6 | 4.76 ms | 6.44 ms | 148.0 ms | 38 ms |
  | Two layers per tensor, `[1, 20, 177, 64]` | 12 | 3.69 ms | 5.61 ms | 139.9 ms | 41 ms |
  | Each layer's keys and values apart, `[1, 5, 177, 64]` | 36 | 3.18 ms | 6.03 ms | 146.4 ms | 54 ms |

  Neat needed about 0.04 ms more per step for each extra tensor. The lowest MLA time was
  therefore not the fastest request, so compare whole requests. The actions were identical.

  Larger slices favor fewer layers per tensor. π0.5's action expert reads 18 layers over 720 tokens
  with one key head of width 256. A request took 324.9 ms with one tensor for all keys and one for
  all values, 319.3 ms with two layers per tensor, and 315.4 ms with one layer per tensor.
- **Guards:** Neat refuses a run whose inputs lie in more than 16 separate buffers. All outputs of
  one run share a buffer, so pass the writer's output tensors on as they are. `Tensor.from_numpy`
  makes a new buffer per call. The compiled program can read the tensors in another order than
  the graph lists them. Take the order from the first MLA step of `*_mpk.json`. Neat matches inputs
  by position and cannot report two swapped tensors of the same size, so compare the values with
  the float graph. Keep the head width a multiple of 16.
