# MLA Compatibility Rewrite Patterns

## Contents

- [Unsupported-stride ConvTranspose1D polyphase shuffle](#unsupported-stride-convtranspose1d-polyphase-shuffle)
- [One-group normalization as global average pools](#one-group-normalization-as-global-average-pools)
- [Small inputs packed to fill 16-byte words](#small-inputs-packed-to-fill-16-byte-words)
- [Channel-padding Pad as a 1×1 Conv](#channel-padding-pad-as-a-11-conv)

Use these rewrites only after `supported_operators.json` or the Model
Compiler's log shows that the original operator form does not run on MLA. Keep
a natively supported operator unless a separate, measured optimization
justifies changing it.

## Unsupported-stride ConvTranspose1D polyphase shuffle

MLA supports 2D and 3D ConvTranspose with dilation 1 and either `group=1` or a
depthwise configuration. Non-depthwise strides may be 1, 2, 4, 8, or 16;
depthwise strides may be 1 or 2. Lift a supported ConvTranspose1D to 2D by adding
a singleton height and retain native ConvTranspose.

For an unsupported non-depthwise stride, use the polyphase rewrite only when:

- width and weights are static;
- `group=1` and `dilation=1`;
- `kernel=2*stride`;
- `padding=ceil(stride/2)`; and
- `output_padding=stride%2`.

Replace the operation with a `(1,2)` Conv2D using stride `(1,1)` and padding
`(0,1)`. It produces `stride*Cout` phase channels. For phase `p`, copy source
taps `stride+p` and `p`, including the ConvTranspose-to-Conv channel transpose,
and repeat the source bias once per phase. Then shuffle phase channels into time:

```text
[N,stride*Cout,1,W+1]
-> Transpose NCHW-to-NHWC
-> Reshape [N,1,(W+1)*stride,Cout]
-> Transpose NHWC-to-NCHW
-> crop width to W*stride, starting at offset ceil(stride/2)
```

The crop offset matters. The shuffled sequence is the unpadded transposed convolution, so a
crop that starts at 0 shifts the output by `ceil(stride/2)` samples.

The transpose pair is intentional. AFE converts the surrounding convolution
region to NHWC, so the layout conversions are absorbed—"eaten" by compiler
layout conversion—and the channel-to-time shuffle becomes a contiguous NHWC
reshape. A direct NCHW expression would require a rank-5
`Reshape -> Transpose -> Reshape` permutation.

Do not apply this rewrite to a supported native stride, grouped or dilated
ConvTranspose, dynamic width, a different kernel/padding relationship, or an
unverified phase order. Do not assume the transpose pair will be absorbed if a
fan-out or layout-sensitive operation interrupts the region.

Validate the isolated rewrite with impulse inputs that expose phase and tap
ordering, compare full-model outputs after the crop, and inspect the AFE graph to
confirm the transpose pair was absorbed.

## One-group normalization as global average pools

PyTorch exports `GroupNorm` with one group as `Reshape [N,1,C*H*W] ->
InstanceNormalization -> Reshape [N,C,H,W]`, followed by the per-channel scale and
shift. The 3D InstanceNormalization fails its database constraint (4D and 5D
only), and AFE lowers it to a layer norm over all `C*H*W` values. On a
`[1,64,128,128]` map, about a million values, AFE reports `Cannot assign node
layer_norm_<n> ... Channel size is too big for certain operators`, the node falls
off the MLA, and the compile fails.

Rewrite the three nodes when the InstanceNormalization's scale is all ones and its
bias all zeros (the exporter applies the group norm's affine after the second
Reshape) and the first Reshape takes a 4D NCHW tensor. Every channel has the same
`H*W` values, so the mean of the per-channel means is the mean over the whole map,
and the same holds for the variance:

```text
x [N,C,H,W]
mean     = ReduceMean(GlobalAveragePool(x), axes=[1], keepdims=1)
centred  = x - mean
variance = ReduceMean(GlobalAveragePool(centred * centred), axes=[1], keepdims=1)
y        = centred / Sqrt(variance + epsilon)
```

`y` replaces the second Reshape's output, so the scale and shift that follow stay
as they are. Do not apply it to more than one group, to an InstanceNormalization
whose scale or bias is not ones and zeros, or to a Reshape whose input is not the
NCHW map. A G-group norm exports the same three nodes with a first Reshape to
`[N,G,-1]`, so read that Reshape's constant target and rewrite only when its
second value is 1. Otherwise the rewrite normalizes over all channels and gives
wrong values with no error. Keep a fixture test with a two-group norm that the
rewrite must reject.

Validate the full graph against the original with ONNX Runtime and compare the
difference relative to the output's range: the pools sum in a different order, so
the outputs agree to float32 rounding, not bit for bit. On the `[1,64,128,128]`
map above, the rewritten graph compiled to one MLA segment at w16a16 and w8a8, and
its outputs differed from the original by at most 1.5e-5 of their range.

## Small inputs packed to fill 16-byte words

The MLA reads each input in whole 16-byte words, but the MPK manifest declares
the input's EV74 cast or quantize output at the tensor's exact size. When an
input's size is not a multiple of 16 bytes, Neat on the DevKit refuses to build
the model, because the MLA would read past the buffer it is given. A `[1,6,2]`
input is 12 bytes at INT8 and 24 bytes at BF16, while the MLA ELF reads 16 and
32. Small prompt, coordinate and metadata inputs hit this.

Give every MLA input a multiple of 16 values, so it fills whole words at INT8 and
at BF16. When a model has several small inputs, pack them into one input and
split it inside the graph with constant MatMuls or Slices, padding the last axis
with columns the graph ignores. EfficientSAM's prompt decoder takes one
`[1,6,8]` `points` input (x, y, five one-hot point types and a zero) in place of
separate `[1,6,2]` coordinates and `[1,6,5]` labels. Keep a test that every
component input's element count is a multiple of 16.

To check a compiled MPK, compare each input's size in the ELF
(`readelf -sW <model>_mla.elf | grep ifm.`) with the MLA plugin's
`input_nodes` sizes in `<model>_mpk.json`. With `GST_DEBUG=2`, the DevKit log
showed `QMLA IFM access exceeds the Core carrier or has invalid alignment at
port <n>` (Model Compiler 3.0.0 and Neat Core develop, October 2026). The full
error and the port number were not recorded.

## Channel-padding Pad as a 1×1 Conv

A TFLite model can widen a tensor by appending zero channels with a `Pad`. The
`Pad` entry of `supported_operators.json` notes that a Pad in the channel
dimension "can be supported in Model Compiler", not that it is. Model Compiler
3.0.1.0 logs `Cannot assign node nn.pad_<n> ... to MLA` with the reasons
`Input is not 4D tensor` and `Pad mode must be constant and pad width must be 0`,
and splits the model there.

Replace each with a 1×1 `Conv` without bias whose weight
`[C + appended, C, 1, 1]` holds an identity matrix in its first `C` rows and
zeros below. It copies the input channels and appends zero channels, the same
tensor. MediaPipe BlazePose GHUM Heavy has three such Pads: with them the model,
measured with three of its outputs, is split into 7 MLA and APU segments, and
with the rewrite it compiles to one MLA segment.

Apply it only when:

- the input is a floating-point 4D NCHW tensor with a static channel dimension `C`
- the Pad has exactly two inputs (`data` and a constant `pads` initializer),
  with neither `constant_value` nor an opset-18 `axes` input, and no attribute
  other than `mode` set to `constant`, so it pads with zeros
- every pad is zero except the end of axis 1

Find each Pad by its tensor name, not by this shape, so an upstream change that
moves a Pad fails the check. Validate the rewrite in ONNX Runtime on several
random inputs: it only copies values and appends zeros, so the outputs match
within floating-point rounding (typically exact on CPU).
