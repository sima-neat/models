# MLA Compatibility Rewrite Patterns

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

## Attention heads folded into the GridSample batch

GridSample quantizes only in BF16. At INT8 the compiler stops with `Only bfloat16 is
supported for quantization of GridSample`, so keep every GridSample in a BF16 profile or
region.

Multi-head deformable attention often folds its heads into the GridSample batch: the value
map becomes `[N*heads, C/heads, H, W]` and the grid `[N*heads, Q, P, 2]`. Model Compiler
3.0.1.0 rejects that form with `Zero axis of the input shape must have a value of 1` on the
GridSample and `Reshape affecting the batch axis is not supported.` Rewrite it as one
batch-one GridSample per head: slice the head's channels of the value map and its grid,
sample, apply the head's attention weights, reduce, and concatenate the heads in their
original channel order. Each head samples, weights, and reduces only its own channels, so
the split reorders no arithmetic.

In BF16 on Model Compiler 3.0.1.0, a batch-one GridSample with a `1x32x80x80` value map and a
`1x300x4x2` grid compiles to one MLA segment, and a decoder of 144 such GridSamples (6
layers, 8 heads, maps of 80x80, 40x40, and 20x20) compiles and runs on a DevKit. Compare the
rewritten graph with the folded one on the CPU before you compile; one 80x80 level of eight
heads matched within 4.8e-7.

## Inverse sigmoid of a sigmoid in a BF16 build

Detection decoders often refine a box as `sigmoid(delta + inverse_sigmoid(reference))`, where
the reference is itself a sigmoid and `inverse_sigmoid` is the chain `Clip(x, 0, 1)`,
`Clip(x, eps)`, `Clip(1 - x, eps)`, `Div`, `Log`. In a BF16 build, `Log` runs as an INT8
lookup table, so its wide input range loses reference values.

When the chain's input is `sigmoid(z)`, replace the chain with `Clip(z, -ln(1/eps), ln(1/eps))`.
It is an approximation, not an exact identity, because FP32 sigmoid saturates. Match each
chain to a `Sigmoid` before rewriting, and leave any other `Log` alone. With `eps=1e-5` on a
six-layer decoder, the rewrite matched the original on 50 COCO val2017 images within 1.6e-3
on boxes and 4.0e-3 on logits, and the decoder compiled to one MLA segment on Model Compiler
3.0.1.0.

## Float32-maximum sentinels in a BF16 build

BF16 cannot hold float32's maximum, so a constant that uses it as a sentinel, such as anchor
logits marking invalid positions, becomes infinite in a BF16 build. When the constant
depends on no input, evaluate it once and replace each sentinel with a finite value that
keeps the same downstream result, for example a logit of `1e4`, whose FP32 sigmoid is 1
exactly, as the sentinel's is. Check that every non-sentinel value is unchanged and below
the replacement.

## LayerNorm after a Linear at W8A8

On Model Compiler 3.0.0.2 and 3.0.1.0, a LayerNorm after a Linear in a detector's proposal
head stopped the W8A8 quantization with an `AssertionError` from the LayerNorm; the same
head compiled at W16A16. The cause is not known. Keep such a LayerNorm in a BF16 profile
until a W8A8 build of it compiles.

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
