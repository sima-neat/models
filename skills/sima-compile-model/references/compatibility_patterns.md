# MLA Compatibility Rewrite Patterns

Use these rewrites only after `supported_operators.json` shows that the original
operator form cannot run on MLA. Keep a natively supported operator unless a
separate, measured optimization justifies changing it. One section is for accuracy
instead: use [Inverse sigmoid of a sigmoid in a BF16
build](#inverse-sigmoid-of-a-sigmoid-in-a-bf16-build) when a detection decoder loses box
accuracy, although each of its operators runs on the MLA.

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

## Attention heads in the GridSample batch

GridSample quantizes only in BF16. At INT8 the compiler stops with `Only bfloat16 is
supported for quantization of GridSample`, so keep every GridSample in a BF16 profile or
region. Give the component that holds it BF16 weights too. A decoder layer with three
GridSamples compiled at W16A16, and at W8A16 the compiler stopped with `Failed to generate mpk
json file`.

Multi-head deformable attention samples each head at its own points, so it often makes the
heads the GridSample batch: a `[heads, C/heads, H, W]` value map and a `[heads, Q, P, 2]`
grid. Model Compiler 3.0.1.0 compiles this form to the MLA for eight heads, on 80x80, 40x40,
and 20x20 maps.

In a graph where a `MatMul` of two activations, such as a query-key product, is connected to
the GridSample, the compiler left the same sampling off the MLA. It reported `Zero axis of
the input shape must have a value of 1`, `Reshape affecting the batch axis is not
supported.`, and `Model is loaded with flexible_batch_size=True but the following nodes do not
use batch size 1`. Write each such product as an `Einsum`, for example `bhqc,bhkc->bhqk` and
`bhqk,bhkc->bhqc`. The result is the same, and every GridSample stays on the MLA. A `MatMul`
with a constant weight does no harm.

## Inverse sigmoid of a sigmoid in a BF16 build

Detection decoders often refine a box as `sigmoid(delta + inverse_sigmoid(reference))`, where
the reference is itself a sigmoid and `inverse_sigmoid` clips its input to `[eps, 1 - eps]`
and takes a `Log`. In a BF16 build, `Log` runs as an INT8 lookup table, so its wide input
range loses reference values.

When the input is `sigmoid(z)`, pass `z` between the layers and clip it to
`[-ln((1 - eps) / eps), ln((1 - eps) / eps)]`. Leave any other `Log` alone. Add the last
`delta` and take its sigmoid on the CPU in FP32, because BF16 keeps 8 significant bits and
rounds a box coordinate between 0.5 and 1 to a step of 1/256.

Check how large the last `delta` is. In two of the five published RT-DETRv2 checkpoints it is
below 1e-5, so the sum on the CPU only repeats a `z` that BF16 has already rounded. Return `z`
from before the last two `delta` steps, and the sum of those two, so that the CPU adds the
last step that moves the box.

The `Sigmoid` that turns `z` into a box is itself inexact in BF16. Where the decoder reads the
box as a position, use a [`bf16-coordinate-table`](optimization_patterns.md#bf16-coordinate-table).

These decoders often mark an anchor outside the image with float32's maximum, which BF16
rounds to infinity. Do the anchor arithmetic on the CPU, or use the finite bound that `z` is
clipped to.
