# MLA Compatibility Rewrite Patterns

Use these rewrites only after `supported_operators.json` shows that the original
operator form cannot run on MLA. Keep a natively supported operator unless a
separate, measured optimization justifies changing it.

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
