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

## Constant minus a quotient

`1 - x / c` with a constant `c`, such as an attention mask turned into zeros and ones, stops a
`w8a16` quantization while the compiler translates the graph. The process can still exit with
code 0, so check that the MPK exists. Write the same value as `x * (-1 / c) + 1`, one
`Mul` and one `Add`. Choose a power of two for `c`, which BF16 holds exactly, so that the result
is an exact 0 or 1.

## An output that shares no computation with the others

A branch that reads only graph inputs and ends in an output of its own, such as
`Concat(mask, Linear(state))`, compiles to a second ELF even when every operator runs on MLA. The
compiler reports `The model was split into 2 MLA partitions`. An input that both branches read
does not join them. Let the main branch read a tensor the small one computes. Here it takes the
mask from a `Split` of the `Concat` result instead of from the input. The values stay the same,
and the graph compiles to one ELF.
