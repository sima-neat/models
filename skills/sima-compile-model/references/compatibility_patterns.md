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

## Replicate an edge in a padded speech sequence

When an edge-mode Pad on a causal convolution falls back to the CPU, slice the
first frame once and concatenate as many copies as the left padding needs
before the input. Zero padding changes the start of the waveform.

For a right edge that varies by sentence, use a mask of one or more ones
followed by zeros. Subtract the mask shifted one frame to the left, filling
the vacated position with zero. Only the last valid frame has a difference
of one. Multiply by that difference and sum over time to select the frame.
Replicate it into the padded positions before the convolution, then mask the
result. Test single-frame, partially padded and full-length sequences against
the unpadded model. Compare only valid samples.

The [BlueV3 conversion](https://github.com/sima-neat/models/blob/main/models/blue_v3/scripts/surgery.py)
uses this rewrite to replace GatherElements. It works for a gather that fills the right edge only when the mask
describes a contiguous prefix. A mask with gaps would select multiple frames.

## Batch the two guidance branches of a speech flow model

If the source graph duplicates a sentence for classifier-free guidance,
extract the single-branch velocity prediction before the guidance and Euler
update. Compile that prediction with batch size two. Send the conditioned
text and voice in slot zero and the learned unconditional values in slot one.
Both slots use the same noise, time, masks and positional tables.

For guidance scale four, combine the outputs on the host as four times the
first velocity minus three times the second. Apply the Euler step and clear
padded frames before the next call. Compare this update with the original
guided graph at early, middle and final steps. Include text longer than the
audio frame count to catch swapped positional tables.

If compilation introduces the batch, checking the two branches separately
cannot detect a slot swap. Save each branch's float prediction for a short
prompt at every step. On the DevKit, run both slots together and check that
each valid output is closer to its own prediction than to the other one.
Advance with the float predictions so both runs see the same next input.
On a Modalix DevKit, both BlueV3 slots matched their own branch at all eight
steps. The accuracy script repeats this check before scoring.
