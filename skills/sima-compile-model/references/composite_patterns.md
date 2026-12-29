# MLA Composite Patterns

`supported_operators.json` covers canonical ONNX nodes. `audit-model` checks
nodes individually and cannot verify that a multi-node pattern will be fused.

## RMSNorm (ONNX opset 22 and earlier)

AFE recognizes this normalized pattern and lowers it to MLA `RMSNormOp`:

```text
x * Rsqrt(ReduceMean(x * x, axis, keepdims=1) + epsilon) * scale
```

Requirements:

- Static input, reduced on its channel axis with `keepdims=1`: axis 1 of a 4D
  `[1, channels, height, width]` tensor, or the last axis of a 3D
  `[1, rows, channels]` tensor.
- Constant scalar epsilon and constant channel scale.
- The complete pattern must remain recognizable after import. The scale may be
  converted to a depth-wise 1x1 convolution.
- INT8 support; BF16 support on Modalix.

Layouts measured with Model Compiler 3.0.1.0 and `SkipCalibration` on one model:

| Input | Axis | Result |
| --- | --- | --- |
| 3D `[1, rows, width]` hidden states | last | quantized and compiled |
| 4D `[1, head size, heads, rows]` per-head norm | 1 | quantized and compiled |
| 4D `[1, rows, heads, head size]` per-head norm | last | `Cannot assign node mean_<n>`: off the MLA |
| 3D `[1, rows × heads, head size]` reshape of the same keys | last | on the MLA, but quantization stops at its `Sqrt` with `Cannot quantize due to missing calibration information` |

For per-head normalization, move the head size to axis 1. For example,
transpose `[1, rows, heads, head size]` to `[1, head size, heads, rows]`
with permutation `[0, 3, 2, 1]`. Reshape the shared scale to
`[1, head size, 1, 1]`. Compare each head with the original after restoring
the output order. A reshape alone can mix values from different heads.

Verify that AFE produces `RMSNormOp`, assigns it to MLA without fallback, and
matches source-model outputs on representative inputs.

[`rmsnorm-fusion-preservation`](optimization_patterns.md#rmsnorm-fusion-preservation)
gives the channel-axis-1 form to keep intact through ONNX simplification.

`RMSNormalization` is canonical from opset 23 and is outside the current
opset-22 database scope.

## Zero Pad before a convolution

When a constant-zero `Pad` on the two spatial axes has a `Conv` as its only consumer, AFE
merges it into the convolution's padding, asymmetric widths included, so it needs no
surgery. The merged `Pad` adds no average pool, the conversion `supported_operators.json`
notes for `Pad`. TensorFlow "SAME" padding on a stride-2 convolution exports in this
form at a fixed input size, as a `Pad` with widths such as `(0, 1)` before a `Conv` with
zero pads.

Verify that the quantized graph (`<model>.sima.json`) has no `Pad` layer and no extra
`AvgPool2D`, and that the compile log's DEBUG line for the convolution
(`filter size = ..., stride = ..., padding = (...)`) shows the `Pad`'s widths.
