# MLA Composite Patterns

`supported_operators.json` covers canonical ONNX nodes. `audit-model` checks
nodes individually and cannot verify that a multi-node pattern will be fused.

## RMSNorm (ONNX opset 22 and earlier)

AFE recognizes this normalized pattern and lowers it to MLA `RMSNormOp`:

```text
x * Rsqrt(ReduceMean(x * x, axis=-1, keepdims=1) + epsilon) * scale
```

Requirements:

- Static 4D input; last/channel-axis reduction with `keepdims=1`.
- Constant scalar epsilon and constant channel scale.
- The complete pattern must remain recognizable after import. The scale may be
  converted to a depth-wise 1x1 convolution.
- INT8 support; BF16 support on Modalix.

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
