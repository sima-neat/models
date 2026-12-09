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
- On a 4D tensor, reduce on axis 1. A `ReduceMean` on the last axis of a 4D
  tensor, such as keys split into heads as `[1, rows, heads, head size]`, stays
  off the MLA: the AFE log reports `Cannot assign node mean_<n>` for it.
- A 3D `[1, rows × heads, head size]` reshape of the same keys stays on the MLA,
  but with `SkipCalibration` quantization stops at its `Sqrt` with `Cannot
  quantize due to missing calibration information`. The per-head form
  `[1, head size, heads, rows]` reduced on axis 1 quantizes and compiles.

Verify that AFE produces `RMSNormOp`, assigns it to MLA without fallback, and
matches source-model outputs on representative inputs.

[`rmsnorm-fusion-preservation`](optimization_patterns.md#rmsnorm-fusion-preservation)
gives the channel-axis-1 form to keep intact through ONNX simplification.

`RMSNormalization` is canonical from opset 23 and is outside the current
opset-22 database scope.
