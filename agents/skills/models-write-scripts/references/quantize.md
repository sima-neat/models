# `quantize.py`

`quantize.py` is the one place a reader learns how the model is quantized: the AFE configuration
for each precision the model ships (`quantization_config`), any profile-specific mixed-precision
marks or Q/DQ nodes (`apply_mixed_precision`), the post-quantization precision check
(`require_mixed_precision`), and CPU graph quantization (`quantize_cpu_graph`). Describe what the
recipe requests. A profile name alone cannot tell you the precision of every compiled operation.
This module has no command line. [`compile.py`](compile.md) imports it, and no other stage does.
It is the only file besides `compile.py` that uses the Model Compiler (AFE), building the
configuration and checking the precision AFE applied. Loading, quantizing, executing and compiling
a model happen in `compile.py`. Follow [`coding-style.md`](../../../coding-style.md#every-script)
for the 1-line module docstring and comments, and
[host imports](workflow.md#host-imports-stay-compiler-free) for lazy AFE imports and lean-venv
safety.

## Contents

- [Interfaces](#interfaces)
- [`quantization_config`](#quantization_config)
- [`apply_mixed_precision`](#apply_mixed_precision)
- [`quantize_cpu_graph`](#quantize_cpu_graph)
- [Exceptions](#exceptions)
- [Failure](#failure)
- [Checks](#checks)

## Interfaces

| Function | In | Out | Present when |
|---|---|---|---|
| `quantization_config(parameters)` | one component's parameters from `component_parameters` | the AFE quantization configuration for that component | always |
| `apply_mixed_precision(model, profile_id)` | the marked component's `onnx.ModelProto` and the build profile ID | one `onnx.ModelProto`, a marked copy or the input unchanged | a profile needs explicit precision marks or Q/DQ |
| `require_mixed_precision(quantized, ...)` | the quantized AFE model (and marks or region list) | raises `RuntimeError` if AFE dropped a precision mark | a profile marks mixed-precision regions |
| `quantize_cpu_graph(source, destination)` | a converted graph that runs on the CPU | the ONNX Runtime quantized graph at `destination` | the package ships such a graph |

CI requires at least one of the first two names and never which one a model needs
([names CI checks](workflow.md#names-ci-checks)). Review decides what the model needs: the
last column is the preferred shape. Never add an empty function for a step the model lacks.

Constants that tests read, such as region names and their expected operation counts, sit at the
top of the module.

## `quantization_config`

One branch per declared precision. Each branch states only the settings that differ from AFE's
defaults (activation and weight schemes, calibration method, bias correction, per-token
quantization), each with a comment. [YOLO26n](../../../../models/yolo26n/scripts/quantize.py):

```python
def quantization_config(parameters: dict[str, Any]) -> QuantizationParams:
    from afe.apis.defines import (
        BiasCorrectionType, HistogramMSEMethod, QuantizationParams, SkipCalibration,
        bfloat16_scheme, quantization_scheme,
    )

    precision = parameters["precision"]
    if precision == "w8a8":
        return QuantizationParams(
            # Histogram MSE picks each activation range from the calibration images.
            calibration_method=HistogramMSEMethod(int(parameters["calibration_bins"])),
            activation_quantization_scheme=quantization_scheme(asymmetric=True, per_channel=False, bits=8),
            weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
            biascorr_type=BiasCorrectionType.REGULAR,
        )
    if precision == "w8a16":
        return QuantizationParams(
            calibration_method=SkipCalibration(),
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
            # Each token's activations get their own INT8 scale before an INT8-weight operation.
            per_token_quant=True,
        )
    if precision == "w16a16":
        return QuantizationParams(
            calibration_method=SkipCalibration(),
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=bfloat16_scheme(),
        )
    raise ValueError(f"unsupported precision: {precision}")
```

Import AFE inside the function and `QuantizationParams` under `TYPE_CHECKING`, so tests read the
module's constants on a host without the compiler.

```python
# Bad: model.yaml's calibration_bins is restated, and the two drift.
calibration_method=HistogramMSEMethod(2048)
```

```python
# Good
calibration_method=HistogramMSEMethod(int(parameters["calibration_bins"]))
```

```python
# Bad: the configuration follows the profile name, so every new profile needs a branch.
if profile_id in ("w8a8", "w8a8_mixed"):
    method = HistogramMSEMethod(int(parameters["calibration_bins"]))
```

```python
# Good: SegFormer B0's w8a8 and w8a8_mixed share this branch, and the marks are the only difference.
if parameters["precision"] == "w8a8":
    method = HistogramMSEMethod(int(parameters["calibration_bins"]))
```

Settings beyond the plain fields stay in their branch with their reason: YOLO-World S's BF16 text
encoder sets `requantization_mode` and turns per-token quantization off
([its scripts](../../../../models/yolo_world_s/scripts)). A model that needs options
`QuantizationParams` does not reach returns AFE's builder chain from the same function, as
[RAFT-Stereo realtime](../../../../models/raft_stereo_realtime/scripts/quantize.py) chains
`default_quantization.with_...()`, including `with_requantization_mode` and
`with_per_token_quant(False)`. Keep that form unless a compile shows the plain fields produce the
same quantized model.

## `apply_mixed_precision`

Write it when a build profile runs selected operations at a different precision from the rest of
the component. Read the component's `bf16_regions` from `model.yaml` when present, as
[SegFormer B0](../../../../models/segformer_b0_ade_512/scripts/quantize.py) does:

```yaml
  w8a8_mixed:
    calibration_dataset: coco-2017-cal
    components:
      model:
        parameters: {precision: w8a8, calibration_bins: 2048, calibration_samples: 20,
                     bf16_regions: [attention_core, norms, gelu]}
```

```python
def apply_mixed_precision(model: onnx.ModelProto, profile_id: str) -> onnx.ModelProto:
    """Return the SegFormer-B0 graph a build profile compiles, with its declared BF16 regions marked on a copy."""
    parameters = component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)
    regions = _bf16_regions(profile_id, parameters)
    if not regions:
        return model

    marked = copy.deepcopy(model)
    annotate_precision(marked, precision_marks(marked, regions))
    onnx.checker.check_model(marked)
    return marked
```

```python
# Bad: the conversion output fidelity compares against, and every other build, now carry the marks.
annotate_precision(model, precision_marks(model, regions))
return model
```

```python
# Good: mark a copy the function owns.
marked = copy.deepcopy(model)
annotate_precision(marked, precision_marks(marked, regions))
return marked
```

1. Validate the real profile ID and component before the unmarked return. Use the declared region
   list when present, and branch on actual IDs only for what parameters cannot express. SegFormer
   requires distinct known regions on W8A8 and a `mixed` profile ID exactly when regions are
   selected. RF-DETR rejects marks on the decoder.
2. Find each region from known anchor operations. Check operator types and counts before editing,
   and fail with the region, the expected count and the found count.
3. Mark a region's boundaries as well as its inside. SegFormer B0 marks the first operations that
   read each BF16 region's outputs so they run INT8. `compile.py` calls `require_mixed_precision`
   from `quantize.py` right after `.quantize()` to verify source precision and fused operation
   counts. Import `QuantizationPrecision` inside `require_mixed_precision` (never at module top
   level) so host and conversion tests import `quantize.py` without AFE installed.
4. Keep input and output names, order, shapes and dtypes, and run `onnx.checker.check_model` on
   the result.
5. Say what each region protects, with a measurement when one is recorded. For an inherited
   choice without evidence, describe only the operations and boundaries you can verify.

When only one component takes marks, call the function with that graph and the profile, as
YOLO-World S does for the detector. When several can, pass the component ID as a third argument,
as [RF-DETR Seg](../../../../models/rf_detr_seg_nano/scripts/quantize.py) does. Each call still
takes and returns one graph.

Reuse `GraphIndex` and `index_graph` from `model_utils.onnx_graph` directly. Put only
model-specific layout-op traversal and precision-hint insertion mechanics into optional
[`utils/compile_helpers.py`](compile-helpers.md), or reuse
[`utils/surgery_helpers.py`](surgery-helpers.md) for lookups shared with `surgery.py`. Keep
`quantization_config`, `apply_mixed_precision`, `require_mixed_precision`, `quantize_cpu_graph`,
and the named BF16 region definitions, anchors and expected counts visible in `quantize.py`.

## `quantize_cpu_graph`

ONNX Runtime runs the predictor and joiner for
[Nemotron 80 ms](../../../../models/nemotron_3_5_asr_streaming_0_6b_80ms/scripts/quantize.py)
and a one-token decoder for
[Cohere Transcribe 2.0 Nano](../../../../models/cohere_transcribe_2_0_nano/scripts/quantize.py).
For tied embeddings and weight projections, follow
[CPU decoder weights](../../../../skills/sima-compile-model/references/model-recipe.md#cpu-decoder-weights).
Keep the ONNX Runtime settings here, because they are a quantization choice. Call the function in
`compile.py`, so the reader sees that these graphs never reach the MLA compiler:

```python
quantize_cpu_graph(converted[graph], cpu_graphs_dir / int8_graph)
```

## Exceptions

- A change every profile needs goes in [`surgery.py`](surgery.md). A structurally different
  graph for one profile is a separate declared conversion output.
- [EdgeTAM](../../../../models/edgetam/scripts/quantize.py) marks selected GELUs INT8 when its
  image encoder runs BF16. The decision follows the component's precision, so it needs no
  `bf16_regions` declaration.
- Custom ONNX `QuantizeLinear`/`DequantizeLinear` pairs (QDQ) are out of scope until
  [PR #1680](https://github.com/sima-neat/models/pull/1680) defines them. Add no QDQ function,
  placeholder or option.
- Add no configuration framework, precision registry or profile table.

## Failure

An undeclared precision raises `ValueError` naming it, and an undeclared profile raises from
`component_parameters`. A region whose anchors or counts differ raises before any mark is
written. Never relax a count to accept a new upstream graph without reading what changed.

## Checks

- In [build tests](../../models-write-tests/references/model-tests.md), call
  `quantization_config` for every declared profile and check the fields that differ between
  precisions, as [YOLO26n's compile tests](../../../../models/yolo26n/tests/build/test_compile.py)
  check which profiles calibrate.
- Run `apply_mixed_precision` on a small ONNX graph for every declared profile. Check the exact
  marked operations and the first operations outside each region. For a profile without regions,
  compare the whole graph with the input. Change an anchor or count and check the rejection, as
  [SegFormer B0's build tests](../../../../models/segformer_b0_ade_512/tests/build/test_compile.py)
  do on one encoder block.
- For a marked graph, `compile.py` checks after `quantize()` that AFE applied the requested precision
  ([compile.md](compile.md#shape)).
- `import quantize` succeeds on a host without AFE
  ([host imports](workflow.md#host-imports-stay-compiler-free)).
- `quantize.py` is a compile input: an edit recompiles every build and reruns no conversion.
