# `utils/convert_helpers.py`

This optional helper holds architecture- or framework-specific conversion mechanics behind
[`convert.py`](convert.md) beyond `model_utils.onnx_graph`
([helpers.md](helpers.md#where-code-goes)), so `convert.py` stays focused on loading, exporting,
applying `surgery.py`, checking against the reference, and publishing outputs.

## Interface

| | |
|---|---|
| Caller | `convert.py` only |
| Import | `from utils.convert_helpers import compare_heads, validate_config` |
| May import | NumPy, ONNX, `model_utils.onnx_graph`, `model_registry.dependencies`, the interface constants of `surgery.py`. Put `torch`, ONNX Runtime, `onnxsim` and exporter imports inside the function that uses them so host imports stay clean. Never import `afe` or `sima_utils` |
| Takes | paths, arrays, loaded models, expected interfaces, seeds and tolerances as arguments |
| Returns | a checked value, or a measured difference. A failed check raises `ValueError` or `AssertionError` naming the tensor |
| Reruns | conversion, when `convert.py` imports it. No build |

## What goes here

Generic constant folding (`fold_constants`), export validation (`validate_export`), CPU ONNX
Runtime sessions (`open_session`), and seeded synthetic inputs (`synthetic_input`) live in
`tools/model_utils/onnx_graph.py`. Keep only model-specific support here:

| Move | Preferred name |
|---|---|
| checkpoint config field checks | `validate_config(directory, ...)` |
| checkpoint key mapping for a layout the library cannot load | named for the mapping, such as `rename_checkpoint_keys` |
| framework-specific export wrappers or preprocessing adapters | named for the step |
| model-specific multi-output numerical comparison or output pairing | `compare_heads`, `require_matching_logits`, `compare_with_pytorch`, `compare_split_with_export` |

## What stays in `convert.py`

- the source constants and short `validate_source(source)` check CI requires
- `load_model` and the upstream `torch.onnx.export` or `detector.export` call in `export_model`
- `SEEDS`, `RTOL`/`ATOL`, and which reference each graph is compared with in `compare_outputs`
- `convert`, calling `prepare_model` from `surgery.py` and moving the verified outputs in order
- a short final `main()`

Graph edits belong to [`surgery.py`](surgery.md), even when `convert.py` is the only caller.

## Example

```python
# Bad, in convert.py: 60 lines of onnxsim, TensorProto shape/dtype loops, and ORT session plumbing
# sit beside the upstream export, hiding the SiMa conversion flow.
def fold_constants(path): ...
def validate_export(path): ...
def compare_heads(expected, actual): ...

# Good, in convert.py: reuse model_utils.onnx_graph directly, and keep model-specific checks concise.
from model_utils.onnx_graph import fold_constants, validate_export

SEEDS = range(123, 133)
RTOL, ATOL = 1e-3, 1e-3

def convert(source, output_dir):
    ...
    export = export_model(detector)
    fold_constants(export, {INPUT: INPUT_SHAPE})
    validate_export(export, {INPUT: INPUT_SHAPE}, SOURCE_OUTPUT_SHAPES)
    cut_graph = prepare_model(export, work / "graphs")
    compare_outputs(detector, cut_graph)
    shutil.move(cut_graph, output_graph)
```

```python
# Bad, in convert.py: hiding the seeds and tolerances inside the helper hides what the check proves.
compare_with_pytorch(reference, export)

# Good, in convert.py: pass seeds and tolerances explicitly to the helper.
compare_with_pytorch(reference, export, samples, rtol=RTOL, atol=ATOL)
```

## When to omit it

- `model_utils.convert` and `model_utils.onnx_graph` already cover every conversion mechanic the
  model needs ([helpers.md](helpers.md#where-code-goes)).
- A function that would only forward arguments to `model_utils.onnx_graph`,
  `np.testing.assert_allclose`, or `onnx.checker.check_model`.
- Code that `compile.py` or a benchmark also needs. A conversion helper is not one of their inputs,
  so put shared preprocessing in the module that owns it ([sharing](helpers.md#sharing-across-stages)).

## Checks

- Read `convert.py` alone. The source, export call, surgery call, reference, seeds, tolerances and
  published files are visible without scrolling past ONNX validation or session plumbing.
- `tests/build/test_conversion.py` rejects a wrong configuration, a wrong interface and a
  difference above the tolerance.
- `tests/test_script_helpers.py` passes, and an edit to the helper changes the conversion
  fingerprint and no compile fingerprint.
