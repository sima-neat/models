# `utils/surgery_helpers.py`

This optional helper holds architecture-specific ONNX graph plumbing behind [`surgery.py`](surgery.md)
beyond `model_utils.onnx_graph` ([helpers.md](helpers.md#where-code-goes)): custom pattern
matchers, subgraph extraction, splicing, and custom post-rewrite validation. `surgery.py` then
reads cleanly as interface constants, `prepare_model`, `split_model` and named rewrites.

## Interface

| | |
|---|---|
| Callers | `surgery.py`. A host script that imports `surgery.py` reaches it too |
| Import | `from utils import surgery_helpers as graph`, so a call site reads `graph.extract(...)` |
| May import | NumPy, ONNX, and `model_utils.onnx_graph` at module level. No `torch`, `afe`, `sima_utils`, `convert_helpers`, or `compile_helpers` |
| Takes | an `onnx.ModelProto`, tensor names and expected shapes or counts |
| Returns | lookups, a new model, or the model it edited. State in the docstring which one |
| Reruns | every build, and conversion when `convert.py` reaches it |

Keep it out of `inference.py`, `accuracy.py` and `performance.py`: a DevKit may have no ONNX. If a
benchmark needs an interface value, keep that value on the inference class and test that the two
agree.

## What goes here

Generic ONNX utilities live in `tools/model_utils/onnx_graph.py`
([helpers.md](helpers.md#where-code-goes)). Keep only architecture-specific graph support here:

| Move | Example name |
|---|---|
| a check that raises `Unsupported <model> graph: ...` | `require` |
| architecture-specific shape freezing | `infer_and_freeze_shapes` |
| cutting out a multi-component subgraph | `extract` |
| architecture-specific node replacement and rewiring | `splice` |
| recognizing a long operator pattern | `attention_layers`, `integral_projections` |
| checking a split or architecture-specific post-rewrite invariant | `validate_split`, `validate_decoder` |
| external-data saving of rebuilt large graphs | `save_export` |

## What stays in `surgery.py`

- `prepare_model`, which shows the order of the rewrites and the files written
- `split_model`, which names the tensors that cross between components
- one function per rewrite, with the reason the compiler needs it
- the interface constants other scripts import, such as `INPUT_SHAPE` and `DECODER_INPUTS`

## Example

```python
# Bad, in surgery.py: every rewrite is behind one call, so the reader learns nothing about the graph.
decoder = graph.adapt_decoder(decoder)
```

```python
# Good, in surgery.py: the rewrites and their order are visible. The helper does the matching.
backbone, decoder = split_model(onnx.load(source))
decoder = per_head_attention(decoder)
decoder = batch_preserving_integral(decoder)
decoder = bounded_reference_logits(decoder)
graph.validate_decoder(decoder, DECODER_LAYERS)
```

## When to omit it

- `model_utils.onnx_graph` already covers every graph utility `surgery.py` needs
  ([helpers.md](helpers.md#where-code-goes)).
- The helper would only wrap functions from `model_utils.onnx_graph`, or the lookup is one
  dictionary such as `producers = {name: node for node in model.graph.node for name in node.output}`.
- The code marks precision. That belongs to [`quantize.py`](quantize.md#apply_mixed_precision), which
  may import `model_utils.onnx_graph` or this helper for its lookups.
- The rewrite runs in PyTorch before export. Keep its modules in `surgery.py`, or in a named domain
  module when they are a component of their own, as [YOLO-World S](../../../../models/yolo_world_s/scripts/clip.py)
  does for its text encoder.

## Checks

- Each matcher rejects a graph with a missing, extra or reordered node, on a small graph built with
  `onnx.helper` in `tests/build/test_compile.py`.
- Importing `surgery` succeeds on a host without AFE and PyTorch
  ([host imports](workflow.md#host-imports-stay-compiler-free)).
- `tests/test_script_helpers.py` passes. Report that an edit reruns conversion and every build.
