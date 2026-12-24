# `surgery.py`

`surgery.py` holds every change the compiler needs that is not the upstream export, even an exact
one such as a cut at an inner tensor ([`rules.md` "Conversion"](../../../rules.md#conversion)).
It also owns the component interface that `compile.py`, the tests and the README read. For which
rewrite to make, use [`sima-compile-model`](../../../../skills/sima-compile-model/SKILL.md).

Keep evaluation seeds and tolerances in `convert.py`. A seed used only to trace a replacement
graph stays beside that trace, as in DINOv3.

## Contents

- [Interfaces](#interfaces)
- [Shape](#shape)
- [Mistakes to avoid](#mistakes-to-avoid)
- [Exceptions](#exceptions)
- [Failure](#failure)
- [Checks](#checks)

## Interfaces

| In | Out |
|---|---|
| `prepare_model(source, output_dir)`, called by `convert.py` with the checked export or the checkpoint | the path of each file written, in `conversion.outputs` order or by name |
| `output_dir`, a temporary directory of `convert.py` | module constants: `INPUT`, `INPUT_SHAPE`, `OUTPUT_SHAPES`, `OUTPUTS`, and split boundaries such as RF-DETR's `BOUNDARY_SHAPES` |

`convert.py` passes the checked ONNX export, or the verified checkpoint when the rewrite must run
in PyTorch before export, as in [YOLO-World S](../../../../models/yolo_world_s/scripts/surgery.py).
`convert.py` imports `surgery.py`. `compile.py` and build tests import its constants. Keep
runtime constants on the standalone inference class and test that they agree with these.
`surgery.py`, `model_utils.onnx_graph`, and `utils/surgery_helpers.py` stay 100% free of
`afe` and `sima_utils`.

The pipeline never runs `surgery.py` as a script. Two older models keep a maintenance command that
regenerates a committed file. Do not copy them, because a new model may not add such a file
([allowed files](helpers.md#allowed-files)):
[CLIP ViT-B/16](../../../../models/clip_vit_b_16/scripts/surgery.py) writes `text_probe.npz`
and [SigLIP 2](../../../../models/siglip2_vit_b_16/scripts/surgery.py) writes
`text_encoder_check.npz`.

## Shape

Follow [`coding-style.md`](../../../coding-style.md#every-script) for the 1-line module docstring
and comments.

1. Check the source's inputs and outputs first (raising `ValueError("Unsupported <model> graph: ...")`),
   so an upstream change fails here and not in the compiler.
2. Find each node by tensor name and check its operator type before changing it (using
   `index_graph(model)` / `GraphIndex` from `model_utils.onnx_graph` or a short local lookup).
3. A split names the tensors that cross between components and checks their shapes on both
   sides, as RF-DETR's `BOUNDARY_SHAPES` do.
4. Each written graph passes `finalize_graph` (from `model_utils.onnx_graph`) or
   `onnx.checker.check_model` before `prepare_model` returns.
5. Keep the interface constants and named rewrites in `surgery.py`. If the graph needs a split,
   make the cut in `split_model`.
6. Reuse `model_utils.onnx_graph` directly ([helpers.md](helpers.md#where-code-goes)), and move
   architecture-specific graph matching, extraction, splicing, or validation to
   [`utils/surgery_helpers.py`](surgery-helpers.md). A one-line `_require` or a match of a few lines
   can stay beside the one rewrite that uses it. Keep [conversion helpers](convert-helpers.md)
   out of surgery because compilation imports it too.

In [D-FINE Nano](../../../../models/dfine_n/scripts/surgery.py), the order is visible in `prepare_model`.

```python
backbone, decoder = split_model(onnx.load(source))
decoder = per_head_attention(decoder)
decoder = batch_preserving_integral(decoder)
decoder = bounded_reference_logits(decoder)
graph.validate_decoder(decoder, DECODER_LAYERS)
```

Comment why each rewrite is needed, which rewrite must run before another, and any compiler
workaround in the words of the compiler's output.

## Mistakes to avoid

```python
# Bad: a re-export moves the index, and the rewrite edits the wrong node without an error.
head = model.graph.node[-3]
```

```python
# Good, as YOLO26n finds its heads (importing prune, rename_value, shapes from model_utils.onnx_graph).
producers = {name: node for node in model.graph.node for name in node.output}
_require(head in producers and producers[head].op_type == "Conv", f"no Conv produces {head}")
```

```python
# Bad: tests that read INPUT_SHAPE now need PyTorch on the host.
import torch
```

```python
# Good: import inside the function that builds the PyTorch rewrite.
def encoder_parts(model: Any, window: Window) -> tuple[Any, list[Any], Any]:
    import torch
    from torch import nn

    class Subsampling(nn.Module):
        ...
```

That is [Parakeet TDT](../../../../models/parakeet_tdt_0_6b_v3/scripts/surgery.py)'s form
([host imports](workflow.md#host-imports-stay-compiler-free)). When the script deletes the
checkpoint before a later step, pass it to the class's constructor: a class that reads it from the
enclosing function keeps it in memory after `del` until the garbage collector runs.

## Exceptions

- A value that fixes the published graph's shapes, such as a streaming chunk size, is a constant
  here, not a build parameter.
- Profile-specific precision marks go in [`quantize.py`](quantize.md), so changing them leaves
  conversion unchanged. A structural variant one profile needs, such as a different cut, is a
  separate declared conversion output.
- Omit `surgery.py` when the export compiles unchanged, as
  [ResNet-18](../../../../models/resnet_18/scripts) does.

## Failure

A source that fails `_require` or `graph.require`, a node with the wrong operator type, or a graph that fails
`onnx.checker` raises before any file is returned. Never relax a check to accept a new upstream
graph without reading what changed.

## Checks

- `tests/build/test_compile.py` runs each rewrite on a fixture graph built with `onnx.helper`.
- A test that takes the `converted` fixture checks the opset and interface against these
  constants and reads every `.json`, `.npy` and `.npz` output.
- `surgery.py` and `utils/surgery_helpers.py` are conversion and compile inputs: an edit reruns
  conversion and every build.
