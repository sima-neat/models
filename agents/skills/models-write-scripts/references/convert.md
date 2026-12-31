# `convert.py`

`convert.py` is the one entry point to the compiler-ready model. It exports the upstream forward
pass, hands the export to `surgery.py`, checks the result and publishes the files
`conversion.outputs` declares. [`rules.md` "Conversion"](../../../rules.md#conversion) owns what
it may export and where every rewrite goes.
[What `convert.py` exports](../../../../docs/conversion-artifacts.md#what-convertpy-exports)
draws the line between export and surgery.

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
| `--conversion` and `--output-dir`, parsed by `parse_arguments(__doc__, MODEL_DIR)` from `model_utils.convert` | the files in `conversion.outputs`, in declared order, in an output directory that did not exist |
| the verified source path | one printed line naming the passed check and the first output |
| `requirements-convert.txt`, which pins the exporter ([pin every input](../../../../docs/adding-a-model.md#3-pin-every-input)) | |

## Shape

Follow [`coding-style.md`](../../../coding-style.md#every-script) for docstrings and comments.
[YOLO26n](../../../../models/yolo26n/scripts/convert.py), with the preferred step names:

```python
def convert(source: Path, output_dir: Path) -> Path:
    import torch

    output_dir.mkdir(parents=True, exist_ok=False)
    output_graph = output_dir / "model.onnx"
    torch.set_num_threads(4)

    with tempfile.TemporaryDirectory(prefix="yolo26n-") as temporary:
        work = Path(temporary)
        detector = load_model(source, work)

        export = export_model(detector)
        fold_constants(export, {INPUT: INPUT_SHAPE})
        validate_export(export, {INPUT: INPUT_SHAPE}, SOURCE_OUTPUT_SHAPES)

        # compile.py compiles the graph cut at its raw heads, so that graph is the one checked and published.
        cut_graph = prepare_model(export, work / "graphs")
        compare_outputs(detector, cut_graph)
        shutil.move(cut_graph, output_graph)

    print(f"Synthetic-input PyTorch/ONNX head check passed with seeds {SEEDS.start}-{SEEDS.stop - 1}: {output_graph}")

    return output_graph


# validate_source, load_model, export_model and compare_outputs follow in this order.


def main() -> None:
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()
```

Several outputs move together after every check, in the order `conversion.outputs` declares, as
[D-FINE Nano](../../../../models/dfine_n/scripts/convert.py) does:

```python
output_graphs = [output_dir / name for name in conversion_outputs(MODEL_DIR)]
...
for split_graph, output_graph in zip(split_graphs, output_graphs, strict=True):
    shutil.move(split_graph, output_graph)
```

Keep `validate_source`, `convert` and `main`, which CI checks
([names CI checks](workflow.md#names-ci-checks)). The other names are the preferred ones. Use a more
precise name when a step has two forms, such as D-FINE's `compare_with_pytorch` and
`compare_split_with_export`. Omit `prepare_model` when nothing changes the graph.

1. `validate_source` rejects any source other than the checkpoint or official ONNX this
   conversion expects.
2. `load_model` loads the pinned checkpoint offline and fails on missing or unexpected weights.
3. `export_model` writes the upstream forward pass to ONNX.
4. Call `validate_export` from `model_utils.onnx_graph` after export, before surgery. Keep it
   inside an export step only when the export and rewrite are inseparable. It checks
   `require_onnx_opset_version(model)` (when `check_opset=True`), input and output names in order,
   static shapes, tensor dtype, self-contained weights, and any `forbidden_ops`.
5. `prepare_model` takes the file `convert` already has: the checked export, or the checkpoint
   when the rewrite runs in PyTorch. Preserve the order of graph operations. For example, if
   a cut depends on the original node names, cut before folding constants. Call `fold_constants`
   from `model_utils.onnx_graph` directly when a conversion only folds constants, as ResNet-18 does.
6. `compare_outputs` runs seeded inputs (`SEEDS`, using `synthetic_input` and `open_session` from
   `model_utils.onnx_graph`) through each graph after surgery and
   `np.testing.assert_allclose`s them against a reference the rewrite did not build. It proves
   agreement only on those inputs and outputs
   ([what a conversion check proves](../../../../docs/conversion-artifacts.md#what-a-conversion-check-proves)).
   For a cut graph, compare the matching intermediate outputs. [RF-DETR Nano](../../../../models/rf_detr_nano/scripts/convert.py)
   checks its two split graphs against the export they came from.
   Vulcan Model Convert runs on arm64, where ONNX Runtime 1.21.1 and 1.22.1 return -6e-8 instead of 0
   for the sigmoid of -18 or less. If a comparison is worse on arm64 than on x86, repeat it with
   1.23.2 before raising the tolerance.
7. The output directory must not exist. Export, rewrite and check in temporary storage, then move
   the outputs. A failed check then leaves no graph a later command could mistake for a result.

Reuse `model_utils.onnx_graph` directly ([helpers.md](helpers.md#where-code-goes)), and move
architecture- or framework-specific conversion support to
[`utils/convert_helpers.py`](convert-helpers.md). Keep `validate_source`, `load_model`, `export_model`,
`SEEDS`, tolerances, `compare_outputs` intent, `convert` and a short final `main()` visible here.

## Mistakes to avoid

```python
# Bad: the checks run on published files, so a failed check leaves a wrong graph in the output directory.
export_model(detector, output_dir / "model.onnx")
compare_outputs(detector, output_dir / "model.onnx")
```

```python
# Good: check in temporary storage and publish last.
compare_outputs(detector, cut_graph)
shutil.move(cut_graph, output_graph)
```

```python
# Bad: the opset drifts from the one deps/manifest.json sets for every model.
torch.onnx.export(model, sample, path, opset_version=17)
```

```python
# Good
torch.onnx.export(model, sample, path, opset_version=onnx_opset_version())
```

```python
# Bad: the reference runs the rewritten modules, so it checks the export, not the rewrite.
expected = rewritten_model(inputs)
```

```python
# Good: the reference is independent of the rewrite.
expected = official_model(inputs)
```

YOLO-World's reference is built from its rewritten modules, so its check covers only the export.

```python
# Bad: surgery reads back a file written only for it.
onnx.save(exported, Path(temporary) / "for_surgery.onnx")
prepared = prepare_model(Path(temporary) / "for_surgery.onnx", ...)
```

```python
# Good: pass the export that validate_export already checked.
prepared = prepare_model(exported, Path(temporary) / "prepared")
```

```python
# Bad: the line repeats the tolerance, not what was measured.
print(f"Check passed within {TOLERANCE}: {output_graph}")
```

```python
# Good. Name the reference and seeds. Include the largest difference when the check computes it.
print(f"Seeded ... check against the official ONNX passed with seeds {SEEDS.start}-{SEEDS.stop - 1}, "
      f"largest difference {largest_difference:.2e}: {output_graph}")
```

## Exceptions

- A source that is already a compiler-ready ONNX skips conversion. `compile.py` takes the
  verified file, as [ResNet-50](../../../../models/resnet_50/model.yaml) does.
- A conversion that rewrites a pinned official ONNX exports nothing and keeps the official
  opset, as [ViT-B/16](../../../../models/vit_b_16/scripts/convert.py) does.
- Upstream model code shipped only as a repository file is pinned at the checkpoint's commit and
  imported from beside the checkpoint with `importlib`
  ([SuperPoint Open](../../../../models/superpoint_open/scripts/convert.py)).
- A checkpoint the library cannot load is first rewritten in a layout it loads, as
  [Fluid Speech Pro Clean](../../../../models/fluid_speech_pro_clean/scripts/convert.py) does for NeMo.
- [Nemotron 80 ms](../../../../models/nemotron_3_5_asr_streaming_0_6b_80ms/scripts/convert.py)
  rewrites in PyTorch and publishes the runtime files its application reads.

## Failure

An existing output directory, an unexpected source or a failed comparison exits nonzero. A failed
check can leave an empty output directory: remove it and retry. CI publishes nothing from a failed
conversion.

## Checks

- `convert.py` and `surgery.py` never import `quantize.py`, so the output is the same for every
  build profile. Importing `calibration.py` for shared preprocessing makes it a conversion input
  ([workflow.md](workflow.md#boundaries-that-decide-reruns)).
- The comparison is against the upstream model, not the baseline's accuracy.
- `tests/build/test_conversion.py` covers `validate_source`, `validate_export` and the
  comparison.
- Run `scripts/run_model_conversion.sh`, then the conversion tests on its output.
- Push and run **Vulcan Model Convert** in each environment that builds the model
  ([publish a conversion](../../../../docs/conversion-artifacts.md#publish-a-conversion)).
