# `convert.py`

`convert.py` is the one entry point to the compiler-ready model. It exports the upstream forward
pass, hands the export to `surgery.py`, checks the result and publishes the files
`conversion.outputs` declares. [`rules.md` "Conversion"](../../../rules.md#conversion) owns what
it may export and where every rewrite goes;
[what `convert.py` exports](../../../../docs/conversion-artifacts.md#what-convertpy-exports)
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

```python
from model_utils.convert import fetch_source, parse_arguments


def convert(source: Path, output_dir: Path) -> list[Path]:
    model = load_model(source)
    with tempfile.TemporaryDirectory(prefix=f"{MODEL_ID}-") as temporary:
        exported = export_model(model, Path(temporary) / "export.onnx")
        validate_export(exported)

        prepared = prepare_model(exported, Path(temporary) / "prepared")  # only with surgery.py
        compare_outputs(model, prepared)

        return move_outputs(prepared, output_dir)


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)
```

Keep `validate_source`, `convert` and `main`, which CI checks
([names CI checks](workflow.md#names-ci-checks)). The other names are the preferred ones: adapt
them only when the step differs, and omit `prepare_model` when nothing changes the graph. Use shared mechanics
only when behavior matches ([helpers.md](helpers.md)).

1. `validate_source` rejects any source other than the checkpoint or official ONNX this
   conversion expects.
2. `validate_export` checks the written file: `require_onnx_opset_version(model)`, input and
   output names in order, float dtypes, static shapes, and every tensor inside the file.
3. `prepare_model` takes the file `convert` already has: the checked export, or the checkpoint
   when the rewrite runs in PyTorch.
4. `compare_outputs` runs seeded inputs (`SEEDS`) through each graph after surgery and
   `np.testing.assert_allclose`s them against a reference the rewrite did not build. It proves
   agreement only on those inputs and outputs
   ([what a conversion check proves](../../../../docs/conversion-artifacts.md#what-a-conversion-check-proves)).
   For a cut graph, compare the matching intermediate outputs. [RF-DETR Nano](../../../../models/rf_detr_nano/scripts/convert.py)
   checks its two split graphs against the export they came from.
5. The output directory must not exist. Work in a temporary directory and move the outputs after
   the checks, or create it with `exist_ok=False` and check in place, as
   [DenseNet-121](../../../../models/densenet_121/scripts/convert.py) does.

## Mistakes to avoid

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
# Good, as models/vit_b_16 prints it.
print(f"Seeded ... check against the official ONNX passed with seeds {SEEDS.start}-{SEEDS.stop - 1}, "
      f"largest difference {largest_difference:.2e}: {output_graph}")
```

## Exceptions

- A source that is already a compiler-ready ONNX skips conversion; `compile.py` takes the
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
check can leave files behind: discard the directory and retry in a new one. CI publishes nothing
from a failed conversion.

## Checks

- `convert.py` and `surgery.py` never import `quantize.py`, so the output is the same for every
  build profile. Importing `calibration.py` for shared preprocessing makes it a conversion input
  ([workflow.md](workflow.md#boundaries-that-decide-reruns)).
- The comparison is against the upstream model, not the FP32 baseline's accuracy.
- `tests/build/test_conversion.py` covers `validate_source`, `validate_export` and the
  comparison.
- Run `scripts/run_model_conversion.sh`, then the conversion tests on its output.
- Push and run **Vulcan Model Convert** in each environment that builds the model
  ([publish a conversion](../../../../docs/conversion-artifacts.md#publish-a-conversion)).
