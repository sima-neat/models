# `calibration.py`

`calibration.py` shows which representative data the compiler calibrates on and how it is
preprocessed, so a reader can inspect or swap it. It owns calibration sample selection, the host
preprocessing the compiled model expects, and each host step between components, such as
RF-DETR's `select_top_proposals`. [`compile.py`](compile.md) imports `prepare_calibration_data`
and, when `model.yaml` declares `numerical_fidelity`, `fidelity_samples`. Accuracy, the FP32
baseline, tests and sometimes `surgery.py` import its preprocessing on a host, so the module loads
without the compiler.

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
| `prepare_calibration_data(dataset, sample_count, input_name)`: the dataset, sample count and graph input name | calibration data ready for AFE `quantize()` |
| encoded images or other samples, for host callers | preprocessed arrays in the layout the compiled model expects |
| component outputs, for a host step between components | the next component's inputs |

`compile.py` passes `input_name`, so `calibration.py` need not import `surgery.py`, which imports
`onnx`. Add an argument only for something `compile.py` holds and the selection needs, such as
LightStereo's seed or YOLO-World's text graph. `sample_count` stays at 20 or fewer per component
([`rules.md` "Compile"](../../../rules.md#compile)). Only components that declare
`calibration_samples` call it, and a BF16 component may. CI requires at least one of
`prepare_calibration_data`, `preprocess_image` or `fidelity_samples`
([names CI checks](workflow.md#names-ci-checks)); which ones the model needs is a review decision.

## Shape

1. List the samples, for images with `image_names(dataset, IMAGE_SUFFIXES)` from
   `model_inputs.images`. Count each image path once, even when a tar archive repeats it.
   Check the actual archive layout and the accuracy split. Prefer a
   dedicated calibration split when one exists. For recursive input, check every parent folder.
   `cal2017/part/a.jpg` belongs to `cal2017` even though its immediate parent is `part`.
   Apply the minimum sample count to the selected pool. If only validation data is available,
   document any overlap with scored samples. Overlap alone is no reason to reject the input.
2. Draw with `random.Random(<seed>)` and keep the sampling order. Comment why that split and seed.
3. Read the chosen samples, for images with `read_images` from the same module.
4. Preprocess as the compiled model expects, skipping what the model does natively. State input
   names, shapes, layout, dtype and normalization, and where the ONNX layout differs from what AFE
   receives.
5. `prepare_calibration_data` wraps the batch for AFE.

[RF-DETR Nano](../../../../models/rf_detr_nano/scripts/calibration.py) accepts nested
folders. Its selector checks `CALIBRATION_SPLIT in PurePosixPath(name).parent.parts`
and falls back to all images if it finds no calibration images.

[YOLO26n](../../../../models/yolo26n/scripts/calibration.py) expects a flat split.
It reads images directly inside `cal2017/` and ignores other folders:

```python
# Calibration draws only from cal2017, so no scored val2017 image calibrates the model.
CALIBRATION_SPLIT = "cal2017"
CALIBRATION_SEED = 20260930


def calibration_names(dataset: Path, count: int) -> list[str]:
    """Return a seeded sample of the dataset's cal2017 images, in sampling order."""
    names = image_names(dataset, IMAGE_SUFFIXES)
    names = [name for name in names if PurePosixPath(name).parent.name == CALIBRATION_SPLIT]
    if count < 1 or len(names) < count:
        raise ValueError(f"cannot select {count} calibration images from {len(names)} {CALIBRATION_SPLIT} images")
    return random.Random(CALIBRATION_SEED).sample(names, count)


def prepare_calibration_data(dataset: Path, sample_count: int, input_name: str) -> Iterable[dict]:
    """Return the seeded cal2017 images as AFE calibration data for the named input."""
    from afe.apis.defines import InputName
    from afe.core.utils import convert_data_generator_to_iterable
    from sima_utils.data.data_generator import DataGenerator

    samples = calibration_images(dataset, sample_count)
    return convert_data_generator_to_iterable(DataGenerator({InputName(input_name): samples}))
```

## Mistakes to avoid

```python
# Bad: the selection depends on whatever else used the global generator, and sorting reorders it.
random.seed(CALIBRATION_SEED)
return sorted(random.sample(names, count))
```

```python
# Good
return random.Random(CALIBRATION_SEED).sample(names, count)
```

```python
# Bad: `import calibration` now fails on a host without the compiler.
from afe.apis.defines import InputName
```

```python
# Good: import AFE and sima_utils inside prepare_calibration_data, as above.
```

## Exceptions

- When conversion needs the same preprocessing, `surgery.py` or `convert.py` imports it from
  here, as [CLIP ViT-B/16](../../../../models/clip_vit_b_16/scripts/surgery.py) and
  [LightGlue](../../../../models/lightglue_sima/scripts/surgery.py) do. `calibration.py` is then
  a conversion input too ([helpers.md](helpers.md#sharing-across-stages)).
- A model with several inputs builds one `DataGenerator` entry per input name.
- A later component calibrates on real outputs of the components before it, after any host step
  between them. Whether those come from the quantized or the FP32 graphs is the model's choice,
  stated in its docstring:
  - [RF-DETR Nano](../../../../models/rf_detr_nano/scripts/compile.py) runs the quantized
    backbone, so the decoder calibrates on the features and proposals it will receive. The run
    stays in `compile.py` and the host step lives here.
  - [EdgeTAM](../../../../models/edgetam/scripts/calibration.py) tracks clips with the FP32
    graphs and calibrates every component on that run, so the memory attention sees memory banks
    built over many frames.
- `fidelity_samples(dataset)` selects what `numerical_fidelity.selection` in `model.yaml` names,
  which may differ from the calibration split or seed on purpose. Keep the separation and say why.
- A reader of non-image files skips names that start with `._`: macOS tar writes them beside a
  file, and they hold no sample.
- `inference.py` runs alone and never imports `calibration.py`. A copy there names the function it
  matches in its docstring:
  `"""calibration.select_top_proposals, without the Pillow import inference.py cannot load."""`.

## Failure

Too few samples fail with both counts. A copy that drifts from `calibration.py` changes what the
benchmark measures without recompiling, so every copy needs an exact parity test.

## Checks

- `import calibration` succeeds on a host without AFE
  ([host imports](workflow.md#host-imports-stay-compiler-free)). Test the benchmark with only its
  stage's dependencies, even when the development environment also has ONNX or Torch.
- Each copy outside `calibration.py` has a parity test against it.
- A host step between components has a test with exact expected values, such as RF-DETR's
  `test_top_proposals_keep_equal_scores_in_order`.
- `calibration.py` is a compile input: an edit, even to a comment, recompiles every build.
