# `calibration.py`

`calibration.py` shows which representative data the compiler calibrates on and how it is
preprocessed, so a reader can inspect or swap it. It owns calibration sample selection, the host
preprocessing the compiled model expects, and each host step between components, such as
RF-DETR's `select_top_proposals`. It returns plain NumPy data and contains no Model Compiler (AFE)
import, wrapper or type. [`compile.py`](compile.md) imports `prepare_calibration_data`, wraps the
arrays for AFE, and imports `fidelity_samples` when `model.yaml` declares `numerical_fidelity`.
Accuracy, the FP32 baseline, tests and sometimes `surgery.py` import the preprocessing on a host.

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
| `prepare_calibration_data(dataset, sample_count)`: the dataset and sample count | one array for a single input, or named arrays for several ([return value](#return-value)) |
| encoded images or other samples, for host callers | preprocessed arrays in the layout the compiled model expects |
| component outputs, for a host step between components | the next component's inputs |

Add an argument only for something `compile.py` holds and the samples need, such as LightStereo's
seed or the prompt vectors `compile.py` computed for YOLO-World. `sample_count` stays at 20 or fewer
per component ([`rules.md` "Compile"](../../../rules.md#compile)). Only components that declare
`calibration_samples` call it, and a BF16 component may. CI requires at least one of
`prepare_calibration_data`, `preprocess_image` or `fidelity_samples`
([names CI checks](workflow.md#names-ci-checks)). Which ones the model needs is a review decision.

Use these names when the model has the step:

| Name | Step |
|---|---|
| `calibration_names` | choose the samples, in sampling order |
| `preprocess_image` | turn one encoded image into the model input |
| `prepare_calibration_data` | choose, read and preprocess, and return the arrays |
| `fidelity_samples` | choose and prepare the samples `numerical_fidelity` declares |

### Return value

Return the simplest form that holds the data. `compile.py` owns the input names of a single-input
graph and every wrapper ([wrapping](compile.md#calibration-data)).

| Component | Return | Example |
|---|---|---|
| one input | one array, samples on the first axis | YOLO26n's NHWC image batch |
| several inputs | a dictionary of arrays by input name, all with the same sample count | SuperGlue Outdoor's keypoints, scores and descriptors |
| each sample needs its own feed | an iterable of dictionaries, one per sample | YOLO-World's image with the shared prompt vectors |

## Shape

Follow [`coding-style.md`](../../../coding-style.md#every-script) for docstrings and comments, and
[host imports](workflow.md#host-imports-stay-compiler-free) so `calibration.py` stays free of `afe`
and `sima_utils`.

1. List the samples, for images with `image_names(dataset, IMAGE_SUFFIXES)` from
   `model_inputs.images`. Count each image path once, even when a tar archive repeats it.
   Check the actual archive layout and the accuracy split. Prefer a
   dedicated calibration split when one exists. For recursive input, check every parent folder.
   `cal2017/part/a.jpg` belongs to `cal2017` even though its immediate parent is `part`.
   Apply the minimum sample count to the selected pool. If only validation data is available,
   document any overlap with scored samples. Overlap alone is no reason to reject the input.
2. Draw with `random.Random(<seed>)` and keep the sampling order. Comment why that split and seed.
3. Read the chosen samples, for images with `read_images` from the same module.
4. Preprocess as the compiled model expects, skipping what the model does natively. State the
   shape, layout, dtype and normalization, and where the layout differs from the ONNX input.
   Round a letterbox as Neat does. Core 0.6.2 rounds the side that does not fill the input up for
   a centered letterbox, and to the nearest pixel for a top-left one, where 640×427 becomes
   1199×800 in an 800×1344 input.
   In a loop over many small arrays, avoid operations that call a threaded BLAS, such as
   `np.einsum(..., optimize=True)`. With NumPy 1.26 on a loaded host, one 7×7 region pool
   took 223 ms that way and 1.4 ms as two plain `einsum` calls (Faster R-CNN).
5. Return the arrays. Stop there: names for a single input, `DataGenerator` and every other
   compiler type belong to `compile.py`.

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
    names = image_names(dataset, IMAGE_SUFFIXES)
    names = [name for name in names if PurePosixPath(name).parent.name == CALIBRATION_SPLIT]
    if count < 1 or len(names) < count:
        raise ValueError(f"cannot select {count} calibration images from {len(names)} {CALIBRATION_SPLIT} images")

    return random.Random(CALIBRATION_SEED).sample(names, count)


def prepare_calibration_data(dataset: Path, sample_count: int) -> np.ndarray:
    """Return the seeded cal2017 images as one NHWC float32 batch (channels-last for the compiler)."""
    names = calibration_names(dataset, sample_count)
    images = read_images(dataset, names)

    return np.stack([preprocess_image(images[name]) for name in names])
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
# Bad, even with the imports inside the function: a reader who only wants the data meets the compiler,
# and a host test cannot call the function.
def prepare_calibration_data(dataset, sample_count, input_name):
    from afe.apis.defines import InputName
    from sima_utils.data.data_generator import DataGenerator

    return DataGenerator({InputName(input_name): load_images(dataset, sample_count)})
```

```python
# Good: SuperGlue Outdoor's pairs as one array per matcher input, which a host test can check.
def prepare_calibration_data(dataset: Path, sample_count: int) -> dict[str, np.ndarray]:
    with opened(dataset) as root:
        pairs = seeded_pairs(root)
        if len(pairs) < sample_count:
            raise ValueError(f"calibration requires {sample_count} pairs, the dataset has {len(pairs)}")
        stacked = [[*image_inputs(root, name0), *image_inputs(root, name1)] for name0, name1 in pairs[:sample_count]]

    return {name: np.concatenate([inputs[index] for inputs in stacked]) for index, name in enumerate(INPUT_SHAPES)}
```

```python
# Bad: calibration runs the quantized graph, so the compile order is split between two files.
features, scores, boxes = quantized_backbone.execute(inputs=inputs, use_jax=True)
```

```python
# Good, in RF-DETR's compile.py: run the component there and pass its arrays to the host step.
features, scores, boxes = execute_backbone(backbone, image)
proposals = select_top_proposals(scores, boxes)
```

## Exceptions

- When conversion needs the same preprocessing, `surgery.py` or `convert.py` imports it from
  here, as [CLIP ViT-B/16](../../../../models/clip_vit_b_16/scripts/surgery.py) and
  [LightGlue](../../../../models/lightglue_sima/scripts/surgery.py) do. `calibration.py` is then
  a conversion input too ([helpers.md](helpers.md#sharing-across-stages)).
- A later component calibrates on real outputs of the components before it, after any host step
  between them. Whether those come from the quantized or the FP32 graphs is the model's choice,
  stated in its docstring:
  - [RF-DETR Nano](../../../../models/rf_detr_nano/scripts/compile.py) runs the quantized
    backbone, so the decoder calibrates on the features and proposals it will receive. The run
    stays in `compile.py` and the host step, `select_top_proposals`, lives here.
  - [EdgeTAM](../../../../models/edgetam/scripts/calibration.py) tracks clips with the FP32
    graphs and calibrates every component on that run, so the memory attention sees memory banks
    built over many frames. ONNX Runtime runs the converted graphs here, which needs no compiler.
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

- `grep -nE "(from|import) (afe|sima_utils)|InputName|DataGenerator" calibration.py` prints nothing.
  The shared interface test rejects the imports. The other two names catch a wrapper left behind.
- A host test calls `prepare_calibration_data` on a small dataset and checks shape, dtype, order and
  count.
- `import calibration` succeeds on a host without AFE
  ([host imports](workflow.md#host-imports-stay-compiler-free)). Test the benchmark with only its
  stage's dependencies, even when the development environment also has ONNX or Torch.
- Each copy outside `calibration.py` has a parity test against it.
- A host step between components has a test with exact expected values, such as RF-DETR's
  `test_top_proposals_keep_equal_scores_in_order`.
- `calibration.py` is a compile input: an edit, even to a comment, recompiles every build.
