# `compile.py`

`compile.py` lets a reader follow the whole Model Compiler (AFE) workflow for one build profile in
one clean file: load the ONNX, quantize, check, compile and audit the MPK. Customers run it
directly. It imports the decisions it applies: `quantization_config`, and where a profile marks
regions, `apply_mixed_precision` and `require_mixed_precision` from [`quantize.py`](quantize.md),
and plain calibration arrays from [`calibration.py`](calibration.md). `quantize.py` builds the AFE
configuration and verifies post-quantization precision marks. Every other AFE import, wrapper,
execution and compile call stays here. Shared mechanics come from
`model_utils.compile` and `model_utils.fidelity` ([helpers.md](helpers.md)). Pack every non-AFE
mechanic (subprocess management, MPK byte-size tables and custom manifest checks, reference ONNX
runs, fidelity reporting, layout helpers and output packaging) into
[`utils/compile_helpers.py`](compile-helpers.md) so `compile.py` stays short and shows only the
SiMa compiler steps. For compiler options, read
[`compile.py` in the model recipe](../../../../skills/sima-compile-model/references/model-recipe.md#compilepy).
A model deployed through LLiMa uses `compile.sh` instead
([LLiMa builds](../../../references/llima-builds.md)).

## Contents

- [Interfaces](#interfaces)
- [Shape](#shape)
- [Step names](#step-names)
- [Calibration data](#calibration-data)
- [Mistakes to avoid](#mistakes-to-avoid)
- [Audit the MPK](#audit-the-mpk)
- [Exceptions](#exceptions)
- [Failure](#failure)
- [Checks](#checks)

## Interfaces

| In | Out |
|---|---|
| the [ONNX recipe command line](../../../../docs/adding-a-model.md#6-define-build-profiles), parsed by `parse_arguments(__doc__, MODEL_DIR)` | the declared component MPKs and any required runtime assets under `--output-dir/<component_id>/` |
| one `--model` per conversion output, in `conversion.outputs` order, or the pinned ONNX | `fidelity.json` when `model.yaml` declares `numerical_fidelity` |
| `--build-profile`, and `--dataset` when a component declares `calibration_samples` | exit status 0 from `raise SystemExit(main())` |

`parse_arguments` derives the compile invocation from `--build-profile`, accepts and hides the
`--compile-invocation` CI passes, and rejects one that differs. It also rejects wrong `--model`
names, a missing path and a missing `--fidelity-dataset`. Do not repeat those checks.

## Shape

The module docstring is the customer's guide: point to step 5 of `docs/getting-started.md` for
installing the checkout's tools in the Model Compiler environment, show the compile command on its
own, say what each dataset variable points to (including the minimum selection when calibration
and fidelity share a directory), and name the MPK or component folder to use next. If a local
build needs assembling, point to "Prepare a local build for inference" in
`docs/local-development.md`.

The file reads top to bottom: imports, constants, `compile_model`, its steps and the audit, then
`main` last. [YOLO26n](../../../../models/yolo26n/scripts/compile.py), one component:

```python
from afe.apis.defines import InputName, gen2_target
from afe.apis.loaded_net import load_model
from afe.core.utils import convert_data_generator_to_iterable
from afe.load.importers.general_importer import onnx_source
from sima_utils.data.data_generator import DataGenerator
from utils.compile_helpers import audit_mpk


def compile_model(source: Path, output_dir: Path, profile_id: str, dataset: Path | None) -> Path:
    """Quantize and compile the converted YOLO26n graph for one build profile and return its audited MPK."""
    parameters = component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)

    calibration_data = None
    if "calibration_samples" in parameters:
        if dataset is None:
            raise ValueError(f"{profile_id} requires --dataset: a dataset-registry archive or an equivalent directory")
        samples = prepare_calibration_data(dataset, int(parameters["calibration_samples"]))
        calibration_data = convert_data_generator_to_iterable(DataGenerator({InputName(INPUT): samples}))

    component_dir = output_dir / COMPONENT_ID
    component_dir.mkdir(parents=True, exist_ok=False)

    with temporary_build_dir() as build_dir:
        importer = onnx_source(
            str(source), shape_dict={INPUT: tuple(INPUT_SHAPE)}, layout="NCHW", flexible_batch_size=True
        )
        loaded = load_model(importer, target=gen2_target)
        quantized = loaded.quantize(
            calibration_data=calibration_data,
            quantization_config=quantization_config(parameters),
            model_name=f"{MODEL_ID}_{profile_id}",
            log_level=compiler_log_level(),
        )
        quantized.compile(output_path=str(build_dir / "mpk"), log_level=compiler_log_level())

        compiled = find_one_mpk(build_dir / "mpk")
        audit_mpk(compiled)
        archive = component_dir / compiled.name
        shutil.copyfile(compiled, archive)

    return archive


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    (model,) = arguments.models
    archive = compile_model(model, arguments.output_dir, arguments.build_profile, arguments.dataset)
    print(f"Compiled MPK: {archive}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- Print the final path in the CLI. The compiler can install a log handler before
  `basicConfig` runs and leave INFO messages hidden.
- Reuse the model's interface owner: YOLO26n imports `INPUT` and `INPUT_SHAPE` from `surgery.py`,
  [ResNet-18](../../../../models/resnet_18/model.yaml) reads them from `parameters`, and SegFormer
  defines its fixed interface in the recipe.
- `component_parameters` raises `ValidationError` for an undeclared profile or component.
- Decide calibration with `"calibration_samples" in parameters`, never the precision or component
  ID ([a condition tests the fact](../../../coding-style.md#a-condition-tests-the-fact-the-branch-depends-on)).
  A BF16 component can calibrate: [NetVLAD](../../../../models/netvlad/model.yaml)'s `w16a16`
  declares 20 samples.
- `temporary_build_dir()` holds every intermediate file and honors `RUNNER_TEMP` in CI. Only the
  audited MPK leaves it.
- Pass `log_level=compiler_log_level()` to every `quantize` and `compile` call.
- Keep each importer setting and compile option that changes the result, with its reason in a
  comment. Pass no keyword at its default and none the compiler does not read. Before deleting an
  option or a save/reload cycle that looks redundant, compile with and without it and compare the
  MPK and fidelity.
- For a profile with marks, call `apply_mixed_precision` on the loaded graph and save the result
  in the build directory for the importer. In a multi-component model, call it only for the
  component it marks. After `quantize()`, call `require_mixed_precision` from `quantize.py` to
  check the precision AFE applied, counting operations after fusion. SegFormer B0 also checks each
  AFE operation's source names against the BF16 and INT8 boundary marks in the returned graph.
  Preserve both checks.
- Measure fidelity only when `model.yaml` declares `numerical_fidelity`. `fidelity_samples` in
  `calibration.py` selects the declared samples.
  [ResNet-50](../../../../models/resnet_50/scripts/compile.py) calls `measure_fidelity` with the
  pinned ONNX and the reloaded model. Its helper runs the shared comparison and saves the report.

## Step names

Use these names when the model has the step. Omit the others.

| Name | Step |
|---|---|
| `compile_model` | the whole recipe for one build profile, in order |
| `prepare_graphs` | write the marked copy and the FP32 reference before any quantization |
| `compile_backbone`, `compile_decoder` | one component whose recipe differs from the others |
| `compile_component` | the shared steps of components that follow the same recipe |
| `audit_mpk` | check one compiled archive |

## Calibration data

`calibration.py` returns arrays. Wrap them immediately before `quantize()`, where the reader sees
which input receives which data. The code below matches each
[return value](calibration.md#return-value).

```python
# One input: an array, samples on the first axis.
data = convert_data_generator_to_iterable(DataGenerator({InputName(INPUT): samples}))

# Several inputs: a dictionary of arrays by input name.
data = convert_data_generator_to_iterable(DataGenerator({InputName(name): samples[name] for name in samples}))

# One dictionary per sample, as YOLO-World's detector takes them.
data = [{InputName(name): value for name, value in feed.items()} for feed in feeds]
```

When a later component calibrates on the outputs of an earlier one, execute the earlier component
here, pass its arrays to the host step in `calibration.py`, and wrap the result here:

```python
features, scores, boxes = execute_backbone(backbone, image)
proposals = select_top_proposals(scores, boxes)
```

## Mistakes to avoid

```python
# Bad: the wrapping is hidden in calibration.py, so the reader cannot see what quantize() receives.
calibration_data = prepare_calibration_data(dataset, sample_count, INPUT)
```

```python
# Good: calibration.py chooses the images. compile.py shows how the compiler receives them.
samples = prepare_calibration_data(dataset, sample_count)
calibration_data = convert_data_generator_to_iterable(DataGenerator({InputName(INPUT): samples}))
```

```python
# Bad: the conversion output is overwritten, so fidelity and every later build read this profile's marks.
onnx.save(apply_mixed_precision(onnx.load(source), profile_id), source)
```

```python
# Good: the marked copy lives in the build directory, as SegFormer B0 does.
graph = build_dir / "model.onnx"
onnx.save(apply_mixed_precision(onnx.load(source), profile_id), graph)
importer = onnx_source(str(graph), ...)
```

```python
# Bad: a generic helper hides the compiler steps and the MPK check behind one call.
archive = compile_and_check(loaded, calibration_data, parameters, output_dir)
```

```python
# Good: the AFE calls and archive check stay visible in compile.py.
quantized = loaded.quantize(
    calibration_data=calibration_data,
    quantization_config=quantization_config(parameters),
    model_name=f"{MODEL_ID}_{profile_id}",
    log_level=compiler_log_level(),
)
quantized.compile(output_path=str(build_dir / "mpk"), log_level=compiler_log_level())
compiled = find_one_mpk(build_dir / "mpk")
audit_mpk(compiled)
```

```python
# Bad: raw MPK manifest parsing and fidelity-report plumbing copied into compile.py hide the recipe.
with tarfile.open(compiled) as tar:
    manifest = json.loads(tar.extractfile("manifest.json").read())
    ...
```

```python
# Good: use audit_single_mla_mpk for a single-MLA archive, or put custom manifest checks (with
# read_mpk_manifest) and measure_fidelity (with compare_with_onnx and write_fidelity_report) in
# utils/compile_helpers.py.
measure_fidelity(source, quantized, profile_id, samples, output_dir)
audit_mpk(compiled)
```

```python
# Bad: AFE's intermediate files land beside the package, and an unaudited MPK is published.
quantized.compile(output_path=str(component_dir), log_level=compiler_log_level())
```

```python
# Good: compile in the build directory; only the audited archive is copied out.
quantized.compile(output_path=str(build_dir / "mpk"), log_level=compiler_log_level())
compiled = find_one_mpk(build_dir / "mpk")
audit_mpk(compiled)
shutil.copyfile(compiled, component_dir / compiled.name)
```

## Audit the MPK

Call `audit_mpk` before copying each archive into the output directory. Reuse
`audit_single_mla_mpk` or `read_mpk_manifest` from `model_utils.compile` rather than parsing tar
members directly.
`audit_single_mla_mpk(archive, *, input_bytes, output_bytes, output_kernel)` accepts only one ELF
and one MLA plugin, no host plugin, no shared object, each input once with the byte size
`input_bytes` gives, and a last plugin that runs `output_kernel` and returns `output_bytes` in
order.

- Pack `INPUT_BYTES`, `OUTPUT_BYTES`, `COMPONENT_INTERFACES`, `float32_bytes`, and `audit_mpk`
  (wrapping `audit_single_mla_mpk` or `read_mpk_manifest`) into `utils/compile_helpers.py` and
  import `audit_mpk` in `compile.py`, as [YOLO26n](../../../../models/yolo26n/scripts/compile.py),
  [ResNet-50](../../../../models/resnet_50/scripts/compile.py) and
  [D-FINE Nano](../../../../models/dfine_n/scripts/compile.py) do.

Take the interface sizes from the model's declared inputs and outputs. A pinned ONNX model such as
ResNet-50 reads the input shape from the component parameters.

## Exceptions

- **Pinned ONNX, no conversion.** [ResNet-50](../../../../models/resnet_50/scripts/compile.py)
  compiles the verified source directly and saves and reloads the quantized model before
  `compile`. Keep that cycle until a comparison shows it changes nothing.
- **Several components.** Keep the order visible in `compile_model`. Name distinct steps
  `compile_backbone` and `compile_decoder`, as in [D-FINE Nano](../../../../models/dfine_n/scripts/compile.py).
  Use a loop when the components follow the same recipe. [RF-DETR Nano](../../../../models/rf_detr_nano/scripts/compile.py)
  calibrates the decoder on the quantized backbone's outputs after CPU proposal selection.
  Both run the components in [separate processes](compile-helpers.md#child-processes) to free
  compiler memory between them. The helper starts the process, and the AFE calls stay here.
- **Own fidelity pairing.** A recipe that pairs outputs its own way writes the same schema with
  `write_fidelity_report`, or with `fidelity_report` and its own `fidelity.json`. Component
  processes that accumulate error sums can write the schema directly. For example, CLIP
  compares different numbers of images and prompts. Keep a separate count for each encoder.
- **AFE builder.** RAFT-Stereo's chained `default_quantization.with_...()` configuration stays in
  its `quantization_config` ([quantize.md](quantize.md#quantization_config)).
- **Package manifests.** Preserve ordered component IDs, all runtime files and their hashes in
  `compile-outputs.json`. Read all component parameters together when decisions span components.
  Nemotron 80 ms packages CPU graphs beside the encoder MPK. Their ONNX Runtime quantization is
  [`quantize_cpu_graph`](quantize.md#quantize_cpu_graph) in `quantize.py`, and `compile.py` shows the call.

## Failure

Preserve guards against a compiler `SystemExit` that exits successfully without an MPK, and check
every expected archive before reporting success. An undeclared profile, a missing calibration
dataset, a precision mismatch after `quantize()`, anything other than one MPK in the output
directory, or a failed audit stops the compile with the value it rejected. If the published graph
needs a change, fix it in [`surgery.py`](surgery.md).

## Checks

- Read `compile_model` top to bottom: load, quantize, check, compile and audit appear in that
  order. `grep -nE "InputName|DataGenerator|\.execute\(|\.quantize\(" models/<id>/scripts -r` finds
  the direct calls. Check that only `compile.py` and `quantize.py` use compiler APIs.
  [Compile helpers](compile-helpers.md) may pass a model to the shared fidelity comparison.
- `tests/build/test_compile.py` checks that each declared profile is read, an undeclared one is
  rejected, and, where profiles differ in calibration, the method and data that reach
  `quantize()`, as [YOLO26n's compile tests](../../../../models/yolo26n/tests/build/test_compile.py)
  do.
- Compile each affected profile and run `model-registry verify-artifact` on each MPK
  ([qualify locally](../../../../docs/local-development.md)). Report the venue and compiler
  version, and name any profile not compiled as `not verified`.
- Check the [compile inputs](../../../rules.md#stages-and-fingerprints) before predicting reruns.
