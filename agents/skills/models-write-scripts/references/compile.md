# `compile.py`

`compile.py` lets a reader follow the whole Model Compiler (AFE) workflow for one build profile in
one file: load the ONNX, quantize, check, compile and audit the MPK. Customers run it directly. It
imports the decisions it applies: `quantization_config` and, where a profile marks regions,
`apply_mixed_precision` from [`quantize.py`](quantize.md), and `prepare_calibration_data` from
[`calibration.py`](calibration.md). The AFE calls stay here. Shared mechanics come from
`model_utils.compile` and `model_utils.fidelity` ([helpers.md](helpers.md)). For compiler options,
read [`compile.py` in the model recipe](../../../../skills/sima-compile-model/references/model-recipe.md#compilepy).
A model deployed through LLiMa uses `compile.sh` instead
([LLiMa builds](../../../references/llima-builds.md)).

## Contents

- [Interfaces](#interfaces)
- [Shape](#shape)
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

The file reads top to bottom: imports, constants, `compile_model`, `main`, then the audit and other
support. [YOLO26n](../../../../models/yolo26n/scripts/compile.py), one component:

```python
def compile_model(source: Path, output_dir: Path, profile_id: str, dataset: Path | None) -> Path:
    """Quantize and compile the converted YOLO26n graph for one build profile and return its audited MPK."""
    parameters = component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)

    calibration_data = None
    if "calibration_samples" in parameters:
        if dataset is None:
            raise ValueError(f"{profile_id} requires --dataset: a dataset-registry archive or an equivalent directory")
        calibration_data = prepare_calibration_data(dataset, int(parameters["calibration_samples"]), INPUT)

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
  component it marks. After `quantize()`, check the precision AFE applied, counting operations
  after fusion. SegFormer B0 also checks each AFE operation's source names against the BF16 and
  INT8 boundary marks in the returned graph. Preserve both checks.
- Measure fidelity only when `model.yaml` declares `numerical_fidelity`. `fidelity_samples` in
  `calibration.py` selects the declared samples.
  [ResNet-50](../../../../models/resnet_50/scripts/compile.py) compares the unmarked ONNX with the
  reloaded candidate in `main`, then writes the report.

### Mistakes to avoid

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

The model states its acceptance criteria in `compile.py`; `model_utils.compile` holds the
mechanics. `read_mpk_manifest` returns an archive's member names and manifest.
`audit_single_mla_mpk(archive, *, input_bytes, output_bytes, output_kernel)` accepts only one ELF
and one MLA plugin, no host plugin, no shared object, each input once with the byte size
`input_bytes` gives, and a last plugin that runs `output_kernel` and returns `output_bytes` in
order.

- A network that runs on one MLA segment calls `audit_single_mla_mpk` with its own interface and
  kernel. [YOLO26n's `audit_mpk`](../../../../models/yolo26n/scripts/compile.py) passes
  `output_kernel="pass_through"`, as every detector with that layout does.
  [ResNet-50](../../../../models/resnet_50/scripts/compile.py) and the other classifiers pass
  `dequantization_transform` for `w8a8` and `cast_transform` otherwise.
- Any other layout, such as several segments, host stages or a split output, reads the manifest
  with `read_mpk_manifest` and checks its own segment count, host plugins and interface here.

Take the interface sizes from the model's declared inputs and outputs. A pinned ONNX model such as
ResNet-50 reads the input shape from the component parameters.

## Exceptions

- **Pinned ONNX, no conversion.** [ResNet-50](../../../../models/resnet_50/scripts/compile.py)
  compiles the verified source directly and saves and reloads the quantized model before
  `compile`. Keep that cycle until a comparison shows it changes nothing.
- **Several components.** [RF-DETR Nano](../../../../models/rf_detr_nano/scripts/compile.py) runs
  each phase in a `multiprocessing.get_context("spawn")` process so the compiler frees memory
  between components, and calibrates the decoder on the quantized backbone's outputs after the
  host proposal selection in `calibration.py`. Keep that sequence visible in `compile_model`; a
  local `utils/compile_helpers.py` may hold the process and temporary-file management.
- **Own fidelity pairing.** A recipe that pairs outputs its own way writes the same schema with
  `write_fidelity_report`, or with `fidelity_report` and its own `fidelity.json`. Component
  processes that accumulate error sums can write the schema directly.
- **AFE builder.** RAFT-Stereo's chained `default_quantization.with_...()` configuration stays in
  its `quantization_config` ([quantize.md](quantize.md#quantization_config)).
- **Package manifests.** Preserve ordered component IDs, all runtime files and their hashes in
  `compile-outputs.json`. Read all component parameters together when decisions span components.
  Nemotron 320 ms packages CPU graphs beside the encoder MPK; keep their ONNX Runtime quantization
  in `quantize.py` and show the call in `compile.py`.

## Failure

Preserve guards against a compiler `SystemExit` that exits successfully without an MPK, and check
every expected archive before reporting success. An undeclared profile, a missing calibration
dataset, a precision mismatch after `quantize()`, anything other than one MPK in the output
directory, or a failed audit stops the compile with the value it rejected. If the published graph
needs a change, fix it in [`surgery.py`](surgery.md).

## Checks

- Read `compile_model` top to bottom: load, quantize, check, compile and audit appear in that
  order, and no AFE call hides in another file.
- `tests/build/test_compile.py` checks that each declared profile is read, an undeclared one is
  rejected, and, where profiles differ in calibration, the method and data that reach
  `quantize()`, as [YOLO26n's compile tests](../../../../models/yolo26n/tests/build/test_compile.py)
  do.
- Compile each affected profile and run `model-registry verify-artifact` on each MPK
  ([qualify locally](../../../../docs/local-development.md)). Report the venue and compiler
  version, and name any profile not compiled as `not verified`.
- Check the [compile inputs](../../../rules.md#stages-and-fingerprints) before predicting reruns.
