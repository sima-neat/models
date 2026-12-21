# Model recipe

The Models repository keeps one folder per model with every script that converts,
compiles, and measures it. CI runs the same scripts to produce the numbers on the
[Model Browser](https://developer.sima.ai/models/), so your rebuild of a published
model can match its results. A recipe laid out the same way pins every input and
keeps every rewrite in code, so another person can rebuild it.

The public pages hold the full rules:

| Page | It covers |
| --- | --- |
| [Getting started](https://github.com/sima-neat/models/blob/main/docs/getting-started.md) | reproducing one published model, step by step |
| [Define the model contract](https://github.com/sima-neat/models/blob/main/docs/adding-a-model.md) | the folder, input pins, build profiles, and the `compile.py` interface |
| [Converted ONNX artifacts](https://github.com/sima-neat/models/blob/main/docs/conversion-artifacts.md) | what `convert.py` exports and what belongs in `surgery.py` |
| [Qualify locally](https://github.com/sima-neat/models/blob/main/docs/local-development.md) | validating, fetching, compiling, and checking MPKs |
| [`model.yaml` reference](https://github.com/sima-neat/models/blob/main/docs/metadata-schema.md) | every `model.yaml` field |

## The path every model takes

```text
model.yaml pins the official checkpoint or ONNX
  -> convert.py exports or loads ONNX, calling surgery.py when a rewrite is needed
  -> convert.py checks the graphs and writes the files ready for the compiler
  -> compile.py quantizes those graphs as they are, writes one MPK per component
  -> performance.py and accuracy.py measure the MPKs on a DevKit
```

For a new recipe, compare each graph with a reference independent of the
rewrite, such as the official model or an export checked against it. For an
existing recipe, check which outputs and reference the converter uses.

- YOLO-World compares its ONNX graphs with the rewritten PyTorch modules it
  exported. A mistake in the rewrite can affect both sides and pass this check.
- Nemotron 3.5 ASR Streaming compares only its encoder graph with the official
  streaming encoder. The conversion does not compare the predictor or joiner
  with the official model on the pinned checkpoint.

`convert.py` is the one script that makes the official model ready for the
compiler. `compile.py` never rewrites a graph, exports one, or loads a
checkpoint. A model that pins an ONNX file that compiles as it is, under
`compilation.source`, has no `convert.py` and starts at `compile.py`.

## The folder

The folder name is the model ID, in lowercase snake case. `model.yaml` does not
repeat it.

```text
models/<model-id>/
  model.yaml                      # the model's only configuration file
  scripts/
    convert.py                    # only when model.yaml declares a conversion
    requirements-convert.txt      # required with convert.py
    surgery.py                    # only when the recipe rewrites the graph
    calibration.py                # a helper: model-specific calibration or shared code
    compile.py                    # compile stage: writes one MPK per component
    performance.py                # performance stage, when model.yaml declares performance
    accuracy.py                   # accuracy stage, when model.yaml declares accuracy
  tests/                          # the model's tests
```

Put every model-specific setting in `model.yaml`, not in separate configuration
files. Keep board-only code inside `performance.py` or `accuracy.py`. For ONNX,
every `.py` or `.sh` file under `scripts/` except `convert.py`, `performance.py`,
`accuracy.py`, `baseline_accuracy.py` and `fp32_baseline_accuracy.py` is a compile
input. A change to a helper therefore recompiles the model, even when only
`accuracy.py` imports it.

## `model.yaml`

`model.yaml` declares everything the scripts use:

| Field | What it holds |
| --- | --- |
| `upstream` | the official model's `repository` and `revision` |
| `license` | the source model's license: `spdx`, `redistribution`, and `attribution` |
| `conversion.source` | the checkpoint or official ONNX `convert.py` downloads, with its SHA-256 and size |
| `conversion.outputs` | the files `convert.py` writes, `[model.onnx]` by default |
| `compilation` | the source's `format` (`onnx` or `huggingface`), its pinned `source` (or `conversion`), and the `components` in run order |
| `calibrations` | the dataset archives build profiles calibrate on |
| `build_profiles` | the variants you can build, with each component's compiler `parameters` |
| `numerical_fidelity` | optional quantized-versus-source comparison during compilation, before the MLA compile |
| `accuracy`, `performance` | the DevKit stages the model declares |
| `reference_metrics` | the scores the official model publishes |

### Pin every input

Every source file carries its SHA-256 and byte count, so everyone starts from
the same bytes. Prefer a Hugging Face checkpoint pinned to a full commit. Use
another approved form only when Hugging Face does not have the checkpoint, and
say why in a comment in `model.yaml`:

| Host | Form |
| --- | --- |
| Hugging Face | `hf://models/<owner>/<repository>@<commit>/<file>`, with the full 40-character commit |
| GitHub | `https://github.com/<owner>/<repository>/releases/download/<tag>/<file>`, a release file of a public repository |
| GitHub raw files | `https://raw.githubusercontent.com/<owner>/<repository>/<commit>/<file>`, with the full 40-character commit |
| OpenMMLab | `https://download.openmmlab.com/<project>/<version>/<config>/<name>-<hash>.pth`, a released checkpoint whose name ends with the first 8 hex digits of its SHA-256 |
| Meta AI Research | `https://dl.fbaipublicfiles.com/<project>/[<folders>/]<name>.pth`, a checkpoint released with a paper, under a lowercase project folder, for projects that publish their weights only there |

No commit or hash addresses a GitHub release file or a Meta AI Research
checkpoint, so its owner can replace or delete it, and only `conversion.source`
pins one. Mutable branches, `releases/latest`, credentials, query parameters,
and fragments are rejected. Record each hash from the exact bytes:

```bash
shasum -a 256 /path/to/model.onnx
wc -c < /path/to/model.onnx
```

A source is one file, or a file set with the `main_file` the recipe opens:

```yaml
compilation:
  format: onnx
  source:
    uri: hf://models/owner/repo@0123456789abcdef0123456789abcdef01234567/model.onnx
    sha256: <SHA-256 of model.onnx>
    size_bytes: 123456
```

### Build profiles

A build profile is one variant users can select. It gives every component's
compiler parameters, keyed by component ID. A single-component model has one
component, `model`:

```yaml
build_profiles:
  w8a8:
    calibration_dataset: coco-2017-cal
    components:
      model:
        parameters: {precision: w8a8}
```

Name a profile by the precision token of each component, in component order,
with a repeated token written once: `w8a8`, `w16a16`, or `w8a8_w16a16` for an
INT8 backbone followed by a BF16 decoder. `mixed` follows a component's token
when some of its operations run above that precision, as in RF-DETR Nano's
`w8a8_mixed_w16a16`. The recipe maps `parameters.precision` to compiler
settings, and the target is `modalix`. A profile commented out in `model.yaml`
is not supported, and the comment above it gives the reason.
`model-registry validate` rejects a declared profile whose expected accuracy
falls more than 8% below the model's reference score, so `model.yaml` comments
such a profile out with its measured gap.
`model.yaml` names no compiler version.

### Datasets

Each stage pins the dataset archive it uses with its `id`, `variant`, `sha256`,
and `size_bytes`. An archive goes by its source ID, `<id>-<variant>`, such as
`coco-2017-val`. A build profile names its calibration with
`calibration_dataset`.

## `convert.py`

`convert.py` exports the official model as it is: its forward pass at the input
shape the package ships, from the model's input to the final outputs the package
keeps. It may simplify the ONNX with `onnxsim.simplify`, including constant
folding, when that keeps the same inputs, outputs, and computation. It then
calls `surgery.py` and publishes the graphs after surgery.

- It receives `--conversion <entry>` and `--output-dir <directory>`, and writes
  `model.onnx` there, or the files `conversion.outputs` names. The output
  directory must not exist.
- YOLO26n's `convert.py` downloads its checkpoint, checks it against the SHA-256
  in `model.yaml`, and exports it. It then cuts the export with `surgery.py` and
  compares the cut graph with the official PyTorch model on ten seeded random
  inputs.
- It exports at the ONNX opset `deps/manifest.json` sets as `onnx.opset`, which it
  reads with `onnx_opset_version()` from `model_registry.dependencies`, and checks
  the written file with `require_onnx_opset_version(model)`. The repository exports at
  opset 17, because the [operator database](operator_database.md) supports `ReduceL1`,
  `ReduceLogSum`, `ReduceLogSumExp`, and `ReduceSumSquare` only up to opset 17, where
  their axes are an attribute.
- A PyTorch `max_pool2d` on an unbatched `[C, H, W]` tensor exports an ONNX
  `MaxPool` whose input lacks the batch axis, and ONNX shape inference cannot type
  its output, so the export ends with a symbolic dimension. Pool a `[N, C, H, W]`
  tensor: add the axis before the pool and remove it after, as SuperPoint Open's
  `convert.py` does around its NMS.
- When the official model is an ONNX graph that needs a rewrite,
  `conversion.source` pins that graph, and `convert.py` passes it to `surgery.py`
  without an export. The published graph keeps the official opset. ViT-B/16
  fuses its attention projections this way.
- Conversions use seeded inputs for numerical checks because they have no dataset.
  Read the last line for the check that passed and the first output path.
- Check the conversion command's exit status before using any file in `--output-dir`.
  Some converters write the graph before checking it. On failure, discard the
  outputs and retry in a new directory. On success, keep any external data file,
  such as `model.onnx.ext`, beside its ONNX graph so the loader can find it.
- tf2onnx numbers the constants it folds differently on each run, and records
  the source file's path in the graph's `doc_string`. Two conversions of one
  TFLite file then differ in bytes, and each new conversion recompiles every
  build of the model. Rename the initializers in order of first use and clear
  the doc strings, as BlazePose GHUM Heavy's `convert.py` does in
  `name_constants`. Two conversions then write the same file.
- `requirements-convert.txt` pins every package `convert.py` and `surgery.py`
  import, because the conversion environment comes from that file.
  `requirements-convert-nodeps.txt` optionally pins packages to install without
  their dependencies.

`scripts/run_model_conversion.sh <model-dir> default <output-dir>` runs it in a
fresh Python 3.12 environment. `default` names the model's one conversion.

### Conversion outputs

`conversion.outputs` lists every file the conversion publishes. The first name
ends in `.onnx`. Further graphs and `.json`, `.npy`, or `.npz` files may follow.
A file the package ships that only the official model can produce, such as a
tokenizer, a token table, or the arrays of an audio frontend, is a conversion
output under the name the package ships it with:

```yaml
conversion:
  outputs: [model.onnx, predictor.onnx, joiner.onnx, tokenizer.json, processor_config.json, frontend.npz, runtime_config.json]
```

In `convert.py` and build tests, read the output names with `conversion_outputs()`.
Pass one `--model` per output to `compile.py` in any order. `parse_arguments`
checks the file names and returns the paths in `conversion.outputs` order.
When renaming an output, update `conversion.outputs` and any scripts or tests
that use the old name. Check where the application opens packaged files such
as `tokenizer.json` by name. Then run the conversion again.

A published graph does not depend on a build profile. When a build profile needs
a structurally different graph, the conversion publishes both, and `compile.py`
picks one from the profile's parameters.

## `surgery.py`

Every other change made for the compiler belongs in `surgery.py`, even one that
leaves the results exactly the same. That includes a cut: an export that ends at
an inner tensor, such as the raw heads before the official decode step, or one
that starts after an official step. This split keeps the export comparable
with the official model.

- `surgery.py` is a module `convert.py` imports, with no command line. Its
  entry point, `prepare_model`, writes into a temporary directory of
  `convert.py` and returns the files it wrote. YOLO26n's surgery cuts the graph
  at its raw detection heads, before the box decode. A model without
  `surgery.py` publishes the export as it is.
- When surgery edits an ONNX graph, `convert.py` exports first and passes the
  export to `prepare_model`. When surgery rewrites the model in PyTorch,
  `convert.py` passes the checkpoint, and `prepare_model` rewrites the model and
  exports the graphs. Either way `convert.py` hands over the file it already has
  and writes no intermediate file only for `surgery.py` to read back.
- A value that fixes the exported graph's shapes, such as a streaming chunk
  size, is a constant in `surgery.py`, not a build parameter, because the
  published graph cannot depend on a build profile.
- Precision marks that depend on the build profile, such as the operations a
  mixed profile runs in BF16, are a compile step. `compile.py` applies them to
  a copy of the published graph in its temporary directory. A module that holds
  only such marks is `precision.py`, not `surgery.py`.
- When the application runs a file on the CPU that the conversion published,
  such as a tokenizer or lookup tables, `compile.py` copies it under the
  profile's output directory and lists each `path` and `sha256` as
  `runtime_files` in `compile-outputs.json`.
- Check for a batched `MatMul` and `Add` fused into `Gemm` when the compiler
  includes the token count in attention weights or reports a mismatch between
  a spatial dimension and the channel count. In RF-DETR Seg Nano, the mask
  blocks project `[1, 78, 78, 256]` features. The fusion flattens them to
  `[6084, 256]` before the projection and restores the spatial axes afterward.
  For Depth Anything V2 Small, the compiler tried to reshape 384 × 384 weights
  to `(384, 1814, 6, 64)`. With `onnxsim==0.7.3`, pass
  `skipped_optimizers=["fuse_matmul_add_bias_into_gemm_batched"]` to `simplify`
  to keep the batched projection and still fold constants.
- One ONNX file holds at most 2 GiB without external data, so one export of a
  larger graph cannot be simplified as a whole. Export each part, such as one
  encoder block, join the parts with `onnx.compose`, and save the result with
  external data. Parakeet TDT 0.6B v3 and Nemotron 3.5 ASR Streaming 0.6B both
  export their encoders this way.
- Check a streaming encoder against its checkpoint over at least two
  consecutive chunks. The first chunk runs on zero caches, so it does not
  measure the cache path. Nemotron 3.5 ASR Streaming 0.6B shows this check.
- A block that the upstream code attaches with a forward hook, such as one that
  replaces a submodule's output, does not run in an export that calls each part's
  own forward function. Export the block as a part of its own. Compare the joined
  export with the upstream model run with its hook registered, on input without
  padding, and keep that comparison in the conversion so that every conversion
  runs it. Fluid Speech Pro's frame cleaner is such a block. Its upstream check
  found its verbatim encoder within 9.56e-4 of the upstream encoder.
- An export for a fixed window pads its input. A stage with a bias, such as a
  projection, leaves nonzero values in the padded rows, where the upstream model
  on the unpadded input has no rows. A convolution over rows after that stage,
  such as a depthwise convolution over frames, then reads those values into the
  last rows that hold audio. Multiply the convolution's input by the padding
  mask, given as a model input, so the rows that hold data match the upstream
  model. The tests of Fluid Speech Pro's `surgery.py` show that its frame cleaner
  matches the upstream block with the mask and differs without it.
- Export a cache-aware streaming encoder only at a lookahead its checkpoint was
  trained with, and choose among those by measuring each. Nemotron 3.5 ASR
  Streaming 0.6B lists 0, 3, 6, and 13 frames of 80 ms as
  `supported_num_lookahead_tokens` in its `processor_config.json`, so its chunks
  are 80, 320, 560, and 1120 ms. A shorter chunk returns text sooner. Its FP32
  WER on all 647 FLEURS en-US test recordings was 0.0826 at both 320 and 560 ms,
  so the FP32 model alone does not show what a chunk costs: measure the compiled
  build on a DevKit at each chunk you consider.

This skill's repair and optimization steps decide which rewrites `surgery.py`
makes.

## `calibration.py`

`calibration.py` is a helper beside `compile.py` for model-specific calibration
code: the preprocessing, and picking the samples with a fixed seed. In the
Models repository it lists and reads the dataset's images with `image_names`
and `read_images` from `model_inputs.images`, a shared module under `tools/`
that also skips the `._` companion files macOS tar writes into an archive.
Pass `image_names` the suffixes as a tuple of lower-case strings, such as
`(".jpg", ".jpeg")`. ResNet-50's
[`calibration.py`](https://github.com/sima-neat/models/blob/main/models/resnet_50/scripts/calibration.py)
is one example.

- Calibration feeds quantization: the compiler runs sample images to choose the
  INT8 value ranges. It is not accuracy evidence.
- Only a profile with a `calibration_dataset` needs it. In YOLO26n, `w8a8`
  calibrates on 20 images from a folder named `cal2017`, and `w16a16` and
  `w8a16` take no calibration dataset.
- Each sample adds compile time. The Models repository keeps a component's
  `calibration_samples` at 20 or fewer. `model-registry validate` rejects a
  `numerical_fidelity` selection of more than 5 samples.
- The recipe calibrates the first component on the profile's calibration
  dataset and later components on its outputs.
- Results match the published ones only when calibration reads the same
  samples. Other images give a different INT8 model.
- When `accuracy.py` imports it, as ResNet-50's does, copy it to the DevKit
  beside `accuracy.py`, with `tools/model_inputs`. It stays a compile input.

## `compile.py`

An ONNX recipe takes this interface:

```text
scripts/compile.py --model <verified-source> [--model <verified-source> ...] \
  --output-dir <new-directory> \
  --build-profile <profile-id> --compile-invocation <profile-id> \
  [--dataset <verified-calibration>] [--fidelity-dataset <verified-fidelity-dataset>]
```

A model with a conversion takes one `--model` per conversion output, in any
order, and the recipe receives them in `conversion.outputs` order. A model that
pins an ONNX under `compilation.source` takes that one file.
`--compile-invocation` repeats the profile ID, because a profile compiles all
its components in one invocation named after it. The recipe does this:

- It builds only a declared build profile, and stops with an error that names
  any other.
- It reads its build profile from `model.yaml`. In the Models repository it
  uses `component_parameters` from `model_registry.compile_script`. That module
  also parses this command line (`parse_arguments`), reads the MPK manifest
  (`read_mpk_manifest`), and gives the log level the recipe passes to
  `quantize` and `compile` (`compiler_log_level`: `DEBUG` in a GitHub Actions
  job, `INFO` anywhere else). `model_registry.fidelity` runs the fidelity
  samples through the ONNX source and the quantized graph (`compare_with_onnx`)
  and writes `fidelity.json` (`write_fidelity_report`). Give
  `compare_with_onnx` float32 samples, channels last and without the batch
  axis, for a model with one input, and give `write_fidelity_report` an output
  directory that exists. The recipe does not copy any of them. The recipe
  itself stays in the model's scripts:
  quantization, the compile call, preprocessing, which samples calibrate the
  model and which measure fidelity, and the MPK audit. A recipe whose step
  differs from a helper keeps its own code, such as one that compares outputs
  between several components, or one whose ONNX takes channels last, because
  `compare_with_onnx` feeds the ONNX channels first.
- `numerical_fidelity` lists every output. When one output packs values of
  different scales, such as pixel coordinates beside logits, its cosine follows
  the large values: negating every visibility and presence logit in BlazePose
  GHUM Heavy's landmark output leaves its cosine at 0.993. In that case the
  recipe also compares the small values as named parts of the output, such as
  `Identity.visibility`, and the compile test limits their absolute error. Limit
  the mean error when a good build's largest error already spans much of the
  range: BlazePose's `w16a16` visibility moved by up to 0.28 and by 0.028 on
  average. A score output of one value per sample gets a limit on its largest
  error, because a cosine over a few values ignores their scale.
- The MPK audit identifies the model's outputs by their order and byte sizes,
  not by their names. The MPK's outputs are the plugin outputs in `*_mpk.json`
  that no other plugin reads, and the compiler names them after its last
  plugin: `pass_through_out_0` and `pass_through_out_1` in a `dino_resnet_50`
  build, `cast_4/assignment` in a `lightglue_superpoint` `w16a16` build. In
  both `dino_resnet_50` builds they came in the ONNX's output order; check the
  order on your own build: by byte size when the outputs' sizes differ, and
  otherwise by comparing each MPK output with the ONNX's outputs on one input.
  A float32 output takes four bytes per value.
- When a compile fails without a clear error, compile again at `DEBUG`. Run a
  Models recipe with the environment variable `GITHUB_ACTIONS=true` set, which
  `compiler_log_level` reads. In your own recipe, pass
  `log_level=logging.DEBUG` to `quantize` and `compile`. Model Compiler 3.0.0.2
  then logs the quantization configuration and each MLA scheduling and memory
  decision. For ResNet-18 `w8a8` that is about 6,700 log lines in place of 70,
  with the compile time unchanged at about a minute.
- It passes `Model.compile` an extra keyword argument only when the compiler
  reads that argument and the value differs from its default. In Model
  Compiler 3.0.0.2, `Model.compile` takes extra keyword arguments through
  `**kwargs` and raises no error for one it never reads, so a leftover argument
  looks like a setting and changes nothing.
- It quantizes each published graph as it is. It then writes exactly one `<model-id>_<profile-id>_mpk.tar.gz` under
  `<output-dir>/<component-id>/` for each component, by passing
  `<model-id>_<profile-id>` to the compiler as the model name. A profile with
  several components adds `_<component-id>` to both.
- It catches `SystemExit` around the quantize and compile calls and raises an
  error. The Model Compiler can stop a failed quantization or compilation with
  `SystemExit()`, which ends the process with exit code 0 and leaves no MPK.
- It writes `fidelity.json` in `<output-dir>` when `model.yaml` declares
  `numerical_fidelity`, and stops before compiling when `--fidelity-dataset` is
  missing.
- For several components, it also writes `<output-dir>/compile-outputs.json`
  with each component's MPK path and SHA-256 and its derived graph's SHA-256.
- It never downloads undeclared data. Download, checksum, MPK validation, and
  publication stay in shared tooling, out of model code.

### Quantization in `compile.py`

One `QuantizationParams` call per precision sets every field that build needs, so a reader sees
a build's settings in one place. The blocks below show that structure. Each model chooses its own
calibration method and options.

```python
# Bad: both builds share one chain, so no single place shows what w8a16 gets.
config = default_quantization.with_weight_quantization(int8_weights)
if precision == "w8a8":
    config = config.with_calibration(HistogramMSEMethod(calibration_bins))
else:
    config = config.with_activation_quantization(bfloat16_scheme()).with_calibration(SkipCalibration())
return config.with_per_token_quant(precision == "w8a16")
```

```python
# Good
if precision == "w8a8":
    return QuantizationParams(
        calibration_method=HistogramMSEMethod(calibration_bins),
        activation_quantization_scheme=quantization_scheme(asymmetric=True, per_channel=False, bits=8),
        weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
        biascorr_type=BiasCorrectionType.REGULAR,
    )
if precision == "w8a16":
    return QuantizationParams(
        calibration_method=SkipCalibration(),
        activation_quantization_scheme=bfloat16_scheme(),
        weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
        per_token_quant=True,
    )
raise ValueError(f"unsupported precision: {precision}")
```

A build that skips calibration passes no data. A placeholder makes the build read as calibrated.

```python
# Bad: a zero image stands in for calibration data.
samples = np.zeros((1, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.float32)
calibration_data = convert_data_generator_to_iterable(DataGenerator({InputName(INPUT): samples}))
```

```python
# Good
calibration_data = None
if "calibration_samples" in parameters:
    samples = calibration_images(dataset, int(parameters["calibration_samples"]))
    calibration_data = convert_data_generator_to_iterable(DataGenerator({InputName(INPUT): samples}))
```

### Formats and scales

A quantized value is an integer code times a scale. A scale may vary only along an axis
the operation does not sum, because the integer sum is rescaled once, at the end. For a
convolution or MatMul the summed axis is the input channels, so weights take one scale per
output channel, and activations never take one per channel.

| Precision | Activations | Weights |
|---|---|---|
| INT8 | asymmetric, one scale per tensor, set by calibration | symmetric, one scale per output channel or per tensor |
| INT4 | rejected | symmetric blocks with a scale per output channel; BF16 activations only |
| BF16 | no scale; before an INT8-weight operation, converted to INT8 on each call with one scale per tensor, or per token with `per_token_quant=True` | no scale; BF16 activations only |
| INT16 | rejected | rejected |

- A per-token scale comes from the layer's input, one per position: a `[1, 56, 56, 256]`
  input gets 3136. It is computed on each call, so it needs BF16 activations.
- `with_activation_quantization(bfloat16_scheme())` also turns `per_token_quant` on. A
  `QuantizationParams(...)` call leaves it off until the build sets it.
- When a w8a8 transformer loses accuracy, run `--analyse-error`
  ([quantize_compile.md](quantize_compile.md)). Large error in the layers after a
  LayerNorm points to a few loud activation channels setting their tensor's one scale;
  w8a16 removes that limit.

## Reproduce a published model

[Getting started](https://github.com/sima-neat/models/blob/main/docs/getting-started.md)
walks through YOLO26n `w8a8`. Replace `yolo26n` and `w8a8` for another model or
variant. Run each command from the root of a clone of the Models repository.
The clone must hold the shared modules these commands use, which
`ls tools/model_inputs tools/model_registry/compile_script.py` confirms. When
it prints an error, check out the branch or release this skill came from.

A rebuild matches the published build only when calibration reads the same
samples. A profile with a `calibration_dataset`, such as YOLO26n's `w8a8`,
calibrates on the registered archive, which needs Dataset Registry access.
Calibrated on other images, it is a different INT8 model, so compare its
accuracy and speed with the published results, not its bytes. A profile
without a `calibration_dataset`, such as YOLO26n's `w16a16`, reads no
calibration images.

| You need | Check it |
| --- | --- |
| Python 3.12 and internet access, for the conversion | `python3.12 --version` |
| The Model Compiler at the version the repository's [`deps/manifest.json`](https://github.com/sima-neat/models/blob/main/deps/manifest.json) pins under `model-compiler`, active in the compile shell | `python -c 'import afe; print("Model Compiler Python APIs available")'` |
| A Modalix DevKit with PyNeat, for the measurements | `~/pyneat/bin/python -c 'import pyneat; print(pyneat.__version__)'` |

1. Pick a build profile declared in `models/yolo26n/model.yaml`.
2. Get the calibration images. Without SiMa access, create a folder named
   `cal2017` with at least 20 COCO images from outside `val2017`, and set
   `calibration` to the directory that holds it. On SiMa's private network or
   VPN, with Dataset Registry access as
   [Datasets](https://github.com/sima-neat/models/blob/main/docs/datasets.md#set-up-artifactory-access-first)
   describes, resolve the registered archive instead:

   ```bash
   calibration="$(model-registry fetch-calibration models/yolo26n \
     --build-profile w8a8 --component model --json | jq -r .path)"
   ```
3. Convert the checkpoint:

   ```bash
   scripts/run_model_conversion.sh models/yolo26n default build/yolo26n/onnx
   ```

   A model that pins its ONNX under `compilation.source`, such as `resnet_50`,
   has no `convert.py`, and this script stops for it. Fetch the verified file
   instead, and pass `"$model"` as `--model` in step 4:

   ```bash
   model="$(PYTHONPATH=tools python -m model_registry fetch models/resnet_50 --json | jq -r .path)"
   ```

4. Compile, with the Model Compiler environment active:

   ```bash
   PYTHONPATH=tools python models/yolo26n/scripts/compile.py \
     --model build/yolo26n/onnx/model.onnx \
     --output-dir build/yolo26n/w8a8 \
     --build-profile w8a8 \
     --compile-invocation w8a8 \
     --dataset "$calibration"
   ```

   `PYTHONPATH=tools` lets `compile.py` import the `model_registry` package that
   reads `model.yaml`, and lets `calibration.py` import `model_inputs`. The
   compiler's summary ends with a line that starts with `Compiled model:`.

   A model that declares `numerical_fidelity`, such as `resnet_50`, also takes
   `--fidelity-dataset "$fidelity"`. Set `fidelity` to a directory of the
   dataset that `numerical_fidelity.dataset` names, or, with the access step 2
   names, resolve the registered archive:

   ```bash
   fidelity="$(PYTHONPATH=tools python -m model_registry fetch-fidelity-dataset models/resnet_50 \
     --build-profile w8a8 --component model --json | jq -r .path)"
   ```
5. Check the archive:

   ```bash
   PYTHONPATH=tools python -m model_registry verify-mpk build/yolo26n/w8a8/model
   ```

   It prints `Valid artifact: yolo26n_w8a8_mpk.tar.gz`.
6. Measure the MPK on a DevKit with the `sima-benchmark-model` skill.

`scripts/run_model_compilation.sh` is the runner CI uses. For a model whose
`compilation.source` is `conversion`, it fetches the conversion outputs that CI
published and passes each as a `--model`. That fetch needs CI's registry
credentials. Call `compile.py` with your own conversion outputs instead.

| What you see | Fix |
| --- | --- |
| `No module named 'afe'` | Activate the Model Compiler environment. In the Neat SDK, run `activate-model-compiler`. |
| `No module named 'model_registry'` or `No module named 'model_inputs'` | Run from the repository root with `PYTHONPATH=tools`. |
| `FileExistsError` from `convert.py` or `compile.py` | Delete the output directory, or name a new one. |
| `pass one --model per conversion output: <names>` | Pass one `--model` for each name the message lists, as the conversion wrote them. |
| `pass one --model, the verified ONNX source, not <paths>` | For a model that pins its ONNX, pass that one `.onnx` file. |
| `model does not exist: <path>` | Pass the ONNX that step 3 wrote or fetched. |
| `a build profile compiles in one invocation named after it` | Pass the same profile ID as `--build-profile` and `--compile-invocation`. |
| `unknown build profile` or `model.yaml declares no build profile` | Pass a name from `build_profiles`. |
| `the INT8 build requires --dataset from dataset-registry` | Pass the calibration archive or directory. |
| `dataset does not exist: <path>` | Pass `--dataset` an existing calibration archive or directory. |
| `cannot select 20 calibration images from 0 cal2017 images` | Put at least 20 images in a folder named `cal2017`. |
| `model.yaml declares numerical_fidelity; pass --fidelity-dataset` | Pass the dataset that `numerical_fidelity.dataset` names. |
| `yolo26n: resolve conversion with plan-stages before compilation` | Pass your own conversion outputs to `compile.py` with `--model`. |

A model with `compilation.format: huggingface` is a language, vision-language,
or speech model. Its `scripts/compile.sh` compiles the pinned checkpoint through
`scripts/run_llima_compilation.sh` into a deployment folder, not an MPK.
