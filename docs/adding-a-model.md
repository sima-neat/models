# Define the model contract

A Model Browser contribution describes a product that developers can find,
build, test, and download reproducibly. For a simple model, that product is one
ONNX input and one compiled MPK. A larger product compiles its source into
several components, which one download package holds. `model.yaml` declares
the product, and the model's `scripts/` directory holds the code that compiles
and measures it.

The `model-registry` commands on this page come with this repository. In a Python 3.12
virtual environment, run `python -m pip install '.[dev]'` from the repository root. To
compile, [install the tools into the Model Compiler
environment](local-development.md#install-the-contributor-tool) instead.

This guide ends when the contract validates. Then follow [Qualify
locally](local-development.md) to compile and measure every build before you
open a pull request.

## 1. Decide what the product contains

Before creating files, identify:

- the product and its responsible owner;
- the source the recipe compiles, and whether it is one file or a set of
  related files;
- the components the recipe compiles that source into, in run order;
- the public entrypoint, concrete compiler inputs, preprocessing and decoding;
- the build profiles users choose between and each component's compiler
  parameters;
- the calibration, fidelity, and accuracy data each build needs.

Do not add a product whose source, ownership, or license is ambiguous. Record
ownership in `CODEOWNERS`; do not add owner or maturity boilerplate to YAML.
Declare the source model's [license](metadata-schema.md#license) with an ID
from `artifact-browser/licenses.json`, which also decides whether the model can be
downloaded. A downloadable ONNX model also pins its upstream license file as a
`license` resource, so every package carries it
([license files in the package](metadata-schema.md#license-files-in-the-package)).
A downloadable ONNX model that SiMa.ai fine-tuned also ships a `NOTICE` file, and a
`CREDITS.md` file when its training data asks for attribution
([models SiMa.ai fine-tuned](metadata-schema.md#models-simaai-fine-tuned)).

Find the model's research paper or technical report and declare it, or say in the pull
request where you looked, as [paper links](metadata-schema.md#paper-links) describes.

## 2. Create the directory

The directory name supplies the lowercase snake-case model ID; `model.yaml`
does not repeat it. A model directory may contain only these entries:

```text
models/<model-id>/
  README.md
  hero.png                        # 1200x480 catalog card image
  model.yaml                      # the model's only configuration file
  scripts/
    compile.py                    # compile stage of an ONNX model: writes one MPK per component.
                                  # In a LLiMa model, Python code that compile.sh runs
    compile.sh                    # compile stage of a LLiMa model
    config.py                     # optional settings that a LLiMa model's compile.sh passes
    inference.py                  # standalone PyNeat example, when provided
    performance.py                # performance stage, when model.yaml declares performance
    requirements-performance.txt  # optional wheels for performance.py
    accuracy.py                   # accuracy stage, when model.yaml declares accuracy
    requirements-accuracy.txt     # optional wheels for accuracy.py
    baseline_accuracy.py          # scores the source model on a host, for reference_metrics
    convert.py                    # only when model.yaml declares a conversion
    requirements-convert.txt      # required with convert.py
    requirements-convert-nodeps.txt # optional, installed with pip --no-deps
    surgery.py                    # structural graph changes, imported by convert.py
    calibration.py                # calibration samples as plain arrays, imported by compile.py
    quantize.py                   # quantization settings and precision marks, imported by compile.py
    utils/                        # support code of the scripts above
      __init__.py                 # docstring only, with any helper
      convert_helpers.py
      surgery_helpers.py
      compile_helpers.py
      accuracy_helpers.py
      performance_helpers.py
  tests/                          # the model's tests; see step 10
    tests.yaml                    # which stage tests run, and the expected DevKit values
    build/test_conversion.py      # only with convert.py
    build/test_compile.py
    benchmark/test_accuracy.py    # only when model.yaml declares accuracy
    benchmark/test_performance.py # only when model.yaml declares performance
    fixtures/                     # optional test data
```

Declare the sources, build profiles, datasets and benchmark stages in
`model.yaml`. [Step 11](#11-write-the-readme) describes the README.

Use only the files the model needs, and add no other file under `scripts/`. A
test rejects any file the list does not name.

Keep each script's module docstring to 1–3 lines pointing to [Getting
started](getting-started.md) (keeping `surgery.py`'s 1-line summary,
`quantize.py`'s 1-line summary, `accuracy.py`'s protocol summary, and
`baseline_accuracy.py`'s shared-vs-replaced note), with no copyable CLI/setup
blocks, no Google `Args:`/`Returns:` blocks, `#` comments only for *why*, and
no semicolons in prose or comments.

Keep SiMa workflow steps and model choices visible in each stage script (what
is exported and cut, named graph rewrites, quantization policy, direct AFE
calls, calibration sample choice, `Model.benchmark()`, clocks and
`TelemetryMonitor`, `subset.sample`, and evaluation metrics). First reuse the
shared utilities in `tools/model_utils/` listed in [step 6](#6-define-build-profiles)
along with `model_report.accuracy`, `model_report.performance`, and `model_inputs.frame.load_frame` for generic
benchmark plumbing. Move the model- or task-specific support mechanics that remain to
`scripts/utils/<stage>_helpers.py` (such as framework checks, custom
ONNX matchers, custom manifest audits, multi-component handoff, or task-specific
dataset I/O, format conversion, and dependent runner threads), never as a trivial
forwarding wrapper. Delete `scripts/utils/__init__.py` (and `scripts/utils/`) when no
stage helper remains, and keep `utils/__init__.py` and
`tools/model_utils/__init__.py` docstring-only or empty because no fingerprint
hashes them.

Keep each helper to its own stage: only conversion imports `convert_helpers.py`,
only `compile.py`, `quantize.py` and `calibration.py` import `compile_helpers.py`,
each benchmark imports only its own helper (`baseline_accuracy.py` can reuse
`accuracy_helpers.py`), `surgery.py` uses only `surgery_helpers.py`, and
`inference.py` stays standalone with no `tools/` or `utils/` imports.
`tools/model_utils/onnx_graph.py`, `surgery.py`, `calibration.py`, and all
files under `scripts/utils/` stay free of `afe` and `sima_utils` (and zero
`.quantize()`, `.compile()`, or `.execute()` calls in `scripts/utils/`). For
lean conversion environment safety, `quantize.py`, `utils/compile_helpers.py`,
and `tools/model_utils/onnx_graph.py` never import `calibration.py`, `PIL`,
`onnxsim`, or `onnxruntime` at module top level.

The model page shows the command that runs `inference.py`. The site build reads it from the
script's `add_argument` calls and takes each example value from
`tools/model_registry/inference_commands.py`. Use only the argument names `EXAMPLES` lists
there, and give each required argument a help text, because the page shows it. If the
script requires `--output`, add an example file name to `OUTPUT_EXAMPLES`. A test runs
each command through the script's own argument parser.

Share code in `tools/` when the same fix should reach every caller, with zero
per-model switches or flags. Each size of a family keeps its own scripts and
helpers so a change to one size reruns only that size. See
[step 9](#9-know-what-a-change-reruns) for which stages each shared module
reruns.

### Share the inference pipeline

For a new PyNeat model, follow the [YOLO26n example](getting-started.md#how-a-model-produces-a-result).
Define the prediction defaults once in the model class. Use them in the example
and each benchmark the model declares. For several components, see how
[RF-DETR Nano](benchmarking.md#multi-component-models) shares proposal
selection and the transfer to the decoder.

| File | What it owns |
| --- | --- |
| `inference.py` | The class owns the graph, loads the components and releases their runners. Prefer native Neat preprocessing, resize, crop, normalization and BoxDecode where supported, and use a CPU fallback only when a native operation is missing or a measured CPU path is faster including CPU cost and accuracy holds. Its `infer()` method prepares the input, runs one step and returns the decoded result. Keep file handling and display filters in the example outside the class. |
| `performance.py` | Import the inference class, run one untimed `infer()` check, then call `Model.benchmark()` on each configured graph for synchronous latency and asynchronous throughput. For components that depend on each other, also [measure the pipeline](benchmarking.md#multi-component-models). Name the input unit and the steps outside timing in `workload`. |
| `accuracy.py` | Import the inference class and score its predictions before any display filter so display top-K does not reduce recall. You may [prefetch samples and queue predictions](local-accuracy-development.md#schedule-predictions) on the same configured components. |
| `baseline_accuracy.py` | Reuse `accuracy.py`'s sample selection and scorer, run the converted graph, match the deployment transforms with portable OpenCV, Pillow or NumPy code, and match native BoxDecode ranking, top-K and NMS where upstream differs. Share common ONNX, math and report utilities, and keep evaluation steps and model choices here. |

Give the constructor one directory, `model_package_dir`. It holds one unzipped
build with the original compressed MPKs and runtime folders. Match one archive
per component role (`*_mpk.tar.gz` for one component, or `*_<component>_mpk.tar.gz`
for several) and reject missing or duplicate matches. `model_inputs.package.model_package`
validates named build consistency for benchmarks. The standalone
script takes `--model-package-dir`. Keep defaults on the constructor or the
operation that uses them. Forward only options the caller supplied.

Benchmark scripts keep their `--mpk` and `--resources` arguments. Use
`model_inputs.package.model_package` to present those files as one folder.
It reuses a matching folder or temporarily links the selected files together.
Keep the folder available until the last measurement finishes.

Trace two inputs through the class. Put fixed configuration in the constructor.
Pass each sample and any reusable inputs to `infer()`. If preparation is
expensive, let the caller prepare the value once and choose when to replace it.
For example, YOLO-World S prepares `prompt_embeddings = model.encode_prompts(names)`
once and passes them to `model.infer(image, prompt_embeddings)` for each image.
Keep history for one sequence in its own state. Start fresh for the next sequence.
For stateful speech, use a recording method such as `transcribe()` to pass state
between successive calls to `infer()`.

`infer()` is synchronous. It takes one logical input and returns a result the caller
owns, which stays valid after later calls and after the class closes. The standalone
`main()` reads one input, calls `infer()` once and prints or saves the result. Its
command line takes `--model-package-dir` and the input, as `--input` or `--audio`, and
only the other arguments the model needs, such as `--prompts`, `--language` or `--output`.
Keep detection limits and other settings on the constructor. An application that
processes several inputs opens the class once and calls `infer()` in a loop.
`accuracy.py` may instead [schedule predictions](local-accuracy-development.md#schedule-predictions)
across samples, with the same results.
`performance.py` [runs its benchmark frame through `infer()` once](benchmarking.md#check-inference-before-timing)
before timing.

If an example needs two models, put the steps that join them in `main()`.
Import the first model there and pass its results directly to the second.
Give `--model-package-dir` both folders in execution order. Each constructor
still takes one folder. For example, [match two images](getting-started.md#match-two-images)
uses an extractor and a matcher. The matcher also works on stored features,
so its benchmarks run without the extractor.

When replacing a pipeline, compare the old and new predictions and performance
on a DevKit for each build. Use the same package and inputs for each comparison.
Explain any processing differences from the [baseline](local-accuracy-development.md#baseline).
Keep conversion, surgery, calibration and compilation independent of
`inference.py`. See [step 9](#9-know-what-a-change-reruns).

If you start from another model's script, leave a comment such as
`# Copied from models/yolo26n/scripts/inference.py` near the top. It tells
readers where the code came from. Each model keeps its own editable script.

## 3. Pin every input

`compilation.source` pins the one source the recipe compiles: one file, or a
file set when the recipe needs related files in a fixed relative layout.
Every file retains its SHA-256 and byte count. Hugging Face file sets can share
one immutable repository/revision declaration; see [Compilation and
sources](metadata-schema.md#compilation-and-sources). Exceptional members can
keep explicit URIs.

Prefer Hugging Face whenever the required checkpoint is available there. Only
otherwise use another approved form below, such as an official upstream GitHub
release asset, and explain the fallback in a source comment in `model.yaml`.

A source comes from an approved host, in this form:

| Host | Form |
| --- | --- |
| Hugging Face | `hf://models/<owner>/<repository>@<commit>/<file>`, with the full 40-character commit |
| GitHub | `https://github.com/<owner>/<repository>/releases/download/<tag>/<file>`, a release file of a public repository |
| GitHub raw files | `https://raw.githubusercontent.com/<owner>/<repository>/<commit>/<file>`, with the full 40-character commit |
| OpenMMLab | `https://download.openmmlab.com/<project>/<version>/<config>/<name>-<hash>.pth`, a released checkpoint whose name ends with the first 8 hex digits of its SHA-256 |
| Meta AI Research | `https://dl.fbaipublicfiles.com/<project>/[<folders>/]<name>.pth`, a checkpoint released with a paper, under a lowercase project folder, for projects that publish their weights only there |
| the registry | the ONNX files the registry converts |

No commit or hash addresses a GitHub release file or a Meta AI Research
checkpoint, so its owner can replace or delete it, and only `conversion.source`
pins one: Convert reads the checkpoint once, and the registry keeps the
converted model. A model whose checkpoint is not on Hugging Face also declares
[`upstream`](metadata-schema.md#product-identity-and-provenance) itself.
Datasets come only from the Dataset Registry.
Mutable branches, `releases/latest`, credentials, query parameters, fragments,
and unapproved hosts are rejected.

A source on any other host fails validation. Approving a host changes the
shared tooling, so propose it in its own pull request.

Record hashes from the exact bytes the registry will fetch:

```bash
shasum -a 256 /path/to/model.onnx
wc -c < /path/to/model.onnx
```

Do not commit downloaded inputs. Once they are declared, check them:

```bash
model-registry validate models/<model-id>
model-registry fetch models/<model-id> --component <component-id>
```

`model-registry fetch` applies to a pinned `compilation.source`, and
`--component` may be omitted when the model has one component.

When upstream publishes a checkpoint instead of ONNX, or an ONNX graph that needs
a rewrite, declare it under `conversion` and provide `scripts/convert.py` with
`scripts/requirements-convert.txt`. `convert.py` calls the model's `surgery.py`, so
pin every package `surgery.py` imports in `requirements-convert.txt` too. `convert.py` receives `--conversion
<entry>` and `--output-dir <directory>` and writes `model.onnx` there, or the
files [`conversion.outputs`](conversion-artifacts.md#publish-other-files) names.
`scripts/run_model_conversion.sh` runs it in a fresh Python 3.12 environment:

```bash
scripts/run_model_conversion.sh models/<model-id> default build/<model-id>/onnx
```

To omit an upstream package's unused dependencies, pin it in the optional
`requirements-convert-nodeps.txt`. The runner installs
that file with `pip --no-deps` after the normal requirements. Pin the dependencies
the exporter uses in `requirements-convert.txt`.

In CI, the **Vulcan Model Convert** workflow runs the same script and
publishes its outputs. Declare `compilation.source: conversion` once they are
published. `compile.py` receives one `--model` per output in `conversion.outputs`.
[Converted ONNX artifacts](conversion-artifacts.md) says what belongs in each script
and [when to run Convert again](conversion-artifacts.md#when-to-run-convert-again).

## 4. Declare the compilation

`compilation` names the source's `format`, `onnx` or `huggingface`, and its
pinned `source`. Conventional recipes are `scripts/compile.py` and
`scripts/compile.sh`; do not repeat their paths. A single-component model
compiles one component, `model`. A recipe that splits the source into several
MPKs lists them in run order under `components`; see [Compilation and
sources](metadata-schema.md#compilation-and-sources).

The public entrypoint defaults to `default`. Qwen/Gemma set `entrypoint: generate`
and Whisper sets `entrypoint: transcribe`, independently of the source's `main_file`.
Keep preprocessing, decoding and surgery in executable code and describe their
application-facing behavior in the README. Put concrete compiler shape overrides
in build parameters. Core execution plans supply tensor details after compilation.

## 5. Declare datasets and calibration

Each stage pins the Dataset Registry archive it uses: a `calibrations` entry,
`numerical_fidelity.dataset`, and each `accuracy.datasets` entry. A pin gives
the dataset ID, variant, SHA-256 and size. An archive goes by its Registry
source ID, `<id>-<variant>` such as `coco-2017-val`. A build profile names its
calibration with `calibration_dataset`. Keep sample selections in their
consuming stage.

Calibration is compiler input for quantization. It is not accuracy evidence.
Calibration, fidelity, and accuracy datasets resolve through Dataset Registry
and need working Artifactory access. See [Datasets for local model
development](datasets.md).

## 6. Define build profiles

A build profile is one variant users can select, such as `w8a8`. It gives
every component's compiler parameters, keyed by component ID:

```yaml
build_profiles:
  w8a8:
    calibration_dataset: coco-2017-cal
    components:
      model:
        parameters: {precision: w8a8, calibration_bins: 2048, calibration_samples: 20}
```

This is YOLO26n's `w8a8` profile. `calibration_samples` is how many images
calibrate the component, and `calibration_bins` is the histogram size its
calibration method uses. Declare a positive integer sample count for each component
that uses calibration data. The recipe decides which components need it.

Name the profile by its variant ID: the precision token of each component from
[`naming-conventions.yaml`](../naming-conventions.yaml), in component order,
with a repeated token written once, such as `w8a8`, `w16a16`, or
`w8a8_w16a16`. Each compiled MPK carries the model and variant ID, such as
`yolo26n_w8a8_mpk.tar.gz`. See [Build profiles](metadata-schema.md#build-profiles)
for the full rules.

A profile compiles all its components in one compile invocation, named after
the profile. Each component calibrates only when its parameters name
`calibration_samples`, whatever its precision. A later component that
calibrates uses inputs the recipe prepares from the earlier components'
results on the profile's `calibration_dataset`. RF-DETR Nano's `w8a16_w16a16`
skips calibration for its W8A16 backbone and calibrates its W16A16 decoder on
the compiled backbone's results, after the top proposals are selected. The build target is
`modalix`; keep runner class and graph-changing parameters explicit.
Profiles whose components differ in precision still declare each component's
precision rather than deriving it from the profile ID.

Speculative profiles can link their normal-decoding model and profile through
`benchmark_baseline`; see [Build profiles](metadata-schema.md#build-profiles).

ONNX recipes use the following interface. For Hugging Face checkpoints, use the
[LLiMa recipe](#llima-language-and-vision-language-models) instead:

```text
scripts/compile.py --model <verified-source> [--model <verified-source> ...] --output-dir <new-directory> \
  --build-profile <profile-id> \
  [--dataset <verified-calibration>] [--fidelity-dataset <verified-fidelity-dataset>]
```

A build profile compiles in one invocation named after it, so the recipe takes
no invocation ID. CI's runner still passes `--compile-invocation <profile-id>`;
the parser accepts it for compatibility, leaves it out of `--help`, and stops on
any other value.

A model whose `compilation.source` is `conversion` takes one `--model` per
conversion output, in any order. A model that pins an ONNX under
`compilation.source` takes that one file. The runner passes `--dataset` when the
profile names a calibration and `--fidelity-dataset` when `model.yaml`
declares `numerical_fidelity`. The recipe does this:

- It reads each component's `parameters` from `model.yaml`, so that it
  compiles with the values the compile fingerprint covers. A single-component
  recipe calls `component_parameters` from `model_utils.compile`. A
  recipe that reads every component's parameters at once keeps its own function.
- It writes exactly one `<model-id>_<profile-id>_mpk.tar.gz` under
  `<output-dir>/<component-id>/` for each component, by passing
  `<model-id>_<profile-id>` to the compiler as the model name. A profile with
  several components adds `_<component-id>` to both.
- It writes `fidelity.json` in `<output-dir>` when `model.yaml` declares
  `numerical_fidelity`.
- For several components, it also writes `<output-dir>/compile-outputs.json`
  with `outputs` (each component's MPK path and SHA-256) and `derived_graphs`
  (each component's derived graph SHA-256).
- It never downloads undeclared data.

For a single-component model, `scripts/run_model_compilation.sh` writes
`compile-outputs.json` when the recipe does not. It also writes
`mla-stage-simulation.json`, the Model Compiler simulator's operation counts
and latency for each MLA stage. Keep download, checksum, MPK validation, and
publication code out of model code. The shared tooling under `tools/` does
that work.

Shared modules under `tools/` hold what ONNX conversion, surgery, and compile
recipes do the same way. Import them directly instead of copying or wrapping
them:

| Function | Module | What it does |
| --- | --- | --- |
| `parse_arguments(__doc__, MODEL_DIR)`, `fetch_source(source)` | `model_utils.convert` | Parses `convert.py`'s `--conversion` and `--output-dir`, validates the conversion entry, and fetches the verified source file. |
| `shapes(values)`, `rename_value(model, old, new)`, `prune(model)`, `finalize_graph(model, *, forbidden_ops=("Constant", "Shape"))`, `GraphIndex`, `index_graph(model)` | `model_utils.onnx_graph` | Compiler-free ONNX graph utilities: read static shapes, rename tensor references, prune dead nodes and initializers, reject forbidden ops with strict shape inference and full validation, and index producers, users, shapes, dtypes, and constants. |
| `fold_constants(path, input_shapes=None, *, perform_optimization=False, skipped_optimizers=None)`, `validate_export(path, inputs, outputs, *, check_opset=True, dtype=onnx.TensorProto.FLOAT, forbidden_ops=())`, `open_session(graph, *, intra_op_num_threads=4, inter_op_num_threads=None)`, `synthetic_input(seed, shape)` | `model_utils.onnx_graph` | Fold static constants with `onnxsim` (imported lazily), check opset, static interface shapes, dtype, self-contained weights and forbidden ops, open a CPU ONNX Runtime session (imported lazily), and build seeded float32 test inputs. Hashed import-scoped in both conversion and ONNX compile fingerprints, never LLiMa or Whisper. |
| `parse_arguments(__doc__, MODEL_DIR)` | `model_utils.compile` | Parses the command line above. It stops when the `--model` file names are not the names in `conversion.outputs`, or not one `.onnx` file for a pinned source, when the compile invocation is not the build profile, when a path does not exist, or when `--fidelity-dataset` is missing while `model.yaml` declares `numerical_fidelity`. It returns `models` in `conversion.outputs` order, `output_dir`, `build_profile`, `dataset`, and `fidelity_dataset` with each path resolved. A dataset the runner did not pass is `None`. |
| `component_parameters(MODEL_DIR, profile_id, component_id)` | `model_utils.compile` | Returns one component's parameters in a build profile. For a profile or component `model.yaml` does not declare, it raises `ValidationError`, such as `unknown build profile: <name>`. |
| `read_mpk_manifest(archive)` | `model_utils.compile` | Returns an MPK's member names and its manifest, and refuses a link or a path outside the archive. |
| `audit_single_mla_mpk(archive, *, input_bytes, output_bytes, output_kernel)` | `model_utils.compile` | Checks for one ELF, one MLA plugin, no host plugin or shared object, and the input names, tensor sizes and output kernel the model specifies. For another layout, inspect the manifest with `read_mpk_manifest`. |
| `audit_float32_single_mla_mpk(archive, input_shapes, output_shapes, *, output_kernel="pass_through")` | `model_utils.compile` | Computes float32 byte sizes from `input_shapes` and `output_shapes` and checks a single-MLA MPK directly through `audit_single_mla_mpk`. |
| `run_in_subprocess(target, **kwargs)` | `model_utils.compile` | Runs a module-level compile step in a fresh spawned process so compiler memory is released between components, turning compiler `SystemExit` failures into errors. |
| `temporary_build_dir()` | `model_utils.compile` | Removes intermediate files after the build. If the compiler exits with status zero before returning to the script, the helper raises an error so the build cannot pass without an audited MPK. |
| `find_one_mpk(directory)` | `model_utils.compile` | Returns the one `*_mpk.tar.gz` the compiler wrote in `directory`, and stops when there is none or more than one. |
| `compiler_log_level()` | `model_utils.compile` | Returns the log level a recipe passes to `quantize` and `compile` as `log_level`: `DEBUG` in a GitHub Actions job, so a failed CI compile leaves its full log, and `INFO` anywhere else. |
| `compare_with_onnx(onnx_path, quantized, samples, input_name, output_names)` | `model_utils.fidelity` | Runs each preprocessed sample through the ONNX source with ONNX Runtime and through the quantized graph, and returns each output's pair of arrays for every sample. Each sample is one float32 array, channels last, without the batch axis. `output_names` names every ONNX output in graph order. It is for a model with one image input. |
| `write_fidelity_report(MODEL_DIR, profile_id, compared, output_dir)` | `model_utils.fidelity` | Computes each output's agreement over the compared samples and writes `fidelity.json` into `output_dir`, which must exist. A recipe that compares outputs its own way, such as a multi-component model, passes its own `compared` pairs. |
| `measure_fidelity(model_dir, source, quantized, profile_id, samples, input_name, output_names, output_dir)` | `model_utils.fidelity` | Runs `compare_with_onnx` and `write_fidelity_report` in one call for standard single-input models. |
| `image_names(dataset, suffixes)` | `model_inputs.images` | Lists a dataset's images from its directory or its tar archive, sorted, without the `._` companion files macOS tar writes. `suffixes` is a tuple of lower-case suffixes, such as `(".jpg", ".jpeg")`. |
| `read_images(dataset, names)` | `model_inputs.images` | Returns the named images' encoded bytes, reading an archive through once. |

The recipe stays in the model's scripts: `quantize.py` owns
`quantization_config(parameters)`, optional `apply_mixed_precision(model, profile_id)`
and `require_mixed_precision` (lazy AFE imports), and `quantize_cpu_graph`.
`calibration.py` returns plain arrays from `prepare_calibration_data` and
selects fidelity samples without importing the Model Compiler. `compile.py`
holds the direct AFE load, wrap, quantize, execute, and compile calls, calling
the shared utilities above directly and reserving optional
`scripts/utils/compile_helpers.py` for model-specific non-AFE mechanics
([step 2](#2-create-the-directory)). Keep `compile_model` near the top in
execution order and end each executable script with a short `main()`.
[`models/yolo26n/scripts/compile.py`](../models/yolo26n/scripts/compile.py) is
one example.

A build compiles on the default runner unless its profile sets `runner_class`
or `runner_market`. They default independently to `default` and `spot`. A
larger class and the `on-demand` market each need an approval first. Follow
[requesting expensive or on-demand runners](runner-class-requests.md).
`runner_market` chooses how the runner is purchased. It is not
`build-on-demand`, which controls when a model builds.

### Ship supporting files

When the application needs files on the CPU that the conversion published, such as
a tokenizer, `compile.py` copies them under the profile's `<output-dir>`. Declare each relative `path`
and its actual `sha256` in `compile-outputs.json` alongside `outputs`:

```json
"runtime_files": [
  {"path": "text_encoder/tokenizer.json", "sha256": "<SHA-256 of tokenizer.json>"},
  {"path": "text_encoder/token_embeddings.npy", "sha256": "<SHA-256 of token_embeddings.npy>"}
]
```

CI verifies these files and ships them in the package beside the MPKs.
`accuracy.py` receives
the verified profile root through `--resources` and reads the declared paths
relative to it. Keep file loading in the model script independent of registry
imports and credentials. CLIP and SigLIP use this for their tokenizer and CPU
lookup weights. Pinned upstream files that a recipe does not derive use the
model's `resources` declaration instead.

## 7. Know what the package holds

Every build profile publishes one package, `default`, holding all its
components; there is nothing to declare. For a multi-component product, add
`pipeline` so the model browser shows the order the components run in and the
steps the application runs on the CPU; see [Packages and
pipeline](metadata-schema.md#packages-and-pipeline).

## 8. Declare quality and performance

Omit the section of a stage the model does not implement. Each section covers
the whole model: every component of a build profile together. Without
`build_profiles`, `accuracy` and `performance` measure every profile; keep
restrictions such as INT8-only accuracy.

| Section | Measured by | Runs in |
| --- | --- | --- |
| `numerical_fidelity` | `compile.py`, comparing the quantized graph with the source model | compile stage |
| `accuracy` | `accuracy.py`, running the profile's compiled MPKs | accuracy stage |
| `performance` | `performance.py`, timing the configured model or pipeline | performance stage |

Fidelity is diagnostic numerical agreement, not task accuracy. `accuracy`
names the datasets it evaluates, and each dataset's
[requirements file](datasets.md#required-accuracy-metrics) lists the metrics
its result must hold for the model's tasks. Every `performance` report holds
the metrics [`metrics.json`](../tools/model_report/metrics.json) marks
`required`. Decoder choices and measurement settings stay in the scripts. See [Quality and
performance](metadata-schema.md#quality-and-performance).

An ONNX model's reference score is its measured FP32 baseline. A push does not measure it.
Run `scripts/baseline_accuracy.py` on a host with the verified conversion output or pinned graph,
review its `reference-metrics.yaml`, and copy the entry into
[`reference_metrics`](metadata-schema.md#reference-metrics) with `origin: baseline`
([baseline](local-accuracy-development.md#baseline)). Scores the source model's authors
published may stay beside it, with the dataset, conditions, and pinned page of each,
for diagnosis. CI and the Model Browser use only the measured baseline for ONNX models. Record only
numbers the page prints for these weights. An LLM or VLM records the
[BF16 baseline](local-accuracy-development.md#genai-baseline) of its original checkpoint
the same way.

Follow [Accuracy and fidelity](local-accuracy-development.md) for the fidelity
and accuracy scripts, and [DevKit performance](benchmarking.md#the-performance-script)
for the performance script, including [multi-component
models](benchmarking.md#multi-component-models).

## 9. Know what a change reruns

Each stage has a fingerprint, a SHA-256 of every input that decides its
result ([concepts](concepts.md)). CI runs a stage only when no published
result carries its current fingerprint, and only for the models a push builds:
the models the change touched and the representative models ([which models a
push builds](contributing.md#which-models-a-push-builds)). A feature branch
also reuses the results its base branch published. A model with
`build-on-demand: true`
compiles only when someone requests the build, and its benchmarks need a
separate request. See [on-demand builds](#on-demand-builds).

| Stage | Fingerprint inputs |
| --- | --- |
| conversion | the content of the pinned official model, `conversion.outputs`, `convert.py` with its requirements and the model files it uses, such as `surgery.py`, `tools/model_utils/convert.py` and `tools/model_utils/onnx_graph.py` when imported, and the ONNX opset. See [when to run Convert again](conversion-artifacts.md#when-to-run-convert-again) |
| compile (ONNX) | the model and profile IDs, the target, each component's ID, source content and `parameters`, the pinned `resources`, the profile's calibration pin, the `numerical_fidelity` section, the model's compile scripts, including `surgery.py`, `tools/model_utils/onnx_graph.py` when imported, the Model Compiler version, the ONNX opset, and the shared compile tooling |
| compile (LLiMa) | the content of the checkpoint files, the target, the component's `parameters`, and the Model Compiler version |
| performance | each component's compile run (plus its MPK digest for ONNX), the `performance` declaration, the [benchmark dataset](#the-benchmark-dataset), the optional `benchmark_baseline` and its compile fingerprint, `performance.py`, its requirements and the model scripts it imports, the shared performance tooling for that kind of model, and the DevKit runtime pins |
| accuracy | each component's compile run (plus its MPK digest for ONNX), each `accuracy` dataset's name, pin, `samples` and required metrics, `accuracy.py`, its requirements and the model scripts it imports, the shared accuracy tooling for that kind of model, and the DevKit runtime pins |

The DevKit runtime pins are the platform and Core versions in
[`deps/manifest.json`](../deps/manifest.json). A model packaged as a deployment folder,
Whisper included, also depends on the LLiMa version.

A new compile run changes the benchmark fingerprints too. Its previous measurements
cannot be reused, even if the package contents match.

### The benchmark dataset

When PyNeat measures both performance and accuracy for a build, CI passes the first
entry in `accuracy.datasets` to the performance script. Changing its name or SHA-256
reruns both benchmarks. Changing the sample count, required metrics or a later dataset
reruns only accuracy. For example, replacing Whisper's first FLEURS dataset affects both
benchmarks. Replacing any later dataset affects only accuracy.

Profiles excluded from accuracy and models that MoLE measures use no performance dataset.

### Changes to one model

Each file under `scripts/` belongs to the stages that run it:

| File | Stages it is an input to |
| --- | --- |
| `convert.py`, `requirements-convert.txt`, `utils/convert_helpers.py` | conversion |
| `surgery.py`, `utils/surgery_helpers.py` | conversion and compile |
| `compile.py`, `quantize.py`, `utils/compile_helpers.py` | compile |
| `calibration.py` | compile, and also conversion or a benchmark when `convert.py` or that benchmark imports it |
| `inference.py` | the benchmarks that import it |
| `accuracy.py`, `requirements-accuracy.txt`, `utils/accuracy_helpers.py` | accuracy |
| `performance.py`, `requirements-performance.txt`, `utils/performance_helpers.py` | performance |
| `baseline_accuracy.py` | none |

For a LLiMa model, no script is a compile input. Put each option that changes the compiled
model in the component's `parameters`.

After a change to a conversion input, planning fails for a model with
`compilation.source: conversion` until you run **Vulcan Model Convert** again. The model
then recompiles if the converted files changed, or if the changed file is also a compile
input, as `surgery.py` is.

The next table names the stages whose fingerprints a change moves. A push reruns
them for the models it builds, and for every other model when CI next builds it.

| Change in the model folder | Reruns |
| --- | --- |
| the README, `hero.png`, display metadata, `example_app`, `upstream.paper_url`, `license`, `pipeline`, `reference_metrics`, `runner_class`, `runner_market`, `build-on-demand`, or the model's tests | nothing |
| the source content, a component's `parameters`, the profile's calibration, `numerical_fidelity`, or a `resources` pin or `install_path` | the affected builds, then their benchmarks. For LLiMa, only the checkpoint content and `parameters` count. |
| the `performance` declaration, including `scope` | performance |
| a profile's `benchmark_baseline` | that profile's performance |
| the first `accuracy` dataset or its SHA-256 | accuracy, and performance for each profile that uses it as [the benchmark dataset](#the-benchmark-dataset) |
| another `accuracy` dataset or its pin, or any dataset's `samples` | accuracy |
| `accuracy.build_profiles` | performance for each profile that gains or loses its benchmark dataset. A newly selected profile also runs accuracy if it has no matching result. |

### Changes to shared files

| Change | Reruns |
| --- | --- |
| the Model Compiler pin | every build, then every benchmark |
| the ONNX opset, `onnx.opset` in `deps/manifest.json` | every conversion, then every ONNX build and its benchmarks |
| the platform or Core pin | every benchmark |
| the LLiMa pin | the benchmarks of every model packaged as a deployment folder, Whisper included |
| `scripts/run_model_compilation.sh`, `tools/model_registry/model.py`, `tools/model_registry/mla_stage_simulation.py`, `tools/model_utils/compile.py`, or `tools/model_inputs/images.py` | every ONNX build, then its benchmarks |
| `tools/model_utils/fidelity.py` | the ONNX builds of models that declare `numerical_fidelity`, then their benchmarks |
| `tools/model_utils/onnx_graph.py` | the conversions and ONNX builds (then their benchmarks) whose scripts import it, never LLiMa or Whisper |
| `tools/model_utils/convert.py` | the conversions of models whose `convert.py` imports it |
| `scripts/unpack_benchmark_datasets.sh`, `schemas/model-report.schema.json`, `tools/model_report/__init__.py`, `tools/model_registry/report_publication.py`, or `BENCHMARK_FINGERPRINT_VERSION` in `tools/model_registry/fingerprints.py` | every benchmark |
| `scripts/run_model_performance.sh` | every performance stage |
| `scripts/run_model_accuracy.sh`, `scripts/cache_accuracy_dataset.sh`, `scripts/install_dataset_registry.sh`, `tools/model_registry/runtime_files.py`, or `tools/model_inputs/subset.py` | every accuracy stage |
| `tools/model_inputs/frame.py` | performance of every model that PyNeat measures, Whisper included |
| `tools/model_inputs/package.py` or `tools/model_report/speech_timing.py` | the benchmark stages whose scripts import it |
| `tools/model_report/accuracy.py` | accuracy stages whose scripts import it |
| `tools/model_report/performance.py` | performance stages whose scripts import it |
| `tools/model_inputs/fleurs.py` or `tools/model_report/speech_transcript.py` | both benchmarks of speech recognition models |
| `tools/model_report/speech_performance.py` | performance of speech recognition models |
| `speech_accuracy.py`, `speech_error_rates.py`, `english_normalizer.py` or `english_spelling.json` under `tools/model_report/` | accuracy of speech recognition models |
| `tools/model_inputs/librispeech.py` | accuracy of models that score LibriSpeech |
| `tools/model_inputs/genai_transcription.py` | both benchmarks of the Whisper models |
| `scripts/install_mole_benchmark_runtime.sh` | both benchmarks of LLMs and VLMs |
| `generation_benchmark.py` or `board_telemetry.py` under `tools/model_report/`, or `scripts/stage_benchmark_inputs.sh` | performance of LLMs and VLMs |
| `tools/model_report/genai_accuracy.py` | accuracy of LLMs and VLMs |
| a task's entry in `datasets/<id>.yaml` | accuracy of models with that task that evaluate the dataset |
| `tools/model_report/metrics.json`, `artifact-browser/licenses.json`, `scripts/run_model_tests.sh`, or any tooling not listed here | nothing |

The shared conversion tooling, such as `scripts/run_model_conversion.sh`, is no
fingerprint input either. When a change to it alters converted output, raise
`FINGERPRINT_VERSION` in `tools/model_registry/conversion.py`, so that every
conversion-backed model needs Convert again. Likewise, the benchmarking workflow and
`tools/model_registry/neat_core.py` are not fingerprint inputs because the pinned Core is
already hashed under `runtime`. When a change to either could alter measured results, raise
`BENCHMARK_FINGERPRINT_VERSION` in `tools/model_registry/fingerprints.py` in the same
change.

[`tools/model_registry/fingerprints.py`](../tools/model_registry/fingerprints.py) and
[`tools/model_registry/conversion.py`](../tools/model_registry/conversion.py) compute the
fingerprints.

### Request fresh outputs

Before you request a fresh run, [replay the tests on a saved
output](#run-the-tests-locally). For fresh conversion outputs, dispatch **Vulcan Model
Convert**. For fresh build and benchmark outputs, dispatch **Vulcan Model Orchestrator**
with `models` set to the model and `force_rebuild_all`. It recompiles and remeasures every
selected build. If a selected package is already published for the current commit, this
requires a new commit because a published package cannot be replaced.

## 10. Write the model's tests

Each model carries its own tests in `tests/`, one file per stage, named by
what it checks. A test either exercises the model's scripts, or checks the real
output of its stage by taking that output's fixture from the root
`conftest.py`:

| File | Exercises | Stage-output fixture | That test runs in CI |
| --- | --- | --- | --- |
| `build/test_conversion.py` | `convert.py` | `converted`: the path of the first conversion output | after conversion, before the upload |
| `build/test_compile.py` | `compile.py`, `quantize.py`, calibration, surgery | `compiled`: the build's output directory | after compilation, before the build is published |
| `benchmark/test_accuracy.py` | `accuracy.py` | `accuracy`: the build profile's accuracy report | after the DevKit accuracy stage, before publication |
| `benchmark/test_performance.py` | `performance.py` | `performance`: the build profile's performance report | after the DevKit performance stage, before publication |

Check the actual graph, package and reports first. Verify that accuracy covers
the right samples, throughput measures the declared workload and the Model
Browser receives the expected results.

The benchmarks call the model class directly. In an enabled test file, run
`inference.main()` on a small input and check the printed or saved prediction.
Keep any stand-in for the DevKit inside the test. A customer should be able to
read the example without encountering test options. Add other host tests when
a good score could hide a model error, such as dropping images with no detections.

Import the real script with `load_script("compile")`. The fixture supplies
stand-ins for the compiler and DevKit modules the host lacks. `build_profile`
names the build profile of the given output.

The tests under `tests/benchmark/` also run on the DevKit, in a separate environment that
holds only this repository's package, NumPy, and pytest. Import any other package, such as
`cv2`, `PIL`, `onnx`, or `torch`, inside the test that needs it, with
`pytest.importorskip("onnx")`. An import at the top of the file stops pytest on the
DevKit, and the benchmark then publishes no result for that stage. Pull request CI
installs the development dependencies. It can miss import failures on a DevKit
and skip cases that require optional packages such as PyTorch. Read the skip reasons.

An enabled stage needs a test that reads its output. A failing conversion or
compile test stops the ONNX upload or the build's
publication. A failing measurement test publishes its report with test status
`failed`, then fails the run.

### Set up `tests/tests.yaml`

`tests/tests.yaml` has one entry per stage the model has: `conversion` when
the model has `scripts/convert.py`, `compile` always, `accuracy` when
`model.yaml` declares `accuracy`, and `performance` when it declares
`performance`. `model-registry validate` rejects a missing or extra entry.

`run_tests` controls the stage for every build profile. Keep it enabled.
When one profile needs a new measurement, put only that profile in `pending`
with the reason and tracking issue. Leave the other targets in `expected`.
Use `expected: {}` if every profile is pending.

```yaml
performance:
  run_tests: true
  expected:
    w8a8:
      throughput_fps: 125.4
  pending:
    w16a16: "Waiting for a measurement with native decoding. See #1671."
```

A pending profile **fails** its test and still publishes its report. After
reviewing the report, move the measured values into `expected` and remove the
pending entry. If a stage cannot run tests at all, `run_tests: false` needs
a `skip_reason` with the reason and tracking issue.

After benchmarking, CI checks every planned ONNX profile, including reused
builds. Disabled tests, missing targets, missing evidence and missing measured
baselines fail this check (and pull requests into `main` run the same check
across every active automatic ONNX profile before merge). CI checks each
primary accuracy metric against its measured baseline even when the original
test was skipped: it fails when a score falls more than 8% below or rises more
than 2% above the FP32 baseline, and prints smaller gains up to 2% as notes in
the job summary. It compares saved scores with the current targets and replays
the current model tests on every eligible saved report, even when its recorded
verdict was `passed`. The original run keeps its verdict.

A running `accuracy` or `performance` entry also states what the model must
deliver on a DevKit in `expected`, keyed by every build profile the stage
measures: the latest published values for the profile's declared scope. For
accuracy, key the values by each dataset `accuracy` names, and supply finite
values of accuracy metrics from
[`tools/model_report/metrics.json`](../tools/model_report/metrics.json),
covering at least the metrics that dataset requires. Keep optional expectations such as
top-5: a missing expected measurement fails. For performance, supply
`throughput_fps`, or `rtfx` for a speech recognition model, whose report holds
no throughput. Take the values from the model browser's latest `develop`
results, rounded to 4 decimal places for accuracy and 1 for throughput and RTFx.

When `model.yaml` declares `performance: {scope: components}`, each component
needs its own throughput expectation. All declared components must appear:

```yaml
performance:
  run_tests: true
  expected:
    w8a16:
      components:
        image_encoder:
          throughput_fps: 230.5
        text_encoder:
          throughput_fps: 643.9
```

The shared limits apply to each component separately. Whole-model scope keeps
the flat `expected.<profile>.throughput_fps` form below. A model of several
components measured as a whole may add a `components` map beside it, with every component's
throughput measured alone. See
[independent components](benchmarking.md#independent-components) and
[multi-component models](benchmarking.md#multi-component-models).

A measured value passes when it falls at most 5% below its expected accuracy
or 10% below its expected performance value. For a metric that `metrics.json` marks
lower is better, it may rise by that much instead. Every model uses these limits:
`ACCURACY_ALLOWED_DROP` and `PERFORMANCE_ALLOWED_DROP` in
`tools/model_registry/model_tests.py`.

```yaml
compile:
  run_tests: true
accuracy:
  run_tests: true
  expected:
    w8a8:
      imagenet-2012-val:
        top1_accuracy: 0.7764
        top5_accuracy: 0.9356
performance:
  run_tests: true
  expected:
    w16a16:
      throughput_fps: 578.6
    w8a8:
      throughput_fps: 1491.4
```

`model-registry validate` requires an `expected` value for every build profile
the stage benchmarks. The benchmark test compares the report's metrics with these
values through one shared function. A performance test also checks that the
report records each component's execution plan, which the model browser draws:

```python
from pathlib import Path
from typing import Any

from model_registry.model_tests import measured_shortfalls


def test_performance_meets_its_expected_values(
    performance: dict[str, Any], model_dir: Path, build_profile: str
) -> None:
    assert measured_shortfalls(model_dir, "performance", build_profile, performance) == []


def test_performance_records_the_execution_plan_the_browser_draws(performance: dict[str, Any]) -> None:
    for component in performance["components"].values():
        plan = component["execution_plan"]
        assert (plan["schema"], plan["schema_version"]) == ("sima.neat.execution_plan", 1)
        assert plan["nodes"] and plan["edges"]
```

When a change affects timing or scoring, check each profile's published
DevKit report. Compare the inputs, sample count, decoder settings and timed
steps. For example, keeping 300 detections per frame changes the work a
decoder does compared with keeping 10. Explain the difference before updating
`expected`. If scoring changed, [refresh the matching baseline](local-accuracy-development.md#baseline)
too. Link the reports in the pull request and [replay the updated tests](#run-the-tests-locally).
Editing `tests.yaml` alone triggers no compilation or benchmark.

### Comment out a variant far below its reference score

A build's primary accuracy metric must stay within 8% of its
[reference score](concepts.md#reference-score) in the worse direction. For
example, mAP may fall by up to 8%, while a depth error may rise by up to 8%.
For each dataset, the check uses the first metric in the reference entry
that also appears in `expected`. For example, if mAP comes first and you
also track small-object AP, only mAP gets the 8% check. Both metrics get
the 5% check against their previous DevKit results.

Record the matched [baseline](local-accuracy-development.md#baseline) for each
dataset, using FP32 for an ONNX model and BF16 for an LLM or VLM. Without a
measured baseline, an ONNX model's reference comparison is unverified and
`check-regressions` and `main-merge` fail it.
Only other model formats can fall back to
the authors' score for the evaluated split. The check ignores entries
with `accuracy_gate: false`. These require a `note` explaining the protocol
difference and code owner approval. The model page still shows measured baselines.

The shared limits in `tools/model_registry/model_tests.py` are enforced by
different checks:

- **8% floor (`ACCURACY_ALLOWED_REFERENCE_DROP`):** applies to both expected
  and measured accuracy. `model-registry validate` and `model-registry validate-models`
  check each declared profile's `expected` accuracy (staging, planning,
  publication, and promotion can still load a revision whose expected accuracy
  fails), while the DevKit accuracy test and `scripts/check_onnx_regressions.py`
  check the measured value, even when it passes the separate 5% regression
  check against `expected`.
- **2% exceedance cap (`ACCURACY_ALLOWED_BASELINE_GAIN`):** enforced on
  measured ONNX reports by `scripts/check_onnx_regressions.py` in
  `check-regressions` and `main-merge` (not by `model-registry validate` or the
  local DevKit accuracy test). Gains in `(0%, 2%]` above the FP32 baseline are
  printed as notes in CI summaries, while a quantized score more than 2% better
  than the FP32 baseline fails the regression gate so you check for a stale
  baseline, checkpoint mismatch, or preprocessing/decoding difference before
  releasing.

For example, Depth Anything V2 Small `w8a8_mixed` scored 0.055556 AbsRel on
NYU Depth V2 while it calibrated with histogram MSE. That was close to its
DevKit expectation of 0.0559 but 8.37% above the FP32 baseline of 0.051266, so
the reference check failed. The profile was disabled until its recipe changed.

If a profile fails this check, fix it or comment it out in `model.yaml` so CI
skips its compilation and benchmarks. If it is the only profile, fix the
model or exclude it from the release. Commenting a profile out does not withdraw a
promoted build of it, and the model browser keeps listing that build while its
promotion stands. Ask a maintainer to withdraw it on both `develop` and `main`
([withdraw a promoted build](model-promotion.md#withdraw-a-promoted-build)).

Record the metric, both scores and the gap above the disabled profile. Include
settings that affected the measurement, such as the calibration method and the
number of samples.

```yaml
build_profiles:
  # With histogram MSE on 10 calibration samples, w8a8_mixed scored 0.055556 AbsRel on NYU Depth V2.
  # That is 8.37% above the FP32 baseline of 0.051266, beyond the 8% limit.
  # w8a8_mixed:
  #   calibration_dataset: nyu-depth-v2-cal
  #   components:
  #     model:
  #       parameters:
  #         precision: w8a8
  #         input_name: pixel_values
  #         input_shape: [1, 3, 518, 686]
  #         calibration_samples: 10
  #         bf16_regions: [normalization_residual, attention]
```

Leave the profile's entries in `tests/tests.yaml`. Validation does not check
the values of a profile `model.yaml` leaves out. Disabling a profile in YAML
does not invalidate the other profiles. Editing examples inside Python scripts
changes the fingerprints of the stages that use those files.

### Run the tests locally

In a virtual environment with this checkout's development extra installed
(`python -m pip install '.[dev]'`), run the model's tests from the repository root:

```bash
python -m pytest models/<model-id>/tests
```

Then replay one stage's tests on an output you produced. For example, check a saved
accuracy report of YOLO26n `w8a8`:

```bash
REGISTRY_PYTHON="$(command -v python)" scripts/run_model_tests.sh accuracy models/yolo26n results/accuracy/model-report.json w8a8
```

The accuracy and performance tests need the build profile the report
measured. The conversion and compile tests take only the output. A replay checks the
saved result. To verify a changed recipe, build and measure it again.

`run_model_tests.sh` prints `passed`, `failed`, or `skipped`, as CI publishes
it.

## 11. Write the README

Every model folder has a `README.md` and a `hero.png`. The model page shows the
metrics, variants, components, license, and source links it reads from
`model.yaml` and the published results, then the README. The README adds what
an application developer needs to run the model: what it finds, how to prepare
its input, and how to read its outputs.

[Model README](model-readme.md) has the rules, the template, and the hero
requirements, and `model-registry validate-models` checks them. Draw the hero
with the [illustration guide](illustration-guide.md).

## 12. Validate the contract

```bash
model-registry validate models/<model-id>
model-registry validate-models --repository .
```

These checks establish that the contract is coherent, not that it compiles or
runs. Continue with [Qualify locally](local-development.md) and complete the
full loop for every build before submitting.


## On-demand builds

Set top-level `build-on-demand: true` only for a model that LLiMa compiles
([LLiMa models](#llima-language-and-vision-language-models)). The default is
`false`, and every other model keeps it. A long compile is no reason for the
flag: CI builds a model on every push only when
[`representative-models.yaml`](../representative-models.yaml) lists it, and
otherwise when a push changes it ([which models a push
builds](contributing.md#which-models-a-push-builds)).

On every push, CI
still validates an on-demand model and publishes its model page. It compiles
and benchmarks the model only on request, even when its inputs change. No
fingerprint includes the flag, so changing it reruns nothing.

To request a build, run the **Vulcan Model Orchestrator** workflow on your
branch with both `models` and `profiles` set, such as `models=qwen3_5_0_8b` and
`profiles=w4a16`. An on-demand build needs both selections. The run compiles
the build and publishes it with its package. Its summary shows the build's
`deployment_id`, which promotion uses. On a feature branch, that branch's
model page then offers the build for download.

The run does not measure the build. To benchmark it, run the **Vulcan Model
Benchmarking** workflow for the model and build profile.

If a job fails, rerun the failed jobs within seven days. After that, the run
reports `candidate assembly expired`, and you start a new workflow run.

A published on-demand build is available from `develop` or `main` only after
promotion. Follow [Promote a model](model-promotion.md).

## LLiMa language and vision-language models

Declare a complete language model as one component, with `compilation.format:
huggingface`, `compilation.entrypoint: generate`, and a pinned Hugging Face file
set whose `main_file` is `config.json`. Share the repository/revision while retaining every weight,
tokenizer, processor and chat-template file's path, size and SHA-256. The conventional
recipe is `scripts/compile.sh`. The verified downloader assembles the checkpoint
directory; do not list LLiMa's generated layers as components.

A build profile names one compiled configuration. Start with one profile per
model and set `max_num_tokens: 4096` explicitly in its component `parameters`,
alongside `language_group_size`. Add `input_height` and `input_width` only for
VLMs needing a resolution override. Omit both for text-only LLMs and VLMs whose
native resolution is fixed. Published context and image dimensions come from
compiled parameters; no copied image tensor inventory is needed.

The shared runner forwards these parameters as compiler options after the
checkpoint and output arguments; `compile.sh` must pass them to `llima-compile`.
Keep these values in `model.yaml` rather than duplicating them in the recipe.

The recipe takes two positional paths followed by compiler options and only
compiles. Put supporting Python code in an adjacent `compile.py`, or settings
alone in `config.py` when there is no `compile.py`.
The shared runner writes a direct reproduction command with download instructions
and the resolved graph arguments, alongside those Python files. Reproduction
defaults to four processes; CI keeps the recipe's process count. The Qwen recipe
shows the simple command form; Whisper uses `compile.py` and Gemma MTP uses `config.py`.

Run it through the LLiMa runner, with Model Compiler and LLiMa activated. The
runner passes the selected profile to the recipe as `BUILD_PROFILE_ID`:

```bash
scripts/run_llima_compilation.sh models/qwen3_5_0_8b w4a16 w4a16 /path/to/output
```

The runner downloads the pinned files and passes the recipe a temporary symlink
named after `upstream.repository`, preserving the verified cache and giving
generated files the checkpoint's name. It then runs
`llima-deploy` into `<output-root>/<model>/<profile>/<component>/deployment/`.
This folder contains `devkit/`, `elf_files/`, any `npy_files/`, and the standalone
`compile.sh` with the selected context, image dimensions and other flags,
plus any `compile.py` or `config.py` needed to rerun it. Run
`model-registry verify-artifact <component-output> --write-manifest` to check
the deployment and write `deployment-manifest.json` beside it. The verifier
checksums every file and rejects folders without ELFs, unsafe paths, and links.

`compile-outputs.json` uses `artifact_path: model/deployment-manifest.json`
for Qwen's `model` component and `artifact_sha256` for that manifest's hash.
ONNX outputs keep their MPK fields. CI publishes the deployment folder as
individual files, not as a ZIP, and a download restores the same folder. See
[LLiMa checkpoint and deployment formats](metadata-schema.md#llima-checkpoint-and-deployment-formats).

Whisper sets `entrypoint: transcribe` and uses a model-specific recipe calling
`WhisperModel` directly instead of `llima-compile`. Its profile selects A16W8
and the Whisper mask and log-probe options, without LLM context or image settings.
The runner forwards boolean parameters as `--name` or `--no-name`.

Declare every option that changes the compiled model in component `parameters`, including
precision, group size, context length and image dimensions. The LLiMa [compile
fingerprint](#9-know-what-a-change-reruns) excludes script files.

Enable LLM/VLM performance with `performance: {}` and a `scripts/performance.py`
entry point. Speculative profiles also declare an ordinary `benchmark_baseline`.
See [LLiMa performance](benchmarking.md#llima-text-and-image-performance).
Enable accuracy with an `accuracy` block that declares each dataset with the same pin as
the other LLMs and VLMs that score it, and a `scripts/accuracy.py` copied from
another LLM or VLM, which passes the datasets to `evaluate` in
`tools/model_report/genai_accuracy.py`. Each dataset sets its own `samples`, which may
differ from another model's when the smaller subset falls inside the larger one
([LLMs and VLMs](local-accuracy-development.md#llms-and-vlms)). Add a
`scripts/baseline_accuracy.py` that scores the original checkpoint in BF16
([GenAI baseline](local-accuracy-development.md#genai-baseline)). A speculative profile
declares no accuracy. Omit stages that are not implemented.
