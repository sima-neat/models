# Qualify locally

This guide covers the complete local qualification loop: validate `model.yaml`,
fetch immutable inputs, compile each declared build, check its MPKs, run the
performance and accuracy stages on a Modalix DevKit, and review the evidence.
Commands assume the repository root as the current directory.

Validation, fetching, and matrix checks run on an ordinary development machine
with the contributor tool installed. Compilation requires the exact pinned
Model Compiler environment. The performance and accuracy stages require a
compatible Modalix DevKit. Treat those as distinct required environments and
complete the entire loop before submitting a model pull request.

## Local-first qualification loop

For each supported build, meaning each build profile, complete this sequence
before opening a pull request:

1. Validate the model directory and the complete catalog, and run the
   model's tests.
2. Convert the model locally and run its conversion tests, or fetch its pinned
   ONNX file. Fetch any calibration and fidelity datasets the build needs.
3. Confirm the pinned compiler and the builds the matrix derives from
   `model.yaml`.
4. Compile the build in the pinned Model Compiler environment.
5. Validate the compile outputs and each MPK, run the compile tests, and read
   the fidelity report when one is declared.
6. Run the performance stage on a DevKit when the model declares performance
   for the build profile.
7. Run the accuracy stage on a DevKit when the model declares accuracy for the
   build profile.
8. Review the results and keep them, and the logs, outside the repository.

## Install the contributor tool

Install the repository-pinned Model Compiler first. Then, with its environment
active, install this checkout into it once, from the repository root:

```bash
python -m pip install --no-deps -e .
python -c "import model_utils; print(model_utils.__file__)"
model-registry --help
```

The check prints a path under this checkout's `tools/model_utils/`. A model's
`compile.py` imports helpers from `model_utils`, so they must come from the
same revision as the model's scripts. The editable install reads them from the
checkout, so it stays matched after you pull or switch branches. `--no-deps`
leaves the compiler's packages unchanged and skips `boto3`, which only registry
publication uses.

This install and the published author package share the package name
`sima-neat-model-registry`. Installing one replaces the other in that
environment, so run the check again after either. The editable install also
lists CI-only commands; they need CI's credentials and do not run locally.

### Use the published author package instead

The published package holds only the author commands: validation, verified
downloads, the compile matrix, compile-output and MPK checks, and local package
assembly. It cannot publish models, taxonomy, or results; publication is
CI-only. Use it only when it was built from the revision you compile:

```bash
sima-cli neat install --stg models-utils/model-registry@develop:latest
model-registry --version
git rev-parse --short=12 HEAD
```

A branch build prints `model-registry 0.1.0+<commit>`, the first 12 characters
of the commit it was built from, and a release prints the version of its
`v<version>` tag. When that does not match your checkout, a model's `compile.py`
can fail on a missing or changed helper: install the checkout as above.

The installer finds an active Model Compiler virtual environment, a Model
Compiler installed with the NEAT SDK, or the standard standalone installation.
For a custom location, name the environment explicitly:

```bash
MODEL_COMPILER_HOME=/path/to/model-compiler \
  sima-cli neat install --stg models-utils/model-registry@develop:latest
```

`MODEL_COMPILER_PYTHON` may instead point directly to its Python executable.
The installer keeps the compiler environment's existing dependencies and
places `model-registry` beside its Python executable. Activate that environment
or call the executable from its `bin` directory if it is not on `PATH`.

Models that use calibration, fidelity, or accuracy data also need Dataset
Registry and working Artifactory access. Complete [Datasets for local model
development](datasets.md) before fetching those inputs.

## Validate one model

```bash
model-registry validate models/<model-id>
```

This checks the JSON Schema, taxonomy references, the immutable source policy,
the build profiles' components and calibration datasets, the `pipeline`, the
`numerical_fidelity`, `accuracy`, and `performance` sections and their
scripts, `reference_metrics`, `tests/tests.yaml`, the model folder layout, and
that the recipe exists. A declared `conversion` also needs `scripts/convert.py`
and `scripts/requirements-convert.txt`. Fix the reported field in `model.yaml`; do
not weaken a declaration just to pass validation.

Then validate every model:

```bash
model-registry validate-models --repository .
```

Use Python 3.12 to match CI. The development extra requires Python 3.11 or
later for Pillow 13 and includes pytest and OpenCV.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python -m pytest models/<model-id>/tests
```

`.venv/bin/python -m pytest` with no path runs the whole repository suite.

Run a stage's tests on an output you produced with
`scripts/run_model_tests.sh <stage> models/<model-id> <output> [<profile-id>]`,
where `REGISTRY_PYTHON` names that environment's Python. The stage decides the
output:

| Stage | Output | Profile |
| --- | --- | --- |
| `conversion` | the first conversion output, such as `build/yolo26n/onnx/model.onnx` | not needed |
| `compile` | the build's compile output directory | not needed |
| `performance`, `accuracy` | the `model-report.json` from the DevKit | the one the report measured |

[Write the model's tests](adding-a-model.md#10-write-the-models-tests) explains
the files and where each test runs.

### Check Python formatting

On a feature branch push, the orchestrator runs both Ruff checks before
catalog validation and build planning. Manual runs and pushes to `develop`,
`main`, `release-*` and `integration/*` skip this step. Pull requests also
check formatting against their target branch.

Stage new Python files before running these checks locally.

```bash
.venv/bin/python -m ruff check .
.venv/bin/python scripts/check_python_format.py origin/develop
```

The first command lints the repository. The second checks the full contents
of each tracked `.py` file you added, edited or renamed since your branch
diverged from the target. It includes unstaged edits and flags old formatting
issues in those files. It skips symbolic links, ignored files and the upstream
copies in `skills/sima-compile-model/scripts/`.

If Ruff reports formatting issues, apply its fixes to the same files.

```bash
.venv/bin/python scripts/check_python_format.py origin/develop --fix
```

Review the diff, stage the fixes and rerun both checks. Reformatting a script
changes the [fingerprint](adding-a-model.md#9-know-what-a-change-reruns) of
each stage that hashes it.

## Fetch and verify immutable inputs

Check `compilation.source` in `model.yaml` before fetching the model.
If it is `conversion`, skip `model-registry fetch`. That command needs CI's
saved conversion plan and registry access. Instead, [convert the model
locally](getting-started.md#4-convert-the-checkpoint-to-onnx). The dataset
and resource commands below work independently of the conversion.

For a pinned ONNX file, `fetch` checks the byte count and SHA-256 before
installing the file in the cache.

```bash
model-registry fetch models/<model-id> --component <component-id>
```

Fetch the declared datasets and resources for either source type.

```bash
model-registry fetch-calibration models/<model-id> \
  --build-profile <profile-id> --component <component-id>
model-registry fetch-fidelity-dataset models/<model-id> \
  --build-profile <profile-id> --component <component-id>
model-registry fetch-resources models/<model-id> --output-dir <directory>
```

`fetch-calibration` and `fetch-fidelity-dataset` verify the datasets for the
selected profile and component. With `--json`, they report `kind: none` when
the build needs no such input. Pass the profile's first component to
`fetch-calibration`: the metadata records the calibration dataset there,
whichever component calibrates. `fetch-resources` verifies the pinned `resources`
and lays them out as the package installs them. It prints the directory for a
model with resources and nothing otherwise.

The default cache is `~/.cache/model-registry`. For an isolated cache, use
either form:

```bash
export MODEL_REGISTRY_CACHE="$PWD/.model-registry-cache"
model-registry fetch models/<model-id> --cache-dir "$PWD/.model-registry-cache"
```

`HF_TOKEN` is used when present and never printed. Do not
put tokens, signed URLs, or cache content in model metadata or Git.

## Inspect builds and fingerprints

Confirm the repository compiler pin and the builds `model.yaml` declares:

```bash
model-registry resolve-compiler --repository .
model-registry matrix --repository . --models <model-id>
```

`resolve-compiler` prints the pinned compiler `identity`, `label`, and
`version`. The matrix is deterministic JSON with one entry per build profile.
Each entry names its `compile_invocation_id`, which is the profile ID, its
`component_ids`, and the benchmark `stages` that measure it. Narrow it with
`--profiles` and `--components`.

Pass the compiler identity to see each build's compile fingerprint
(`--compiler-version` requires a pinned source or CI's saved conversion plan):

```bash
model-registry matrix --repository . --models <model-id> \
  --compiler-version <identity>
```

The fingerprint appears as `compile_fingerprint`. Compare it before and after
an edit: an unchanged fingerprint means CI reuses the published compilation.
[What a change reruns](adding-a-model.md#9-know-what-a-change-reruns) lists the
inputs of each fingerprint.

## Compile locally from `model.yaml`

Compilation needs the exact Model Compiler version that `model-registry
resolve-compiler` reports. A normal Python virtual environment is not that
compiler environment. Activate the compiler environment and check that its
Python APIs and compiler executable are available:

```bash
python -c 'import afe; print("Model Compiler Python APIs available")'
command -v mla-masm
```

Model Compiler does not read `model.yaml`. The model's recipe reads its build
profile from `model.yaml` and turns it into importer, quantization, and
compiler calls. Compilation is intentionally model-owned; `model-registry`
does not provide a public compile command.

For a model with a pinned `compilation.source`, `scripts/run_model_compilation.sh`
runs one build the way CI does:

```bash
scripts/run_model_compilation.sh models/<model-id> <profile-id> <profile-id> <output-root>
```

The third argument is the compile invocation, which is named after the
profile. The script fetches the source, resolves the calibration and fidelity
datasets, runs `scripts/compile.py`, writes
`compile-outputs.json` for a single-component recipe that did not, and
validates every declared MPK. Results land in
`<output-root>/<model-id>/<profile-id>/`, with one directory per component.
Set `MODEL_COMPILER_PYTHON` when the compiler's Python is not `python3`, and
`MODEL_REGISTRY_CACHE_DIR` to choose the download cache.

For a local conversion, skip the runner and call `compile.py` directly.
Set `source_paths` to the files your conversion wrote, one per name in
`conversion.outputs`. If the list is absent, use `model.onnx`, as in the
[YOLO26n example](getting-started.md#4-convert-the-checkpoint-to-onnx).
Leave external data such as `model.onnx.ext` beside its graph and out of the list.

```bash
source_paths=(build/yolo26n/onnx/model.onnx)
```

For a pinned ONNX file, set `source_paths` from `fetch` instead. Use the first
component when the model has several.

```bash
mapfile -t source_paths < <(model-registry fetch models/<model-id> \
  --component <component-id> --json | jq -r '.paths[]')
```

For either source, resolve the datasets once. Set `<component-id>` to the
first component the profile lists in `model.yaml`. The recipe takes at most one
calibration dataset and one fidelity dataset for the whole profile. The
metadata records the profile's `calibration_dataset` on its first component,
even when only a later one calibrates, as RF-DETR Nano's decoder does in
`w8a16_w16a16`. Asked for any other component, `fetch-calibration` reports
`kind: none` with an empty path. The fidelity dataset belongs to the model, so
any component returns it.

```bash
calibration_path="$(model-registry fetch-calibration \
  models/<model-id> --build-profile <profile-id> --component <component-id> --json | jq -r .path)"
fidelity_path="$(model-registry fetch-fidelity-dataset \
  models/<model-id> --build-profile <profile-id> --component <component-id> --json | jq -r .path)"
```

Pass each file as a separate `--model`, in any order. Invoke the recipe once
for the profile with a new output directory.

```bash
model_args=()
for path in "${source_paths[@]}"; do
  model_args+=(--model "$path")
done
recipe_args=()
if [[ -n "$calibration_path" ]]; then
  recipe_args=(--dataset "$calibration_path")
fi
if [[ -n "$fidelity_path" ]]; then
  recipe_args+=(--fidelity-dataset "$fidelity_path")
fi

python models/<model-id>/scripts/compile.py \
  "${model_args[@]}" \
  --output-dir <new-output-directory> \
  --build-profile <profile-id> \
  "${recipe_args[@]}"
```

In short, the interface is `compile.py --model <verified-entrypoint>`, with one
`--model` per conversion output, then `--output-dir <directory> --build-profile
<profile-id>`, plus the optional dataset flags. CI's runner also passes
`--compile-invocation <profile-id>`. The recipe derives it from the build
profile when you leave it out.
The recipe runs once and writes every component's MPK.

### Check the compile outputs

Each component directory must contain exactly one `*_mpk.tar.gz`. Validate an
MPK with:

```bash
model-registry verify-mpk <output-directory>/<component-id>
```

Then validate `compile-outputs.json`. Many recipes write it themselves:
every multi-component recipe, which must also list each component's
`derived_graphs` digest, and single-component recipes that list
`runtime_files`, such as Nemotron 80 ms. Record it only when the recipe wrote
none, as CI's runner does. `record-compile-outputs` refuses to replace a
manifest that lists `runtime_files` or `derived_graphs`.

```bash
manifest=<output-directory>/compile-outputs.json
if [[ ! -f "$manifest" ]]; then
  model-registry record-compile-outputs <output-directory> \
    --model-id <model-id> --build-profile-id <profile-id> \
    --compile-invocation-id <profile-id> --components <component-ids>
fi
model-registry validate-compile-outputs "$manifest" \
  --output-root <output-directory> --model-id <model-id> \
  --build-profile-id <profile-id> --compile-invocation-id <profile-id> \
  --components <component-ids>
```

`<component-ids>` lists the profile's component IDs, separated by commas.

When `model.yaml` declares `numerical_fidelity`, read
`<output-directory>/fidelity.json` and confirm its metrics are what the
section's status claims. See [Accuracy and
fidelity](local-accuracy-development.md#compile-time-fidelity).

`model-registry assemble-package` builds the download ZIP only from CI's
compile results. It reads `<model-id>/<profile-id>/<component-id>/compile-result.json`
under `--compiled-dir` and requires provenance in it that names the model,
profile, component, target and source SHA-256. A local compile writes no such
file, and writing one by hand would invent that provenance. To run a local
build, lay it out as [Prepare a local build for
inference](#prepare-a-local-build-for-inference) describes.

Keep MPKs and compiler intermediates outside the repository or in an ignored
directory, and never commit them. If the pinned compiler is not installed, get
access to it before continuing; validation alone is not enough to submit.

## Prepare a local build for inference

Lay out a local build from its `compile-outputs.json`. Leave each MPK
compressed. For YOLO26n, the `model/` folder already has everything you need.
For a build with several components or extra runtime files, open
`build/<model>/<profile>/compile-outputs.json`.

1. Create an empty folder for this build.
2. Copy each file listed under `outputs` at `mpk_path` into the top level
   of that folder. Keep the filenames. RF-DETR Nano needs both the backbone
   and decoder MPKs, even if they came from separate directories.
3. Copy each file listed under `runtime_files` to the same relative `path`
   in the new folder. YOLO-World S needs `prompt_assets/` beside the two
   MPKs. Nemotron 80 ms needs `model/` beside its encoder MPK.
4. If `model.yaml` lists `resources`, fetch them into that same folder.
   Supertonic 3 needs the CPU models and voices under `supertonic-3/` in
   addition to its MPKs and runtime file.

   ```bash
   model-registry fetch-resources models/<model-id> --output-dir <package-folder>
   ```

For [image matching](getting-started.md#match-two-images), repeat these steps
for the second package. Keep both scripts in their original folders and pass
both package folders in order, extractor first.

For one model, copy the folder and its `inference.py` to the DevKit. For example,
if you named your folder `rf_detr_nano`, run this beside a photo called
`frame.jpg`.

```bash
~/pyneat/bin/python inference.py --model-package-dir rf_detr_nano --input frame.jpg
```

## Benchmark locally on a Modalix DevKit

If the model has `scripts/inference.py`, [try one input](getting-started.md#run-inference-on-one-image)
before measuring it. A matcher benchmark uses stored features and needs no extractor.
The benchmark scripts still take `--mpk` and any required `--resources`.
Keep the inference script beside the benchmark scripts that import it.

The performance stage runs the model's `scripts/performance.py`
once per benchmarked build profile, with every component's MPK, and measures
the configured pipeline. See [what one sample
covers](benchmarking.md#what-one-sample-covers), and read the report's `workload` for
what this script timed.

Complete the DevKit setup in [DevKit performance](benchmarking.md#set-up-a-devkit)
once. Then copy the exact compiled MPKs, the model folder,
`tools/model_report`, and `tools/model_inputs` to the DevKit, extract the model's accuracy dataset as
for [accuracy](local-accuracy-development.md#run-it-on-a-devkit), and install
the model's performance dependencies in a temporary directory. ResNet-50
uses Pillow to resize and crop the input.

```bash
site=$(mktemp -d)
~/pyneat/bin/python -m pip install --no-deps --only-binary=:all: --target "$site" \
  -r models/resnet_50/scripts/requirements-performance.txt
PYTHONPATH="$PWD/tools:$site${PYTHONPATH:+:$PYTHONPATH}" ~/pyneat/bin/python models/resnet_50/scripts/performance.py \
  --mpk /workspace/resnet_50_w8a8_mpk.tar.gz \
  --dataset imagenet-2012-val=/media/nvme/datasets/imagenet-2012-val \
  --output /workspace/performance 2>&1 | tee /workspace/performance.log
```

A multi-component model takes one `--mpk <component>=<path>` per component;
see [Multi-component models](benchmarking.md#multi-component-models). Confirm
a successful exit and check the saved `performance/model-report.json` for
`latency_avg_ms`, `throughput_fps`, and the power metrics under `metrics`, and
its `runtime.pyneat` version. A speech recognition report holds `rtfx` in
place of `throughput_fps`. For the script's settings, follow [DevKit
performance](benchmarking.md#the-performance-script).
Keep the report and log outside Git.

`scripts/run_model_performance.sh <model-dir> <profile-id> <output-root>
<result-directory>` runs the stage the way CI does against a local compile
output: it also unpacks the dataset
([benchmark input](benchmarking.md#benchmark-input)), sets the MLA and CPU
clocks, and runs `model-registry check-report`. It needs a full `model-registry`
install from this checkout (`python -m pip install .`) with Dataset Registry,
named by `REGISTRY_PYTHON`, a mounted NVMe at `/media/nvme`, and passwordless
`sudo` for the clocks.

## Measure declared accuracy locally

Run this step when `model.yaml` declares `accuracy` for the build profile; the
matrix lists `accuracy` in the profile's `stages`.

`scripts/run_model_accuracy.sh` runs the accuracy stage on a DevKit against a
local compile output:

```bash
scripts/run_model_accuracy.sh models/<model-id> <profile-id> <output-root> <result-directory>
```

It needs a full `model-registry` install from this checkout (`python -m pip
install .`) with Dataset Registry, named by `REGISTRY_PYTHON`, and PyNeat,
named by `PYNEAT_PYTHON`. It writes `model-report.json`, `accuracy.log`, and
`environment.json`. For a short smoke test, run `accuracy.py` directly with
`--limit`. [Accuracy and fidelity](local-accuracy-development.md#accuracy-on-the-devkit)
covers both forms and the report.

## Finish the local review

Before leaving the local workflow, confirm that:

- the model and the complete catalog validate, and the model's tests pass,
  including each stage's tests on its local output;
- every intended build appears in the matrix;
- every build compiles and its compile outputs and MPKs validate;
- each declared fidelity report has the expected metrics;
- the performance stage succeeds when declared, on those exact MPKs, with the
  required metrics;
- the accuracy stage succeeds when declared, with the expected sample count and
  required metrics;
- each build's main accuracy metric stays [within 8% of its reference
  score](adding-a-model.md#comment-out-a-variant-far-below-its-reference-score),
  which for an ONNX model is its [measured
  baseline](local-accuracy-development.md#baseline); and
- fetched inputs, MPKs, reports, and logs remain outside the repository.

Summarize each stage in the pull request. A compact record such as `validate:
pass`, `compile w8a8/model: pass`, `performance: pass`, and `accuracy:
not declared` is clearer than a broad claim that local testing passed.

When this checklist passes, continue to [Submit for review](contributing.md).

## Common failures

| Failure | What to check |
| --- | --- |
| `No module named 'model_utils'`, or an `ImportError` from `model_utils` in `compile.py` | The Model Compiler environment has no install of this checkout, or holds a package built from another revision. [Install the checkout](#install-the-contributor-tool) and run its import check. |
| `unknown model id(s)` | Pass the folder name under `models/`. The folder name is the model ID, and `model.yaml` does not repeat it. |
| Unknown or incompatible taxonomy ID | Select an ID from the canonical taxonomy or propose a reviewed taxonomy change. |
| `source.sha256` or size mismatch | Hash and measure the exact immutable bytes addressed by `source.uri`. |
| `resolve conversion with plan-stages before compilation` | The model compiles from a conversion, so `fetch`, `matrix --compiler-version`, and `scripts/run_model_compilation.sh` need CI's saved conversion plan. [Convert it locally and call `compile.py` directly](#compile-locally-from-modelyaml). |
| Source host or URL rejected | Use one of the [approved forms](adding-a-model.md#3-pin-every-input), and pin a GitHub release file or a Meta AI Research checkpoint only as `conversion.source`. |
| Referenced file does not exist | Keep recipe and surgery paths under the model's `scripts/`; a declared `conversion` also needs `scripts/convert.py` and `scripts/requirements-convert.txt`. |
| Unexpected file in the model directory | A model directory holds only `model.yaml`, `README.md`, `hero.png`, `scripts/`, and `tests/`. |
| `set up exactly the stages this model has` or `unexpected test files` | Give `tests/tests.yaml` one entry per stage the model has, and keep only `tests.yaml`, the stage test files, and `fixtures/` under `tests/` ([write the model's tests](adding-a-model.md#10-write-the-models-tests)). |
| `tests run but tests/<group>/test_<stage>.py is missing` | Add the stage's test file, or set the stage's `run_tests: false` with a `skip_reason`. |
| `accuracy.expected.<profile> lacks` or `performance.expected.<profile> lacks` | Add the build profile's latest published value under `expected` ([set up `tests/tests.yaml`](adding-a-model.md#set-up-teststestsyaml)). |
| `each component must also be measured alone` or `a single-component model is measured only as the whole model` | A model of several components measured as a whole passes each component's report measured alone to `model_report.from_performance()` as `components`; a single-component model passes none ([multi-component models](benchmarking.md#multi-component-models)). |
| Build missing from the matrix | Check the requested model, profile, and component IDs against `model.yaml`. |
| Unexpected MPK count | Start from an empty output directory. A build writes exactly one MPK per component. |


## Compile an LLM or VLM with LLiMa

For a Hugging Face language or vision-language model, use the LLiMa runner:

```bash
scripts/run_llima_compilation.sh models/<model-id> <profile-id> <profile-id> /path/to/output
model-registry verify-artifact /path/to/output/<model-id>/<profile-id>/<component-id> --write-manifest
```

Activate the matching LLiMa and pinned Model Compiler tools first. The recipe
calls `llima-compile`, except for Whisper, whose recipe calls LLiMa's Python
API. The runner verifies the pinned checkpoint download, calls that recipe, saves the recipe's complete arguments in a standalone
`compile.sh`, and runs `llima-deploy`. It writes
`<model-id>/<profile-id>/<component-id>/deployment/` with `devkit/`, `elf_files/`,
any `npy_files/`, and that script. The runner then verifies the folder and writes
`deployment-manifest.json` beside it. Run the second command to repeat that check
later. `compile-outputs.json` points to `<component-id>/deployment-manifest.json`
and hashes that index; it does not point to an archive.

A profile is a named compilation configuration in `model.yaml`. For an LLM or a
VLM, its component parameters explicitly set `max_num_tokens: 4096` and
`language_group_size`.
Add `input_height` and `input_width` only for VLMs needing a resolution override;
omit them for LLMs and fixed-resolution VLMs. The runner forwards declared
settings to the recipe. Additional compiled configurations use separate profiles.

See [on-demand builds](adding-a-model.md#on-demand-builds)
for how to request a CI build of a model that sets `build-on-demand`.
See [LLiMa model definitions](adding-a-model.md#llima-language-and-vision-language-models)
for the source and package contracts.
