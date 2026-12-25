# Architecture

What this repository owns, what each folder holds, and which module owns which job. Read
it before you add shared code, move a file, or change what a stage depends on. How CI runs
the stages is in [CI flow](ci-flow.md). What a run records is in
[publication](publication.md).

## Component boundaries

This repository holds reviewable inputs: model definitions, schemas, shared tooling, runner
scripts, workflows, and the model browser. It stores no ONNX file, dataset, MPK, log, or
result. `tests/test_target_branch_checks.py` rejects a committed file over 2 MiB. Compiled
artifacts and results live in the Vulcan registry, which records each object's storage key,
version, size, and SHA-256.

| Component | Owns | Where this repository meets it |
| --- | --- | --- |
| This repository | `models/<model_id>/` definitions and model code, `schemas/`, the shared tooling in `tools/`, the runner scripts in `scripts/`, the workflows, and the model browser | |
| Vulcan | The artifact registry API (runs, artifacts, measurements, catalog snapshots, deployments), object storage, the self-hosted Model Compiler and DevKit runners, and the reusable workflows in `sima-neat/.github` | `registry_http.py` signs each request and sends an idempotency key. The registry owns the catalog fields `approved_deployments` and `branch_deployments` (`SERVER_OWNED_SELECTIONS` in `registry.py`). Its environment specification holds the runner approvals that `authorize-runner-matrix` reads. |
| Dataset Registry (`sima-neat/dataset`) | Dataset identities, archives, and the `dataset-registry` resolver | `model.yaml` pins each archive by ID, variant, SHA-256, and size. `resolve_dataset` in `fetch.py` calls `dataset-registry resolve` and verifies both values. `datasets/<id>.yaml` here holds only the accuracy metrics each task must report. |
| Model Compiler | Quantization, compilation, and the `mla-msim` simulator | `deps/manifest.json` pins one version for every model. `resolve_model_compiler` in `dependencies.py` derives its identity and runner label. A model's `scripts/compile.py` calls the compiler. |
| Core and PyNeat | Loading an MPK, running it on a DevKit, and the benchmark API (`Model.benchmark`, `BenchmarkReport`) | `deps/manifest.json` names the package in `neat-core.install_target`, and `neat_core.py` installs it before a benchmark. Where present, `inference.py` runs the application example with the same class defaults as both benchmarks ([one inference pipeline](#one-inference-pipeline)). |
| LLiMa | `llima-compile`, `llima-deploy`, the LLM and VLM runtime, and the MoLE benchmark | [LLiMa builds](llima-builds.md) |
| `sima-cli` | Package installation on hosts and DevKits | `packaging/model-registry/build.sh` builds the author package with `sima-cli packages build`. CI installs Core and the Dataset Registry wheel with `sima-cli neat install`. |

Three rules follow from these boundaries:

- Model-specific code lives in `models/<model_id>/scripts/`. Download, checksum, cache,
  validation, report, and publication code lives in `tools/`. [Model scripts](#model-scripts)
  says which file owns each step.
- A stage runs the same way locally and in CI, because both call the same runner script in
  `scripts/`.
- Customers can copy a model's `inference.py` to a DevKit and run it without `tools/`.
  The [import rules](../coding-style.md#imports) keep FP32 scoring usable on a host without PyNeat.
  Benchmark scripts can use `tools/model_report` and `tools/model_inputs`, but never
  `model_registry`. [One inference pipeline](#one-inference-pipeline) shows which
  script owns which step. The report writer in
  `model_report/__init__.py` needs only the Python standard library and PyNeat, and
  `model_inputs` only what PyNeat's environment has, so both run inside it.
  `generation_benchmark.py` and `genai_accuracy.py` also import the MoLE environment's
  packages, and run in it.

The product name is Model Browser. Commands, code, and paths keep `model-registry` and
`model_registry`. "Registry" alone names the Vulcan service that stores runs and artifacts.

## Model scripts

A customer opens a model's `scripts/` to learn what to run, how the model changes at each
step, and where each result lands. Each step therefore has one owning file, and the
decisions stay in the model's own scripts. This applies to models whose
`compilation.format` is `onnx`. A LLiMa model compiles with `compile.sh`
([LLiMa builds](llima-builds.md)).

```text
model.yaml + verified upstream source
  → convert.py ⇄ surgery.prepare_model, only for structural changes
  → checked float ONNX graph(s) + runtime assets, one file per conversion.outputs name
      ├─ host: baseline_accuracy.py → FP32 predictions → accuracy.py's scoring → reviewed reference
      └─ compile.py, one build profile
           ← calibration.prepare_calibration_data(...), plain arrays, only when a component declares calibration_samples
           ← quantize.quantization_config(parameters)
           ← quantize.apply_mixed_precision(copy, profile_id), only for a marked profile
           → AFE load → wrap the arrays → quantize → verify → compile, visible in compile.py
  → audited MPK per component → model package
  → inference.py class → standalone CLI, accuracy.py, performance.py
```

A model with a pinned compiler-ready ONNX and no conversion starts at the checked graph. CI checks
only the generic public names each file defines, and review judges the engineering
([names CI checks](../skills/models-write-scripts/references/workflow.md#names-ci-checks)).

| File | Owns | Reruns when edited |
|---|---|---|
| `convert.py`, optional `utils/convert_helpers.py` | Selecting and verifying the source, the upstream export, export checks, the call to `surgery.prepare_model`, the comparison with the upstream outputs, and writing `conversion.outputs` in order. Reuses `model_utils.onnx_graph` before creating a local helper | conversion |
| `surgery.py`, optional `utils/surgery_helpers.py` | Structural rewrites, cuts and component splits, their tensor interfaces, and checks before and after each mutation. A PyTorch rewrite can load the verified checkpoint before export. No command line in the pipeline. CLIP ViT-B/16 and SigLIP 2 keep a maintenance command that regenerates their committed text-encoder check file. Reuses `model_utils.onnx_graph` before creating a local helper | conversion and compile |
| `calibration.py` | Sample selection and preprocessing. `prepare_calibration_data` returns plain arrays and never touches the compiler. Host preprocessing other stages share, such as an image transform a conversion check or a benchmark reuses | compile, and each conversion or benchmark that imports it |
| `quantize.py` | `quantization_config(parameters)`, optional `apply_mixed_precision(model, profile_id)` (marks a copy and returns the model unchanged for any other profile) or Q/DQ graph quantization, `require_mixed_precision` (post-quantization AFE precision verification with lazy `QuantizationPrecision` import), and `quantize_cpu_graph`. Import-only | compile |
| `compile.py`, optional `utils/compile_helpers.py` | One build profile: its component parameters, the compiler load, quantize, verify and compile calls, wrapping calibration arrays in compiler input types, and `quantized.execute`. Only `compile.py` and `quantize.py` [use the compiler](../rules.md#compile). Reuses `tools/model_utils/` directly ([module map](#toolsmodel_utils)). Optional `utils/compile_helpers.py` holds only model-specific support beyond them | compile |
| `inference.py` | The standalone class and CLI ([one inference pipeline](#one-inference-pipeline)) | each benchmark that imports it |
| `accuracy.py`, optional `utils/accuracy_helpers.py` | Dataset split, `subset.sample`, metrics, denominators, `load_dataset`, `predict`, and `evaluate`. Reuses `model_report.accuracy` for generic CLI, `--mpk`, queue, prefetch, progress, and report plumbing. Optional `utils/accuracy_helpers.py` holds only task- or model-specific mechanics beyond it (such as format conversion, dataset parsers, or scoring geometry) | accuracy |
| `performance.py`, optional `utils/performance_helpers.py` | Constants, sample input choice, untimed `infer()` precheck, `BenchmarkOptions` and `model.benchmark()` (or `perf_counter()` and `TelemetryMonitor` for dependent pipelines), and `workload` with `Not timed:`. Reuses `model_report.performance` and `frame.load_frame` for generic CLI, `--mpk`, and 720p frame loading. Optional `utils/performance_helpers.py` holds only model- or pipeline-specific mechanics beyond them (such as runtime staging or dependent runner threads) | performance |
| `baseline_accuracy.py` | The source-model reference run on a host, writing a candidate `reference_metrics` entry for review | nothing |

Before moving code between these files, list every consumer of what moves: `calibration.py`
can serve a conversion check, the compile, a benchmark and the baseline at once. The
[script guides](../skills/models-write-scripts/SKILL.md) give each file's shape, and
[workflow.md](../skills/models-write-scripts/references/workflow.md) traces one model through
all of them. A recompiled build changes benchmark identity, so its benchmarks also run again.

### Shared and local helpers

Three places hold code that is not a recipe step:

- **`tools/model_registry`** owns the lifecycle: `model.yaml` loading, source verification,
  fetching, fingerprints, CI and publication. Board scripts never import it.
- **`tools/model_utils`** holds the script mechanics every recipe shares
  ([module map](#toolsmodel_utils)): conversion CLI and source handling (`convert.py`), compiler-free
  ONNX graph and export utilities (`onnx_graph.py`), compile CLI, parameters, log level, build dir,
  MPK audits, and subprocess workers (`compile.py`), and fidelity comparison and reporting
  (`fidelity.py`). It runs in the conversion or Model Compiler environment, never on a DevKit.
- **`models/<model_id>/scripts/utils/`** holds **optional** stage helpers (`convert_helpers.py`,
  `surgery_helpers.py`, `compile_helpers.py`, `accuracy_helpers.py`, `performance_helpers.py`)
  beside a docstring-only `__init__.py`, deleted when no stage helper remains. Create a helper only
  for model- or task-specific support beyond `tools/model_utils/`, `model_report.accuracy`,
  `model_report.performance`, and
  `frame.load_frame`, never as a trivial forwarding wrapper. Each file is an
  input of its own stage only (and `surgery_helpers.py` of conversion and compile), so editing an
  accuracy helper remeasures accuracy and nothing else. Follow
  [helpers.md](../skills/models-write-scripts/references/helpers.md) for the exact boundaries and
  [host imports](../skills/models-write-scripts/references/workflow.md#host-imports-stay-compiler-free)
  for compiler-free and lean-venv import rules. `inference.py` stays standalone and imports none of
  them.

A shared helper holds identical semantics with real consumers. It takes no model-specific
switch, forwarding layer, base class or registration framework, because a branch for one model
in a shared file recompiles or remeasures every model that hashes it. A step that differs
keeps its own code in the model's folder. Direct AFE calls, quantization settings and BF16 region
names, calibration sample choices, named graph rewrites, `Model.benchmark()`, clocks, and
evaluation protocols stay visible in the stage scripts.

### Imports across hosts

Accuracy, the baseline, and host tests import constants, preprocessing, decoding and
scoring on a machine without PyNeat or the Model Compiler. A module host code imports loads
without either ([host imports](../skills/models-write-scripts/references/workflow.md#host-imports-stay-compiler-free)).
Keep `model_inputs` and `model_report` the only `tools/` packages a board script imports.

## One inference pipeline

A model with `scripts/inference.py` runs one prediction path for the customer
application and both benchmarks. The [inference guide](../skills/models-write-scripts/references/inference.md)
owns the code shape and [rules.md](../rules.md#benchmark) the rules.

```text
extracted ZIP directory ────────────────┐
verified stage paths → package layout ──┘
    ↓
model = Model(model_package_dir, **overrides)
    │
    ├─ sample + caller-held prepared input → infer → owned prediction
    └─ transcribe → new_state → infer(window, state) in order → text updates

accuracy.py     → CPU prefetch → configured handles: bounded push/pull, or infer() when justified
                → ordered predictions → dataset format → scoring
performance.py  → image or features: infer once → close the runners → real tensor → Model.benchmark
                → components that feed each other: overlapped end-to-end run → Model.benchmark on each
                → speech: warm up → time recordings with fresh state
baseline_accuracy.py       → converted or pinned ONNX graph + host preprocessing and decoding → scoring → reference-metrics.yaml
```

- Two independent packages can share a [CLI example](../skills/models-write-scripts/references/inference.md#composing-models).
  The caller passes the first result to the second class. Neither class loads the other.
- A customer extracts one build into its own folder. The stage scripts keep
  `--mpk` and `--resources`. Use the package folder directly when its files
  match, otherwise link verified inputs into a temporary directory. Resolve
  files with `tools/model_inputs/package.py` outside the measured workload.
  Only stages importing that helper hash it. Never infer a component role
  from archive order. Both paths use the same constructor.
- The class owns preprocessing, transfers between components and decoding.
  Both benchmarks use its defaults. `accuracy.py` scores the full result before
  any display filter. It may queue independent samples on the configured
  handles with the class's existing operations, keeping prediction and graph
  parity with `infer()` ([scheduling](../skills/models-write-scripts/references/accuracy.md#scheduling)). `performance.py` passes
  the same configured models to `Model.benchmark`, so it measures the graph and its options as
  the application runs them. CPU steps outside that graph are not timed, and `workload` names them
  ([what to time](../skills/models-write-scripts/references/performance.md#what-to-time)).
- RF-DETR Nano's backbone feeds its decoder, so Core cannot measure one prediction in one call.
  All three paths share the CPU proposal selection, the proposal tensor transfer,
  Neat's `DetrFocal` box decode, and the final box scaling and category filtering,
  and its end-to-end measurement includes them.
- Nemotron 80 ms shares `transcribe()` with both speech stages through
  `speech_timing.timed_transcribe()`, which owns the clock.
- Keep dependent updates in order. An image segmentation map follows
  the detector path, with its output size set in the constructor and separate
  from the input capacity.
- `inference.py` is a benchmark input only of a stage that imports it, directly or
  through a sibling (`local_imports` in `tools/model_registry/conversion.py`, which `fingerprints.py` calls), and never a conversion
  or compile input.

## Directory contract

```text
.github/workflows/         every workflow (ci-flow.md)
agents/                    for agents working in this repository, never shipped: rules.md,
                           change-map.md, coding-style.md, skills/, and references/, which
                           explains tooling, CI, publication, and operations
artifact-browser/          the model browser app, preview.py, licenses.json, fixtures
config/                    model-browser-deployment-environment.json: protection settings of
                           the GitHub environment that gates manual browser deployment
datasets/                  <dataset id>.yaml: the accuracy metrics each task must report
deps/                      manifest.json: platform, Model Compiler, Core, and LLiMa pins
docs/                      the published site, for people who reproduce or add a model
models/<model_id>/         model.yaml, README.md, hero.png, scripts/, tests/
packaging/model-registry/  build, installer, and checks for the author package
schemas/                   JSON Schemas: model, model tests, dataset requirements, package
                           manifest, model report, numerical fidelity, MLA stage
                           simulation, licenses
scripts/                   one runner script per stage, and CI helper scripts
skills/                    skills for customers' agents, which sima-cli ships alone
taxonomies/                model-taxonomy.yaml: model categories and display labels
tests/                     repository-wide tests, browser tests in tests/browser/, fixtures
tools/model_registry/      the model-registry command and the shared lifecycle code
tools/model_utils/         conversion, compile, and fidelity mechanics that model scripts share
tools/model_report/        the report writer and metric vocabulary used on the DevKit
tools/model_inputs/        the image listing, subset draw, package staging, benchmark frame and
                           plumbing, and FLEURS, LibriSpeech, and GenAI transcription helpers model
                           scripts share
website/                   the Docusaurus site and the scripts that assemble the portal
```

Root files: `pyproject.toml` installs `tools/` as the `model-registry` command.
`conftest.py` provides pytest setup, script loading and stage-output fixtures
([test helper placement](../rules.md#tests)). `naming-conventions.yaml` is an
author reference for build profile IDs and MPK names, and no code loads it. `state.json`
is the registry release state ([CI flow](ci-flow.md#registry-release-state)).
`representative-models.yaml` names the models every push builds and benchmarks
([which models a push plans](branch-catalogs.md#which-models-a-push-plans)).

A model folder may hold only the entries in `MODEL_FOLDER_ENTRIES` (`model.py`), and
`validate` rejects any other entry. A model's `tests/` may hold only `TESTS_DIR_ENTRIES`
(`model_tests.py`).

## Module map

### `tools/model_registry`

One module per job. Put a new operation in the module that owns its job. Give a new job a
new module named after what it does, and add a row here. `build.sh` removes the modules
marked CI only from the author package.

| Module | Owns |
| --- | --- |
| `cli.py` | The `model-registry` command. `AUTHOR_COMMANDS` lists the commands the author package exposes. |
| `model.py` | Loading and validating `model.yaml` and the model folder (`load_models`). Expanding it into components, build profiles with their one compile invocation, and the `default` package. Declared conversion outputs (`conversion_outputs`) and MPK file names (`mpk_filename`). It is in `COMPILE_TOOLING`, so an edit recompiles every ONNX build: a rule that only a benchmark needs goes in `benchmark_declarations.py`. |
| `compile_matrix.py` | The compile matrix: one entry per compile invocation, with its compile fingerprint and the benchmark stages that measure it (`build_matrix`). |
| `orchestrator_outputs.py` (CI only) | Splits dynamic matrices into batches (`split_matrix`) so no GitHub Actions strategy exceeds 256 jobs, checks each job's combined UTF-16 output budget, and builds the job outputs and summaries for `plan` (`plan_outputs`) and `authorize-runner-classes` (`authorization_outputs`). |
| `fingerprints.py` | `compile_fingerprint`, `benchmark_fingerprint`, the shared files each one hashes, and each benchmark's run type. |
| `stage_plan.py` | Which models a push plans (`load_representative_models`, `models_planned_by_push`), which builds compile and which benchmarks run (`plan_stages`), the registry reads that decision needs, base-branch resolution, the merge of source catalogs, and the check that `main` can take a merge from `develop` without compiling, losing a result, promoting a build without results, or keeping a promoted build of a profile that no longer builds on demand (`find_main_merge_blockers`). |
| `conversion.py` | The conversion fingerprint, bundles, conversion publication, the saved selection a plan records, and exact downloads. |
| `registry_http.py` | The signed HTTP transport, and registry reads that sign only requests to the configured IAM API, including the retry of a denied build-file read. |
| `registry.py` (CI only) | Publishing compile runs, packages with their fidelity report and MLA stage simulation, model documentation, and the branch catalog. Staging a published build's receipts and file list for a benchmark (`stage-registry-build`). |
| `candidates.py` (CI only) | On-demand candidates: publication, run binding, finalization, and selection in a feature catalog. |
| `catalog_selection.py` (CI only) | Publishing `main`'s complete catalog as the selection for its platform and Core release, with its `catalog_qualification` run, and making it the platform's default (`publish-selection`). |
| `promotions.py` (CI only) | Promotion requests, decisions, receipts, and the benchmark reference refresh after a promotion. |
| `report_publication.py` (CI only) | Checking a `model-report.json` against `model.yaml` (`check_report`) and publishing one benchmark run (`publish_report`). |
| `compiler_transfer.py` (CI only) | Moving compiler output between the jobs of one workflow run through private storage, and refusing links it cannot send. |
| `neat_core.py` (CI only) | Resolving the selected Core artifact and installing it only when the installed one differs or `pyneat` cannot be imported. |
| `benchmark_declarations.py` | The `performance` and `accuracy` declarations: benchmarked profiles, stage scripts, required metrics, `reference_metrics` validation, the check that `performance.samples` has a `benchmark_baseline` profile, the dataset names the model browser shows, and which Python measures a model on a DevKit (`benchmark_runner`). |
| `artifact.py` | `compile-outputs.json` validation, MPK and LLiMa deployment verification, the LLiMa reproduction recipe, and deployment file indexes. |
| `runtime_files.py` | Path and checksum validation of a compile's `runtime_files`, and their restoration from a package ZIP. |
| `mla_stage_simulation.py` | The simulator's operation counts and latency for each MLA stage (`simulate-mla-stages`). |
| `package.py` | Assembling a profile's `default` package from MPKs, pinned `resources`, and `runtime_files`, or from a complete LLiMa deployment folder. |
| `dependencies.py` | Resolving the Model Compiler and DevKit runtime pins in `deps/manifest.json`, and the ONNX opset every model exports at (`onnx_opset_version`, `require_onnx_opset_version`). |
| `fetch.py` | Verified downloads, the cache, dataset resolution through the Dataset Registry, the verified unpack of a dataset read in place from the DevKit pool's shared dataset archive share (`unpack_shared_dataset`), unsigned registry reads, and the DevKit's download of a staged build by compile run (`download-build`). |
| `source.py` | The approved source hosts (`HTTPS_HOST_CHECKS`), source identity, and URL redaction. |
| `taxonomy.py` | Loading the taxonomy and validating a model's categories. |
| `documentation.py` | Loading and validating a model's README and hero image, and the example application page the model browser links. |
| `runner_approval.py` | Authorizing requested compile runner classes and markets, and selecting the runner audit fields a compile run records. |
| `model_tests.py` | Each model's test files and `tests/tests.yaml`, the comparison of a report with its expected values and of measured accuracy with the reference score, an accuracy report's sample counts against each dataset's `samples` (`accuracy_sample_shortfalls`), the reference rule for expected accuracy that `validate` and `validate-models` apply (`require_reference_accuracy`), and the test outcomes. |
| `errors.py` | The error types every module raises. |

`__init__.py` exports the loaders and error types, `__main__.py` runs `cli.main`, and
`py.typed` marks the package as typed. The author package replaces `__main__.py` with
`packaging/model-registry/__main__.py`, which runs `cli.author_main`. Its installer finds
the Model Compiler's Python and installs the wheel there with `--no-deps`, so it replaces
no compiler dependency.

### `tools/model_utils`

Mechanics that model scripts share, with no model-specific branch. A module's edit reruns the
stage of every model that hashes it.

| Module | Owns |
| --- | --- |
| `convert.py` | What every model's `convert.py` shares: its command line and verified source path. Each conversion that imports this module fingerprints it. Other shared conversion tooling follows the version rule in [rules.md](../rules.md#stages-and-fingerprints). |
| `onnx_graph.py` | Generic, compiler-free ONNX graph and export utilities (`shapes`, `rename_value`, `prune`, `finalize_graph`, `fold_constants`, `validate_export`, `open_session`, `synthetic_input`, `GraphIndex`, `index_graph`). Zero `afe` or `sima_utils` imports, and lazy-imports `onnxsim` and `onnxruntime` inside `fold_constants` and `open_session`. Hashed import-scoped (`ONNX_GRAPH_TOOLING`) in both conversion and ONNX compile fingerprints (never LLiMa or Whisper). |
| `compile.py` | What every model's `compile.py` shares: its command line (`parse_arguments`), one component's build parameters (`component_parameters`), the log level it passes to the Model Compiler (`compiler_log_level`), `temporary_build_dir()`, `find_one_mpk(directory)`, the MPK member names and manifest (`read_mpk_manifest`), single-MLA audits (`audit_single_mla_mpk`, `audit_float32_single_mla_mpk`), and spawned compile subprocesses (`run_in_subprocess`). It runs in the Model Compiler environment, and every ONNX compile fingerprint hashes it. |
| `fidelity.py` | The numerical fidelity measurement: running samples through the ONNX source and the quantized graph (`compare_with_onnx`), writing `fidelity.json` (`write_fidelity_report`, `fidelity_report`), and the single-input combined wrapper (`measure_fidelity`). It runs in the Model Compiler environment, and the compile fingerprint hashes it only for a model that declares `numerical_fidelity`. |

### `tools/model_report`

| Module | Owns |
| --- | --- |
| `__init__.py` | Building `model-report.json` from what Core returned: `from_performance`, which also takes each component measured alone, `from_component_performance`, `from_accuracy`, which takes the runtime MoLE reports for an LLM or VLM, and `from_generation` for LLiMa. Also `log`, which a benchmark script prints its progress with. |
| `accuracy.py` | Generic accuracy-stage CLI (`parse_accuracy_args`), `--mpk` validation (`parse_mpk`, `parse_mpks`), `RunnerQueue`, `prefetched`, `log_progress`, and `save_accuracy_report`. Imports only the Python standard library and `model_report`, so host baselines can import `accuracy.py` without PyNeat, OpenCV, or NumPy. Hashed import-scoped (`ACCURACY_HELPER_TOOLING`) into `accuracy` fingerprints only. |
| `performance.py` | Generic performance-stage CLI (`parse_performance_args`, `parse_multi_performance_args`) and `--mpk` validation (`parse_mpk`, `parse_mpks`). Imports only the Python standard library. Hashed import-scoped (`PERFORMANCE_HELPER_TOOLING`) into `performance` fingerprints only. |
| `board_telemetry.py` | Sentinel traces around measured inference, summarized like Core's telemetry, and stopping a recording a killed benchmark left active (`stop_active_recording`). |
| `onnx_baseline.py` | Host inputs, ONNX Runtime provider, file hashes and candidate reference scores. |
| `preproc.py`, `boxdecode.py` | Generic host versions of Neat's preprocessing and BoxDecode for baselines. The model's script passes the parameters. No stage fingerprint includes them, so [refresh the affected references](ci-flow.md#reference-accuracy) by hand. |
| Other `*_baseline.py` modules | Host prediction, decoding and ranking mechanics shared within a family, such as ranking ImageNet logits. Each model's `baseline_accuracy.py` keeps sample selection, evaluation steps and model choices. Only the baseline scripts import them. |
| `generation_benchmark.py` | MoLE timings, dataset comparisons, and telemetry for deployed LLiMa models. |
| `genai_reference.py`, `genai_baseline.py`, `genai_baseline_images.py` | Host reference scores for GenAI models. The model script pins the checkpoint. The host reads the model's sample counts and image size and uses the DevKit protocol. No stage fingerprint includes the host scripts. |
| `genai_accuracy.py` | Accuracy of a deployed LLM or VLM through MoLE, which every LLM's and VLM's `accuracy.py` calls: `evaluate` scores each dataset `model.yaml` declares with its scorer in `SCORERS`, such as zero-shot GSM8K in the chat template, on the seeded subset every model scores, and saves the report. Runs in MoLE's Python. Hashed only into the accuracy fingerprints of models MoLE measures. |
| `speech_performance.py` | Timing a speech recognition model: warm-up and timed passes over the recordings with board telemetry (`measure_transcription`), and the performance report with `rtfx`, the latency of one step, and the feature, encoder, and decoder latency of that step when the model times them, without throughput (`report`). `ModelWithoutExecutionPlan` stands in for a component Core can export no plan for. Hashed only into the performance fingerprints of models with the task `automatic_speech_recognition`. |
| `speech_accuracy.py` | The loop a speech model's `accuracy.py` runs over its recordings (`transcribe_recordings`). Hashed with the scorer. |
| `speech_transcript.py` | What the shared speech modules ask of a model: `transcribe(audio)` yields a `Step` after each step, with the text so far, the seconds it took, and the seconds of its `STAGES`. `StageClock` times the stages inside the model's `transcribe`, or the whole step for a model that cannot time them apart (`step_without_stages`), and `final_transcript` reads the last step's text. Hashed into both speech tooling lists. |
| `speech_timing.py` | `timed_transcribe` wraps the plain-text `transcribe(audio, *, on_stage_end=None)` of an ONNX speech model's `scripts/inference.py` in timed `Step` values, with one `StageClock` per recording. A model that reports no stage boundary gets whole-step time only. Hashed into both benchmark fingerprints of the stage scripts that import it (`SPEECH_TIMING_TOOLING`), and no other. |
| `speech_error_rates.py` | Scoring speech recognition transcripts: one text normalization per language, then corpus word and character error rates (`wer`, `wer_as_written`, `cer`), which `error_rates` returns together, or `cer` alone for a language written without spaces (`UNSPACED_LANGUAGES`). Hashed only into the accuracy fingerprints of models that must report `wer`, `wer_as_written` or `cer`. |
| `english_normalizer.py`, `english_spelling.json` | Whisper's English text normalizer and its British-American spelling map, which `speech_error_rates.py` scores English with. Hashed with it. |
| `metrics.json` | The one metric vocabulary: each metric's stage, label, unit, direction, Vulcan measurement name (`registry_name`), and whether a performance report requires it. A speech recognition report requires `REQUIRED_SPEECH_PERFORMANCE_METRICS` in `report_publication.py` instead. |

### `tools/model_inputs`

| Module | Owns |
| --- | --- |
| `images.py` | Listing a dataset's images from its directory or tar archive (`image_names`) and reading the named ones (`read_images`). It needs only the Python standard library. It is in `COMPILE_TOOLING`, so an edit recompiles every ONNX build, including those whose `calibration.py` does not import it. |
| `subset.py` | `sample` selects all items or a seeded draw in population order. Every accuracy stage hashes this module. |
| `package.py` | `runtime_directory` finds runtime files in supplied resources, a package or a local build. `model_package` reuses a matching folder or temporarily links the selected files into one package through the last measurement. |
| `frame.py` | The 720p benchmark frame of an image model: `read_rgb`, `letterbox_to_720p`, `load_frame`, and the frame size. It needs OpenCV and NumPy, and a performance fingerprint hashes it for a model that PyNeat measures. |
| `genai_transcription.py` | Transcribing with a deployment loaded in Neat's GenAI server: `TranscriptionServer` starts the server on a free local port and sends each recording as one PCM16 WAV request (`wav_upload`, `transcription_request`). It imports PyNeat when it starts the server. Hashed into both benchmark fingerprints of a speech model packaged as a deployment folder (`GENAI_TRANSCRIPTION_TOOLING`). |
| `fleurs.py` | The test split of a FLEURS dataset: its recordings in filename order (`recordings`), the seeded `--limit` sample (`sample`), which draws the way `subset.sample` does, the first recordings that hold 30 s for a performance run (`performance_recordings`), the clips of consecutive recordings that fit a fixed window, for a model that transcribes one window per request (`window_clips`), and a recording's samples from its PCM16 or float32 WAV (`read_audio`). It needs NumPy. Hashed into both speech tooling lists, and into the performance fingerprint of a text-to-speech model that imports it for its prompts. |
| `librispeech.py` | The test-other split of a LibriSpeech dataset in its own layout: its recordings in utterance order with each chapter's transcripts (`recordings`) and a recording's samples from its 16 kHz mono PCM16 WAV (`read_audio`). It needs NumPy. Hashed into the accuracy fingerprint of a model whose accuracy datasets include `librispeech` (`DATASET_READER_TOOLING`), and no other. |

## Stages and fingerprints

A build is one build profile of one model, compiled in one compile invocation named after
the profile. It passes through up to three stages. Compile runs in the Model Compiler
environment, and performance and accuracy run on a DevKit. Conversion runs before them, on
request.

| Stage | Runner script | Model entry point | Fingerprint | Registry record |
| --- | --- | --- | --- | --- |
| conversion | `scripts/run_model_conversion.sh` | `scripts/convert.py` | `conversion_fingerprint` in `conversion.py` | one `model_conversion` run |
| compile (ONNX) | `scripts/run_model_compilation.sh` | `scripts/compile.py` | `compile_fingerprint` in `fingerprints.py` | one `model_compile` run per component and one `model_package` run per profile |
| compile (LLiMa) | `scripts/run_llima_compilation.sh` | `scripts/compile.sh` | `compile_fingerprint`, LLiMa branch | the same |
| performance | `scripts/run_model_performance.sh` | `scripts/performance.py` | `benchmark_fingerprint` | one `model_performance` run under the package run |
| accuracy | `scripts/run_model_accuracy.sh` | `scripts/accuracy.py` | `benchmark_fingerprint` | one `model_accuracy` run under the package run |

A fingerprint is a SHA-256 of every input that decides a stage's result. CI runs a stage
only when the run plans the model
([which models a push plans](branch-catalogs.md#which-models-a-push-plans)) and the
registry holds no result for the current fingerprint
([branch catalogs](branch-catalogs.md#what-a-push-compiles-and-benchmarks)). The code is
the truth for what each fingerprint hashes:

| Fingerprint | Built from |
| --- | --- |
| ONNX compile | The profile's projection of `model.yaml` (sources, parameters, calibration pin, `numerical_fidelity`, `resources`), the compiler identity, the files in `COMPILE_TOOLING`, `tools/model_utils/fidelity.py` for a model that declares `numerical_fidelity`, `tools/model_utils/onnx_graph.py` (`ONNX_GRAPH_TOOLING`) when imported by the model's compile-stage scripts (never LLiMa or Whisper), and the model's compile-stage scripts: `compile.py`, `surgery.py`, `calibration.py`, `quantize.py`, optional `utils/compile_helpers.py` and `utils/surgery_helpers.py`, and any other compile-only file under `scripts/` ([model scripts](#model-scripts)). |
| LLiMa compile | Checkpoint content, target, the component's `parameters`, and the compiler identity. No script or shared file. |
| performance | Also `BENCHMARK_FINGERPRINT_VERSION`, `PERFORMANCE_TOOLING`, the profile's optional `benchmark_baseline` and its compile fingerprint, plus conditional `PACKAGE_INPUT_TOOLING` (`package.py`), `PERFORMANCE_HELPER_TOOLING` (`model_report/performance.py`), and `SPEECH_TIMING_TOOLING` (`speech_timing.py`) when imported. PyNeat adds `FRAME_TOOLING` and, for profiles selected for accuracy, the name and digest of the first accuracy dataset, including for Whisper. MoLE adds `LLIMA_PERFORMANCE_TOOLING` and uses no dataset. Speech recognition adds `SPEECH_PERFORMANCE_TOOLING`, and any other model whose performance script imports `model_inputs.fleurs` adds that reader (`FLEURS_READER`). |
| accuracy | Also `BENCHMARK_FINGERPRINT_VERSION`, `ACCURACY_TOOLING`, the metrics each dataset requires for the model's tasks, the applicable readers in `DATASET_READER_TOOLING`, and conditional `PACKAGE_INPUT_TOOLING` (`package.py`), `ACCURACY_HELPER_TOOLING` (`model_report/accuracy.py`), and `SPEECH_TIMING_TOOLING` (`speech_timing.py`) when imported. A dataset that requires `wer`, `wer_as_written` or `cer` adds `SPEECH_ACCURACY_TOOLING`. MoLE adds `LLIMA_ACCURACY_TOOLING`. |
| conversion | `conversion.source`, `conversion.outputs`, `onnx.opset`, `FINGERPRINT_VERSION`, `convert.py`, `requirements-convert.txt`, optional `utils/convert_helpers.py`, each model script `convert.py` imports (including nested local helpers such as `utils/surgery_helpers.py`, `surgery.py` or `calibration.py`), and `tools/model_utils/convert.py` and `tools/model_utils/onnx_graph.py` (`ONNX_GRAPH_TOOLING`) when imported. |

[What a change reruns](../../docs/adding-a-model.md#9-know-what-a-change-reruns) lists each
kind of change and the stages it reruns. Keep it in step with the code.

Rules for changing what a stage depends on:

- For compile and benchmarks, record shared stage inputs in the tooling lists in
  `fingerprints.py`. Add the file there, update the docs table, and add a test in
  `tests/test_compile_matrix.py`, `tests/test_stage_plan.py` or, for inference
  dependencies, `tests/test_inference_scripts.py`.
- A new script under the repository's `scripts/` is an input of no stage until a tooling
  list names it. Add it to the list of each stage that runs it.
- A `compilation.source: conversion` source resolves during planning
  ([selection](publication.md#selection)). The compile fingerprint hashes only the
  SHA-256 of the resolved conversion bundle, the archive of every file in
  `conversion.outputs` (`source_identity` in `source.py`), never the run that produced it.
  A conversion that reruns and yields the same files therefore recompiles nothing.
- A recompiled build has new compile run IDs, so its benchmark fingerprints change and its
  benchmarks run again.
- No fingerprint includes a model's `tests/`, `tools/model_report/metrics.json`,
  `.github/workflows/vulcan-model-benchmarking.yml`, `tools/model_registry/neat_core.py`,
  the license, `reference_metrics`, `build-on-demand`, `representative-models.yaml`, or the
  runner class and market. When a change to `vulcan-model-benchmarking.yml` or
  `neat_core.py` could alter measured results, raise `BENCHMARK_FINGERPRINT_VERSION` in
  `fingerprints.py` in the same change.
- Conversion includes the ONNX opset and the shared conversion helper for recipes that import it. A fingerprint with no published
  conversion fails `plan-stages`, and with it the whole run, until someone runs Vulcan
  Model Convert for that model. When other shared tooling changes converted output, raise
  `FINGERPRINT_VERSION` in the same change.
- `scripts/require_source_board_tooling.sh` reads the same tooling lists. It stops a manual
  benchmark whose branch changed that tooling after the measured revision.
