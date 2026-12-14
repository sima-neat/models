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
| Core and PyNeat | Loading an MPK, running it on a DevKit, and the benchmark API (`Model.benchmark`, `BenchmarkReport`) | `deps/manifest.json` names the package in `neat-core.install_target`, and `neat_core.py` installs it before a benchmark. A model's `performance.py` and `accuracy.py` call PyNeat and hand the results to `tools/model_report`. |
| LLiMa | `llima-compile`, `llima-deploy`, the LLM and VLM runtime, and the MoLE benchmark | [LLiMa builds](llima-builds.md) |
| `sima-cli` | Package installation on hosts and DevKits | `packaging/model-registry/build.sh` builds the author package with `sima-cli packages build`. CI installs Core and the Dataset Registry wheel with `sima-cli neat install`. |

Three rules follow from these boundaries:

- Model-specific code lives in `models/<model_id>/scripts/`. Download, checksum, cache,
  validation, report, and publication code lives in `tools/`.
- A stage runs the same way locally and in CI, because both call the same runner script in
  `scripts/`.
- A model's `performance.py` and `accuracy.py` import `tools/model_report` and
  `tools/model_inputs`, and never `model_registry`. The report writer in
  `model_report/__init__.py` needs only the Python standard library and PyNeat, and
  `model_inputs` only what PyNeat's environment has, so both run inside it.
  `generation_benchmark.py` also imports the MoLE environment's packages.

The product name is Model Browser. Commands, code, and paths keep `model-registry` and
`model_registry`. "Registry" alone names the Vulcan service that stores runs and artifacts.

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
tools/model_report/        the report writer and metric vocabulary used on the DevKit
tools/model_inputs/        the image listing, benchmark frame, and FLEURS recordings that
                           model scripts share
website/                   the Docusaurus site and the scripts that assemble the portal
```

Root files: `pyproject.toml` installs `tools/` as the `model-registry` command.
`conftest.py` holds the fixtures of each model's tests. `naming-conventions.yaml` is an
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
| `model.py` | Loading and validating `model.yaml` and the model folder (`load_models`). Expanding it into components, build profiles with their one compile invocation, and the `default` package. MPK file names (`mpk_filename`). It is in `COMPILE_TOOLING`, so an edit recompiles every ONNX build: a rule that only a benchmark needs goes in `benchmark_declarations.py`. |
| `compile_matrix.py` | The compile matrix: one entry per compile invocation, with its compile fingerprint and the benchmark stages that measure it (`build_matrix`). |
| `fingerprints.py` | `compile_fingerprint`, `benchmark_fingerprint`, the shared files each one hashes, and each benchmark's run type. |
| `stage_plan.py` | Which models a push plans (`load_representative_models`, `models_planned_by_push`), which builds compile and which benchmarks run (`plan_stages`), the registry reads that decision needs, base-branch resolution, the merge of source catalogs, and the check that `main` can take a merge from `develop` without compiling, losing a result, promoting a build without results, or keeping a promoted build of a profile that no longer builds on demand (`find_main_merge_blockers`). |
| `conversion.py` | The conversion fingerprint, declared outputs, bundles, conversion publication, the saved selection a plan records, and exact downloads. |
| `registry_http.py` | The signed HTTP transport, and registry reads that sign only the configured IAM API. |
| `registry.py` (CI only) | Publishing compile runs, packages with their fidelity report and MLA stage simulation, model documentation, and the branch catalog. Staging a published build's receipts and file list for a benchmark (`stage-registry-build`). |
| `candidates.py` (CI only) | On-demand candidates: publication, run binding, finalization, and selection in a feature catalog. |
| `catalog_selection.py` (CI only) | Publishing `main`'s complete catalog as the selection for its platform and Core release, with its `catalog_qualification` run, and making it the platform's default (`publish-selection`). |
| `promotions.py` (CI only) | Promotion requests, decisions, receipts, and the benchmark reference refresh after a promotion. |
| `report_publication.py` (CI only) | Checking a `model-report.json` against `model.yaml` (`check_report`) and publishing one benchmark run (`publish_report`). |
| `neat_core.py` (CI only) | Resolving the selected Core artifact and installing it only when the installed one differs. |
| `benchmark_declarations.py` | The `performance` and `accuracy` declarations: benchmarked profiles, stage scripts, required metrics, `reference_metrics` validation, the check that `performance.samples` has a `benchmark_baseline` profile, the dataset names the model browser shows, and which Python measures a model on a DevKit (`benchmark_runner`). |
| `artifact.py` | `compile-outputs.json` validation, MPK and LLiMa deployment verification, the LLiMa reproduction recipe, and deployment file indexes. |
| `runtime_files.py` | Path and checksum validation of a compile's `runtime_files`, and their restoration from a package ZIP. |
| `compile_script.py` | What every model's `compile.py` shares: its command line (`parse_arguments`), one component's build parameters (`component_parameters`), the MPK member names and manifest (`read_mpk_manifest`), and the log level it passes to the Model Compiler (`compiler_log_level`). It runs in the Model Compiler environment and is in `COMPILE_TOOLING`. |
| `fidelity.py` | The numerical fidelity measurement: running samples through the ONNX source and the quantized graph (`compare_with_onnx`), and the report's metrics and `fidelity.json` (`write_fidelity_report`, `fidelity_report`). It runs in the Model Compiler environment, and the compile fingerprint hashes it only for a model that declares `numerical_fidelity`. |
| `mla_stage_simulation.py` | The simulator's operation counts and latency for each MLA stage (`simulate-mla-stages`). |
| `package.py` | Assembling a profile's `default` package from MPKs, pinned `resources`, and `runtime_files`, or from a complete LLiMa deployment folder. |
| `dependencies.py` | Resolving the Model Compiler and DevKit runtime pins in `deps/manifest.json`, and the ONNX opset every model exports at (`onnx_opset_version`, `require_onnx_opset_version`). |
| `fetch.py` | Verified downloads, the cache, dataset resolution through the Dataset Registry, the verified unpack of a dataset read in place from the DevKit pool's shared dataset archive share (`unpack_shared_dataset`), unsigned registry reads, and the DevKit's download of a staged build by compile run (`download-build`). |
| `source.py` | The approved source hosts (`HTTPS_HOST_CHECKS`), source identity, and URL redaction. |
| `taxonomy.py` | Loading the taxonomy and validating a model's categories. |
| `documentation.py` | Loading and validating a model's README and hero image, and the example application page the model browser links. |
| `runner_approval.py` | Authorizing requested compile runner classes and markets, and selecting the runner audit fields a compile run records. |
| `model_tests.py` | Each model's test files and `tests/tests.yaml`, the comparison of a report with its expected values and of measured accuracy with the reference score, an accuracy report's sample counts against `accuracy.samples` (`accuracy_sample_shortfalls`), the reference rule for expected accuracy that `validate` and `validate-models` apply (`require_reference_accuracy`), and the test outcomes. |
| `errors.py` | The error types every module raises. |

`__init__.py` exports the loaders and error types, `__main__.py` runs `cli.main`, and
`py.typed` marks the package as typed. The author package replaces `__main__.py` with
`packaging/model-registry/__main__.py`, which runs `cli.author_main`. Its installer finds
the Model Compiler's Python and installs the wheel there with `--no-deps`, so it replaces
no compiler dependency.

### `tools/model_report`

| Module | Owns |
| --- | --- |
| `__init__.py` | Building `model-report.json` from what Core returned: `from_performance`, which also takes each component measured alone, `from_component_performance`, `from_accuracy`, and `from_generation` for LLiMa. Also `log`, which a benchmark script prints its progress with. |
| `board_telemetry.py` | Sentinel traces around measured inference, summarized like Core's telemetry, and stopping a recording a killed benchmark left active (`stop_active_recording`). |
| `generation_benchmark.py` | MoLE timings, dataset comparisons, and telemetry for deployed LLiMa models. |
| `speech_performance.py` | Timing a speech recognition model: warm-up and timed passes over the recordings with board telemetry (`measure_transcription`), and the performance report with `rtfx`, the latency of one step, and the feature, encoder, and decoder latency of that step when the model times them, without throughput (`report`). `ModelWithoutExecutionPlan` stands in for a component Core can export no plan for. Hashed only into the performance fingerprints of models with the task `automatic_speech_recognition`. |
| `speech_accuracy.py` | The loop a speech model's `accuracy.py` runs over its recordings (`transcribe_recordings`). Hashed with the scorer. |
| `speech_transcript.py` | What the shared speech modules ask of a model: `transcribe(audio)` yields a `Step` after each step, with the text so far, the seconds it took, and the seconds of its `STAGES`. `StageClock` times the stages inside the model's `transcribe`, or the whole step for a model that cannot time them apart (`step_without_stages`), and `final_transcript` reads the last step's text. Hashed into both speech tooling lists. |
| `speech_error_rates.py` | Scoring speech recognition transcripts: one text normalization per language, then corpus word and character error rates (`wer`, `wer_as_written`, `cer`), which `error_rates` returns together. Hashed only into the accuracy fingerprints of models that must report `wer`, `wer_as_written` or `cer`. |
| `english_normalizer.py`, `english_spelling.json` | Whisper's English text normalizer and its British-American spelling map, which `speech_error_rates.py` scores English with. Hashed with it. |
| `metrics.json` | The one metric vocabulary: each metric's stage, label, unit, direction, Vulcan measurement name (`registry_name`), and whether a performance report requires it. A speech recognition report requires `REQUIRED_SPEECH_PERFORMANCE_METRICS` in `report_publication.py` instead. |

### `tools/model_inputs`

| Module | Owns |
| --- | --- |
| `images.py` | Listing a dataset's images from its directory or tar archive (`image_names`) and reading the named ones (`read_images`). It needs only the Python standard library. It is in `COMPILE_TOOLING`, so an edit recompiles every ONNX build, including those whose `calibration.py` does not import it. |
| `subset.py` | The samples an `accuracy.py` scores (`sample`): every item of its population, or with `--limit` a draw of that many seeded with `random.Random(0)`, kept in the population's order. It needs only the Python standard library. It is in `ACCURACY_TOOLING`, so an edit remeasures every model's accuracy and nothing else. |
| `frame.py` | The 720p benchmark frame of an image model: `read_rgb`, `letterbox_to_720p`, and the frame size. It needs OpenCV and NumPy, and a performance fingerprint hashes it for a model that PyNeat measures. |
| `genai_transcription.py` | Transcribing with a deployment loaded in Neat's GenAI server: `TranscriptionServer` starts the server on a free local port and sends each recording as one PCM16 WAV request (`wav_upload`, `transcription_request`). It imports PyNeat when it starts the server. Hashed into both benchmark fingerprints of a speech model packaged as a deployment folder (`GENAI_TRANSCRIPTION_TOOLING`). |
| `closed_loop.py` | The DevKit's end of a closed-loop accuracy run: the frame format shared with the simulator hosts, the DevKit's address from `POLICY_HOST` and `POLICY_PORT` and the optional token from `SIMULATOR_HOST_TOKEN` on both machines (`address_from_environment`), and the loop that serves on that address until the host connects, ignores a connection that sends no accept, sends the hello, answers each request in arrival order, takes the host's next connection after a drop, and at `done` writes the report through the caller and sends its files in `bye` (`answer_requests`). It needs NumPy. Hashed with each host in `SIMULATOR_HOST_TOOLING`. |
| `fleurs.py` | The test split of a FLEURS dataset: its recordings in filename order (`recordings`), the seeded `--limit` sample (`sample`), which draws the way `subset.sample` does, the first recordings that hold 30 s for a performance run (`performance_recordings`), the clips of consecutive recordings that fit a fixed window, for a model that transcribes one window per request (`window_clips`), and a recording's samples from its PCM16 or float32 WAV (`read_audio`). It needs NumPy. Hashed into both speech tooling lists. |

### `tools/simulator_hosts`

The GPU machine's end of a closed-loop accuracy run, which no DevKit and no author package installs.

| Module | Owns |
| --- | --- |
| `broker.py` | What every host shares: connecting to the DevKit at `POLICY_HOST:POLICY_PORT`, again after a drop (`connect_devkit`), one DevKit run with its handshake and resumed sessions, the units of drawn episodes the simulator copies take, the first-in first-out stream of their requests to the DevKit, one more attempt for an errored episode, and `episodes.jsonl` and `summary.json` with per-request timing, and the DevKit's report from its `bye` under `devkit/`. `run_copy` is a copy's side. |
| `installation.py` | What every host checks before it serves: its installed packages against its pin file, by PEP 440 public version (`pins`, `installed_mismatches`, `installed_version`), and the physical cores that bound its copies (`physical_cores`). |
| `stand_in_policy.py` | The DevKit's place without a model: it serves on `POLICY_HOST:POLICY_PORT`, draws the episodes from the manifest like a policy's `accuracy.py`, answers zero actions of the policy's shape, and sends `stand-in-report.json`, to test a host and the link between the machines. It needs the standard library and NumPy and runs on any machine; no fingerprint reads it, because it measures nothing. |
| `gr00t_libero/` | LIBERO under Isaac-GR00T's evaluation loop: `serve.py` checks `git`, the commits and unchanged files of the Isaac-GR00T and LIBERO checkouts that `gr00t` and `libero` import from, and `ffmpeg`, and `installed.txt` through `installation.py`, checks the hello against the episode manifest (`check_hello`), and starts the copies; `simulation.py` runs each drawn episode as one call of NVIDIA's `run_gr00t_sim_policy` with its seed (`Copy`); `shim.py` serves NVIDIA's `PolicyServer` and `Gr00tSimPolicyWrapper` on a loopback port around a policy that forwards each call, and maps NVIDIA's observation and reply onto a request (`Shim`); `manifest.py` describes the protocol's 800 episodes; `setup.sh` installs the host without root: the Isaac-GR00T clone with its LIBERO submodule, and exactly the packages of `installed.txt`, the same list as the simulator container image. |
| `lerobot_libero/` | LIBERO under LeRobot's evaluation loop: `serve.py` checks the installation against `constraints.txt`, checks the hello against the episode manifest (`check_hello`), and starts the copies; `simulation.py` runs a unit's episodes with LeRobot's `rollout` and a policy that forwards each call (`Forwarder`); `manifest.py` describes the protocol's 400 episodes; `setup.sh` installs the host. |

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
| ONNX compile | The profile's projection of `model.yaml` (sources, parameters, calibration pin, `numerical_fidelity`, `resources`), the compiler identity, the files in `COMPILE_TOOLING`, `fidelity.py` for a model that declares `numerical_fidelity`, and every `.py` and `.sh` file under the model's `scripts/` that is not in `NON_COMPILE_SCRIPTS`. |
| LLiMa compile | Checkpoint content, target, the component's `parameters`, and the compiler identity. No script or shared file. |
| benchmark | Each component's compile run ID, plus its MPK SHA-256 for an ONNX build. The stage's `model.yaml` declaration without `build_profiles`. For accuracy it includes the metrics each dataset's `datasets/<id>.yaml` requires for the model's tasks. The stage script and its optional requirements file. `PERFORMANCE_TOOLING` or `ACCURACY_TOOLING`. Performance adds `LLIMA_PERFORMANCE_TOOLING` for a model MoLE measures, `tools/model_inputs/frame.py` for a model PyNeat measures, and `SPEECH_PERFORMANCE_TOOLING` for a model with the task `automatic_speech_recognition`. Accuracy adds `SPEECH_ACCURACY_TOOLING` for a model whose accuracy datasets require `wer`, `wer_as_written` or `cer`. Both add `GENAI_TRANSCRIPTION_TOOLING` for a model with the task `automatic_speech_recognition` packaged as a deployment folder. The DevKit runtime pins. A performance fingerprint adds the profile's `benchmark_baseline` with that baseline's compile fingerprint. |
| conversion | `conversion.source`, `conversion.outputs`, `FINGERPRINT_VERSION`, and the model's conversion files under `scripts/`. No shared file. |

[What a change reruns](../../docs/adding-a-model.md#9-know-what-a-change-reruns) lists each
kind of change and the stages it reruns. Keep it in step with the code.

Rules for changing what a stage depends on:

- A shared file reruns a stage only when it is in that stage's tooling list in
  `fingerprints.py`. Add the file there, update the docs table, and add a test in
  `tests/test_compile_matrix.py` or `tests/test_stage_plan.py`.
- A new script under the repository's `scripts/` is an input of no stage until a tooling
  list names it. Add it to the list of each stage that runs it.
- A `compilation.source: conversion` source resolves during planning
  ([selection](publication.md#selection)). The compile fingerprint hashes only the
  SHA-256 of the resolved conversion bundle, the archive of every file in
  `conversion.outputs` (`source_identity` in `source.py`), never the run that produced it.
  A conversion that reruns and yields the same files therefore recompiles nothing.
- A recompiled build has new compile run IDs, so its benchmark fingerprints change and its
  benchmarks run again.
- No fingerprint includes a model's `tests/`, `tools/model_report/metrics.json`, the
  license, `reference_metrics`, `build-on-demand`, `representative-models.yaml`, or the
  runner class and market.
- Keep the conversion fingerprint free of shared files. The ONNX opset in
  `deps/manifest.json` is its one shared value. A fingerprint with no published
  conversion fails `plan-stages`, and with it the whole run, until someone runs Vulcan
  Model Convert for that model. When shared tooling changes converted output, raise
  `FINGERPRINT_VERSION` in the same change.
- `scripts/require_source_board_tooling.sh` reads the same tooling lists. It stops a manual
  benchmark whose branch changed that tooling after the measured revision.
