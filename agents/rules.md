# Repository rules

Use these rules for every change. The [coding style](coding-style.md) covers
shared Python conventions. Read the relevant [script](skills/models-write-scripts/SKILL.md)
and [test](skills/models-write-tests/SKILL.md) guides before editing.
The [change map](change-map.md) lists the files that change together.

## Stages and fingerprints

| Stage | Venue | Model entry point | Runner script |
|---|---|---|---|
| compile (ONNX) | Model Compiler | `scripts/compile.py` | `scripts/run_model_compilation.sh` |
| compile (LLiMa) | Model Compiler | `scripts/compile.sh` | `scripts/run_llima_compilation.sh` |
| performance | DevKit | `scripts/performance.py` + `requirements-performance.txt` | `scripts/run_model_performance.sh` |
| accuracy | DevKit | `scripts/accuracy.py` + `requirements-accuracy.txt` | `scripts/run_model_accuracy.sh` |

Conversion comes before the stages when a model declares it: `scripts/convert.py`,
run by `scripts/run_model_conversion.sh`, exports the official model, rewrites it with
`scripts/surgery.py`, checks it, and produces the files in `conversion.outputs`.
`compile.py` receives one `--model` per conversion output and compiles the graphs
the build profile needs. [Model scripts](references/architecture.md#model-scripts) shows
which script owns each step and which stages an edit to it reruns.

Each stage's registry run carries its fingerprint, and CI runs a stage only
when no completed run carries the current fingerprint. A change therefore
reruns exactly the stages whose inputs it touches, for the models the push plans
([which models a push plans](references/branch-catalogs.md#which-models-a-push-plans)).
`compile_fingerprint` and
`benchmark_fingerprint` in `tools/model_registry/fingerprints.py` and
`conversion_fingerprint` in `tools/model_registry/conversion.py` compute them.
[What a change reruns](../docs/adding-a-model.md#9-know-what-a-change-reruns)
lists their inputs. Read the code and that table before you change what a stage
depends on.

- A tooling change reruns a stage only when the changed file is in that stage's
  tooling list in `fingerprints.py` or imported under an import-scoped rule. Conversion
  hashes `tools/model_utils/convert.py` for recipes that import it, because its
  `parse_arguments` selects the declared conversion source and output directory, and
  `fetch_source` returns the verified file to the exporter. Both conversion and ONNX
  compilation hash `tools/model_utils/onnx_graph.py` (`ONNX_GRAPH_TOOLING`) only for
  models whose scripts import it, so editing it reruns only those conversions and ONNX
  compiles and never LLiMa or Whisper. A conversion change needs a new conversion
  selection. Its output digest determines whether the build can reuse a previous
  compilation.
- The ONNX opset, `onnx.opset` in `deps/manifest.json`, is a conversion input and
  an ONNX compile input. Changing it means Vulcan Model Convert for every
  conversion-backed model, and every ONNX build then recompiles.
- Raise `FINGERPRINT_VERSION` in `conversion.py` in the change that makes other shared
  tooling convert the same inputs to a different model. Planning then fails
  until Vulcan Model Convert reruns for every conversion-backed model.
- Raise `BENCHMARK_FINGERPRINT_VERSION` in `fingerprints.py` in the rare change to
  `vulcan-model-benchmarking.yml` or `tools/model_registry/neat_core.py` that could
  alter measured results. Both files stay out of `BOARD_STAGE_TOOLING` because the
  pinned Core is hashed under `runtime`, so routine CI plumbing and install-retry fixes
  do not invalidate every benchmark.
- Each file under `models/<id>/scripts/` is an input of the stages that run it, as
  [model scripts](references/architecture.md#model-scripts) lists: `surgery.py`,
  `calibration.py`, `quantize.py`, `compile.py` and compile helpers are compile inputs, and a
  helper under `scripts/utils/` is an input of its own stage only. The optional
  `utils/surgery_helpers.py` reruns the same stages as `surgery.py`. Editing a comment in a
  compile input recompiles and then remeasures the model. Before moving code between files,
  list every stage that imports it, because `calibration.py` can feed a conversion check,
  the compile, and a benchmark.
- PyNeat performance reads its input from the profile's first accuracy dataset, for Whisper's
  deployment folders as for ONNX builds. That dataset's name and digest are therefore a
  performance input. A new sample limit or metric is not. MoLE performance takes no dataset.
- Editing `inference.py` reruns, for every build of the model, each benchmark
  stage whose script imports it directly or through a sibling, and no conversion
  or compile. Before a push, compare every build's fingerprints with the base and report
  the invalidated stages apart from the jobs a push dispatches.
- No fingerprint reads a model's `README.md`, `hero.png`, `tests/`, its `license`
  field, the taxonomy, `docs/`, `agents/`, `skills/`, or `AGENTS.md`. Editing them
  reruns nothing. The `license` resource pin is a compile input, like every
  resource.

## Before a push

Check [which models the push plans](references/branch-catalogs.md#which-models-a-push-plans)
and [which stages a change invalidates](references/architecture.md#stages-and-fingerprints)
separately. A shared file can affect more models than the push selects. Even a comment in
a hashed file changes its fingerprint. A later run may have to rebuild the remaining models.

- Before each push, list the changed files and check each against the stage inputs.
- When one matches, say so before you edit it, in these terms: the file, the stages it reruns,
  and that it reruns all models or how many, beyond the models the pull request is about.
  First look for a change that reruns nothing. Edit and push only after the user agrees, or
  move that file to its own pull request.
- A code owner in `.github/CODEOWNERS` approves a pull request that reruns models it is not
  about. Until then, cancel the branch's **Vulcan Model Orchestrator** run after each push with
  `gh run cancel <run-id>`, and start it with `gh run rerun <run-id>` after the approval.
- The pull request description states the same in the top `CAUTION` banner (or under `Impact and
  infra` in `## Verification` when only the pull request's own model reruns).

## Rules no check catches

Pull request CI passes when one of these is broken, and the failure shows up
later or never. Apply them while you write.

### Sources

- **Pin sources by content.** Prefer a Hugging Face checkpoint pinned to a full
  repository commit. Use another [approved host's
  form](../docs/adding-a-model.md#3-pin-every-input), such as an official
  upstream GitHub release asset, only as a fallback, with its SHA-256 and byte
  count, and explain the fallback in a comment in `model.yaml`.
- **Ship the notices of weights SiMa.ai fine-tuned.** Every package of such a downloadable
  ONNX model installs `licenses/NOTICE`, which says SiMa.ai changed the original weights, and
  `licenses/CREDITS.md` when a work in the training data asks for attribution. The model page
  and the checkpoint's repository do not travel with a package
  ([models SiMa.ai fine-tuned](../docs/metadata-schema.md#models-simaai-fine-tuned)).

### Conversion

- **`convert.py` exports, `surgery.py` rewrites.** `convert.py` exports the
  upstream forward pass at the shipped input shape, from its input to the final
  outputs the package keeps. `onnxsim.simplify`, including constant folding, is
  allowed there when it preserves the upstream inputs, outputs, and computation.
  Every other change for the compiler belongs in `surgery.py`, even an exact
  one. That includes a cut: an export that ends at an inner tensor, such as raw
  heads before the upstream decode, or starts after an upstream step
  ([what `convert.py` exports](../docs/conversion-artifacts.md#what-convertpy-exports)).
- **`convert.py` is the one entry point to the compiler-ready model.** `convert.py` imports
  `prepare_model` from `surgery.py`, and the conversion publishes the graphs after surgery.
  `compile.py` never rewrites, exports, or loads a checkpoint. A shared test fails for a
  `surgery.py` that `convert.py` does not import. `surgery.py` is then a conversion input and
  stays a compile input. After editing it, push the commit so Vulcan Model Convert can
  check it out. Run Convert on that branch in each environment that builds the model.
  If Vulcan Model Orchestrator stopped with `no matching validated conversion`, rerun it
  after Convert publishes the outputs.
- **One environment runs the conversion.** `requirements-convert.txt` pins every package
  `convert.py` and `surgery.py` import, because `scripts/run_model_conversion.sh` builds the
  conversion environment from that file.
- **A published graph does not depend on a build profile.** A value that fixes the exported
  graph's shapes, such as a streaming chunk size, is a constant in `surgery.py`, not a build
  parameter, because a build parameter cannot change a conversion output. When a profile needs a
  structurally different graph, the conversion publishes both and `compile.py` picks one from
  the profile's parameters. Precision marks that depend on the profile stay a compile step on a
  copy of the published graph, made by `apply_mixed_precision` in `quantize.py`, never by
  `surgery.py`.
- **Publish what only the official model can produce.** A file the package ships that only the
  official model can produce, such as a tokenizer or a token table, is a conversion output under
  the name the package ships it with. The first conversion output is an `.onnx` graph, which the
  schema requires.
- **Read named conversion outputs in order.** If `model.yaml` declares `conversion.outputs`,
  use `conversion_outputs()` in the converter and build tests. A single unnamed output
  defaults to `model.onnx`. In `compile.py`,
  `parse_arguments` checks the `--model` file names and returns the paths in that order.
  When renaming an output, update `conversion.outputs` and any scripts or tests that
  refer to the old name. Check the benchmark scripts too, because they run without
  `model_registry` and may open a packaged file by name.

### Compile

- **Build on demand only a LLiMa model.** Only a model whose `compilation.format` is
  `huggingface` sets `build-on-demand: true`. Every other model builds automatically, however
  long its compile takes: a push builds it when `representative-models.yaml` lists it or the
  push changes it, and a commit that sets `scope: all` builds every model before a release
  ([which models a push plans](references/branch-catalogs.md#which-models-a-push-plans)). A
  slow model stays off that list and asks for the runner it needs
  ([runner requests](../docs/runner-class-requests.md)).
- **Hide an unready variant by commenting it out.** A commented-out profile in
  `model.yaml` is neither compiled nor benchmarked, and its tests skip. A promoted
  build of it stays promoted, and `check-main-merge` blocks the merge into `main`
  while the catalog of `develop` or `main` promotes a profile `model.yaml` no
  longer declares, so a maintainer first withdraws it on each of those branches
  ([when a promoted profile leaves
  `model.yaml`](references/promotion-operations.md#when-a-promoted-profile-leaves-modelyaml)).
- **Back a recipe choice taken from another model with a measurement of this one.** A
  precision another model leaves out or an option it sets holds for this model only with a
  measurement of this model behind it, because quantization error depends on the network's
  operators and value ranges. When another model in `models/` has the same backbone
  architecture at the same size, whatever its task or head, declare each weight and
  activation precision it ships. Leave one out as a commented-out profile, as the bullet above
  says, whose comment gives the measurement that rules it out.
- **Calibrate on at most 20 samples.** Keep each component's `calibration_samples` at 20 or
  fewer, because each sample adds compile time to every build. Check the quantization
  configuration to decide which components need a count. Validation checks only that a
  declared ONNX count is a positive integer.
- **A stage script shows the SiMa workflow, and shared or optional local helpers hold the rest.**
  Keep SiMa API calls, named graph rewrites, quantization and precision choices, `Model.benchmark()`,
  clocks and `TelemetryMonitor`, and `subset.sample` visible in each stage script. Reuse generic
  utilities in `tools/model_utils/` first, and add an optional `scripts/utils/<stage>_helpers.py`
  only for remaining model-specific support mechanics, never as a trivial forwarding wrapper
  ([shared and local helpers](references/architecture.md#shared-and-local-helpers),
  [helpers.md](skills/models-write-scripts/references/helpers.md)). Delete `scripts/utils/__init__.py`
  when no stage helper remains. Shared helpers under `tools/` hold zero per-model switches or flags,
  because editing a shared file recompiles or remeasures every model that hashes it.
- **Each size of a family is independent.** A size imports nothing from another size's folder.
  Its scripts and local helpers repeat a sibling's code where the steps agree, so a change to one
  size reruns that size alone. When a sibling needs the same fix, make it there too and count
  that model's reruns.
- **`quantize.py` owns the quantization decisions.** `quantization_config(parameters)` states
  each supported precision explicitly from the component's build parameters, and
  `compile.py` passes its result to the compiler. A model with mixed-precision regions adds
  `apply_mixed_precision(model, profile_id)`, which reads the selected component parameters for the profile in
  `model.yaml`, marks a copy, and returns the model unchanged for any other profile, together with
  `require_mixed_precision(...)` to verify the precision AFE applied after `.quantize()`. Add no
  placeholder function, unused precision option, or configuration framework. Custom QDQ waits
  for [PR #1680](https://github.com/sima-neat/models/pull/1680) and belongs in `quantize.py`.
- **CI checks interfaces. Review checks model decisions.** CI requires only a few generic
  public names per script, such as `compile_model` and `main` in `compile.py`, `main()` as the
  last function, `afe` and `sima_utils` imports only in `compile.py` and `quantize.py`, and the minimal
  command line ([names CI checks](skills/models-write-scripts/references/workflow.md#names-ci-checks)).
  It never decides whether a model needs a feature or reads how a helper works. Architecture,
  precision, build parameters, non-default runtime settings, reference decoding and parity
  are review decisions
  ([what engineering review decides](skills/models-write-scripts/references/workflow.md#what-engineering-review-decides)).
- **Only `compile.py` and `quantize.py` use the Model Compiler.** Among a model's scripts, they
  hold every `afe` and `sima_utils` import and every use of a compiler object: wrapping
  calibration arrays in `InputName` and `DataGenerator`, running a quantized component, and
  reading the precision it got. `calibration.py` returns plain arrays. Follow
  [host imports](skills/models-write-scripts/references/workflow.md#host-imports-stay-compiler-free)
  for compiler-free modules, lazy AFE imports in `quantize.py`, and lean-venv top-level import
  boundaries. `tests/test_script_interfaces.py` enforces both `afe`/`sima_utils` rules,
  top-level `calibration`, `PIL`, `onnxsim`, and `onnxruntime` bans in `quantize.py` and
  `utils/compile_helpers.py`, `inference` imports in `performance.py` and `accuracy.py`, and
  `surgery` imports in `convert.py` whenever `surgery.py` exists. Review still checks transitive reachability and compiler objects
  passed across calls: a
  [fidelity helper](skills/models-write-scripts/references/compile-helpers.md) or
  `model_utils.fidelity.measure_fidelity` may pass a quantized model unchanged to
  `compare_with_onnx`.
- **Every model exports at the opset `deps/manifest.json` sets.** An export passes
  `onnx_opset_version()` as its opset, and `validate_export` calls
  `require_onnx_opset_version(model)`, both from `model_registry.dependencies`. A model
  script writes no opset number, so one edit to the manifest moves every model. A conversion
  that rewrites a pinned official ONNX exports nothing and keeps the official opset.
- **A recipe takes its compiler log level from `compiler_log_level()`.** It passes the
  result to every `quantize` and `compile` call as `log_level`, so CI keeps the full log
  of a failed compile and a local compile stays readable. A hard-coded level loses one of
  the two.
- **Name a shared module once.** A fingerprint hashes a shared file's path with its
  content, so renaming or moving `onnx_graph.py`, `fidelity.py`, `images.py`, or `frame.py`
  reruns every stage that hashes it.
- **`tools/model_inputs/__init__.py` holds only its docstring.** `calibration.py` imports
  the package where OpenCV may be absent, and no fingerprint or test reads that file, so
  nothing reruns or catches an import added there.
- **A LLiMa deployment is one component.** Declare the complete model as one
  component with one 4K profile (`max_num_tokens: 4096` and
  `language_group_size`). Keep graph-changing options in component
  `parameters`. Leave generated layers out of `components`, and ship the
  deployment folder as files, never as a nested archive. A speculative pair is
  still one component: deploy and publish the target and its draft together.

### Benchmark

- **Board-only code stays in `inference.py`, `performance.py`, `accuracy.py`, or that
  benchmark's own helper under `scripts/utils/`.** Reuse `tools/model_report/accuracy.py`,
  `tools/model_report/performance.py`, and
  `frame.load_frame` for generic CLI, `--mpk`, 720p frame loading, queue, prefetch, progress, and
  report plumbing, and pack remaining task- or pipeline-specific mechanics into optional
  `scripts/utils/accuracy_helpers.py` or `scripts/utils/performance_helpers.py` so the stage script
  keeps `subset.sample`, the evaluation protocol, `Model.benchmark()`, clocks, and
  `TelemetryMonitor` crisp and visible. Board-only code in a compile-stage module
  recompiles the model whenever it changes. `inference.py` stays standalone with zero `tools/` or
  `utils/` imports, is excluded from `compile_fingerprint` (so compile inputs must never import it),
  and is hashed into `benchmark_fingerprint` only for a stage that imports it. Put maintainer
  explanations in `model.yaml` comments or in the docstrings of `convert.py`, `inference.py`,
  `performance.py`, and `accuracy.py`.
- **`inference.py` needs nothing from `tools/`, and benchmark scripts need only `tools/model_report`
  and `tools/model_inputs`.** Keep the model class standalone on a DevKit.
  Declare extra runtime dependencies in each stage that imports them, including through
  the model class. Keep the baseline and its helpers usable without PyNeat.
  `performance.py` and `accuracy.py` run with `tools/`
  on `PYTHONPATH`. They can use `model_report`, `model_inputs` and the siblings they need,
  without `model_registry` imports, YAML configuration, registry credentials, or downloads. They
  take verified local paths: `--mpk`, or `--deployment` for a build packaged as a deployment
  folder, `--dataset`, `--output`, and `--resources` when the model declares supporting files.
  `accuracy.py` also takes `--limit`, the size of the seeded sample to score, or for an LLM or
  VLM one `--limit <dataset name>=<count>` per dataset that sets `samples`. `model_report` needs
  only the Python standard library, and `model_inputs` only what PyNeat's environment has, so a
  customer copies both to a DevKit beside the model folder.
- **Compose separately packaged models only in the example.** When a customer
  needs another model to prepare an input, only the consuming CLI's `main()` runs the producer.
  Pass the prepared result explicitly to `infer()`. Keep the consumer usable
  and measurable without the producer. Follow the [composition guide](skills/models-write-scripts/references/inference.md#composing-models).
- **Load one extracted package per class.** Each constructor takes one directory and finds
  its compressed MPK(s) with a short glob (`*_mpk.tar.gz` for one component, or per-component
  `*_<component>_mpk.tar.gz` when a package ships multiple components). Keep the benchmark
  flags above, stage verified paths outside timing, and retain the files through the last
  runner or benchmark. See [package loading](references/architecture.md#one-inference-pipeline).
- **Use one inference pipeline for the application and both benchmarks.** When
  adding or migrating a model, configure preprocessing, execution and decoding
  in the class ([one inference pipeline](references/architecture.md#one-inference-pipeline)).
  Expose one synchronous `infer` per logical input. Keep the example to one
  input and put iteration in the caller. Keep sequence state in task methods
  such as `transcribe`. Use the same defaults for both benchmarks. `infer` returns the final
  prediction. Prefer Neat preprocessing and BoxDecode when they match the model.
  Keep dataset selection and scoring in `accuracy.py`, which scores the public predictions before any display filter,
  timing in the benchmark scripts, and display filters in the application. Keep
  a second prediction path out of the benchmark scripts: `accuracy.py` may
  prefetch on the CPU and queue the class's configured handles with its existing
  operations, but never rebuilds `ModelOptions` or a graph, copies a decoder or
  adds a model method for it ([scheduling](skills/models-write-scripts/references/accuracy.md#scheduling)). A migration changes no
  conversion, surgery, calibration or compile input.
- **Let Core time the configured graph.** The class in `inference.py` owns the Neat graph and
  its options. Keep a step on the CPU if Core cannot express it or a [matched comparison](skills/models-write-scripts/references/inference.md#check-the-graph)
  shows that the CPU improves the full prediction without losing accuracy.
  `performance.py` imports the class and passes
  its `pyneat.Model` one real input. `Model.benchmark` then measures latency with one input in
  flight, throughput in a separate asynchronous pass, telemetry and both MLA stats. Name the
  CPU work outside timing after `Not timed:` in `workload`
  ([what to time](skills/models-write-scripts/references/performance.md#what-to-time)).

  ```python
  # Bad: one prediction at a time, so the rate hides the overlap Neat provides.
  fps = len(latencies) / sum(latencies)

  # Good: Core measures the graph the application runs.
  options.inputs = [detector.frame_tensor(frame)]
  benchmark = detector.model.benchmark(options)
  ```

  - An image model takes one 1280x720 RGB frame per sample. For an oriented detector, INT8 builds
    letterbox that frame to 1024x1024 inside Neat and decode the rotated boxes, while BF16 builds
    letterbox on the CPU before timing (disclosed under `Not timed:`) and decode inside Neat.
    Cutting DOTA images into windows and merging the results belong to `accuracy.py` and the baseline.
  - Benchmark independent components separately on their real inputs, as CLIP, SigLIP 2 and
    YOLO-World do, and never combine their rates.
  - Only components that feed each other in one prediction, such as RF-DETR's, need their own
    end-to-end measurement: latency one frame at a time, throughput with the stages overlapped
    under `pyneat.TelemetryMonitor`, then `Model.benchmark` on each component
    ([dependent components](skills/models-write-scripts/references/performance.md#dependent-components)).
- **Validate only real runtime footguns.** Guard against silent corruption and PyNeat
  requirements: HWC `uint8` image layout, `max_frame_width`/`max_frame_height` capacity,
  writable C-contiguous positive-stride arrays, `np.isfinite` outputs, and hardware source
  limits (`4096 px`). Skip defensive library trivia (`.zip` hints, build-prefix parsing,
  `bool` subclass checks, `setflags(write=False)`). Rely on PyNeat and standard libraries for
  ordinary argument errors.
- **Keep the baseline a separate reference run.** Every ONNX model that declares `accuracy`
  has `baseline_accuracy.py`, even before `model.yaml` records a baseline score. It scores
  the converted ONNX graph, or the pinned graph when there is no conversion. Its docstring
  names the steps it shares with the DevKit and those it replaces. For example, Nemotron
  320 ms shares windowing, the audio frontend and decoding.
  Before changing or removing a helper in `accuracy.py` or `inference.py`, check
  whether a baseline script imports it. Keep the baseline's methodology and results
  unchanged unless the change is about them. A person reviews `baseline_accuracy.py`'s
  `reference.json` and `reference-metrics.yaml` before the entry enters `model.yaml`
  with `origin: baseline`. That entry is an ONNX model's only reference score, for the
  model browser and the 8% check. A published score never stands in for it. Published
  scores may stay as diagnostics of conversion, surgery or runtime differences.
  `tests/tests.yaml` takes its expected values from the build's DevKit reports instead.
  Keep the evaluation steps and settings in each `baseline_accuracy.py`. Reuse the sample
  selection and scoring from `accuracy.py`. [Share common math, ONNX and report utilities](skills/models-write-scripts/references/baseline-accuracy.md#sharing-host-code).
  Host-only edits do not trigger DevKit work or a new baseline. When a change affects
  predictions, identify all callers, including indirect imports, and [refresh the affected
  references](references/ci-flow.md#reference-accuracy).
- **Check the selected input before timing.** For image and feature models with
  `inference.py`, run `infer()` once on the selected frame or
  feature sample. For tracking, check the prompt and the next frame. For synthesis,
  run one sentence with a packaged voice. Close the class's runners before timing, because
  Core and an overlapped pipeline build their own. A failed prediction stops the stage
  even if saved report tests are disabled. Speech recognition uses the shared transcription warm-up
  and starts each recording from fresh state.
- **Measure a pipeline change before adopting it.** A change to what a model
  predicts or how it is timed is measured on a DevKit for every declared build,
  against the old path on the same package, board and inputs, before it becomes
  a family's pipeline. Check the MLA clock first. Report each metric that moves,
  the stages and builds that ran, those skipped, and those not run. Never lower
  an `expected` value or a tolerance to absorb an unexplained change.
- **Check each output of a model that declares `accuracy` or `numerical_fidelity`.** Each
  output the README's Outputs table lists is scored on the DevKit by `accuracy.py` or compared
  with the source model by `numerical_fidelity`. Fidelity runs on the quantized graph before
  the MLA compile, so only the DevKit score covers what the compiled MPK returns. The
  description lists each output that only fidelity checks under `Not verified`.
- **The benchmark tooling asks who measures a model, not how it is packaged.** A deployment
  folder that transcribes speech is packaged like a language model, and PyNeat measures it
  like a vision model. Shared benchmark code that must tell them apart calls
  `benchmark_runner` in `benchmark_declarations.py`, which returns `mole` only for a
  deployment that generates text.
- **Benchmark code that chooses nothing about the measurement is written once, in a new module
  under `tools/model_inputs`.** List the module in its stage's tooling list in
  `fingerprints.py`, because no fingerprint reads it until then, and `images.py` and `frame.py`
  are inputs to the stages that use them. Keep the preprocessing and decoding a DevKit runs
  in the model folder. Keep the loop that runs the model and sends predictions to the scorer
  in `accuracy.py`, so a reader can follow the evaluation in one file.
  Each `accuracy.py` builds the population its protocol scores and draws from it with
  `sample` from `tools/model_inputs/subset.py`, because a subset decides the published score and
  every model must draw it the same declared way ([accuracy guide](skills/models-write-scripts/references/accuracy.md)). Move a copy that models already hold only in a
  change that remeasures every model, because an edit to `accuracy.py` or `performance.py`
  reruns that model's stage.
- **A task whose models must compare measures through one shared module per stage.** Speech
  recognition and LLM and VLM performance and accuracy are those tasks today. The
  `performance.py` of every LLM and VLM that MoLE measures parses its arguments and calls
  `measure` from `tools/model_report/generation_benchmark.py`, and every ordinary or every
  speculative one holds the same code, which `tests/test_llima_benchmark.py` checks. A model
  script never imports a shared module's `main`. The `accuracy.py` of every LLM
  and VLM that MoLE scores holds the same code: it parses its arguments and passes the datasets
  `model.yaml` declares to `evaluate` in `tools/model_report/genai_accuracy.py`, which holds the
  seeded question selection, the prompts, and the scorer of each dataset. A model declares the
  same pin for a dataset as every other model that scores it, and its `samples` answers a
  subset or a superset of every other model's questions, so scores share the smaller set.
  `tests/test_genai_accuracy.py` fails a model whose script, pin, or questions break this.
  Every model with the task `automatic_speech_recognition`
  times its recordings with `measure_transcription` and writes its report with `report` from
  `tools/model_report/speech_performance.py`, runs its accuracy recordings with
  `transcribe_recordings` from `speech_accuracy.py`, and scores them with `error_rates` from
  `speech_error_rates.py` (passing each dataset's language, returning `cer` alone for unspaced
  languages in `UNSPACED_LANGUAGES`). `tests/test_speech_models.py` fails a speech model whose script
  does not call them. A model that measures FLEURS selects and reads its recordings with
  `tools/model_inputs/fleurs.py`, and one that measures LibriSpeech with
  `tools/model_inputs/librispeech.py`, and draws its `--limit` sample with `subset.sample`.
  The sample selection and the scorer are shared here, unlike the rule above,
  because two speech models compare only when both transcribe the same recordings and count the
  same errors. `fleurs.py` is an input of both speech stages of every speech model.
  `librispeech.py` is an input of the accuracy stage of a model whose accuracy datasets include
  `librispeech` only (`DATASET_READER_TOOLING` in `fingerprints.py`), so a change to it reruns
  no other model. A model that scores several datasets takes one `--dataset <name>=<directory>`
  per dataset and applies `--limit` to each, clamped to the dataset's size, so a smaller
  dataset that omits `samples` stays whole beside a capped larger dataset. An ONNX speech model's `scripts/inference.py`
  starts `transcribe(audio)` with fresh state, yields the text so far after each step, and
  reports each stage boundary through `on_stage_end`. Both benchmarks wrap `transcribe` with
  `speech_timing.timed_transcribe()`, which times each recording with a `StageClock` from
  `speech_transcript.py`, and only the scripts that import `speech_timing.py` hash it. An FP32
  transcriber with the same interface reuses `accuracy.predict()`, including that clock. A
  model packaged as a deployment folder keeps a `Transcriber` in each stage script whose
  `transcribe(audio)` yields a `Step` after each step: the text so far, the seconds the step
  took, and the seconds of its features, encoder, and decoder stages, which a `StageClock`
  times. A model that cannot time those stages apart, such as Whisper behind Neat's GenAI
  server, yields `clock.step_without_stages(text)`. A model behind that server sends its
  requests through `tools/model_inputs/genai_transcription.py`.
  `tests/test_speech_models.py` checks that both stages run the model with the same code.
  A model whose first step sets nothing up passes
  `first_step_includes_setup=False`, so that step counts toward the latency. A speech
  performance report holds `rtfx`, the latency of one step, and the three stage latencies of
  a model that times them. It holds no `throughput_fps` and no
  `energy_per_inference_joules`, because a step of one model holds a different amount of audio
  from a step of another. `REQUIRED_SPEECH_PERFORMANCE_METRICS` in `report_publication.py`
  lists what such a report must hold, and a speech model's `tests.yaml` expects `rtfx`. The shared
  modules are in `SPEECH_PERFORMANCE_TOOLING` and `SPEECH_ACCURACY_TOOLING`, so an edit
  remeasures the speech models and no other model.

### Tests

Use the real conversion, package and DevKit reports as the primary checks.
Verify the selected profile, sample count, active thresholds and the data the
Model Browser displays. Test the standalone command separately because the
benchmarks call the class directly. Keep other host tests only for a specific
model failure those checks could miss. Runtime option coverage belongs with
the runtime.

- **DevKit tests import lazily.** Tests under `tests/benchmark/` also run on the
  DevKit, in the registry tooling environment the job installs with
  `pip install '.[tests]'`. It has NumPy and pytest, and no `pyneat`, `cv2`,
  Pillow, `onnx`, `onnxruntime`, or `torch`. Import such
  a package inside the test with `pytest.importorskip("onnx")`. A module-level
  import stops collection on the DevKit, and the stage publishes no result
  ([the tests step](../docs/adding-a-model.md#10-write-the-models-tests)).
- **Keep regression tests enabled.** `run_tests` covers the whole stage. If one
  profile lacks a comparable result, list it in `pending` with a reason and issue.
  This fails its check while other profiles still run against their targets.
  For a temporary skip, give the reason and tracking issue in `skip_reason`.
  Restore the check as soon as comparable reports are available.
- **Expected values follow published DevKit results.** When the workload or
  scoring changes, review each affected profile's new report. Explain each drop
  before updating `expected`, then [replay the saved reports](../docs/adding-a-model.md#run-the-tests-locally).
  Preserve the [shared limits](#limits). The reference limit applies to the primary
  metric per dataset. The DevKit regression limits apply to every expected metric.
- **Disabling `accuracy_gate` requires code owner approval.** Setting `accuracy_gate: false`
  on a `reference_metrics` entry turns off the 8% reference accuracy gate for that entry
  (default `true`). Use it only when the reference and deployment differ in protocol, such as
  beam search with fallback versus greedy decoding, never to waive quantization loss. The
  entry must carry a `note` stating the protocol difference, and a code owner in
  `.github/CODEOWNERS` must approve the pull request.
- **Resolve a failed [reference check](../docs/adding-a-model.md#comment-out-a-variant-far-below-its-reference-score)
  before release.** Fix the profile or comment it out. If it is the only one, fix
  or exclude the model before merging into `main`. A published report can still
  have failed or skipped tests.
- **Keep the root `conftest.py` model-independent.** It owns pytest setup, script loading
  and stage-output fixtures. Keep each model's decisions and real output checks in
  its stage files so CI can test that build. Share a host check across sizes only
  when maintaining one test is simpler than maintaining the local copies.

### Publication and approval

- **Approval comes from the server.** Read `approved_deployments` and
  `branch_deployments` as Vulcan returns them. Never write or infer one.
- **Check `sima-cli` before you change what it reads.** `sima-cli models` reads each branch's
  catalog, reads the registry runs and their reports, and downloads the package as a ZIP, an
  MPK, or an LLiMa folder through its manifest. `tests/test_sima_cli.py` runs its list, model
  card, and download commands against the preview, with the latest release in CI. It covers
  neither the `develop` version nor an older catalog. Before you add,
  rename, remove, or reinterpret a field or file in one of these, read the code that uses it in
  `sima_cli/models/` of [`sima-neat/sima-cli`](https://github.com/sima-neat/sima-cli), on
  `develop` and in the latest release. The change must work with the installed release, which
  customers update on their own schedule. The new `sima-cli` must work with older catalogs
  too, because a branch's catalog changes only when a commit that contains the change
  publishes it. The description names the code you read, what it does in both cases, and the
  `sima-cli` pull request when one is needed.

### Dependency pins

- **Pin only stable releases.** Each pin in `deps/manifest.json`, the platform, Model
  Compiler, Neat Core, and LLiMa, names a published release, never a branch build such as
  `develop`, because a customer reproduces the published results with released packages.
- **Pin the LLiMa release of the Core release's version,** such as `llima@v0.6.2` beside
  `core@v0.6.2`. Installing Core puts LLiMa's runtime packages of Core's version
  (`sima-lmm-core`, `sima-lmm-cli`) on the DevKit, but not MoLE. The LLiMa pin installs MoLE
  separately, and MoLE drives that runtime. Move both pins in one change.
  `resolve-benchmark-runtime` in `dependencies.py` rejects any other LLiMa pin.

### Machine-specific values

- **Name no specific machine.** Files, pull request text, and review comments hold no DevKit
  or host IP address or hostname, no lab or site name, and no home directory or local path of
  one person's machine, such as `/Users/<name>`. Code and configs read these values from the
  config or the command line. Docs and logs write a placeholder, such as `<devkit-ip>` or
  `<path>`, because each reader's values differ and the repository is public.

### Workflows

- **Workflow YAML only orchestrates.** It holds triggers, jobs, permissions,
  inputs, and the order of steps. A step that needs more than one command calls
  a named, executable script with a usage header, under `scripts/` or beside the
  code it serves. Registry logic belongs in a `model-registry` command.

### Schemas

- **Schemas reject unknown fields.** Published reports keep their
  `schema_version` (model report 1, numerical fidelity 1), because the model
  browser and `sima-cli` choose a renderer by it. Documents only this
  repository reads (`model.yaml`, compile outputs, package manifests) carry no
  version. Change their readers and writers together.

## Limits

The code holds each limit, and this table names where. A change to a limit updates its row.

| Limit | Held by | Value |
|---|---|---|
| A committed file is neither excluded by `.gitignore` nor larger than this, unless `ALLOWED_FILES` lists it | `MAX_FILE_BYTES` in `tests/test_target_branch_checks.py` | 2 MiB |
| How far an accuracy measurement may be worse than its `expected` value in `tests/tests.yaml`, relative to that value, and still pass | `ACCURACY_ALLOWED_DROP` in `tools/model_registry/model_tests.py` | 0.05 |
| How far a performance measurement may be worse than its `expected` value, relative to that value, and still pass | `PERFORMANCE_ALLOWED_DROP` in `model_tests.py` | 0.10 |
| How far a profile's expected or measured accuracy may be worse than the source model's reference score, relative to that score, before `model-registry validate`, `model-registry validate-models`, or the DevKit accuracy test fails | `ACCURACY_ALLOWED_REFERENCE_DROP` in `model_tests.py` | 0.08 |
| How far an ONNX profile's measured primary accuracy metric may beat its FP32 baseline before `scripts/check_onnx_regressions.py` fails (smaller gains still appear as summary notes) | `ACCURACY_ALLOWED_BASELINE_GAIN` in `model_tests.py` | 0.02 |
| Samples a model's numerical fidelity compares during each compile | `maximum` of `numerical_fidelity.selection.samples` in `schemas/model.schema.json` | 5 |
| The conversion fingerprint's version, raised as [Stages and fingerprints](#stages-and-fingerprints) says | `FINGERPRINT_VERSION` in `tools/model_registry/conversion.py` | 1 |
| The benchmark fingerprint's version, raised as [Stages and fingerprints](#stages-and-fingerprints) says | `BENCHMARK_FINGERPRINT_VERSION` in `tools/model_registry/fingerprints.py` | 1 |
| Words in a model README after the hero | `MAX_README_WORDS` in `tools/model_registry/documentation.py` | 400 |
| Words in the README's Overview, in one or two paragraphs | the check in `load_model_documentation` in `documentation.py` | 50 to 120 |
| Size of a model README | `MAX_README_BYTES` in `documentation.py` | 128 KiB |
| Size of a model's `hero.png` | `MAX_HERO_BYTES` in `documentation.py` | 2 MiB |
| Pixel size of a model's `hero.png` | `HERO_WIDTH` and `HERO_HEIGHT` in `documentation.py` | 1200 by 480 |
| Clock cycles and seconds the MLA stage simulation runs before it stops | `CYCLE_LIMIT` and `TIMEOUT_S` in `tools/model_registry/mla_stage_simulation.py` | 2,000,000,000 cycles, 600 s |
| Roles and required names in one Vulcan candidate | the check in `tools/model_registry/candidates.py` | 32 roles, 4096 names |
| Lines in `AGENTS.md`, which every agent session loads | `AGENTS_LINE_BUDGET` in `tests/test_docs.py` | 150 |
| Entries in one batch of a matrix a run decides. GitHub Actions expands one strategy into at most 256 jobs, so the orchestrator's compile and benchmark jobs expand batches ([matrix batches](references/ci-flow.md#matrix-batches)) | `MATRIX_BATCH_SIZE` in `tools/model_registry/orchestrator_outputs.py` | 200 |
| Bytes, counted as UTF-16, that the combined outputs of one orchestrator job may take. GitHub fails a job whose outputs exceed 1,048,576 bytes, and `plan_outputs` and `authorization_outputs` check against this budget | `JOB_OUTPUTS_BUDGET` in `tools/model_registry/cli.py` | 1,000,000 |
| Compile invocations that build automatically, so that `authorize-runner-classes` can output the authorized matrix of a run that builds them all. It is `JOB_OUTPUTS_BUDGET` over `LARGEST_AUTHORIZED_ENTRY_BYTES`, the largest authorized entry with its comma and its share of the batch headers, 1,475 bytes as UTF-16. `model-registry validate-models` fails above it. Past it, the batches must pass through an artifact | `MAX_AUTOMATIC_INVOCATIONS` in `tools/model_registry/cli.py` | 677 |
| Bytes of one environment variable. `initialize-catalog`, `publish-candidates`, `publish-catalog`, and each build's Compile and Publish jobs receive `conversion_sources` as `MODEL_REGISTRY_CONVERSIONS`, which reaches it at about 210 conversion-backed models. `model-registry plan-stages` fails above it. Passing `conversion_sources` as a file lifts it | `ENVIRONMENT_VARIABLE_LIMIT` in `tools/model_registry/cli.py` (Linux's `MAX_ARG_STRLEN`) | 131,072 |

## Where a lesson goes

Every pull request feeds what its work taught back into the file that owns the topic:

- **Check.** Before a change rewrites a graph, sets a quantization or compile option, or
  changes how a build is measured, read what `skills/sima-compile-model/` or
  `skills/sima-benchmark-model/` says about it. Compare that with the change's compile
  output or measurement.
- **Lesson.** A finding the work established goes where its topic belongs:

  | The lesson is about | It goes in |
  |---|---|
  | A mistake a test can catch, with one right answer and no correct change it would reject | a test under `tests/`, or in `website/scripts/portal-checks.mjs` for a browser page, in place of a rule |
  | A graph surgery pattern, an operator fact, or a quantization or compile option | `skills/sima-compile-model/references/` |
  | A way to measure performance or accuracy | `skills/sima-benchmark-model/` |
  | Python readability across scripts, tests and tooling | [coding-style.md](coding-style.md) |
  | One script’s inputs, outputs or processing | Its [script guide](skills/models-write-scripts/SKILL.md) |
  | Where a test or fixture belongs and what it proves | The relevant [test guide](skills/models-write-tests/SKILL.md) |
  | A step an agent's workflow in this repository lacked or got wrong | the skill under `agents/skills/` that runs it |
  | A rule every change in this repository follows | this file |
  | A change that is incomplete without another file | [change-map.md](change-map.md) |
  | How tooling, CI, or publication works | `agents/references/` |
  | The contributor contract for people | `docs/` |

- **Generalize.** Write a lesson brief and to the point, as general as it holds, as a rule with
  its condition: when X, do Y, because Z. It names the condition, not the model where it was
  found, and holds for any model that meets the condition. A fact true of only one model stays
  in that model's folder. A fact about one operator or option is stated exactly, because it
  holds wherever that operator or option appears.
- **Evidence.** Each lesson cites a compile output or a measurement from the pull request.
- **Correct.** A statement the work proves wrong is fixed in the same pull request, wherever
  it lives, even when the pull request is about something else.
- **Merge.** Extend or generalize an existing statement before adding a new one, so each
  fact lives in one place.

The files `skills/sima-compile-model/source.json` lists started as copies from
`sima-neat/model-compiler`, at the commit it names. This repository owns them from then on, so
a lesson edits them here. A later sync from the compiler repository is a manual merge that
updates `source.json`.

`skills/` ships alone, so a skill links only files inside its own folder and public URLs. It
reaches `docs/` and other files of this repository only by their public URL, and it never
names an `agents/` path or links a URL into `agents/` (tested). General compiler knowledge
is written once, in `skills/`, and `agents/` points to it. A skill keeps routing in its
`SKILL.md` and detail in its `references/`.

Every pull request description lists each change under `Rule, skill, and knowledge updates`,
or writes `Rule, skill, and knowledge updates: none` with the reason.

## Updating a skill

Start with the task that exposed a gap. If a reader missed an existing instruction,
link it at the step where they need it. If the advice was wrong or incomplete, fix
the original passage and remove conflicting copies.

Follow [Anthropic's skill authoring guide](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/best-practices)
when editing a skill.

- Use the description to say what the skill does and when to choose it over a nearby skill.
- Keep the required steps and completion checks in `SKILL.md`. Aim for fewer than 500 lines.
  Link each specialized reference directly from the step that needs it and say when to
  read it. Give references longer than 100 lines a contents list near the top.
- Specify the order when it affects correctness. Show an example when several approaches
  work. Keep instructions usable from a clean checkout without personal skills or paths.
- Walk through the original task with the revised instructions. Check that the reader
  can find the missing step and verify its result. Run `python -m pytest tests/test_docs.py`
  to check links, discovery in both hosts and the separation of customer skills.
