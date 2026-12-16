# Repository rules

These rules hold for every change in this repository. [coding-style.md](coding-style.md)
owns how model scripts, model tests, and shared Python read, and [change-map.md](change-map.md) lists the
files that change together.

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
the build profile needs.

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
  tooling list in `fingerprints.py`. No shared file is a conversion input.
- The ONNX opset, `onnx.opset` in `deps/manifest.json`, is a conversion input and
  an ONNX compile input. Changing it means Vulcan Model Convert for every
  conversion-backed model, and every ONNX build then recompiles.
- Raise `FINGERPRINT_VERSION` in `conversion.py` in the change that makes shared
  tooling convert the same inputs to a different model. Planning then fails
  until Vulcan Model Convert reruns for every conversion-backed model.
- For an ONNX model, every `.py` and `.sh` file under `models/<id>/scripts/` is a
  compile input, except `convert.py`, `performance.py`, `accuracy.py`, and
  `fp32_baseline_accuracy.py` (`NON_COMPILE_SCRIPTS`). Editing a comment in a
  compile input recompiles and then remeasures the model.
- No fingerprint reads a model's `README.md`, `hero.png`, `tests/`, its `license`
  field, the taxonomy, `docs/`, `agents/`, `skills/`, or `AGENTS.md`. Editing them
  reruns nothing. The `license` resource pin is a compile input, like every
  resource.

## Before a push

A push reruns each build whose fingerprint changed, among the models it plans: the models
`representative-models.yaml` lists and the models the branch changed. Some files are
fingerprint inputs of every model: `scripts/run_model_compilation.sh`, the compile helpers in
`tools/model_registry/compile_script.py`, the `model.yaml` validation in
`tools/model_registry/model.py`, the image listing in `tools/model_inputs/images.py`,
`scripts/unpack_benchmark_datasets.sh`, and the other entries of `COMPILE_TOOLING`,
`BOARD_STAGE_TOOLING`, `PERFORMANCE_TOOLING`, and `ACCURACY_TOOLING` in `fingerprints.py`, the
compiler pin, the Core runtime target, and `FINGERPRINT_VERSION` in `conversion.py`. Five
more lists there each cover part of the models: `FIDELITY_TOOLING` recompiles each model that
declares `numerical_fidelity`, `FRAME_TOOLING`, the benchmark frame in
`tools/model_inputs/frame.py`, remeasures the performance of each model PyNeat measures,
`LLIMA_PERFORMANCE_TOOLING` that of each model MoLE measures, `SPEECH_PERFORMANCE_TOOLING`, the
shared speech timing and recording reader, that of each model with the task
`automatic_speech_recognition`, and `SPEECH_ACCURACY_TOOLING`, the recording reader, the
transcription loop and the transcript scorer, remeasures the accuracy of each model whose accuracy
datasets require `wer`, `wer_as_written` or `cer`, and `SIMULATOR_HOST_TOOLING`, a simulator host with
its broker and the DevKit's end of the connection, that of each model whose accuracy dataset is the ID
and variant the host serves. An edit to one of them, even a comment made
while working on one model, recompiles or remeasures models the pull request has nothing to do
with: the listed models on each push, and every other model once a commit sets `scope: all`,
which a release needs. Until then the catalog lists those builds as pending
([which models a push plans](references/branch-catalogs.md#which-models-a-push-plans)).

- Before each push, list the changed files and check each against those inputs.
- When one matches, say so before you edit it, in these terms: the file, the stages it reruns,
  and that it reruns all models or how many, beyond the models the pull request is about.
  First look for a change that reruns nothing. Edit and push only after the user agrees, or
  move that file to its own pull request.
- A code owner in `.github/CODEOWNERS` approves a pull request that reruns models it is not
  about. Until then, cancel the branch's **Vulcan Model Orchestrator** run after each push with
  `gh run cancel <run-id>`, and start it with `gh run rerun <run-id>` after the approval.
- The pull request description states the same on the `Reruns` line under `Risk`.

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
  copy of the published graph. A module that holds only such marks is `precision.py`, not
  `surgery.py`.
- **Publish what only the official model can produce.** A file the package ships that only the
  official model can produce, such as a tokenizer or a token table, is a conversion output under
  the name the package ships it with. The first conversion output is an `.onnx` graph, which the
  schema requires.
- **Read conversion output names from `model.yaml`.** In `convert.py` and build tests,
  use `conversion_outputs()` to read the declared names in order. In `compile.py`,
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
  fewer, because each sample adds compile time to every build and nothing validates the
  parameter.
- **A shared helper holds what every recipe does the same way, never a recipe step.**
  `tools/model_registry/compile_script.py` holds the command line, one component's
  parameters, the MPK manifest, and the compiler log level. `tools/model_registry/fidelity.py`
  runs samples through the ONNX source and the quantized graph and writes `fidelity.json`.
  `tools/model_inputs/images.py` lists and reads a dataset's images. Quantization, the
  compile call, preprocessing, which samples calibrate the model and which measure
  fidelity, graph surgery, and the MPK audit stay in the model's scripts, because they
  show how the model reaches its MPK. A script whose step differs from a helper keeps its
  own code, because a per-model branch or flag in a helper recompiles every ONNX build
  when one model changes.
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
  content, so renaming or moving `fidelity.py`, `images.py`, or `frame.py` recompiles or
  remeasures every model that reads it.
- **`tools/model_inputs/__init__.py` holds only its docstring.** `calibration.py` imports
  the package where OpenCV may be absent, and no fingerprint or test reads that file, so
  nothing reruns or catches an import added there.
- **An LLM or VLM is one component.** Declare the complete model as one
  component with one 4K profile (`max_num_tokens: 4096` and
  `language_group_size`). Keep graph-changing options in component
  `parameters`. Leave generated layers out of `components`, and ship the
  deployment folder as files, never as a nested archive. A speculative pair is
  still one component: deploy and publish the target and its draft together.

### Benchmark

- **Board-only code stays in `performance.py` or `accuracy.py`.** A helper
  module under `scripts/` is a compile input. Put maintainer explanations in
  `model.yaml` comments or in the docstrings of `convert.py`, `performance.py`,
  and `accuracy.py`.
- **Benchmark scripts need only `tools/model_report` and `tools/model_inputs`.**
  `performance.py` and `accuracy.py` run with `tools/` on `PYTHONPATH` and import only those
  two packages from it, without `model_registry` imports, YAML configuration, registry
  credentials, or downloads. They take verified local paths: `--mpk`, or `--deployment` for
  a build packaged as a deployment folder, `--dataset`, `--output`, and `--resources` when
  the model declares supporting files. `accuracy.py` also takes `--limit`, the size of
  the seeded sample to score. A closed-loop accuracy also reads the address it serves the
  simulator host on from `POLICY_HOST` and `POLICY_PORT`, which the job that pairs the DevKit with
  the GPU machine sets, and stops with an error naming them when they are unset. `model_report` needs only the Python standard library,
  and `model_inputs` only what PyNeat's environment has, so a customer copies both to a
  DevKit beside the model folder.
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
  are inputs of every model. Preprocessing, the decode, and the scorer stay in the model's
  script, because they show how the number was measured. The loop that runs the model and hands
  its outputs to scorer threads stays there too, even where several models' loops match, so a
  reader follows the run and the scoring in one file. Of these choices, only the sample selection
  is shared. Each `accuracy.py` builds the population its protocol scores and draws from it with
  `sample` from `tools/model_inputs/subset.py`, because a subset decides the published score and
  every model must draw it the same declared way ([`coding-style.md`
  "accuracy.py"](coding-style.md#accuracypy)). Move a copy that models already hold only in a
  change that remeasures every model, because an edit to `accuracy.py` or `performance.py`
  reruns that model's stage.
- **A task whose models must compare measures through one shared module per stage.** Speech
  recognition is that task today. Every model with the task `automatic_speech_recognition`
  times its recordings with `measure_transcription` and writes its report with `report` from
  `tools/model_report/speech_performance.py`, runs its accuracy recordings with
  `transcribe_recordings` from `speech_accuracy.py`, and scores them with `error_rates` from
  `speech_error_rates.py`. `tests/test_speech_models.py` fails a speech model whose script
  does not call them. A model that measures FLEURS selects and reads its recordings with
  `tools/model_inputs/fleurs.py`, whose `sample` is the speech form of the shared seeded draw.
  The scorer is shared here, unlike the rule above, because two speech models compare only when
  both transcribe the same recordings and count the same errors. The model keeps what is its
  own: a `Transcriber` whose
  `transcribe(audio)` starts from fresh state and yields a `Step` after each step: the text so
  far, the seconds the step took, and the seconds of its features, encoder, and decoder
  stages, which a `StageClock` from `speech_transcript.py` times. A model that cannot time
  those stages apart, such as Whisper behind Neat's GenAI server, yields
  `clock.step_without_stages(text)`. A model behind that server sends its requests through
  `tools/model_inputs/genai_transcription.py`. A model whose first step sets nothing up passes
  `first_step_includes_setup=False`, so that step counts toward the latency. A speech
  performance report holds `rtfx`, the latency of one step, and the three stage latencies of
  a model that times them. It holds no `throughput_fps` and no
  `energy_per_inference_joules`, because a step of one model holds a different amount of audio
  from a step of another. `REQUIRED_SPEECH_PERFORMANCE_METRICS` in `report_publication.py`
  lists what such a report must hold, and a speech model's `tests.yaml` expects `rtfx`.
  `performance.py` and `accuracy.py` each hold that class and the code it calls, and the same
  test fails a model whose two copies differ, so the timed model is the scored one. The shared
  modules are in `SPEECH_PERFORMANCE_TOOLING` and `SPEECH_ACCURACY_TOOLING`, so an edit
  remeasures the speech models and no other model.

- **A closed-loop benchmark runs its own evaluation loop on a simulator host.** When a model's
  accuracy is a task success rate in a simulator, such as LIBERO for a robot policy, the
  benchmark's evaluation loop runs unchanged on a GPU machine from a host under
  `tools/simulator_hosts/`, which replaces only the policy with one that forwards each request,
  because a DevKit has no GPU to render the simulator and a loop rewritten for the DevKit would
  measure a different protocol. Both machines run the same commit. `accuracy.py` stays the
  model's: it lists the episodes from the pinned episode manifest, draws them with
  `subset.sample`, turns each request into the package's input, and scores the host's records
  through `model_inputs.closed_loop`, which serves the host on the DevKit and sends the finished
  report to it, so the GPU machine, which the host's job uploads from, holds the whole result. Load
  the policy before `answer_requests` opens the port, so a port that answers means a ready policy.
  Draw any randomness the policy takes, such as flow-matching
  noise, from the episode's seed and the request's index, so the result does not depend on how
  many simulator copies run. An episode without a result fails the run, so the score never
  covers fewer episodes than `model.yaml` declares. A benchmark under another evaluation loop,
  with other step caps or initial states, is another dataset variant, served by another host
  and listed in `SIMULATOR_HOST_TOOLING` by that variant, because its scores do not compare
  ([closed-loop accuracy](../docs/closed-loop-accuracy.md)).

### Tests

- **DevKit tests import lazily.** Tests under `tests/benchmark/` also run on the
  DevKit, in the registry tooling environment the job installs with
  `pip install '.[tests]'`. It has NumPy and pytest, and no `pyneat`, `cv2`,
  Pillow, `onnx`, `onnxruntime`, or `torch`. Import such
  a package inside the test with `pytest.importorskip("onnx")`. A module-level
  import stops collection on the DevKit, and the stage publishes no result
  ([the tests step](../docs/adding-a-model.md#10-write-the-models-tests)).
- **Expected values follow published results.** When a reviewed change moves a
  published value, set `expected` in `tests/tests.yaml` to the new published
  result. Leave `ACCURACY_ALLOWED_DROP` and `PERFORMANCE_ALLOWED_DROP` alone:
  every model shares them. When the new accuracy is more than
  `ACCURACY_ALLOWED_REFERENCE_DROP` below the reference score, comment the profile out
  instead ([the reference rule](../docs/adding-a-model.md#comment-out-a-variant-far-below-its-reference-score)),
  because `model-registry validate` fails that `expected` value.
- **Disabling `accuracy_gate` requires code owner approval.** Setting `accuracy_gate: false`
  on a `reference_metrics` entry turns off the 8% reference accuracy gate for that entry
  (default `true`). Use it only when the reference and deployment differ in protocol, such as
  beam search with fallback versus greedy decoding, never to waive quantization loss. The
  entry must carry a `note` stating the protocol difference, and a code owner in
  `.github/CODEOWNERS` must approve the pull request.
- **Comment out a profile that fails the reference test on `develop` before the merge into
  `main`.** The DevKit accuracy test fails a measured accuracy more than
  `ACCURACY_ALLOWED_REFERENCE_DROP` below the reference score, but the stage still publishes
  its report. `check-main-merge` (`find_main_merge_blockers` in `stage_plan.py`) checks
  that each profile has a completed result, not its test outcome, so it lets the merge carry
  the profile to customers.
- **A test helper that two models need goes in `conftest.py`.** No fingerprint reads `tests/`
  or `conftest.py`, so the move reruns no stage. The helper imports a package the DevKit lacks
  inside its body, as "DevKit tests import lazily" says. A fixture that states one model's interface
  stays in that model's tests.

### Publication and approval

- **Approval comes from the server.** Read `approved_deployments` and
  `branch_deployments` as Vulcan returns them. Never write or infer one.
- **Check `sima-cli` before you change what it reads.** `sima-cli models` reads each branch's
  catalog, reads the registry runs and their reports, and downloads the package as a ZIP, an
  MPK, or an LLiMa folder through its manifest. No test here runs it. Before you add, rename,
  remove, or reinterpret a field or file in one of these, read the code that uses it in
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
| Samples a model's numerical fidelity compares during each compile | `maximum` of `numerical_fidelity.selection.samples` in `schemas/model.schema.json` | 5 |
| The conversion fingerprint's version, raised as [Stages and fingerprints](#stages-and-fingerprints) says | `FINGERPRINT_VERSION` in `tools/model_registry/conversion.py` | 1 |
| Words in a model README after the hero | `MAX_README_WORDS` in `tools/model_registry/documentation.py` | 400 |
| Words in the README's Overview, in one or two paragraphs | the check in `load_model_documentation` in `documentation.py` | 50 to 120 |
| Size of a model README | `MAX_README_BYTES` in `documentation.py` | 128 KiB |
| Size of a model's `hero.png` | `MAX_HERO_BYTES` in `documentation.py` | 2 MiB |
| Pixel size of a model's `hero.png` | `HERO_WIDTH` and `HERO_HEIGHT` in `documentation.py` | 1200 by 480 |
| Clock cycles and seconds the MLA stage simulation runs before it stops | `CYCLE_LIMIT` and `TIMEOUT_S` in `tools/model_registry/mla_stage_simulation.py` | 2,000,000,000 cycles, 600 s |
| Roles and required names in one Vulcan candidate | the check in `tools/model_registry/candidates.py` | 32 roles, 4096 names |
| Lines in `AGENTS.md`, which every agent session loads | `AGENTS_LINE_BUDGET` in `tests/test_docs.py` | 150 |
| Compile invocations that build automatically, because GitHub Actions expands one matrix into at most this many jobs. `model-registry validate-models` fails above it | `MATRIX_JOB_LIMIT` in `tools/model_registry/cli.py` | 256 |

## Where a lesson goes

Every pull request feeds what its work taught back into the file that owns the topic:

- **Check.** Before a change rewrites a graph, sets a quantization or compile option, or
  changes how a build is measured, read what `skills/sima-compile-model/` or
  `skills/sima-benchmark-model/` says about it. Compare that with the change's compile
  output or measurement.
- **Lesson.** A finding the work established goes where its topic belongs:

  | The lesson is about | It goes in |
  |---|---|
  | A graph surgery pattern, an operator fact, or a quantization or compile option | `skills/sima-compile-model/references/` |
  | A way to measure performance or accuracy | `skills/sima-benchmark-model/` |
  | How model scripts, model tests, or shared Python are written | [coding-style.md](coding-style.md) |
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
