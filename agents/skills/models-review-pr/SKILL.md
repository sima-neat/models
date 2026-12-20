---
name: models-review-pr
description: Review a sima-neat/models pull request, branch, or working diff for merge readiness. Use for the automatic review, for an author's self-review before requesting review, for a review of one changed model or of a shared tooling, CI, or browser change, and for judging whether a change should update agents/, skills/, or docs/.
---

# Review a Models pull request

Review each changed model whole: its source pins, conversion, surgery, compile recipe,
benchmark scripts, tests, and README. A changed line can break a stage it does not touch, and a
stage the change does not rerun keeps its old result. [`rules.md`](../../rules.md), with its
[rules no check catches](../../rules.md#rules-no-check-catches),
[`coding-style.md`](../../coding-style.md), [`change-map.md`](../../change-map.md), and
[`docs/`](../../../docs) own the rules. This skill says what to check and in which order, and
each finding cites the owning file and section.

Review the full diff from the merge base of the change and the pull request's target branch,
and state the base and the revision reviewed. On a follow-up review, check each earlier
finding against the current diff. Take the rules from the merge base, this skill included:
when the change edits `AGENTS.md`, `naming-conventions.yaml`, or a file under `agents/`,
`docs/`, or `skills/`, read that file with
`git show <merge-base>:<path>` and judge the rest of the change by it, so a change cannot
permit its own exception. Judge each rule edit itself in step 7, on its evidence.

## Steps

1. Read the linked issue and the description. List every claim: each changed model and build
   profile, each rewrite and quantization choice, the reruns, each measured value, and each
   local run. Check the description against
   [`models-write-pr-description`](../models-write-pr-description/SKILL.md), and report each block, graph,
   table row, or closing line it lacks.
2. Read [`AGENTS.md`](../../../AGENTS.md), `rules.md`, `coding-style.md`, and the `change-map.md`
   rows of every changed file. Then read the owners of each changed file in
   [Owners](#owners). The step is done when each changed file maps to its rows and owners, you
   have listed the files each row requires, and each requirement the owners state for what the
   change adds or edits is met or reported.
3. For each changed model, trace source pin, conversion, surgery, compile recipe, benchmark
   scripts, tests, and README, in that order. Judge the graph and recipe choices with
   [`sima-compile-model`](../../../skills/sima-compile-model/SKILL.md), and the measurement
   with [`sima-benchmark-model`](../../../skills/sima-benchmark-model/SKILL.md). Read each
   build's compile log and performance report from the run that produced its result: they show
   whether every operator runs on the MLA and whether the MLA or the CPU bounds throughput.
   When the change holds several recipe families, give each family its own subagent with the
   merge base and the head, and take back its findings in the form [Findings](#findings) sets.
   The step is done when every claim maps to code you read, or is reported missing.
4. For each changed file outside `models/`, read the reference that [`AGENTS.md`
   "References"](../../../AGENTS.md#references) names for it. Trace each changed function,
   command, script, and workflow step to every caller. The step is done when each caller is
   named with the test that covers the changed behavior, or the test is reported missing.
5. Work out which stages the change reruns with [`rules.md` "Stages and
   fingerprints"](../../rules.md#stages-and-fingerprints) and [what a change
   reruns](../../../docs/adding-a-model.md#9-know-what-a-change-reruns), and compare the result
   with the description's `Reruns` line. Report a stage that reruns without a stated reason, and
   a change meant to move a result that reruns nothing. A push reruns a stage only for the
   models it plans ([which models a push
   plans](../../references/branch-catalogs.md#which-models-a-push-plans)).
6. Check every item under Shape and under Evidence, and report each one that fails.
7. Compare the change with [`rules.md` "Where a lesson goes"](../../rules.md#where-a-lesson-goes).
   Name each lesson the work established that no file holds, and each statement in `agents/`,
   `skills/`, or `docs/` the change proves wrong, with the file and the text to add or correct.
   A comment that names a Model Compiler limit is such a lesson when
   `skills/sima-compile-model/references/` does not hold it. So is a measurement that shows
   how a package version, option, or setting moves a result. For each rule the change edits,
   name the evidence for the new text, or report it as unsupported.
8. Report the two verdicts, then the findings:
   - **Shape:** whether the change follows `rules.md`, `coding-style.md`, and `change-map.md`.
   - **Rule, skill, and knowledge updates:** the file and the text to add or correct, or
     `none` with the reason.

## Owners

Each changed file has pages that own its contract. Read them at the merge base, as the
introduction says, and check the change against each requirement they state.

| Changed file | Owners |
|---|---|
| `model.yaml` | [metadata schema](../../../docs/metadata-schema.md), [adding a model](../../../docs/adding-a-model.md) steps 2 to 8, [`naming-conventions.yaml`](../../../naming-conventions.yaml), `rules.md` "Sources" and "Compile" |
| `README.md`, `hero.png` | [model README](../../../docs/model-readme.md), [writing model READMEs](../../references/writing-model-readmes.md) |
| `scripts/convert.py`, `surgery.py`, and their requirements | [conversion artifacts](../../../docs/conversion-artifacts.md), `rules.md` "Conversion", `coding-style.md` "convert.py" and "surgery.py", [`sima-compile-model`](../../../skills/sima-compile-model/SKILL.md) |
| `scripts/calibration.py`, `compile.py`, `precision.py` | their sections of `coding-style.md`, `rules.md` "Compile", [define build profiles](../../../docs/adding-a-model.md#6-define-build-profiles), [`sima-compile-model`](../../../skills/sima-compile-model/SKILL.md) |
| `scripts/compile.sh` | [LLiMa models](../../../docs/adding-a-model.md#llima-language-and-vision-language-models), `rules.md` "Compile" |
| `scripts/performance.py`, `requirements-performance.txt` | [DevKit performance](../../../docs/benchmarking.md), `coding-style.md` "performance.py", `rules.md` "Benchmark", [`sima-benchmark-model`](../../../skills/sima-benchmark-model/SKILL.md) |
| `scripts/accuracy.py`, `fp32_baseline_accuracy.py`, `requirements-accuracy.txt` | [accuracy and fidelity](../../../docs/local-accuracy-development.md), `coding-style.md` "calibration.py" and "accuracy.py", `rules.md` "Benchmark", `sima-benchmark-model` |
| `tests/` | [the tests step](../../../docs/adding-a-model.md#10-write-the-models-tests), `coding-style.md` "Tests", `rules.md` "Tests" |
| the description | [`models-write-pr-description`](../models-write-pr-description/SKILL.md) |

## Shape

- **Scope.** The change does what its issue and description claim and adds only stated scope.
  A new model has one owner, an unambiguous source, and a license
  ([step 1](../../../docs/adding-a-model.md#1-decide-what-the-product-contains)).
- **Provenance.** Every source, resource, and dataset is pinned as `rules.md` and [pin every
  input](../../../docs/adding-a-model.md#3-pin-every-input) say. `license.spdx` is listed in
  `artifact-browser/licenses.json`, and a downloadable ONNX model carries its [license
  files](../../../docs/metadata-schema.md#license-files-in-the-package). A `published` entry in
  `reference_metrics` holds only numbers its pinned page prints for these weights, and an
  `fp32_baseline` entry holds what `scripts/fp32_baseline_accuracy.py` measured ([reference
  metrics](../../../docs/metadata-schema.md#reference-metrics)).
- **Paper.** For a new model or a change to `upstream`, open `upstream.paper_url` and
  confirm that it resolves and that the publication describes this model or its family, as
  the original authors' repository or model card shows. When the field is absent, search those
  pages for an official paper. Report a missing or incorrect paper link as a finding
  ([product identity](../../../docs/metadata-schema.md#product-identity-and-provenance)).
- **License.** For a new model or a change to the source, weights, license, or packaged
  resources, open the license file at the pinned upstream revision and the model card.
  Check the terms for each resource the package ships. `license.spdx` names the weights'
  license, and each further license the weights carry has its own resource.
  `license.redistribution` and the license's `downloadable` value in
  `artifact-browser/licenses.json` match the terms it sets for distributing the weights
  ([license](../../../docs/metadata-schema.md#license)). When SiMa.ai fine-tuned the weights
  of a downloadable ONNX model, open the pinned `NOTICE` and the training data the model
  card names, and check both against
  [models SiMa.ai fine-tuned](../../../docs/metadata-schema.md#models-simaai-fine-tuned). A
  package without its `NOTICE`, or without `CREDITS.md` when the data asks for attribution, is
  a blocker.
- **Accuracy.** When upstream documents an evaluation for this exact checkpoint, compare
  its dataset, split, sample selection, preprocessing, decoding, and scoring with
  `accuracy.py`. Report any difference the description omits. For an FP32 baseline, check
  that it scores the same inputs with the same protocol as the build, or that an entry with
  `accuracy_gate: false` states the protocol difference in `note` and has code owner
  approval ([`rules.md` "Tests"](../../rules.md#tests)).
- **Published scores.** Check each published score the browser pairs with a measured
  score by dataset ID and metric. Report incompatible tests as a major finding even
  when the description explains the difference. Recommend commenting out only the
  incompatible score and keeping or adding a comparable
  [FP32 baseline](../../../docs/metadata-schema.md#reference-metrics).
- **Gains over FP32.** If a build beats its FP32 baseline in the direction specified by
  `tools/model_report/metrics.json`, verify the checkpoint, inputs,
  evaluation protocol and reproducibility. Report a material gain that the evidence
  cannot explain as a major finding, even when the accuracy check passes.
- **Conversion and surgery.** `convert.py` exports and `surgery.py` rewrites as `rules.md`
  splits them, `convert.py` calls `surgery.py` and publishes the graphs after surgery, and
  `compile.py` compiles each conversion output as it is. Each rewrite has a purpose in the
  description and a test.
- **Recipe.** Compiler parameters live in the build profile, and profile IDs follow
  [`naming-conventions.yaml`](../../../naming-conventions.yaml). Each choice away from the
  compiler default carries its reason, and no `**kwargs` compiler argument is passed at its
  default ([`coding-style.md` "compile.py"](../../coding-style.md#compilepy)). `compile.py`
  takes the shared helpers from `model_registry.compile_script` and `model_registry.fidelity`, passes
  `compiler_log_level()` to every `quantize` and `compile` call, keeps its recipe,
  and calibrates each component on at most 20 samples ([`rules.md`
  "Compile"](../../rules.md#compile)). Report a choice taken from another model with no
  measurement of this one, and a precision that another model with the same backbone
  architecture and size ships and this model leaves out without a commented-out profile that
  gives the measurement (same section). A
  `runner_class` or `runner_market` request links its
  approval ([request additional compile
  resources](../../../docs/contributing.md#request-additional-compile-resources)).
- **Benchmark scripts.** They import only `model_report` and `model_inputs` as `rules.md` says, follow the [canonical
  script](../../../docs/benchmarking.md#the-performance-script), and name what ran in
  `workload`. For the stages the build declares, state any differences between what
  `performance.py` times, what `accuracy.py` scores, and what the README tells customers to run.
  Each accuracy report holds the metrics its `datasets/<id>.yaml` requires. Their
  Neat options ask for each preprocessing step as `coding-style.md` "performance.py" says. Report
  `preprocess.enable`, a `color_convert.enable` or `normalize.enable` set On, `scaling_type`, or
  a resize size. Report as a blocker a resize mode or pad without `resize.enable =
  AutoFlag.On`, because the mode alone does not turn the resize on, and an image-route
  `ModelOptions` that sets neither a preset nor `normalize.has_explicit_stats` nor
  `normalize.enable = AutoFlag.Off`, because Neat then does not normalize. Either way the result
  measures input the model may not expect.
  `accuracy.py` scores every sample its evaluation protocol scores, or the `--limit` sample CI
  passes from `accuracy.samples`. In an `accuracy.py` or `fp32_baseline_accuracy.py` the change
  adds or edits, report a selection not drawn through `subset.sample`, or `fleurs.sample` for a
  speech model, and a constant or branch that narrows the population, such as a fixed number of
  classes ([`coding-style.md` "accuracy.py"](../../coding-style.md#accuracypy)), also when it
  was copied from another model. Report a script that, without `--limit`, scores fewer samples
  than it writes as `available_samples`, because `check-accuracy-samples` fails that accuracy
  run while `model.yaml` sets no `accuracy.samples`.
- **Code.** Each changed script follows `coding-style.md`. Model-specific code sits under
  `models/<model_id>/scripts/` and shared code under `tools/` ([review and merge
  expectations](../../../docs/contributing.md#review-and-merge-expectations)). Report each
  comment that restates the code, runs past two lines, tells how the code got this way, or names
  compiler or runtime source that is not public, each docstring that repeats its function's
  name, and each chosen value that lacks its reason
  ([`coding-style.md` "A comment leads with its
  point"](../../coding-style.md#a-comment-leads-with-its-point)).
- **Shared code.** A change outside `models/` follows its reference, and Python under `tools/`
  follows [`coding-style.md` "How the code reads"](../../coding-style.md#how-the-code-reads). A
  browser change passed the [checks before a
  push](../../../artifact-browser/README.md#checks-before-a-push).
- **`sima-cli`.** For a change to a catalog field, a published run or report, or the package
  layout, read the code that uses it in [`sima-cli`](https://github.com/sima-neat/sima-cli)
  yourself and confirm that the installed release and older catalogs still work
  ([`rules.md` "Publication and approval"](../../rules.md#publication-and-approval)). Report a
  description that does not name the code its author read.
- **Simplest form.** For each guard, fallback, option, and helper, name the build profile,
  command, or workflow input that reaches it, and report the ones nothing reaches. Keep the
  checks `coding-style.md` prescribes, such as `_require` in `surgery.py`, and guards for
  failures a run can hit. For each simplification you propose, show the code to change, the
  behavior it keeps, and the stages it reruns ([`rules.md` "Stages and
  fingerprints"](../../rules.md#stages-and-fingerprints)).
- **Repeated code.** Report code that a second model's tests or a second shared module repeats,
  and name the place [`rules.md`](../../rules.md#rules-no-check-catches) gives it. A recipe step
  that models repeat is expected.
- **Machine-specific values.** Report a hardcoded address, hostname, lab name, or user path in
  any changed file or in the description ([`rules.md` "Machine-specific
  values"](../../rules.md#machine-specific-values)).
- **Tests.** They follow `coding-style.md` "Tests" and the DevKit import rule in `rules.md`.
  `tests/tests.yaml` has one entry per stage, and its `expected` values follow published
  results under the shared limits in [`rules.md` "Limits"](../../rules.md#limits).
- **README and graph.** The README follows [model README](../../../docs/model-readme.md). Its
  Inputs, Between the components, and Outputs match the surgery constants and `decode` in
  `accuracy.py`. The description's graph follows [`flowgraph.md`](../../references/flowgraph.md)
  and matches the components and `pipeline` in `model.yaml`.
- **Structure.** Every change-map row the change touches is complete in the same commit,
  including the fingerprint lists, rerun tables, and tests a shared tooling change needs.
- **Variants.** A profile is commented out, as `rules.md` says, only after it is proven
  unusable ([review and merge
  expectations](../../../docs/contributing.md#review-and-merge-expectations)), because its
  accuracy is more than 8% below its reference score, or because another declared profile
  makes it redundant. Its comment then gives the metric, both values, and the gap; for a
  redundant profile, both profiles' measured accuracy and throughput and why the difference
  does not justify a separate variant. While `accuracy` in `tests/tests.yaml` sets `run_tests: false`, no
  check applies the 8% rule, so compare each profile's measured accuracy with its reference
  score yourself.

## Evidence

- **Claims.** Each changed build produces what the description claims.
- **Local compile.** Each changed build compiled with its runner script in the pinned Model
  Compiler, `verify-artifact` passed, and the compile tests passed on the output. Pull request
  checks compile nothing ([CI and trust
  boundaries](../../../docs/contributing.md#ci-and-trust-boundaries)).
- **Compiler warnings.** Check warnings that could affect the result against the build's
  available accuracy and numerical fidelity measurements. Report what the measurements
  show and what remains unverified.
- **Local DevKit.** Each declared stage ran on a DevKit with the pinned platform and Core and
  the clocks that [set up a DevKit](../../../docs/benchmarking.md#set-up-a-devkit) requires. Its
  numbers are labelled local and kept apart from published values.
- **CI.** Read the **Vulcan Model Orchestrator** run of the branch's head commit, each build's
  Compile, Publish, and benchmark jobs ([CI flow](../../references/ci-flow.md)). A successful
  compile says nothing about its benchmarks. For each declared `expected` value, verify that
  the stage test ran against it. Report a skipped test or a result checked only against an
  older value as `not verified`.
- **Planned models.** The branch's run builds each model the change touched, whether or not
  `representative-models.yaml` lists it. For a change to a shared file it builds only the
  listed models, so report every other model that file reruns as `not verified`: it keeps its
  previous build until a commit sets `scope: all`, which a release needs. A pull request that
  sets `scope: all` makes its target branch build every model after the merge.
- **Outputs.** For a model that declares `accuracy` or `numerical_fidelity`, each output its
  README's Outputs table lists is scored on the DevKit by `accuracy.py` or compared by
  `numerical_fidelity` ([`rules.md` "Benchmark"](../../rules.md#benchmark)). Report an output
  that only fidelity checks as `not verified` for the compiled MPK, and an output neither
  checks as a finding.
- **Earlier commits.** Evidence recorded at an earlier commit holds while no later commit
  changes an input of that stage's fingerprint. Report it as `not verified` when one does.
- **Published values.** Each value in the table matches the model browser's developer view for
  the branch at the commit the description names. Its change is against the base branch's
  published value.
- **On demand.** Only a LLiMa model sets `build-on-demand: true`. Report the flag on any other
  model ([`rules.md` "Compile"](../../rules.md#compile)). A model that sets it has a requested
  build and benchmark for each result it claims ([on-demand
  builds](../../../docs/adding-a-model.md#on-demand-builds)).
- **Conversion.** When a conversion input changed, **Vulcan Model Convert** ran again in each
  environment that builds the model ([when to run Convert
  again](../../../docs/conversion-artifacts.md#when-to-run-convert-again)).
- **FP32 baseline.** A `reference_metrics` entry with `origin: fp32_baseline` comes with its
  command and output ([FP32 baseline](../../../docs/local-accuracy-development.md#fp32-baseline)).
- **Runner.** An elevated class or the on-demand market links the first run's **Compile
  runner** summary ([verify the
  result](../../../docs/runner-class-requests.md#verify-the-result-and-diagnose-failures)).

## Findings

- Anchor each finding to the smallest changed line range. State the condition, the breakage,
  its impact, and what should change, in plain English.
- Report one finding per root cause. Separate blockers, such as a wrong pin, a missing
  companion file, a broken stage, or a result the evidence does not support, from optional
  naming, style, and performance follow-ups. A blocker can stand while CI passes.
- Report style only where `coding-style.md` states the rule, and a test request only with the
  behavior that could regress.
- Report anything not run or observed as `not verified`.
