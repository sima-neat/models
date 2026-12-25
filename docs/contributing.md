# Submit for review

This guide covers the contribution boundary after a model works through the
required checks in [Qualify locally](local-development.md). It
owns Git hygiene, pull-request evidence, review, and what happens after merge;
it does not repeat the local qualification procedure.

## Entry requirement

Do not start submission until every supported component/profile pair in the change has
completed the local qualification loop: each build compiled, its MPKs
validated, and its declared performance and accuracy stages run on a DevKit.
Keep the resulting MPKs, fidelity and accuracy reports, performance reports,
and logs outside Git. You will summarize that evidence
in the pull request so reviewers can see exactly what was tested.

## Keep the change reviewable

Create a focused branch from the current integration branch and keep model
lifecycle inputs separate from unrelated changes:

```bash
git fetch origin
git switch -c feat/add-<model-id> origin/develop
```

A typical ONNX contribution has the files below. For an LLM, VLM or Whisper, use
`compile.sh` and follow the [deployment folder workflow](local-development.md#compile-an-llm-or-vlm-with-llima) instead.

```text
models/<model-id>/README.md
models/<model-id>/hero.png                          # required, the image the README opens with
models/<model-id>/model.yaml                        # identity, builds, fidelity, accuracy, performance
models/<model-id>/scripts/convert.py                # only with a declared conversion
models/<model-id>/scripts/requirements-convert.txt  # required with convert.py
models/<model-id>/scripts/surgery.py                # only when convert.py must rewrite the graph
models/<model-id>/scripts/compile.py                # compile one build profile
models/<model-id>/scripts/quantize.py               # the quantization settings compile.py uses
models/<model-id>/scripts/calibration.py            # only when the recipe prepares calibration or fidelity samples
models/<model-id>/scripts/inference.py              # the model class an application and both benchmarks use
models/<model-id>/scripts/performance.py            # only with a performance declaration
models/<model-id>/scripts/requirements-performance.txt # optional, with performance.py
models/<model-id>/scripts/accuracy.py               # only with an accuracy declaration
models/<model-id>/scripts/requirements-accuracy.txt # optional, with accuracy.py
models/<model-id>/scripts/baseline_accuracy.py      # with accuracy.py, scores the source model
models/<model-id>/tests/tests.yaml                  # required, one entry per stage the model has
models/<model-id>/tests/build/test_compile.py       # one test file per stage whose tests run
models/<model-id>/tests/build/test_conversion.py    # only with convert.py
models/<model-id>/tests/benchmark/test_performance.py # only with a performance declaration
models/<model-id>/tests/benchmark/test_accuracy.py  # only with an accuracy declaration
```

A taxonomy change may also be necessary, but it changes a repository-wide
published contract. Explain it separately and follow the publication rules in
[Model categorization taxonomy](model-taxonomy.md).

Put common lifecycle behavior in `tools/`; do not copy download, cache,
checksum, MPK validation, or publication code into a model directory. Changes
to shared tooling, schemas, dependency pins, and workflows affect more than one
model and should include corresponding unit or contract tests. A model change
updates that model's own tests under `models/<model-id>/tests/` ([write the
model's tests](adding-a-model.md#10-write-the-models-tests)).

## Request additional compile resources

For expensive runners or on-demand purchasing, follow the [runner request
guide](runner-class-requests.md) before enabling the model's request. In the
Models pull request, link the reviewed Vulcan policy pull request and give the
exact model IDs, the owner, the duration, memory, or interruption evidence, the
expected build frequency, and the cost tradeoff. Larger size and on-demand are
separate permissions. An existing expensive-size grant does not authorize
on-demand.

A passing Models pull request validates the request in `model.yaml`, not the
approval. Confirm that the grant is deployed, as the
[runner request guide](runner-class-requests.md#obtain-access-through-a-vulcan-policy-pr)
describes, before you expect CI to compile on the requested runner. A change to
the runner request alone reuses the existing build. Force a new build of that
one model only to collect new runner evidence.

## Never commit generated or sensitive artifacts

Do not add:

- ONNX files or other source model binaries;
- calibration, training, fidelity, or accuracy datasets;
- MPKs, compiler output, build directories, performance or accuracy output, or logs;
- virtual environments, caches, or Python bytecode;
- credentials, tokens, cookies, signed URLs, or private keys;
- hand-authored generated catalog, package, checksum, or publication metadata.

Store approved large assets through an immutable location supported by the
registry source policy and declare its URI, exact byte size, SHA-256, license,
and provenance.
The repository `.gitignore` is a guardrail, not permission to omit a review of
staged files.

## Review, commit, and push the inputs

Stage only the source-controlled model definition and recipe files you reviewed.
Do not use the generated MPK or local stage output as Git inputs.

```bash
git add models/<model-id>
git status --short
git diff --cached --check
git diff --cached --stat
git diff --cached
git commit -m "feat(models): add <model-id>"
git push --set-upstream origin HEAD
```

If the change includes a separately reviewed taxonomy or shared-tool update,
stage that explicit path too. Before committing, confirm that no downloaded
input, generated output, result, log, cache, or credential appears in the
staged diff. Pull requests reject any committed file that `.gitignore`
excludes, even when added with `git add -f`, and any file over 2 MiB; a test
fixture that must be committed anyway goes in `ALLOWED_FILES` in
`tests/test_target_branch_checks.py`. Write a commit message that describes
the model or lifecycle contract, not just the filenames.

If `model.yaml` sets `compilation.source: conversion` and your change alters a
conversion input, [publish the conversion](conversion-artifacts.md#publish-a-conversion)
from the pushed branch. CI builds the published ONNX files, not your local ones.
Until a matching conversion exists, planning stops with
`no matching validated conversion`, and CI compiles no model on that branch.
Rerun the failed workflow once the conversion is published. If you cannot
start workflows in this repository, ask a maintainer to run the conversion.

Open a pull request against `develop`. `Target Branch Checks` reruns
validation on the merge result. It does not compile or measure the model.
CI compiles, measures, and publishes after each push to this repository,
including the merge.
Model authors do not invoke those publication steps themselves.

## Pull request description

The pull request template puts risk, critical changes, model facts, results, and verification on
the first screen so a reviewer can judge the change quickly. No CI check restricts pull request
body wording, so keep human descriptions concise while covering every applicable item. Leave out
the history of intermediate commits, past review discussion, explanations of what does not rerun,
and facts another section already states.

- **High risk:** replace the opening placeholder with a red `> [!CAUTION]` banner whenever the
  change touches infrastructure (`tools/`, `scripts/`, `.github/`, `schemas/`,
  `artifact-browser/`, `website/`, or `deps/`), reruns unrelated models (following [what a change
  reruns](adding-a-model.md#9-know-what-a-change-reruns)), changes permissions or runners, breaks a
  published release, the deployed browser, or an installed `sima-cli`, or introduces a `develop` to
  `main` merge blocker. List the exact items that need review and approval.
- **Architecture review needed:** add an amber `> [!WARNING]` banner at the top whenever the
  design is new, differs from existing patterns, or has an open trade-off that needs code-owner
  attention, naming the files and the decision to settle. When neither high risk nor architecture
  review applies, replace the placeholder with a blue `> [!NOTE]` stating `No high risk` and
  `Infrastructure untouched`.
- **Summary:** two to four short bullets with only the critical changes: the architectural shift,
  the key fix or feature, and the headline outcome.
- **Model facts:** for a new or changed model, four visible lines under the summary. They give the
  source and paper, the license with its redistribution terms and whether the model is
  downloadable, each variant with its calibration method and dataset, and the key graph surgery.
- **Flow:** a Mermaid flowchart (or text diagram) showing the model pipeline (inputs, MLA
  components, CPU steps, decoder, and outputs) or how changed scripts, workflows, tests, and
  consumers connect, with `(new)` and `(changed)` markers.
- **Results:** for a model change, a timing note and a table directly below the flowgraph, with one
  row per variant. Its columns give the compile status, performance, accuracy, FP32 reference (or a
  precision-labelled baseline such as `0.712 BF16`, plus any published reference, or `none`), CI
  compile time, CI benchmark time, and runner. Below it, add a one-line optimization judgment, the
  commit the results came from, and a link to the GPU Reference Accuracy run when measured on GPU
  (otherwise state the reference precision and source, or `none`).
- **Verification:** unified checkboxes covering impact and infrastructure, host and CI tests, UI
  and README inspection (open affected pages in the
  [local preview](https://github.com/sima-neat/models/blob/develop/artifact-browser/README.md#run-the-browser-locally)
  at phone, tablet, and desktop width in both themes, confirm minimal UI and human-readable docs,
  and state what you saw rather than "UI checked"), code readability and reference adherence,
  compile and optimization, DevKit benchmarks and baseline comparison (including the GPU Reference
  Accuracy run when applicable), and self-review. Check `[x]` only with a short observation of
  what was verified, and leave pending or non-applicable items unchecked `[ ]` with the reason.
- **Not verified:** each stage or check that did not run, by build and venue, and why.
- **Details (collapsed):** place the full list of changes, the test inventory, license file pins,
  non-default compile parameters, and per-output numerical fidelity inside a collapsed `<details>`
  block.
- **Rule, skill, and knowledge updates:** each guide or skill the change corrects or extends,
  or `none` with the reason.

Link the model's tracking issue, upstream model card or conversion pull
request, and Dataset Registry change when new data was introduced. `model.yaml`
and `deps/manifest.json` already pin every input hash and tool version, so the
description does not repeat them. Keep the machine-readable local results
available for review. Screenshots alone are not reproducible evidence.

## Publication boundary

Model authors submit the reviewed contract; they do not publish registry state.
The `model-registry` publication commands require controlled credentials and
provenance and are reserved for CI.

## CI and trust boundaries

A pull request runs `Target Branch Checks` on the merge result:

- [Ruff lint for the repository and formatting for changed Python files](local-development.md#check-python-formatting)
- the repository tests and each model's tests that need no stage output, which
  also validate the complete catalog and taxonomy, resolve the compiler pin,
  and reject the committed files described above
- the pinned Neat Core commit
- the `model-registry` package build
- the model browser build and its checks
- for a pull request into `main`, a check that `develop` has built and measured
  everything `main` will show and that every active automatic ONNX model passes
  its regression tests. It reads the public registry without credentials and
  prints each missing build, missing result, disabled or pending test, or
  failing score. A maintainer re-runs it once those are resolved. It also fails
  while `develop` or `main` still promotes a build of a profile that
  `model.yaml` no longer declares as an on-demand build, and it names the branch
  to withdraw it on ([withdraw a promoted build](model-promotion.md#withdraw-a-promoted-build)).

A pull request also runs `PR Sanitization`. A pull request into `main` must come from
`develop` or a `release-*` branch. Any other pull request must target `develop`,
`release-*`, or `integration/*`, and its description must reference a GitHub issue, as in
`Refs #123`.

A pull request never compiles a model, measures it on a DevKit, or publishes a
result. Those steps run only after a push to this repository.

For a model change, a passing pull request confirms that:

- every model's `model.yaml`, its tests, and the taxonomy are valid
- the repository-wide Model Compiler pin resolves
- the `model-registry` package builds
- the model browser builds and loads

It is **not** evidence that the recipe compiled, the MPK passed validation,
fidelity or accuracy met a threshold, or the model ran on a DevKit. Those
claims must come from your stated local results, or from the CI run of a push
to your branch or of the merge.

## After merge: trusted staging automation

The merge to `develop` starts the **Vulcan Model Orchestrator** workflow on the
merged revision. You start nothing yourself, unless a conversion is missing
([publish a conversion](conversion-artifacts.md#publish-a-conversion)). The workflow:

1. validates every model
2. selects the models your change touched and the representative models
   ([which models a push builds](#which-models-a-push-builds))
3. compiles each of their builds whose compile fingerprint has no published
   result, and runs the model's compile tests on the output
4. runs the performance and accuracy stages of each new build on a DevKit, and
   the model's benchmark tests on each report
5. publishes the builds and reports, which the model browser then shows

CI reuses a build whose fingerprints did not change, as [what a change
reruns](adding-a-model.md#9-know-what-a-change-reruns) explains. CI validates a
model with `build-on-demand: true` but compiles it only on request. See
[on-demand builds](adding-a-model.md#on-demand-builds).

The workflow runs on every push to this repository, not only on a merge. When
you push your branch here, CI compiles and benchmarks its changed builds too.
On a feature branch it first runs the [Ruff
checks](local-development.md#check-python-formatting). If one fails, the run
stops before it plans any build. The pull request checks run Ruff separately.

A merge never stops a run that is already working. When another merge to
`develop` is still running, yours waits for it and then starts. When several
merges arrive while one runs, only the newest waits. It holds the changes of
the ones it replaced. On your own branch, a newer push stops the running run
and starts again, keeping the builds and results the stopped run published.

Follow the run in the repository's Actions tab. Each build has its own compile
job and benchmark jobs, grouped under the build's name inside its batch,
`Compile <k>/<n> (<first model> … <last model>)`, or
`Benchmark <k>/<n> (<first model> … <last model>)` for a build the run reuses.
Open the batch whose model range holds your model. A successful compile does
not by itself mean the benchmark succeeded, so check each build's benchmark
jobs, then the model's page in the model browser.

When a stage fails:

- A failed compile, or a failed compile test, leaves the build unpublished.
  Read the job log, reproduce the failure with [Qualify
  locally](local-development.md), and open a pull request with the fix.
- A failed benchmark test still publishes its report, with test status
  `failed`, and then fails the run. Fix the script, or update `expected` in
  `tests/tests.yaml` when a reviewed change moved the value ([set up
  `tests/tests.yaml`](adding-a-model.md#set-up-teststestsyaml)). If a dataset's
  primary accuracy metric fails the [reference check](adding-a-model.md#comment-out-a-variant-far-below-its-reference-score),
  fix the profile or exclude it from release.
- When the failure is not in your model's files, tell a maintainer.

Each fix is a focused change to `model.yaml`, the recipe, or a script, with
the local results that show it works.

### Which models a push builds

A push does not build every model.
[`representative-models.yaml`](../representative-models.yaml) lists the
representative models, one small model for each path through the shared code.
CI builds and benchmarks them on every push, so that each push tests a change
to shared code.

| Push to | CI builds and benchmarks |
| --- | --- |
| your branch | the representative models, and each model the branch changed since it left its base branch |
| `develop`, a `release-*` branch, or an `integration/*` branch | the representative models, each model changed since the revision CI last published for that branch, and each model that has no build on that branch. When the file sets `scope: all`, every model. |
| `main` | every model, whatever the file says |

- A push changes a model when it changes a file in `models/<model-id>/` other
  than `README.md`, `hero.png`, and the files under `tests/`.
- Among the selected models, CI compiles or measures only a build whose
  fingerprint has no published result.
- CI never selects a model with `build-on-demand: true` on a push.
- A workflow run that a maintainer starts with `models` set builds those
  models, whatever the file lists.

Every other model waits, and what its page shows depends on the change:

- After a change to a compile input, such as `scripts/run_model_compilation.sh`,
  the model keeps its previous build with that build's results.
- After a change to benchmark code only, such as `scripts/run_model_accuracy.sh`,
  the model keeps its build, and its results are missing until CI measures it
  again.

When you change your model, CI therefore builds it on your branch and again
after the merge, even when the file does not list it. When you change a shared
file, CI builds only the representative models. It builds and measures the
other models again once the file sets `scope: all`, which a maintainer sets on
`develop` before a release into `main` and sets back to `scope: representative`
afterwards. A pull request that must measure every model again sets
`scope: all` itself.

`model-registry validate-models` checks the file. It accepts only the keys
`scope` and `models`, and it rejects a repeated model ID, an unknown one, and a
model with `build-on-demand: true`. It also fails when more compile
invocations build without a request than one CI run can carry. Tell a
maintainer when your change reaches that limit.

## Review and merge expectations

A model is ready to merge when the local qualification evidence is complete,
the pull request checks pass, and reviewers accept the contract, licensing,
ownership, test plan, and remaining gaps. A merge into `develop` is not a
release. CI first builds and measures the merged revision and publishes it in
the `develop` catalog. Customers see the `main` catalog, which takes those
builds and results when a maintainer merges `develop` into `main`.
[Promotion](model-promotion.md) of a build-on-demand model is a separate
reviewed step for each catalog.

Reviewers also check that:

- a change to a model's scripts, inputs, or outputs updates that model's
  tests, `tests/tests.yaml`, README, and hero in the same pull request
- the description links each changed expectation to its published DevKit
  report and explains each skipped test with a tracking issue
- the description states which stages the change reruns, following [what a
  change reruns](adding-a-model.md#9-know-what-a-change-reruns)
- model-specific code is under `models/<model-id>/scripts/`, and shared code
  is under `tools/`

If CI exposes a model-specific failure after the merge, update the recipe or
`model.yaml` with reproducible evidence and tests. To withhold a build profile
that does not work, comment it out in `model.yaml`, so that CI neither
compiles nor benchmarks it. Do that only after the profile is proven unusable,
not as a shortcut around an unresolved failure. A profile whose primary accuracy metric is
more than 8% worse than its reference score counts as unusable, as [comment out a
variant far below its reference
score](adding-a-model.md#comment-out-a-variant-far-below-its-reference-score)
describes.
