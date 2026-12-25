---
name: models-write-pr-description
description: Write or update the description of a sima-neat/models pull request with verified claims, reruns, flowgraphs, per-build evidence by venue, and the rule, skill, and knowledge update line. Use when opening a pull request, after a push that changes what the description says, and after CI publishes the results its table reports. Excludes reviewing pull requests (models-review-pr) and editing model scripts or tests (models-write-scripts, models-write-tests).
---

# Write a Models pull request description

A code owner reads the top screen in 30 seconds and knows whether high risk or architecture
review needs their attention, what critically changed, what a model ships and how it scored, and
whether verification ran with real proof. No CI check restricts pull request body wording, so
human contributors may write concisely.

## Before writing

Read the guides that govern each part of the description before drafting:

- [`rules.md` "Stages and fingerprints"](../../rules.md#stages-and-fingerprints),
  [`rules.md` "Before a push"](../../rules.md#before-a-push), and
  [what a change reruns](../../../docs/adding-a-model.md#9-know-what-a-change-reruns) to
  state reruns accurately.
- [`flowgraph.md`](../../references/flowgraph.md) before drawing the `## Flow` graph (required
  for both model pull requests and shared tooling, CI, or browser pull requests).
- [`ci-flow.md`](../../references/ci-flow.md) and
  [`publication.md`](../../references/publication.md) when reading CI job durations, runner
  summaries, or published results.
- [`verification.md`](../../references/verification.md) for the acceptance bar, infrastructure and
  `develop` to `main` checks, and the unified `## Verification` checklist.
- [`rules.md` "Where a lesson goes"](../../rules.md#where-a-lesson-goes) for the closing
  `Rule, skill, and knowledge updates:` line.
- [`writing-docs.md` "Language"](../../references/writing-docs.md#language) for plain English.

## Top banners

Open every pull request description with GitHub's native colored alert banners in this exact
position and color order:

1. **Red `> [!CAUTION]` (`**High risk**`):** include whenever the change touches infrastructure
   (`tools/`, `scripts/`, `.github/`, `schemas/`, `artifact-browser/`, `website/`, or `deps/`),
   reruns models the pull request is not about, breaks a published release, the deployed browser,
   or an installed `sima-cli`, changes permissions or runners, or introduces a `develop` to
   `main` blocker. Name each risk and the exact item that needs approval.
2. **Amber `> [!WARNING]` (`**Architecture review needed**`):** include whenever the change adds
   a new pattern, deviates from existing conventions, changes repository architecture, or leaves
   the agent uncertain about a design choice. State what is new or uncertain, the file and line
   range, and the decision to settle.
3. **Blue `> [!NOTE]` (`**No high risk.**`):** include only when neither red nor amber applies.
   Write: `**No high risk.** Infrastructure untouched. No develop to main blocker. Routine review.`

## Signal vs. noise

Keep on the first screen:

- architecture or design changes, infrastructure edits, unrelated reruns, and `develop` to `main`
  blockers
- for a model, its variants, license and whether it is downloadable, calibration method and
  dataset, surgery and optimization judgment, flowgraph with the timing boundary, and results
  table with the FP32 reference, CI compile time, CI benchmark time, and GPU FP32 run link
- short verification observations and required proof that did not run

Collapse secondary reference into `<details>`: the full change list, the `Tests` table, license
file pins, non-default compile options, and per-output numerical fidelity.

Cut completely:

- **Commit archaeology:** what each intermediate commit changed, tried, or fixed.
- **Reruns that do not happen:** why an untouched or unhashed file reruns nothing. State only what
  does rerun, or write `none`.
- **Past discussion:** review threads, investigations of other issues, and the order of earlier
  pull requests, when they do not change what this diff does.
- **Repository defaults:** checks a test always runs, routine commands, input hashes, and pinned
  tool versions.
- **Repeated facts:** a fact stated in the banner, `Summary`, model facts, or `Verification` does
  not come back in another section. Link to it or leave it out.

## Steps

1. Read the linked issue, every commit, and the full diff. List each changed model, each
   declared build profile, and each changed file outside `models/`.
2. Decide the [top banners](#top-banners).
3. Write `## Summary` as 2 to 4 bullets that state only critical changes: the architectural
   shift, the key fix or feature, and the headline outcome.
4. For a model change, write the four model facts below the summary. Keep all four when only one
   changed, and mark what changed.
5. Draw `## Flow` using [`flowgraph.md`](../../references/flowgraph.md) with `(new)`, `(changed)`,
   and `(removed)` markers. For a model change, put the timing note, the results table with one
   row of its own values per variant, and the **Optimization** line directly below it.
6. First pass, when the pull request opens: write each stage cell as `running`, `not run`, or
   `reused`, and leave out published values. Put any local measurements under the table labelled
   `Local:`.
7. Second pass, after CI publishes: fill each cell from the published results and name the
   commit they came from. Repeat after each push that changes a result.
8. Fill every item in `## Verification`. Check `[x]` only with one line that says what was
   inspected and seen. Leave other items unchecked `[ ]` with `N/A` or the venue that supplies
   the proof, and list unrun required proof under `## Not verified`.
9. Check every claim against a file or a run, then cut every line that
   [Signal vs. noise](#signal-vs-noise) excludes.
10. For a draft, return the text for review. When publication is authorized, use
    `gh pr edit <number> --body-file <file>` and read the published body back.

## Completion checks

The description is done when:

- The top banner follows [Top banners](#top-banners).
- `## Summary` holds 2 to 4 bullets of critical changes, and `## Flow` shows the changed path.
- A model pull request shows its model facts, timing note, results table, **Optimization**
  judgment, and GPU `Reference Accuracy` run link (when an ONNX baseline was measured) outside
  `<details>`.
- Every declared build profile has its own status across venues (published CI, fresh local
  DevKit, saved-report replay, and host tests), with spot checks distinguished from full
  per-build qualification.
- Any changed methodology, timing, measured deltas, effects on `expected` values and gates, and
  unresolved stage failures or skips are recorded separately and accurately.
- Pending profiles are listed, each disabled test is explained with its tracking issue, and any
  changed baseline or expected value gives old and new values, the reason, the source run link,
  and the replay result.
- Every item in `## Verification` has an observation or a reason, every skipped stage
  (`run_tests: false`) and missing proof appears under `## Not verified`, and the closing
  `Rule, skill, and knowledge updates:` line names each lesson or `none` with the reason.

## Model changes

````markdown
> [!CAUTION]
> **High risk** (omit when no high risk applies, and use `> [!NOTE]` when neither CAUTION nor WARNING applies)
> - **Infrastructure:** untouched | <paths under tools/, scripts/, .github/, schemas/, artifact-browser/, website/, deps/ and why>
> - **Reruns:** <which stages rerun for which models, and the input that causes each, or none>
> - **Develop to main:** no blocker | <concrete blocker and action needed before main>
> - **Approval needed:** <what breaks or needs code-owner approval>

> [!WARNING]
> **Architecture review needed** (omit when routine)
> - <What is new, non-standard, or uncertain, with file/line links and the decision to settle.>

## Summary
- <Critical change: the architectural shift, key fix, or feature, and why it is needed.>
- <Headline measured outcome or decision needed.>

**Model facts**
- **Source & paper:** [<repository>@<short revision>](<repository>/tree/<revision>) · [<title>](<`upstream.paper_url`>) | none
- **License:** <spdx>, redistribution <allowed, restricted, prohibited, or unknown>, <downloadable or not available for download>
- **Variants & calibration:** <profile>: <precision>, <calibration method, dataset, and image or sample count, or no calibration>. <Next profile.>
- **Surgery:** <key rewrites and why the compiler or the MLA needs them, or none>

## Flow

```mermaid
<flowgraph drawn with agents/references/flowgraph.md, with (new)/(changed)/(removed) markers>
```

- **Timing:** <which steps timing covers and which CPU steps it leaves out.>

| Build | Compile | Performance | Accuracy | FP32 reference | Compile time (CI) | Benchmark time (CI) | Runner |
|---|---|---|---|---|---|---|---|
| <profile> | passed | passed, 32.1 fps (+0.4%) | passed, coco_map 0.442 (-0.001) | 0.447, 0.451 published | 41 min | 12 min + 38 min | expensive, spot |

**Optimization:** <MLA placement from compile log, surgery and quantization confirmed against `sima-compile-model`, and whether speed and accuracy make sense or leave room for optimization.>
Results from commit <sha>. Reference from the [GPU Reference Accuracy run](<run URL>) when measured on GPU, or state the reference precision and source, or none.

## Verification
- [x] **Impact and infra** - <what reruns, or none, and how infrastructure and develop to main were checked>
- [x] **Host and CI tests** - <ruff, format, pytest, model-registry validate, and any skipped tests>
- [x] **UI and README** - <pages/widths/themes inspected and what was seen, minimal UI, human-readable README (leave unchecked `[ ]` with N/A when no visitor-facing file changed)>
- [x] **Code and references** - <coding-style.md, script/test reference guides, repo structure, graph topology>
- [x] **Compile and optimization** - <compiled, verify-artifact, compile tests, MLA placement checked>
- [x] **Benchmarks and FP32 baseline** - <DevKit performance and accuracy runs, and the comparison with the FP32 reference>
- [x] **Self-review and lessons** - <fresh models-review-pr cleared, lessons recorded>

## Not verified
<What did not run, by build and venue, and why. Write "None." when everything ran.>

<details>
<summary>Details: &lt;model_id&gt; provenance, recipe, and other changes</summary>

- **Paper search:** <only when no paper is linked: where you looked, and why nothing there counts>
- **License files:** <files pinned and their repository, plus `NOTICE` and `CREDITS.md` for SiMa.ai fine-tuned weights>
- **Components:** <each component in run order, where it runs, and the host step between them>
- **Conversion:** <the run or pull request that published it, or unchanged>
- **Other rewrites:** <each rewrite the model facts leave out, with its reason, or none>
- **Numerical fidelity:** <each build's worst output: its metric, value, and limit, or none declared>
- **Compile:** <non-default options with reasons, and any commented-out profile with its reason>
- **Accuracy:** <dataset and split scored>, judged against <baseline from the reviewed `reference-metrics.yaml` | published score (not ONNX) | no reference>.
- **Builds:** every push | when it changes | on demand
- **Other changes:** <changed files outside `models/` and why, or none>

</details>

Rule, skill, and knowledge updates: <file and lesson, or none with the reason>
Refs #<issue>
````

Add a `Links:` line above `Refs` only when the change has a conversion pull request or a Dataset
Registry change.

`Results from commit` names one commit per group of builds when the builds came from different
commits.

For a change to the inference pipeline or benchmark methodology, include the following
evidence:

- **Interface and package layout:** for an interface change, show the customer call from an
  extracted package (`model_package_dir`), explain any replaced or removed CLI flags or modes,
  and report which extracted packages and staged inputs you tested.
- **Changed methodology:** what synchronous `infer()` (or a task method such as `transcribe()`
  or `synthesize()`) returns, what `accuracy.py` scores before any display filter, any changed
  preprocessing, image reader, crop, Neat preset, ranking, or decoder settings, and any
  difference from the separate baseline run (`baseline_accuracy.py`) (including host-op
  substitutions).
- **Timing:** what input check or warm-up runs before timing, the input `Model.benchmark`
  measures, what one sample is, and the CPU work `workload` names after `Not timed:`, matching
  the note under the flowgraph. For components that feed each other, say how the end-to-end
  pass overlaps them. When a change replaces a serial measurement with Core's, or moves a step
  into or out of the graph, say so: the old and new rates measure different things.
- **Measured deltas and expected values:** per-build deltas against the base branch and, when
  processing or decoding changed, paired before/after DevKit deltas on the same MPKs and
  inputs (with image library versions when image loading changed), plus the effect on
  `tests/tests.yaml` `expected` values and gates (unchanged, updated from published results,
  deferred to a named follow-up issue, or profile commented out with the reference gap). Name
  every failing metric and give its measured and expected values, even when the headline
  metric passes.
- **Per-build venues, skips, and evidence gaps:** keep published CI rows, fresh local DevKit
  runs, saved-report replays, and host tests separate for every declared build. Distinguish
  representative spot checks from full per-build qualification, and preserve unresolved stage
  failures and skips as separate evidence (omit resolved scratch-commit debugging). Under
  `## Not verified`, list every build or stage still needing a DevKit or CI run, every stage
  with `run_tests: false`, and any missing proof. Under `## Verification`, keep host checks
  (explaining any skipped tests) and saved-report replays separate from fresh DevKit runs.
- **Accuracy scheduling:** for a change to how `accuracy.py` prepares or submits samples, say
  per model what runs ahead on CPU workers and at what depth, and whether predictions use a
  local `push`/`pull` loop or keep synchronous `infer()`, with the reason. Give each build one
  `Local:` line pairing the synchronous control with the change on the same package, board
  and sample, then list each build without the pair under `Not verified`:
  `Local: w8a8 on a Modalix DevKit (paired with the synchronous control, MLA 1 GHz, CPU 1.4 GHz, commit 0123abc, 5,000 images): ordered predictions and all metrics identical. Accuracy wall time 24.1 → 15.3 min, prediction 20.2 → 11.8 min, peak memory 1.1 → 1.3 GB`

A family that shares one recipe gets one set of model facts naming every model ID, and one graph whose
question names every model ID. A new model's component boxes carry `(new)`. Its table has one
row per `<model_id>/<profile>`, and a field that differs per size gives each size's value on
its line.

## Fields

| Field | Source |
|---|---|
| Source | `upstream.repository` and `upstream.revision` in `model.yaml`. When `upstream` is absent, the file-set source's `repository` as `https://huggingface.co/<repository>` and its `revision` ([product identity](../../../docs/metadata-schema.md#product-identity-and-provenance)) |
| Paper | `upstream.paper_url` in `model.yaml`, as a link labelled with the document's title or arXiv ID. When the field is absent, `none`, with where you looked and why nothing there counts in `Details` ([paper links](../../../docs/metadata-schema.md#paper-links)) |
| License | `license.spdx` and `license.redistribution` in `model.yaml`, and the `downloadable` value of that ID in `artifact-browser/licenses.json`. `License files` in `Details` says how it is handled: each `license` resource under `resources`, with the repository and commit that its `uri`, or its `repository` and `revision`, pin, and where its files install. Say so when the weights carry a second license, when the text is pinned from another repository, when the change adds the license to `licenses.json`, when no file ships because the license forbids redistribution, and, for weights SiMa.ai fine-tuned, which `NOTICE` and `CREDITS.md` ship or why no `CREDITS.md` is needed ([license](../../../docs/metadata-schema.md#license), [license files in the package](../../../docs/metadata-schema.md#license-files-in-the-package), [models SiMa.ai fine-tuned](../../../docs/metadata-schema.md#models-simaai-fine-tuned)) |
| FP32 reference | the `reference_metrics` values for the metric and dataset the Accuracy cell reports: the `published` score of the source model's authors and the `baseline` score on the package's own inputs, as a bare number for an FP32 baseline and labelled `published` for the authors' score. A baseline measured in another precision, as LLM and VLM baselines often are, carries its precision label, for example `0.712 BF16` ([reference metrics](../../../docs/metadata-schema.md#reference-metrics)). Give both when the model declares both. Write `none` when it declares neither, and say so under `Not verified`, because the accuracy then has nothing to be judged against |
| Variants & calibration | `build_profiles` in `model.yaml`, each with its precision, the calibration method `quantization_config` in `quantize.py` sets, and the profile's `calibration_dataset` with its sample count. `Details` names each commented-out profile with the reason in its comment |
| Accuracy | the model's first `accuracy` dataset and its split. The published score's page and conditions are the `source` and `conditions` of its `reference_metrics` entry ([reference metrics](../../../docs/metadata-schema.md#reference-metrics)). The reference is the baseline when `reference_metrics` declares one for that dataset (include the GPU **Reference Accuracy** CI run link when produced or updated). Otherwise an ONNX model has none and another format uses the published score ([comment out a variant far below its reference score](../../../docs/adding-a-model.md#comment-out-a-variant-far-below-its-reference-score)). Compare the dataset with the one the source's paper or model card reports its score on, and say so when they differ |
| Optimization | compile log MLA placement (confirming no unintended CPU fallback), surgery and quantization confirmation against [`sima-compile-model`](../../../skills/sima-compile-model/SKILL.md), and a short judgment of whether measured throughput, latency, and accuracy make sense or leave room for further optimization |
| Other changes | each changed file outside `models/`, from the diff |
| Conversion | the **Vulcan Model Convert** run or the pull request that published the files `conversion.outputs` lists ([publish a conversion](../../../docs/conversion-artifacts.md#publish-a-conversion)). `unchanged` when the conversion fingerprint is the target branch's |
| Numerical fidelity | the compile's comparison of the build's outputs with ONNX, from its `numerical-fidelity.json`, against the limits `numerical_fidelity` in `model.yaml` declares |
| Surgery, Other rewrites | the rewrites `prepare_model` in `surgery.py` runs, each with the purpose its docstring or comment states |
| Components | `components` and `pipeline` in `model.yaml`. Trace host steps in the scripts that run them, including `inference.py` when present, and note under the flowgraph which steps timing covers and which CPU steps it leaves out. |
| Compile | each component's `parameters` in the build profile, the options `quantization_config` in `quantize.py` builds from them, and the regions `apply_mixed_precision` marks for that profile |
| Builds | `build-on-demand: true` in `model.yaml` is `on demand`. Otherwise `every push` when `representative-models.yaml` lists the model, and `when it changes` when it does not ([which models a push plans](../../references/branch-catalogs.md#which-models-a-push-plans)) |
| Compile time (CI) | **Compile recipe duration** in the build's Details in the [model browser](../../../docs/model-browser.md)'s developer view. It shows the compile run's `compile_timing`, which `scripts/run_model_compilation.sh` records around the recipe alone ([duration reporting](../../../artifact-browser/README.md#duration-reporting)). Components compiled together share one value. |
| Runner | the build's Compile job in the Actions tab: its runner labels name the class, and its **Compile runner** summary names the requested, selected, and actual market. The package manifest's `provenance` keeps the same fields ([verify the result](../../../docs/runner-class-requests.md#verify-the-result-and-diagnose-failures)). Write `<class>, <actual market>`, and add the requested one in parentheses when it differs. |
| Performance | the published `throughput_fps` in the model browser's developer view with the branch selected, plus each component's `throughput_fps` measured alone for a model of several components, or one value per component for `scope: components`. For a speech recognition model, the published `rtfx` with the step latency: `passed, RTFx 8.2, 61.5 ms per step` |
| Accuracy | the published value of the first metric `datasets/<id>.yaml` requires for the model's task, on its first accuracy dataset, with the digits `tools/model_report/metrics.json` gives |
| Benchmark time (CI) | the durations of the `Measure performance on DevKit` and `Measure accuracy on DevKit` steps of the build's `Benchmark on DevKit` job, as `<performance> + <accuracy>`. No registry run records them. The job's own duration adds the DevKit setup: tooling, the build's download from the registry, the dataset unpacked for the job, Core, and MoLE for a model it measures ([benchmark workflow](../../references/ci-flow.md#benchmark-workflow)). |
| Reruns (`CAUTION` banner, or `Impact and infra` when routine) | [`rules.md` "Stages and fingerprints"](../../rules.md#stages-and-fingerprints) and [what a change reruns](../../../docs/adding-a-model.md#9-know-what-a-change-reruns), per model and build profile, with the input that causes each. Distinguish invalidated stage fingerprints (such as zero conversion or compile reruns for an inference-only change) from dispatched CI jobs. When a shared file reruns models the pull request is not about, open `Reruns` in the `CAUTION` banner with the file, the stages, and all models or how many ([`rules.md` "Before a push"](../../rules.md#before-a-push)). Name the [models the push plans](../../references/branch-catalogs.md#which-models-a-push-plans) and any builds that need a separate request. |
| `sima-cli` (`CAUTION` banner or `Details`) | for a change to a catalog field, a published run or report, or a package's files: the code in `sima_cli/models/` of [`sima-cli`](https://github.com/sima-neat/sima-cli) the author read, what the installed release and an older catalog do with the change, and the `sima-cli` pull request when one is needed ([`rules.md` "Publication and approval"](../../rules.md#publication-and-approval)) |
| Verification checklist | the seven unified checkboxes in `## Verification`, separating host checks ([Ruff lint and formatting](../../../docs/local-development.md#check-python-formatting), `python -m pytest` with any skipped tests explained, `model-registry validate`, and browser or docs checks), UI and README inspection, code and reference review, compile (`verify-artifact` and compile tests), saved-report replays, fresh DevKit performance and accuracy runs, and self-review |
| Links | the pull request that published the conversion when that was a separate one, and the Dataset Registry change when the change adds data |

The existing description is a claim to check, never a source. A value taken from it is checked
against a file or a run, or goes under `Not verified`. When the Actions runs of a build can no
longer be read, take the runner from the package manifest's `provenance`, and write `unknown`
for what no source gives. `Not verified` also names each model output that only
`numerical_fidelity` checks, because no DevKit score covers it
([`rules.md` "Benchmark"](../../rules.md#benchmark)).

## Cells

- A stage cell reads `passed`, `failed`, `skipped`, `running`, `not run`, `reused`, or
  `unknown`. `not run` states that the stage did not run. A stage whose state no source shows
  reads `unknown`, and `Not verified` says what could not be read. `skipped` means the stage
  ran and published its result, but `tests/tests.yaml` sets `run_tests: false` for it so no
  stage test checked the result (`TEST_OUTCOMES` in `tools/model_registry/model_tests.py`).
  Never write `passed` for a `skipped` stage, and list every `skipped` stage under
  `Not verified`. `reused` means the build came from the base branch and this change did not
  rerun it ([the prior catalog](../../references/branch-catalogs.md#the-prior-catalog)). A
  `failed` cell names the failing job or test: `failed, compile test`.
- The time cell of a stage that is `reused`, `running`, or `not run` repeats that word. A
  stage the build does not declare reads `none`.
- Identify the reference source and evaluation pipeline. Attribute a difference to
  quantization only when the comparison isolates it. Differences in decoding, preprocessing,
  or sample selection can also change the score.
- A measured value sits beside its change from the base branch's published value: in percent
  for throughput, in the metric's own unit for accuracy. Write `new` when the base branch has
  no value.
- Only published values enter the table. Each local DevKit measurement goes on its own line
  under the table, starting `Local:`, per build profile, with the DevKit type, the MLA and
  CPU clocks, the commit it ran, and whether it was a fresh benchmark, a spot check, or a
  saved-report replay, in the digits the table uses. Include paired before/after deltas when
  processing or decoding changed. A local value without its clocks and commit goes under
  `Not verified`.
- A model with `build-on-demand: true` keeps `not run` until someone requests its build and
  its benchmark ([on-demand builds](../../../docs/adding-a-model.md#on-demand-builds)).

## Shared tooling or docs

A pull request that changes shared tooling, CI, browser code, or docs also draws a `## Flow`
graph showing how the changed components connect:

````markdown
> [!CAUTION]
> **High risk** (omit when no high risk applies, and use `> [!NOTE]` when neither CAUTION nor WARNING applies)
> - **Infrastructure:** <paths under tools/, scripts/, .github/, schemas/, artifact-browser/, website/, deps/ and why, or untouched>
> - **Reruns:** <which stages rerun for which models, and the input that causes each, or none>
> - **Develop to main:** no blocker | <concrete blocker and action needed before main>
> - **Approval needed:** <what breaks or needs code-owner approval>

> [!WARNING]
> **Architecture review needed** (omit when routine)
> - <What is new, non-standard, or uncertain, with file/line links and the decision to settle.>

## Summary
- <Critical change: the architectural shift, key fix, or feature, and why it is needed.>
- <Headline outcome or decision needed.>

## Flow

```mermaid
<flowgraph drawn with agents/references/flowgraph.md, with (new)/(changed)/(removed) markers>
```

## Verification
- [x] **Impact and infra** - <what reruns, or none, and how infrastructure and develop to main were checked>
- [x] **Host and CI tests** - <ruff, format, pytest, sima-cli / portal smoke, and any skipped tests>
- [x] **UI and README** - <pages/widths/themes inspected and what was seen, minimal UI, human-readable docs (leave unchecked `[ ]` with N/A when no visitor-facing file changed)>
- [x] **Code and references** - <coding-style.md, verification.md, repo test guides, repo structure>
- [ ] **Compile and optimization** - N/A (no model recipe changed)
- [ ] **Benchmarks and FP32 baseline** - N/A (no model recipe changed)
- [x] **Self-review and lessons** - <fresh models-review-pr cleared, lessons recorded>

## Not verified
<What did not run, and why. Write "None." when everything ran.>

<details>
<summary>Details: what changed and tests</summary>

### What changed
- <One line per change: **Added**, **Changed**, or **Removed**, what the file, command, or workflow says or does now and what it said or did before, and why. Files that get the same change share one line.>

### Tests
| Test | Checks |
|---|---|
| `<file>` | <the behaviors it covers, in one short sentence> |

</details>

Rule, skill, and knowledge updates: <file and lesson, or none with the reason>
Refs #<issue>
````

## Example

A change that raises `calibration_samples` of the `w8a8` profile. Model facts and reference scores
match the repository, while the deltas, timings, and run links are illustrative.

````markdown
> [!NOTE]
> **No high risk.** Infrastructure untouched. No `develop` to `main` blocker. Routine review.

## Summary
- `w8a8` calibrates on 20 images instead of 10, because it lost more COCO mAP to quantization than `w8a16` did.
- COCO mAP rises by 0.002 to 0.369 with throughput unchanged.

**Model facts**
- **Source & paper:** [Ultralytics/YOLO26@070ac3c](https://huggingface.co/Ultralytics/YOLO26/tree/070ac3c51435984d992ba92eb3f234daf4e4500d) · [arXiv 2606.03748](https://arxiv.org/abs/2606.03748)
- **License:** AGPL-3.0-only, redistribution restricted, downloadable
- **Variants & calibration:** `w8a8`: INT8 weights and activations, histogram MSE on 20 `coco-2017-cal` images (changed). `w8a16`: INT8 weights, BF16 activations, no calibration. `w16a16`: BF16, no calibration.
- **Surgery:** cuts the graph at the raw one-to-one Detect heads, so box decode and TopK run after the MLA in `BoxDecode`.

## Flow

```mermaid
flowchart TD
  in["RGB image"] -->|"letterboxed 640x640x3 RGB, 0 to 1"| model
  subgraph MLA
    model["model (changed: 20 calibration images)"]
  end
  model -->|"bbox_0..2, class_logit_0..2"| dec["BoxDecode YoloV26"]
  dec -->|"boxes, classes, scores"| out["Boxes and class scores"]
```

- **Timing:** from the 720p frame through `BoxDecode YoloV26`. Accuracy maps frame corners to COCO boxes outside the timed path.

| Build | Compile | Performance | Accuracy | FP32 reference | Compile time (CI) | Benchmark time (CI) | Runner |
|---|---|---|---|---|---|---|---|
| w8a8 | passed | passed, 1236.5 fps (+0.2%) | passed, coco_map 0.369 (+0.002) | 0.391, 0.401 published | 19 min | 6 min + 24 min | default, spot |
| w8a16 | reused | reused, 233.4 fps | reused, coco_map 0.384 | 0.391, 0.401 published | reused | reused | default, spot |
| w16a16 | reused | reused, 232.8 fps | reused, coco_map 0.391 | 0.391, 0.401 published | reused | reused | default, spot |

**Optimization:** all model layers run on the MLA, and the surgery and calibration match `sima-compile-model`. `w8a8` stays within 5.6% of FP32, which is expected for INT8, and no cheap gain remains.
Local: w8a8 on a Modalix DevKit (fresh run, MLA 1 GHz, CPU 1.4 GHz, commit 0123abc): 1234.8 fps, coco_map 0.369
Results from commit 0123abc. Reference from the [GPU Reference Accuracy run](https://github.com/sima-neat/models/actions/runs/123456789).

## Verification
- [x] **Impact and infra** - yolo26n `w8a8` compile, performance, and accuracy rerun. The diff holds only files under `models/yolo26n/`.
- [x] **Host and CI tests** - Ruff lint and format, `python -m pytest`, and `model-registry validate models/yolo26n` passed.
- [x] **UI and README** - Inspected YOLO26n-det `w8a8` in the local preview at 390, 768, and 1440 px in both themes. COCO 2017 mAP, baseline difference, and the AGPL-3.0 download notice render cleanly.
- [x] **Code and references** - The recipe follows `compile.md` and `calibration.md`, and the graph topology is unchanged.
- [x] **Compile and optimization** - `w8a8` compiled, `verify-artifact` and its compile tests passed, and the compile log lists no CPU fallback.
- [x] **Benchmarks and FP32 baseline** - A fresh DevKit run of `w8a8` reproduced the CI scores, and accuracy passed the 8% check against FP32.
- [x] **Self-review and lessons** - Fresh `models-review-pr` cleared, no new skill lesson needed.

## Not verified
No second DevKit was tested.

<details>
<summary>Details: yolo26n recipe change</summary>

- **Accuracy:** COCO 2017 val, 5,000 images, judged against the reviewed baseline.
- **Builds:** every push

</details>

Rule, skill, and knowledge updates: none, because the change applies the existing calibration guidance.
Refs #<issue>
````

## Rules

- Name runners by class and DevKit type, never by host name.
- Each list item, field line, and table row stays on one source line.
- Leave out AI attribution, private links, and customer information, and name no specific
  machine, as
  [`rules.md` "Machine-specific values"](../../rules.md#machine-specific-values) says. The
  repository is public.

## Writing

- **A `What changed` line says what is different and why.** A reader who has not opened the
  diff knows from it what was added, changed, or removed, what was there before, and the
  reason. Naming the file and its topic is not enough:
  - Unclear: "`agents/rules.md`: the rule under Sources, because no test looks for a `NOTICE`."
  - Clear: "**Added** a rule to `agents/rules.md`: every package of a model SiMa.ai fine-tuned
    holds a `NOTICE` file. No test checks this, so an author has to read it there."

  Files that only link to or repeat a change share one line that says so.
- **Leave unchanged fields out of `Details`** when the change is to an existing model. A new model
  gets every line.
- **A Tests row names the behaviors its file covers in one short sentence.** The test names
  hold the inputs, edge cases, and messages. Give a threshold only when the reviewer must
  judge it.
- **Use the model README's name for each thing** and keep it the same in every section. Give a
  number with its unit, and a link with a short label where a bare URL or hash would run long.
