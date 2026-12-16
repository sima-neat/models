---
name: models-write-pr-description
description: Write or update the description of a sima-neat/models pull request. Use when opening a pull request, after a push that changes what the description says, and after CI publishes the results its table reports.
---

# Write a Models pull request description

A person reads it top to bottom in a minute and knows what changed, what it measured, what
reran, and what nobody checked. Write it as [Writing](#writing) says, so that reader finds each
point without reading the rest.

## Steps

1. Read the linked issue, every commit, and the full diff. List each changed model and each
   changed file outside `models/`. A family that shares one recipe is one block.
2. Write the Summary, then each model's block from the sources under [Fields](#fields), and
   draw its graph with [`flowgraph.md`](../../references/flowgraph.md), with change markers.
3. First pass, when the pull request opens: write each stage cell as `running`, `not run`, or
   `reused`, and leave out measured values.
4. Second pass, after CI publishes: fill each cell from the published results and name the
   commit they came from. Repeat after each push that changes a result.
5. Check every claim against a file or a run. Remove what you cannot check, or move it under
   `Not verified`.
6. Read the draft as the reviewer: cut each line that tells them nothing they would act on.
7. Publish with `gh pr edit <number> --body-file <file>`, then read the published body back.

The description is done when each changed model has its block, each published stage has its
cell, and each stage nobody ran is under `Not verified`.

## Model changes

````markdown
## Summary
<Two or three plain sentences, without labels. Open with why the change is needed, then say
how it meets that need. Say what changed only where the reason does not already show it.>

## Risk
- **Reruns:** <which stages rerun for which models, and the input that causes each, or none>
- <Each other thing that can break, and for whom. Leave the line out when nothing can.>

## <model_id>
- **Source:** [<repository>@<short revision>](<repository>/tree/<revision>)
- **License:** <spdx>, redistribution <allowed, restricted, prohibited, or unknown>, <downloadable or not available for download>. <Which license file ships in the package and where it is pinned, or why none ships. For weights SiMa.ai fine-tuned, also the `NOTICE` and `CREDITS.md` files.>
- **Components:** <each component in run order, where it runs, and the host step between them>
- **Surgery:** <each rewrite and why the compiler or the MLA needs it, or none>
- **Compile:** <weights, activations, and calibration per build profile, and each compiler option away from its default with its reason>
- **Variants:** <each build profile and what sets it apart. A commented-out profile with its reason.>
- **Accuracy:** <dataset and split scored>, judged against <the measured baseline | the published score | no reference>. Published score from [<page>](<pinned source URL>), measured at <its conditions>. <Whether the source model reports its score on this dataset.>
- **Builds:** every push | when it changes | on demand

```text
<flowgraph drawn with agents/references/flowgraph.md, with change markers>
```

| Build | Compile | Performance | Accuracy | Reference | Compile time | Benchmark time | Runner |
|---|---|---|---|---|---|---|---|
| <profile> | passed | passed, 32.1 fps (+0.4%) | passed, coco_map 0.442 (-0.001) | 0.451 published, 0.447 FP32 | 41 min | 12 min + 38 min | expensive, spot |

Results from commit <sha>.

## Other changes
- <One line per changed file outside the model folders: the file and why it changes.>

## Not verified
<What did not run, and why.>

Tested locally: <the stages that passed, and any that failed or did not run>

Rule, skill, and knowledge updates: <file and lesson, or none with the reason>
Refs #<issue>
````

Leave out `Other changes` when the pull request touches only model folders. Add a `Links:` line above `Refs` only when the change has a conversion pull request or a
Dataset Registry change. Input hashes, tool versions, and the commands that ran stay out:
`model.yaml` and `deps/manifest.json` pin the first two, and the runner scripts fix the third.

`Results from commit` names one commit per group of builds when the builds came from different
commits.

A family that shares one recipe gets one block headed by every model ID, and one graph whose
question names every model ID. A new model's component boxes carry `(new)`. Its table has one row
per `<model_id>/<profile>`, and a field that differs per size gives each size's value on its
line.

## Fields

| Field | Source |
|---|---|
| Source | `upstream.repository` and `upstream.revision` in `model.yaml`. When `upstream` is absent, the file-set source's `repository` as `https://huggingface.co/<repository>` and its `revision` ([product identity](../../../docs/metadata-schema.md#product-identity-and-provenance)) |
| License | `license.spdx` and `license.redistribution` in `model.yaml`, and the `downloadable` value of that ID in `artifact-browser/licenses.json`. How it is handled: each `license` resource under `resources`, with the repository and commit that its `uri`, or its `repository` and `revision`, pin, and where its files install. Say so when the weights carry a second license, when the text is pinned from another repository, when the change adds the license to `licenses.json`, when no file ships because the license forbids redistribution, and, for weights SiMa.ai fine-tuned, which `NOTICE` and `CREDITS.md` ship or why no `CREDITS.md` is needed ([license](../../../docs/metadata-schema.md#license), [license files in the package](../../../docs/metadata-schema.md#license-files-in-the-package), [models SiMa.ai fine-tuned](../../../docs/metadata-schema.md#models-simaai-fine-tuned)) |
| Reference | the `reference_metrics` values for the metric and dataset the Accuracy cell reports: the `published` score of the source model's authors and the `baseline` or `fp32_baseline` score on the package's own inputs, each labelled ([reference metrics](../../../docs/metadata-schema.md#reference-metrics)). Give both when the model declares both. Write `none` when it declares neither, and say so under `Not verified`, because the accuracy then has nothing to be judged against |
| Variants | `build_profiles` in `model.yaml`, each with the parameters that differ from the others, and each commented-out profile with the reason in its comment |
| Accuracy | the model's first `accuracy` dataset and its split. The published score's page and conditions are the `source` and `conditions` of its `reference_metrics` entry ([reference metrics](../../../docs/metadata-schema.md#reference-metrics)). The reference is the measured baseline when `reference_metrics` declares one for that dataset, and the published score otherwise ([comment out a variant far below its reference score](../../../docs/adding-a-model.md#comment-out-a-variant-far-below-its-reference-score)). Compare the dataset with the one the source's paper or model card reports its score on, and say so when they differ |
| Other changes | each changed file outside `models/`, from the diff |
| Surgery | the rewrites `prepare_model` in `surgery.py` runs, each with the purpose its docstring or comment states |
| Components | `components` and `pipeline` in `model.yaml`, with each host step from `calibration.py` |
| Compile | each component's `parameters` in the build profile and the `QuantizationParams` that `compile.py` builds from them, with the profile's `calibration_dataset` |
| Builds | `build-on-demand: true` in `model.yaml` is `on demand`. Otherwise `every push` when `representative-models.yaml` lists the model, and `when it changes` when it does not ([which models a push plans](../../references/branch-catalogs.md#which-models-a-push-plans)) |
| Compile time | **Compile recipe duration** in the build's Details in the [model browser](../../../docs/model-browser.md)'s developer view. It shows the compile run's `compile_timing`, which `scripts/run_model_compilation.sh` records around the recipe alone ([duration reporting](../../../artifact-browser/README.md#duration-reporting)). Components compiled together share one value. |
| Runner | the build's Compile job in the Actions tab: its runner labels name the class, and its **Compile runner** summary names the requested, selected, and actual market. The package manifest's `provenance` keeps the same fields ([verify the result](../../../docs/runner-class-requests.md#verify-the-result-and-diagnose-failures)). Write `<class>, <actual market>`, and add the requested one in parentheses when it differs. |
| Performance | the published `throughput_fps` in the model browser's developer view with the branch selected, plus each component's `throughput_fps` measured alone for a model of several components, or one value per component for `scope: components`. For a speech recognition model, the published `rtfx` with the step latency: `passed, RTFx 8.2, 61.5 ms per step` |
| Accuracy | the published value of the first metric `datasets/<id>.yaml` requires for the model's task, on its first accuracy dataset, with the digits `tools/model_report/metrics.json` gives |
| Benchmark time | the durations of the `Measure performance on DevKit` and `Measure accuracy on DevKit` steps of the build's `Benchmark on DevKit` job, as `<performance> + <accuracy>`. No registry run records them. The job's own duration adds the DevKit setup: tooling, the build's download from the registry, the dataset unpacked for the job, Core, and MoLE for a model it measures ([benchmark workflow](../../references/ci-flow.md#benchmark-workflow)). |
| Reruns, the first line under `Risk` | [`rules.md` "Stages and fingerprints"](../../rules.md#stages-and-fingerprints) and [what a change reruns](../../../docs/adding-a-model.md#9-know-what-a-change-reruns), per model and build profile, with the input that causes each. When a shared file reruns models the pull request is not about, the line opens with that: the file, the stages, and all models or how many ([`rules.md` "Before a push"](../../rules.md#before-a-push)). It also says that the branch reruns only the models `representative-models.yaml` lists and that the others stay pending until a commit sets `scope: all` |
| `sima-cli`, a line under `Risk` | for a change to a catalog field, a published run or report, or a package's files: the code in `sima_cli/models/` of [`sima-cli`](https://github.com/sima-neat/sima-cli) the author read, what the installed release and an older catalog do with the change, and the `sima-cli` pull request when one is needed ([`rules.md` "Publication and approval"](../../rules.md#publication-and-approval)) |
| Tested locally | the stages run before the push and the result of each: compile, `verify-artifact`, the compile tests, performance, and accuracy. For a shared change, `ruff check .`, `python -m pytest`, and the browser checks |
| Links | the pull request that published the conversion when that was a separate one, and the Dataset Registry change when the change adds data |

[CI flow](../../references/ci-flow.md) and [publication](../../references/publication.md) say
which job publishes each result and what a run records.

The existing description is a claim to check, never a source. A value taken from it is checked
against a file or a run, or goes under `Not verified`. When the Actions runs of a build can no
longer be read, take the runner from the package manifest's `provenance`, and write `unknown`
for what no source gives. `Not verified` also names each model output that only
`numerical_fidelity` checks, because no DevKit score covers it ([`rules.md`
"Benchmark"](../../rules.md#benchmark)).

## Cells

- A stage cell reads `passed`, `failed`, `skipped`, `running`, `not run`, `reused`, or `unknown`.
  `not run` states that the stage did not run. A stage whose state no source shows reads
  `unknown`, and `Not verified` says what could not be read.
  `skipped` means the stage ran and published its result, but `tests/tests.yaml` sets
  `run_tests: false` for it, so no stage test checked the result (`TEST_OUTCOMES` in
  `tools/model_registry/model_tests.py`). `reused` means the build came from the base branch
  and this change did not rerun it ([the prior
  catalog](../../references/branch-catalogs.md#the-prior-catalog)). A `failed` cell names the
  failing job or test: `failed, compile test`.
- The time cell of a stage that is `reused`, `running`, or `not run` repeats that word. A stage
  the build does not declare reads `none`.
- An accuracy value means little alone. The Reference cell beside it gives what the unquantized
  model scores, so the reader sees the cost of quantization at a glance.
- A measured value sits beside its change from the base branch's published value: in percent
  for throughput, in the metric's own unit for accuracy. Write `new` when the base branch has
  no value.
- Only published values enter the table. A local DevKit measurement goes on its own line under
  the table, starting `Local:`, with the DevKit type, the MLA clock, and the commit it ran, in the digits
  the table uses. A local value without its clock and commit goes under `Not verified`.
- A model with `build-on-demand: true` keeps `not run` until someone requests its build and its
  benchmark ([on-demand builds](../../../docs/adding-a-model.md#on-demand-builds)).

## Shared tooling or docs

A pull request that changes no model folder draws no graph:

```markdown
## Summary
<Two or three plain sentences, without labels. Open with why the change is needed, then say
how it meets that need. Say what changed only where the reason does not already show it.>

## Risk
- **Reruns:** <which stages rerun for which models, and the input that causes each, or none>
- <Each other thing that can break, and for whom. Leave the line out when nothing can.>

## What changed
- <One line per change: **Added**, **Changed**, or **Removed**, what the file, command, or workflow says or does now and what it said or did before, and why. Files that get the same change share one line.>

## Tests
| Test | Checks |
|---|---|
| `<file>` | <the behaviors it covers, in one short sentence> |

## Not verified
<What did not run, and why.>

Tested locally: <the checks that passed, and any that failed or did not run>

Rule, skill, and knowledge updates: <file and lesson, or none with the reason>
Refs #<issue>
```

## Example

A change that raises `calibration_samples` of the `w8a8` profile. Only the changed field line
appears, because the model already exists. The numbers are illustrative.

````markdown
## Summary
The yolo26n `w8a8` build lost more COCO mAP to quantization than `w8a16` did. It now calibrates on 20 images in place of 10, which raises its COCO mAP by 0.002.

## Risk
- **Reruns:** yolo26n `w8a8` compile, performance, and accuracy, because `calibration_samples` is a compile input. No other build or model reruns.

## yolo26n
- **Compile:** `w8a8` now calibrates on 20 coco-2017-cal images (was 10). `w8a16` and `w16a16` are unchanged.

```text
How does an input become a result in yolo26n?

   ┌───────────────────────────┐
   │ RGB image                 │
   └───────────────────────────┘
                 │ letterboxed to 640×640×3 RGB, 0 to 1
╭┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄│┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄╮
┆ MLA            ▼                                            ┆
┆  ┌───────────────────────────┐                              ┆
┆  │ model (changed)           │                              ┆
┆  └───────────────────────────┘                              ┆
╰┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄│┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄╯
                 │ bbox_0 to bbox_2: 80×80, 40×40, 20×20 cells × 4 distances
                 │ class_logit_0 to class_logit_2: the same cells × 80 logits
                 ▼
   ┌───────────────────────────┐
   │ BoxDecode YoloV26         │
   └───────────────────────────┘
                 │ boxes, classes, scores
                 ▼
   ┌───────────────────────────┐
   │ Boxes and class scores    │
   └───────────────────────────┘
```

| Build | Compile | Performance | Accuracy | Reference | Compile time | Benchmark time | Runner |
|---|---|---|---|---|---|---|---|
| w8a8 | passed | skipped, 966.4 fps (+0.2%) | passed, coco_map 0.383 (+0.002) | 0.409 published | 19 min | 6 min + 24 min | default, spot |
| w8a16 | reused | reused, 610.2 fps | reused, coco_map 0.386 | 0.409 published | reused | reused | default, spot |
| w16a16 | reused | reused, 315.5 fps | reused, coco_map 0.403 | 0.409 published | reused | reused | default, spot |

Local: w8a8 on a Modalix DevKit, MLA at 1 GHz, commit 0123abc: 964.9 fps, coco_map 0.383
Results from commit 0123abc.

## Not verified
`w8a8` performance and accuracy on a second DevKit.

Tested locally: compile, artifact verification, compile tests, and accuracy passed for `w8a8`.

Rule, skill, and knowledge updates: none, because the change applies the existing calibration guidance.
Refs #<issue>
````

## Rules

- Name runners by class and DevKit type, never by host name.
- Each list item, field line, and table row stays on one source line.
- Leave out AI attribution, private links, and customer information, and name no specific
  machine, as [`rules.md` "Machine-specific values"](../../rules.md#machine-specific-values)
  says. The repository is public.

## Writing

- **Lead with why.** The Summary opens with the reason for the change, in plain sentences a
  reader new to it understands: a problem, a request, or a model the catalog lacks. Then it says
  how the change meets that reason, so the reviewer knows what to look for in the diff. Each
  field line gives its reason beside its fact in the same way.
- **Risk comes second and is never left out.** A change to a shared file that reruns models the
  pull request is not about opens the `Reruns` line: the file, the stages, and how many models.
- **One line per field, and no line a reviewer would not act on.** A model block fits on one
  screen.
- **A `What changed` line says what is different and why.** A reader who has not opened the diff
  knows from it what was added, changed, or removed, what was there before, and the reason.
  Naming the file and its topic is not enough:
  - Unclear: "`agents/rules.md`: the rule under Sources, because no test looks for a `NOTICE`."
  - Clear: "**Added** a rule to `agents/rules.md`: every package of a model SiMa.ai fine-tuned
    holds a `NOTICE` file. No test checks this, so an author has to read it there."

  Files that only link to or repeat a change share one line that says so.
- **The table has one row per variant**, with that variant's own performance and accuracy. A
  value never stands for several variants.
- **Keep only what the reviewer needs to judge the change:** what changed, what it measured,
  what reran, and what can break. For a change to an existing model, a field line that did not
  change is left out. A new model gets every line.
- **Leave out the rest.** How the work went, what was tried, failures on earlier commits,
  investigations of other issues, and anything the diff already shows stay in commit messages
  or issue comments. Commands, file hashes, and tool versions stay out, because the repository
  already pins them.
- **A Tests row names the behaviors its file covers in one short sentence.** The test names
  hold the inputs, edge cases, and messages. Give a threshold only when the reviewer must
  judge it.
- **`Tested locally` and `Not verified` hold only what supports or limits a claim the
  description makes.** Each entry names the check and its result, without output.
- **State each fact once.** A fact in the Summary does not come back in a model block, `Risk`,
  or `Not verified`.
- **Use the model README's name for each thing** and keep it the same in every section. Give a
  number with its unit, and a link with a short label where a bare URL or hash would run long.
- **Follow the [language rules](../../references/writing-docs.md#language):** full sentences,
  the condition first, active voice, and the plain word.
