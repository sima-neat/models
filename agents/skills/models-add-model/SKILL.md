---
name: models-add-model
description: Guides a model contribution to sima-neat/models from model.yaml through qualification and pull request. Use for a new model, family member, source, build profile or component, or to qualify a model change. Use models-write-scripts for focused script edits and models-write-tests for test edits.
---

# Add or change a model

Follow the steps that apply to the model. For an isolated script or test
change, go straight to the corresponding authoring skill below.

Before step 1, read [`rules.md`](../../rules.md),
[`coding-style.md`](../../coding-style.md), and the [`change-map.md`](../../change-map.md) rows
of every file the change will touch. For work under `models/<model_id>/scripts/`, follow
[`models-write-scripts`](../models-write-scripts/SKILL.md) before editing. Its
[workflow](../models-write-scripts/references/workflow.md) traces one model from `model.yaml`
to the benchmarks, and [model scripts](../../references/architecture.md#model-scripts) says
which file owns each step.
For tests and fixtures, use [`models-write-tests`](../models-write-tests/SKILL.md).
For a bug fix, first write the test that fails for the
reported reason, and run it to confirm it fails.

Start in the model's folder. Before extracting a [helper](../models-write-scripts/references/helpers.md#when-to-extract),
ask whether every caller should receive the next change together. For example, changing
`scripts/run_model_compilation.sh` affects every ONNX compile fingerprint
([before a push](../../rules.md#before-a-push)). For another size of a published family, copy the
closest size's scripts and check every constant against the new checkpoint. Keep the copies
([each size is independent](../../rules.md#compile)).

Before a change to what a model publishes, such as its license's `downloadable`, a catalog field,
or the files in its package, check how [`sima-cli`](https://github.com/sima-neat/sima-cli) reads it
([`rules.md` "Publication and approval"](../../rules.md#publication-and-approval)).

## Steps

Read the [acceptance bar](../../references/verification.md#the-acceptance-bar) and
[check the impact](../../references/verification.md#1-check-the-impact) before step 1.

1. Decide what the product contains, as
   [step 1](../../../docs/adding-a-model.md#1-decide-what-the-product-contains) lists: the
   source and its owner, the license, the components in run order, the build profiles, and the
   data each stage needs. For a change, also list what the model's README and
   `model.yaml` promise today. The step is done when each item has a value, or a reason the pull
   request will state.
2. Declare `model.yaml` as [steps 2 to 8](../../../docs/adding-a-model.md#2-create-the-directory)
   and the [`model.yaml` reference](../../../docs/metadata-schema.md) describe, including the
   license resource, the `NOTICE` and `CREDITS.md` files of a [model SiMa.ai
   fine-tuned](../../../docs/metadata-schema.md#models-simaai-fine-tuned), and any
   published scores in `reference_metrics` as diagnostics. Find and open the paper or
   technical report as [paper links](../../../docs/metadata-schema.md#paper-links) says. The
   step is done when `model-registry validate models/<model_id>` passes and `upstream.paper_url`
   names the document, or the description will say where you looked.
3. When upstream publishes a checkpoint, or an ONNX graph the compiler needs rewritten, write
   `convert.py` and its requirements. Add `surgery.py` only for structural changes, and put every
   rewrite there ([`rules.md` "Conversion"](../../rules.md#conversion)). Follow the
   [conversion](../models-write-scripts/references/convert.md) and
   [surgery](../models-write-scripts/references/surgery.md) guides and [what `convert.py`
   exports](../../../docs/conversion-artifacts.md#what-convertpy-exports).
   Run `scripts/run_model_conversion.sh`, then run **Vulcan Model Convert** in each environment that builds the model ([publish a
   conversion](../../../docs/conversion-artifacts.md#publish-a-conversion)). The step is done
   when the conversion tests pass and a published conversion matches the current conversion
   inputs.
4. Read the [calibration](../models-write-scripts/references/calibration.md),
   [quantize](../models-write-scripts/references/quantize.md) and
   [compile](../models-write-scripts/references/compile.md) guides, and
   [helpers](../models-write-scripts/references/helpers.md) before adding a file under
   `scripts/utils/`.
   Apply the [compile rules](../../rules.md#compile) to each component, including the sample
   limit and the two scripts that may use the compiler.
   Judge each rewrite and quantization choice with
   [`sima-compile-model`](../../../skills/sima-compile-model/SKILL.md). The step is done when
   each rewrite has a purpose the description can state under `Surgery`, each choice away
   from the compiler default has its comment, and the profiles declare each precision that
   [`rules.md` "Compile"](../../rules.md#compile) asks for until a measurement of this model
   rules one out. A model deployed through LLiMa uses `compile.sh` as [LLiMa
   models](../../../docs/adding-a-model.md#llima-language-and-vision-language-models)
   describes instead.
5. For a new PyNeat model or an inference migration, follow
   [one inference pipeline](../../references/architecture.md#one-inference-pipeline).
   Leave MoLE generation scripts on their existing benchmark path: `performance.py` calls
   `generation_benchmark.measure`, and `accuracy.py` passes the `--dataset` and `--limit` values
   it receives to `genai_accuracy.evaluate` and names no dataset, split or sample count of its
   own ([LLMs and VLMs](../../../docs/local-accuracy-development.md#llms-and-vlms)).

   For every model, declare the accuracy datasets and each one's `samples` only in
   `model.yaml`'s `accuracy` block ([sampling](../models-write-scripts/references/accuracy.md#sampling)).

   Write the [standalone class and CLI](../models-write-scripts/references/inference.md),
   with [Composing models](../models-write-scripts/references/inference.md#composing-models)
   for two separately packaged models, then the
   [workload](../models-write-scripts/references/performance.md) and
   [sample draw](../models-write-scripts/references/accuracy.md). Those guides own
   tracing two inputs and a reset, package archive checks, prepared inputs such as
   `prompt_embeddings`, runner release, `Not timed:`, speech warm-up, and
   [accuracy scheduling](../models-write-scripts/references/accuracy.md#scheduling). The
   [inference tests](../../../tests/test_inference_scripts.py) discover the script
   automatically. Beyond those guides:

   - Keep existing benchmark arguments and runtime file layouts working, and show how to
     prepare the same package directory from local compile outputs.
   - Before moving a helper, check what the
     [baseline](../models-write-scripts/references/baseline-accuracy.md) imports,
     and keep its reference processing and shared scoring.
   - Trace the CLI defaults through both benchmarks. Compare RGB and EXIF handling, crop,
     resize, normalization, component transfers, ranking, thresholds, coordinates and
     category mapping with the baseline, and explain each difference.
   - Produce the [required outputs](../../rules.md#benchmark) as
     [the benchmark skill](../../../skills/sima-benchmark-model/SKILL.md) measures them.
     Compare old and new paths on the same inputs and MPKs for each build, on every
     expected metric, including precision and recall by object size. If one regresses,
     isolate the changed step before proposing a new baseline. Log board-supplied image
     library versions and record them with the measured differences in the
     [PR description](../models-write-pr-description/SKILL.md#cells). Update the
     [comparison guidance](../../../skills/sima-benchmark-model/references/comparability.md)
     only when the lesson generalizes.
   - For an ONNX model, run `baseline_accuracy.py` on the verified conversion output or
     pinned graph, review its `reference.json` and `reference-metrics.yaml`, and copy the
     entry into `reference_metrics` ([baseline](../../../docs/local-accuracy-development.md#baseline)).
     When the script needs a GPU, dispatch the
     [reference accuracy workflow](../../references/ci-flow.md#reference-accuracy).
     It is the model's only reference for the model browser and the 8% check; a published
     score never replaces it. Take `tests/tests.yaml` values from the DevKit reports.

   The step is done when each measured difference from the old path or the baseline
   is explained, and an inference migration changes the benchmark fingerprint while
   keeping the conversion and compile fingerprints.
6. Follow the [model test guide](../models-write-tests/references/model-tests.md)
   and [declare the checks](../../../docs/adding-a-model.md#10-write-the-models-tests).
   Verify that host tests run even when a benchmark stage skips its report checks.
   For changes to shared tooling use the [repository test guide](../models-write-tests/references/repository-tests.md).
   Keep tests enabled. List only profiles awaiting measurements in `pending` with
   a reason and issue. Each fails until its target is recorded. When comparable
   DevKit reports publish, replace the pending entries with `expected` values and
   [replay each report](../../../docs/adding-a-model.md#run-the-tests-locally).
   Even for a skipped test, check each dataset's primary metric against its
   [reference score](../../../docs/adding-a-model.md#comment-out-a-variant-far-below-its-reference-score).
   Follow the [test rules](../../rules.md#tests) if it fails. The step is done when
   `python -m pytest models/<model_id>/tests` passes and each behavior the change adds or
   changes has a test.
7. Write or update the README and hero as [model README](../../../docs/model-readme.md) and
   [writing model READMEs](../../references/writing-model-readmes.md) describe, and draw the
   model's graph with [`flowgraph.md`](../../references/flowgraph.md). The step is done when
   the README's Inputs, Between the components, and Outputs match the surgery constants and
   decoding in `inference.py` / `accuracy.py`, and `model-registry validate-models --repository .` passes.

   Use [models-update-docs](../models-update-docs/SKILL.md) if developers need to
   follow a new step or should expect a different result.
8. Run the [host checks](../../references/verification.md#2-run-the-host-checks) that apply to
   the changed files.
   `tests/test_target_branch_checks.py` rejects a committed file that `.gitignore` excludes or
   that is larger than [`rules.md` "Limits"](../../rules.md#limits) allows, unless
   `ALLOWED_FILES` lists it. The step is done when all checks pass.
9. For a benchmark-only change, reuse the verified package for each unchanged
   compile fingerprint. For a changed compile fingerprint, compile the build in
   the pinned Model Compiler and check each artifact with
   `model-registry verify-artifact` ([qualify locally](../../../docs/local-development.md)).
   Use `scripts/run_llima_compilation.sh` for LLiMa models and
   `scripts/run_model_compilation.sh` for a pinned `compilation.source`. A conversion-backed
   model compiles locally by passing its local conversion outputs as `--model` to
   `scripts/compile.py`. The step is done when every new compile output is verified and
   `scripts/run_model_tests.sh compile` passed on its output.
10. On a DevKit prepared as [set up a DevKit](../../../docs/benchmarking.md#set-up-a-devkit)
    describes, run the [standalone example](../../../skills/sima-benchmark-model/references/inference-script.md)
    on one input with its documented assets and without repository tooling when the model
    provides one. Then run `scripts/run_model_performance.sh <model_dir> <profile>
    <compile-output-root> <result-dir>` for every changed build profile, and
    `scripts/run_model_accuracy.sh` with the same arguments for every changed build that
    declares accuracy ([benchmark
    locally](../../../docs/local-development.md#benchmark-locally-on-a-modalix-devkit)). A
    direct `performance.py` run sets no clocks and runs no `check-report`, and it needs
    `--output`, and `--dataset` for a model with an accuracy dataset, beside `--mpk`.
    After compilation and DevKit runs finish, evaluate the compile log and benchmark numbers:
    confirm whether every operator lands on the MLA, check surgery and quantization choices
    against [`sima-compile-model`](../../../skills/sima-compile-model/SKILL.md), compare DevKit
    accuracy against the GPU CI FP32 baseline, and judge whether throughput, latency, and
    accuracy make sense or leave room for further optimization. The step is done when any
    standalone example worked, every declared build and stage wrote `model-report.json` and
    passed its stage test (or its failure or skip is recorded for the description), each
    precision step 4 left out has the measurement that rules it out, and the optimization
    evaluation is ready for the description.
    For an accuracy scheduling change, also record per build the stage wall time and the
    prediction parity with the synchronous path.
11. Before a push, list the stages the change reruns, per model and build profile, with
    [`rules.md` "Stages and fingerprints"](../../rules.md#stages-and-fingerprints) and [what a
    change reruns](../../../docs/adding-a-model.md#9-know-what-a-change-reruns). A push
    builds each model the branch changed, whether or not `representative-models.yaml` lists
    it, and builds only the listed models for a change to a shared file ([which models a push
    plans](../../references/branch-catalogs.md#which-models-a-push-plans)). Only a LLiMa
    model sets `build-on-demand: true`, and it builds only on request ([on-demand
    builds](../../../docs/adding-a-model.md#on-demand-builds)). When the list holds a
    model the change is not about, stop and say so as [`rules.md` "Before a
    push"](../../rules.md#before-a-push) says. The step is done when every changed file maps to
    a row of that table, and the user has approved any rerun beyond the changed models.
12. List what the work taught, including what your own compile errors, rewrites, and
    measurements showed, and write each lesson briefly and generally into the file that owns
    it, as [`rules.md` "Where a lesson goes"](../../rules.md#where-a-lesson-goes) says. An
    operator fact, a graph surgery pattern, or a quantization or compile option goes into
    [`sima-compile-model`](../../../skills/sima-compile-model/SKILL.md)'s `references/`, and a
    way to measure into [`sima-benchmark-model`](../../../skills/sima-benchmark-model/SKILL.md),
    because customers' agents act on those skills. A step this workflow lacked goes into the
    repository skill that runs it. The step is done when each lesson is written into its file,
    or the description records `Rule, skill, and knowledge updates: none` with the reason.
13. Judge the finished change against every criterion of the
    [acceptance bar](../../references/verification.md#the-acceptance-bar), using the evidence
    from steps 8 to 11, and run [`models-verify`](../models-verify/SKILL.md) whenever a visitor
    could see a difference (a new model always changes its model page and the catalog, so
    inspect both). Then write the description with
    [`models-write-pr-description`](../models-write-pr-description/SKILL.md), filling the top
    risk and architecture banners, the `Flow` graph, the `Optimization` note, and every item of
    the `Verification` checklist. It reports which stages ran and where. CI publishes the
    results. The step is done when every criterion passes, has a reason it does not apply, or
    needs evidence that only CI or a release can supply and is under `Not verified` with that
    venue, every local run appears in the description labelled local, and every stage not run
    is under `Not verified`.
14. Run [`models-review-pr`](../models-review-pr/SKILL.md) in a fresh session or subagent, and give
    it the issue, the target branch, and the description. The step is done when each blocker is
    fixed, and each other finding is fixed or reported to the user.
