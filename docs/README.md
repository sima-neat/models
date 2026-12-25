import ContributionPath from '@site/src/components/ContributionPath';

# Reproduce or contribute a model

Use these guides to run a model on a Modalix DevKit, reproduce the results you see
in the Model Browser or contribute a new model. Each model folder includes the
source version, the build recipe and the scripts that measure it.

For ONNX models, `convert.py` prepares the graph unless the recipe already provides it.
Then `compile.py` compiles the graph for the DevKit. After you unpack the model package,
`inference.py` runs it. The [workflow diagram](getting-started.md#how-a-model-produces-a-result)
shows how the accuracy and performance scripts use the same prediction.

## Start here

With a compiled model, [run inference on one image](getting-started.md#run-inference-on-one-image)
and [use the model in a Python loop](getting-started.md#run-several-frames).
[Try another model](getting-started.md#try-another-model) shows how to select
classes with text prompts, save segmentation maps or transcribe a recording.
To build the model yourself and compare its speed
and accuracy with the model page, follow the [full walkthrough](getting-started.md#before-you-start).
[Concepts](concepts.md) defines build, build profile, stage and fingerprint.

## Contribute a model

A contribution adds or updates one model folder. Its `model.yaml` records the
exact source, components, build profiles, and datasets, and its scripts compile
and measure each build. These guides explain how to define a model, qualify it
locally, and submit it for review, and what CI does after the merge.

### Where each step runs

| Phase | What runs | What it shows |
| --- | --- | --- |
| Local development | Validation, verified downloads, the compile of each build, MPK checks, and the performance and accuracy stages on a DevKit. | You have reproducible results for every build you submit. |
| Pull request | `Target Branch Checks`: [Python lint and formatting](local-development.md#check-python-formatting), the repository tests and model tests, the `model-registry` package build, and the model browser checks. `PR Sanitization`: the target branch, and a GitHub issue reference in the description. | The committed files are valid on the merge result. Pull requests do **not** run recipe or surgery code to compile or measure a model. |
| After a push | On every push to this repository, CI compiles and benchmarks each changed build of the [models the push builds](contributing.md#which-models-a-push-builds) and publishes the results. | The results come from the pushed revision. Customers see the `main` catalog. |

The pinned Model Compiler and a compatible Modalix DevKit are submission
prerequisites, not optional CI substitutes. Do not open a model pull request
until every submitted build has compiled, produced valid MPKs, and completed
its declared performance and accuracy stages on a DevKit. CI repeats those
stages after a push. It does not replace local qualification.

### Workflow

A contribution moves through six steps. Each produces what the next one needs.
Select a step to open its guide.

<ContributionPath />

### Before you begin

You need a checkout of this repository, `sima-cli`, and the repository-pinned
Model Compiler from the NEAT SDK or a standalone installation. The DevKit
stages need a compatible Modalix DevKit. Contributing a model that uses calibration,
fidelity, or accuracy data also needs [dataset access](datasets.md) from SiMa.ai.
Without it, you can still [reproduce a model with the original
datasets](getting-started.md#3-get-the-datasets).

Start with [Define the model contract](adding-a-model.md). The [local
qualification guide](local-development.md) owns the tool installation and
complete test sequence. Follow it before you submit anything.

### Guides

Follow these guides in order:

1. [Define the model contract](adding-a-model.md): the model directory,
   scripts, components, sources, build profiles, packages, and stage entries.
2. [Qualify locally](local-development.md): install the contributor tool,
   then compile and measure every submitted build.
3. [Submit for review](contributing.md): commit only reviewed inputs and
   report the stages you ran.
4. [Promote a model](model-promotion.md): make a tested build of a
   build-on-demand model available for download.

Use these references when the model needs them:

- [Concepts](concepts.md): build, build profile, stage, benchmark,
  fingerprint, model component, model package, and MPK.
- [Model README](model-readme.md): the README and hero rules, with the README
  template. [Geometric comic illustrations](illustration-guide.md) gives the
  hero's styles, palette, and prompts.
- [Converted ONNX artifacts](conversion-artifacts.md): what `convert.py`
  exports, what belongs in `surgery.py`, and what reruns a conversion.
- [Datasets for local model development](datasets.md): Artifactory access,
  registered dataset resolution, and adding a dataset or variant.
- [Accuracy and fidelity](local-accuracy-development.md): compile-time
  numerical fidelity and DevKit task accuracy.
- [DevKit performance](benchmarking.md): the performance script, its
  workload, and how results are published.
- [`model.yaml` reference](metadata-schema.md): the meaning of each field.
- [Expensive and on-demand compile runners](runner-class-requests.md):
  decide whether a model qualifies for an exception, prepare approval evidence,
  configure the request, and verify a build.
- [Model taxonomy](model-taxonomy.md): sanctioned category IDs.

To use a published model, see [Model browser](model-browser.md) for what each
model page shows and [Download a model with sima-cli](downloading-models.md)
for the `sima-cli models` commands.

The JSON Schemas under
[`schemas/`](https://github.com/sima-neat/models/tree/develop/schemas) and the
taxonomy files under
[`taxonomies/`](https://github.com/sima-neat/models/tree/develop/taxonomies)
are authoritative. These guides explain how to work with them.
