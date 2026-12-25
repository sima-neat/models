# `model.yaml` reference

[`schemas/model.schema.json`](https://github.com/sima-neat/models/blob/develop/schemas/model.schema.json)
is the authoritative contract. JSON Schema rejects unknown fields; semantic
validation then checks references, taxonomy compatibility, source policy, and
model-local paths.

`model.yaml` describes a deployable model: the source it compiles, the build
profiles users choose between, and what each profile's whole model must
measure on a DevKit.

```text
model
├── display_name ─────────── name on the model card
├── description ──────────── one-line description on the model card
├── example_app ──────────── optional: Apps portal page of an application that runs the model
├── parameter_count_billion  optional: parameter count in billions
├── model_type ───────────── taxonomy ID
├── tasks ────────────────── taxonomy IDs
├── modalities ───────────── input and output taxonomy IDs
├── architecture ─────────── model family ID
├── license ──────────────── license of the source model
├── upstream ─────────────── where the source model comes from
├── build-on-demand ──────── optional: build only when selected
├── conversion ───────────── optional: upstream source for scripts/convert.py
├── compilation ──────────── the source the recipe compiles, and its components
├── resources ────────────── optional: pinned files every package installs
├── calibrations ─────────── optional: Dataset Registry archives build profiles calibrate on
├── build_profiles ───────── each variant's per-component build parameters
├── pipeline ─────────────── optional: run order, for the model browser
├── numerical_fidelity ───── optional: quantized outputs compared during compilation
├── accuracy ─────────────── optional: whole-model DevKit accuracy
├── performance ──────────── optional: whole-model or independent-component DevKit performance
└── reference_metrics ────── optional: baselines shown beside the measured accuracy, and published scores
```

The tree lists every top-level field. A field without "optional" is required, except
`upstream`, which has a [default](#product-identity-and-provenance) for some sources.
Each stage pins its own datasets under `calibrations`, `numerical_fidelity`, or
`accuracy`.

`model.yaml` is the model's only configuration file. Every stage reads its own
section, and model-owned code lives in `scripts/` beside it:

```text
models/<model-id>/
  model.yaml
  README.md
  hero.png      1200x480 catalog card image
  scripts/      convert.py, compile.py (or compile.sh for LLiMa), inference.py, performance.py,
                accuracy.py, baseline_accuracy.py, and helpers, as the model needs them
  tests/        tests.yaml and the model's stage tests
```

Validation rejects any other entry in the model directory.

## Product identity and provenance

Keep the display name, description, taxonomy, license and provenance. The model
directory supplies `id`, and `architecture` is a plain ID such as `qwen`.
Ownership lives in `CODEOWNERS`.
See [Model taxonomy](model-taxonomy.md) for sanctioned taxonomy values.

Optional `parameter_count_billion` gives the unquantized total parameter count,
including embeddings and all experts, in billions (for example `0.8` or `5.1`).
Speculative models use the target's count.

Optional `example_app` is the Apps portal page of an example application that runs
this model:

```yaml
example_app: https://developer.sima.ai/examples/app/object-detection%2Fyolo26-object-detector
```

Copy the address from the application's page on the
[Apps portal](https://developer.sima.ai/examples). The model browser shows an
application icon beside the download action that opens it. Changing it reruns no
stage.

`upstream` records where the source model comes from, for people to review:

```yaml
upstream:
  repository: https://github.com/owner/repo
  revision: 0123456789abcdef0123456789abcdef01234567
  model_card: https://github.com/owner/repo/releases/tag/v1.0.0
  paper_url: https://arxiv.org/abs/2005.12872
  derived_from: https://github.com/original-owner/original-repo
```

| Field | Meaning |
| --- | --- |
| `repository` | Required. URL of the repository that holds the source model. |
| `revision` | Required. The revision of that repository, such as a commit. |
| `model_card` | Optional HTTPS URL of the page the model browser links as the original model. Defaults to `repository`. |
| `paper_url` | Optional URL of the official research paper or technical report of the model or its family, on one of the [allowed sites](#paper-links). The model browser shows a paper icon that opens it. |
| `derived_from` | Optional URL of the original model or code that `repository` derives from, such as the base model of a requantized checkpoint. The model browser does not show it. |

`upstream` has a default in one case only. When `compilation.source` is a file set
that names a `repository` and `revision`, `upstream` defaults to that Hugging Face
repository and revision. Keep an explicit `upstream` there when it identifies a
different original model, or to add a `paper_url`. When both name the same
repository, update both revisions together. `tests/test_model.py` fails when
they differ. Every other model declares `upstream` itself, including a
model whose source is one file or `conversion`. Without it, validation fails with
`upstream is required when the source has no Hugging Face repository`.

Downloadable inputs belong in a `conversion` or `compilation` `source`, where
exact bytes are pinned.

### Paper links

`upstream.paper_url` links the model's research paper or technical report:

```yaml
upstream:
  repository: https://huggingface.co/onnx-community/resnet-50-ONNX
  revision: b6ef686fe842388c9449c7acb7269d02c69bacfb
  paper_url: https://arxiv.org/abs/1512.03385
```

1. Look in the original authors' repository, model card, and publications. For a converted
   or quantized copy, the original authors are those of `upstream.derived_from`.
2. Open the document. Check that the original authors wrote it, and that it describes
   this model, its family, or a design the model uses unchanged.
3. Add its address in one of the forms below.
4. When there is no such document, leave the field out and say in the pull request
   where you looked. These do not count: a blog post, a model page, a paper about only one
   technique the model uses, a report about a separate model with a similar name, and the
   paper of another team's model whose design this one changes.

Validation and the website build reject every other address:

| Source | Accepted address | Use it when |
| --- | --- | --- |
| arXiv | `https://arxiv.org/abs/<id>`, without a version | the paper is on arXiv |
| Conferences and journals | a page on `openreview.net`, `openaccess.thecvf.com`, `aclanthology.org`, `proceedings.mlr.press`, or `proceedings.neurips.cc` | the paper is not on arXiv |
| The authors' repository | a file page, `https://github.com/<owner>/<repo>/blob/<revision>/<file>` or the same form on `huggingface.co` | the authors publish the document only there |

`doi.org` is not accepted, because it forwards the reader to another site. When the authors
publish only on a site the table lacks, add the site to the `paper_url` pattern in
`schemas/model.schema.json` and to this table in the same pull request.

No fingerprint reads `paper_url`, so adding or changing it recompiles and benchmarks
nothing. A page under `reference_metrics` is the source of a score and can be a different
publication.

### License

`license` records the license of the source model:

```yaml
license:
  spdx: Apache-2.0
  redistribution: allowed
  attribution: Derived from microsoft/resnet-50 and distributed under Apache-2.0.
```

- `spdx` is an ID listed in [`artifact-browser/licenses.json`](../artifact-browser/licenses.json): an SPDX
  identifier, or a `LicenseRef-` ID for a license SPDX does not list.
- `redistribution` is `allowed`, `restricted`, `prohibited`, or `unknown`.
  Publication refuses a package marked `prohibited` or `unknown`.
- `attribution` is the credit line the model page shows.

Each entry there holds the license's `name`, a `summary` of what it
asks from someone who redistributes the model, and `downloadable`. The model
page shows the name and summary in its License section and offers the model's
downloads only when `downloadable` is `true`. A model whose license forbids
redistribution still compiles and benchmarks in CI, and its page shows **Not
available for download**. CI also publishes `downloadable` in the branch's catalog,
so that `sima-cli models download` can apply the same decision.

Read the license at the source model's repository before declaring it. When it
is not listed, add an entry, validated by
`schemas/licenses.schema.json`. `python -m pytest tests/test_licenses.py` fails
when a model declares an unlisted license. No fingerprint includes the license
or the license list, so a correction reruns nothing.

### License files in the package

A license that allows redistribution asks that its text, and for MIT and BSD
the authors' copyright line, travel with every copy. A downloadable ONNX model
therefore ships its upstream license inside every package, as a `license`
[resource](#packages-and-pipeline) installed under `licenses/`:

```yaml
resources:
  license:
    source:
      uri: https://raw.githubusercontent.com/ultralytics/ultralytics/f2d3aed634a5b0e4828024718d4a61ab2f83fb19/LICENSE
      sha256: 0d96a4ff68ad6d4b6f1f30f713b18d5184912ba8dd389f86aa7710db079abcb0
      size_bytes: 34523
    install_path: licenses/LICENSE
```

- Pin the license file of the source model itself, at the commit `upstream`
  names: the checkpoint's Hugging Face repository when it holds the file, or
  the authors' code repository as a GitHub raw file.
- When neither holds the file and the license is standard text with no
  authors' copyright line, such as Apache-2.0, pin that text from another
  repository and say so in a comment, as `resnet_50` does. Never borrow
  another project's MIT or BSD file: it names that project's authors.
- When the weights carry a second license, add one resource per license. The
  torchvision weights that timm republishes under Apache-2.0 ship
  `licenses/LICENSE` and `licenses/LICENSE-torchvision`.
- When the upstream has a `NOTICE` file, pin it the same way as
  `licenses/NOTICE`.
- A model whose license is `downloadable: false` offers no package and
  declares no license resource.
- The model's `performance.py` takes `--resources`, because the performance
  runner passes every model's resources, and reads nothing from it.

A resource is a compile input, so adding or changing a license pin recompiles
the model and remeasures it. LLiMa packages ship their deployment folder and
take no resources.

### Models SiMa.ai fine-tuned

When SiMa.ai fine-tuned the weights of a downloadable ONNX model, every package also says
so and credits the training data. Fine-tuning means training the original weights further.
Quantizing them without training is not fine-tuning. A customer who passes the
package on has neither the model page nor the checkpoint's repository. Keep these files
beside the weights in that repository:

| File | What it holds | When it is needed |
|---|---|---|
| `LICENSE` | the original model's license text, with its copyright line | always |
| `NOTICE` | the original model's name, link, authors, and license, the statement that SiMa.ai changed the weights, and the text of the original's own `NOTICE` file when it has one | always |
| `CREDITS.md` | the title, author, license, and link of each work in the training data whose license asks for attribution, such as CC-BY-4.0 | when the training data holds such a work |

One `license` resource installs them all from one commit:

```yaml
resources:
  license:
    source:
      repository: <owner>/<repository>
      revision: <full commit>
      files:
        LICENSE: {sha256: <SHA-256>, size_bytes: <bytes>}
        NOTICE: {sha256: <SHA-256>, size_bytes: <bytes>}
        CREDITS.md: {sha256: <SHA-256>, size_bytes: <bytes>}
    install_path: licenses
```

Set `upstream.derived_from` to the original model. In `license.attribution`, credit its
authors and say that SiMa.ai fine-tuned the weights.

### Build on demand

Optional top-level `build-on-demand` is a boolean, default `false`. Only a
model that LLiMa compiles sets it. When `true`, pushes validate the
model and publish its metadata but never compile or measure it. Manual
selection requires model and profile IDs. This field changes scheduling and
catalog metadata only; it is excluded from compilation fingerprints. See
[on-demand builds](adding-a-model.md#on-demand-builds).

## Conversion

`conversion` is optional. It names the upstream checkpoint that
`scripts/convert.py` exports to ONNX:

```yaml
conversion:
  source:
    uri: hf://models/owner/repo@0123456789abcdef0123456789abcdef01234567/checkpoint.pth
    sha256: 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef
    size_bytes: 123456
```

The checkpoint is a pinned Hugging Face file or, as a fallback, a file on
another approved host, such as a release file of a public GitHub repository.
[Pin every input](adding-a-model.md#3-pin-every-input) lists the approved forms.

A model that declares `conversion` must also provide `scripts/convert.py` and
`scripts/requirements-convert.txt`, which the **Vulcan Model Convert** workflow
runs through `scripts/run_model_conversion.sh` in a fresh Python environment.
The workflow publishes the converted files. Set `compilation.source: conversion`
to compile its latest matching output. See
[conversion artifacts](conversion-artifacts.md) for how to publish a conversion and
when to run it again.

`conversion.outputs` is optional and lists the files `convert.py` writes, such as
several ONNX graphs, or the `.json`, `.npy`, and `.npz` files the compile or an
application reads. The first name ends in `.onnx`. The others end in `.onnx`,
`.json`, `.npy`, or `.npz`, and none is `manifest.json`. It defaults to
`[model.onnx]`, and `compile.py` receives one `--model` per name. See
[publish other files](conversion-artifacts.md#publish-other-files).

## Compilation and sources

`compilation` names the one source the recipe compiles and its format:

```yaml
compilation:
  format: onnx
  source:
    uri: hf://models/owner/repo@0123456789abcdef0123456789abcdef01234567/model.onnx
    sha256: 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef
    size_bytes: 123456
```

The recipe is `scripts/compile.py` for `onnx` and `scripts/compile.sh` for
`huggingface`. A single-component model produces one component, `model`. A
multi-component model lists its components in run order:

```yaml
compilation:
  format: onnx
  source: {uri: ..., sha256: ..., size_bytes: ...}
  components: [backbone, decoder]
```

`entrypoint` names the package's public entrypoint when it is not `default`:
`generate` for Qwen and Gemma, `transcribe` for Whisper. Preprocessing,
postprocessing and surgery live in executable code, with application
instructions in the README. Tensor details come from Core execution plans
rather than a copied inventory.

A source is one file, as above, or a set of files with the `main_file` the
recipe opens. Files in one Hugging Face repository share its `repository` and
`revision`:

```yaml
source:
  repository: owner/repo
  revision: 0123456789abcdef0123456789abcdef01234567
  main_file: config.json
  files:
    config.json: {sha256: 1111111111111111111111111111111111111111111111111111111111111111, size_bytes: 1000}
    model.safetensors: {sha256: 2222222222222222222222222222222222222222222222222222222222222222, size_bytes: 2000}
```

A member's own `uri` overrides the shared repository and revision. Every
member is verified separately; the tool materializes the declared layout in a
content-addressed cache and passes the main file to the recipe.

A single file, and each member of a file set, may add `media_type`, the file's content
type. It defaults to `application/octet-stream`. In a file set it is part of the
source's identity, so changing it recompiles the model:

```yaml
files:
  config.json: {sha256: 1111111111111111111111111111111111111111111111111111111111111111, size_bytes: 1000, media_type: application/json}
```

## Datasets and calibration

Each stage pins the Dataset Registry archive it uses. A pin gives the
dataset `id`, `variant`, `sha256`, and `size_bytes`, and the archive goes by
its Registry source ID, `<id>-<variant>`. Calibration archives are
`calibrations` entries:

```yaml
calibrations:
- id: coco-2017-cal
  dataset: {id: coco-2017, variant: cal, sha256: 54c64d84…, size_bytes: 187510866}
```

A build profile that needs calibration names its entry with
`calibration_dataset`. The recipe receives the verified archive as
`--dataset`. Each component calibrates only when its parameters name
`calibration_samples`, and a later component calibrates on inputs the recipe
prepares from the earlier components' results. The first component need not
calibrate: in RF-DETR Nano's `w8a16_w16a16`, only the decoder calibrates. The
metadata records the archive on the profile's first component, so
`model-registry fetch-calibration --component` takes that component's ID.
Calibration prepares quantization ranges. It is not a quality measurement. See
[Datasets for local model development](datasets.md).

A component's `calibration_samples` parameter sets how many samples it
calibrates on. Keep it at 20 or fewer, because every sample adds compile time
to each build. For an ONNX model, validation checks that a declared sample
count is a positive integer. The recipe determines which components need data.

## Build profiles

A build profile is one variant users can select. It gives each component's
build parameters:

```yaml
build_profiles:
  w8a16_w16a16:
    calibration_dataset: coco-2017-cal
    components:
      backbone:
        parameters: {precision: w8a16, per_token: true}
      decoder:
        parameters: {precision: w16a16, calibration_bins: 2048, calibration_samples: 20}
```

The model's `compile.py` decides what each parameter does. In this RF-DETR
Nano profile, `per_token: true` gives each token's activations their own INT8
scale in the backbone's INT8-weight operations.

Compose the profile ID from the precision tokens in
[`naming-conventions.yaml`](../naming-conventions.yaml): one token per
component in component order, with a repeated token written once. Both
components W8A8 is `w8a8`. A W8A16 backbone followed by a BF16 decoder is
`w8a16_w16a16`, as above. Leave the target out of the ID. If two profiles of one model
would share an ID, append the first vocabulary tokens that tell them apart.
The Model Browser shows variant IDs in uppercase, while
`sima-cli models download --variant` takes the lowercase ID.

Each component's `parameters.precision` is its precision token, and the
recipe maps it to compiler settings. The target is `modalix`.

A profile may declare `benchmark_baseline: {model_id: gemma_4_e2b_it_textonly,
build_profile: w4a16}` to link to a normal-decoding build. Both references are
validated. This changes only its performance fingerprint; it neither compiles
nor benchmarks the baseline.

| Runner field | Values | Default | Access requirement |
| --- | --- | --- | --- |
| `runner_class` | `default`, `moderate`, `expensive`, `most-expensive` | `default` | Elevated classes require a sufficient Vulcan maximum-class grant. |
| `runner_market` | `spot`, `on-demand` | `spot` | On-demand requires an independent v3 `allow_on_demand: true` grant, including at default size. |

Both fields belong on the profile or a component binding, outside `parameters`.
Bindings inherit from the profile; prefer profile-level settings because all its
components compile on one runner. Effective markets must agree across that grouped
invocation. Neither field changes a compile fingerprint. `build-on-demand` is a
separate top-level scheduling flag, not a purchasing market. See [runner access
and approval](runner-class-requests.md) for eligibility, evidence and usage.

The recipe compiles a profile's components together in one compile
invocation, named after the profile.
[Define build profiles](adding-a-model.md#6-define-build-profiles) lists what the
recipe must write.

`model.yaml` names no compiler version.
[`deps/manifest.json`](https://github.com/sima-neat/models/blob/develop/deps/manifest.json)
pins the Model Compiler for every model.

Each compiled MPK is named after its model and variant:
`<model_id>_<profile_id>_mpk.tar.gz`, or
`<model_id>_<profile_id>_<component_id>_mpk.tar.gz` when the model has
several components. `scripts/compile.py` passes the name without
`_mpk.tar.gz` to the compiler as the model name, and CI rejects an
MPK with any other name. For example, RF-DETR's `w8a16_w16a16` profile
produces `rf_detr_nano_w8a16_w16a16_backbone_mpk.tar.gz` and
`rf_detr_nano_w8a16_w16a16_decoder_mpk.tar.gz`. The package and the browser and
CLI downloads all use this name.

## Packages and pipeline

Every build profile publishes one package, `default`, holding all its
components. An ONNX model's package is a deterministic
`<model_id>_<profile_id>_default.zip` holding the MPKs at its top level, one
for a single-component model. A single-component build published before
packages became ZIPs stays a bare `<model_id>_<profile_id>_mpk.tar.gz` until
its next compile.

An ONNX model lists pinned files that only the application needs, such as
CPU graphs, tokenizer tables or voice data, in `resources`. Pin
each resource like a source, but without `main_file`, because no recipe opens
a resource file. Give each resource its own `repository` and `revision`, even
when they match the compile source, so a resource can come from another
repository. Every package of the model installs each resource's files under
its `install_path`, and the package is then a ZIP even with one component:

```yaml
resources:
  supertone_runtime:
    source:
      repository: Supertone/supertonic-3
      revision: 724fb5abbf5502583fb520898d45929e62f02c0b
      files:
        onnx/text_encoder.onnx: {sha256: c7befd5e..., size_bytes: 36416150}
    install_path: supertonic-3
```

`model-registry validate` and `validate-models` hold each resource's source to
the rules of a compile source, before any compile runs. When a model's CPU code
must match its compiled graphs, as Supertonic's text encoder must match its
vector estimator, the model's build test checks that the two pins name the
same revision.

The compile lists supporting files from conversion, such as generated
tables, in `compile-outputs.json` under `runtime_files`. Each entry holds a `path`,
relative to the profile's output directory, and `sha256`. The package carries
each file at that path beside the MPKs. Changing a resource recompiles the
model. LLiMa packages ship their deployment folder and take neither.

CLIP and SigLIP ship `text_encoder/tokenizer.json` and
`text_encoder/token_embeddings.npy` as `runtime_files`. The conversion publishes
both, `compile.py` copies them unchanged, and the package carries them beside the
encoder MPKs. The
accuracy runner passes the profile's output directory as `--resources`. Accuracy
evaluation generates the class embeddings, so the package does not hold them.

BlueV3 also keeps unchanged upstream files in `runtime_files`. Its compile
checks the generated tables with the CPU graphs, voice and vocabulary from
the same conversion. The accuracy runner restores only `runtime_files`
beside the MPKs, so the set includes the English dictionaries and offline
recognizer. The compile also saves the two FP32 guidance predictions for
each step of a short prompt in `blue_v3/guidance.npz`. The accuracy script
checks the compiled batch against them before scoring. The package includes
the vocoder change notice in `licenses/NOTICE`. For a [standalone benchmark](benchmarking.md#benchmark-input),
extract the complete package.

A multi-component model can add `pipeline` so the model browser shows the
order its components run in. List each component once, in run order. Add a
`cpu` entry for each step the application runs on the CPU before, between, or
after the components, and describe what that step does:

```yaml
pipeline:
- {component: backbone}
- {cpu: Top 300 proposals}
- {component: decoder}
```

The browser reads `pipeline` only for display; the model's scripts run the
components.

## Quality and performance

Omit a section when its stage is not implemented. Each covers the whole
model, every component of a build profile together.

### `numerical_fidelity`

Computed by the compile recipe and written as `fidelity.json` beside the
profile's MPKs. CI publishes it with the package.

| Field | Meaning |
| --- | --- |
| `status` | `diagnostic`, `provisional`, or `ready`. |
| `dataset` | The Dataset Registry pin it compares on. |
| `selection` | `method: seeded_random_without_replacement`, with `seed`, `offset`, and `samples`. The recipe sorts the split's image names, shuffles them with `random.Random(seed)`, and takes `samples` names from `offset`. `samples` is 1 to 5, because the compile runs the source and the quantized graph, in the Model Compiler, on each one. Validation rejects more. |
| `outputs` | Output names of the model to compare. |

The report follows
[`numerical-fidelity.schema.json`](https://github.com/sima-neat/models/blob/develop/schemas/numerical-fidelity.schema.json).
The section is a compile input.

### `accuracy`

Measured on a DevKit by `scripts/accuracy.py` in the accuracy stage:

```yaml
accuracy:
  datasets:
  - {id: imagenet-2012, variant: val, sha256: 018bf95e…, size_bytes: 6666407650}
  build_profiles: [w8a8]
```

| Field | Meaning |
| --- | --- |
| `datasets` | Dataset Registry pins; the stage resolves each on the DevKit and evaluates the model on all of them in one run. Each goes by its source ID, such as `imagenet-2012-val`. A pin may add `samples`. |
| `datasets[].samples` | Optional. A positive whole number: CI has the script score that many samples of the dataset, drawn with `sample` from [`tools/model_inputs/subset.py`](../tools/model_inputs/subset.py), the same seeded draw for every model. A script whose evaluation protocol counts whole classes or pairs draws whole ones. DINO's `samples` is therefore a multiple of the 50 images in each ImageNet class, and `5000` scores 100 classes. A PyNeat `accuracy.py` takes one `--limit` for all its datasets, so every dataset that sets `samples` sets the same one, which `model-registry validate` checks. Keep it no larger than the smallest dataset the model evaluates, because the script stops with an error when a dataset holds fewer. Multi-dataset speech models are the exception: they clamp `--limit` to each dataset's size, so any smaller dataset that omits `samples` stays whole beside a capped larger dataset. An LLM or VLM gets `--limit <name>=<samples>` for each dataset, and a smaller `samples` answers a subset of the questions a larger one answers ([LLMs and VLMs](local-accuracy-development.md#llms-and-vlms)). Omitted, the script scores every sample its protocol scores, and CI fails an accuracy run that scores fewer. Set it when the full split would keep the benchmark job past its limit: 45 minutes for a compiled model, and 4 hours for each accuracy dataset of an LLM or VLM, as `benchmark-job` in `tools/model_registry/cli.py` sets. Changing it measures accuracy again. |
| `build_profiles` | Optional; the profiles measured. Omitted, every profile is measured. |

The metrics each dataset's result must hold come from
`datasets/<registry id>.yaml` for the model's `tasks`; see [Required accuracy
metrics](datasets.md#required-accuracy-metrics). Metric names come from
[`tools/model_report/metrics.json`](../tools/model_report/metrics.json).
`tests/tests.yaml` supplies the expected values per build profile and dataset;
a missing expected measurement fails.

### `performance`

Measured on a DevKit by `scripts/performance.py` in the performance stage:

```yaml
performance: {}
```

The optional `build_profiles` selects the measured profiles, as for `accuracy`.
The optional `scope` is `model` by default: one measurement of the whole model, from
the input to the final predictions ([what one sample
covers](benchmarking.md#what-one-sample-covers)). A pipeline of several components, such
as RF-DETR, also reports each component alone. Independent encoders declare:

```yaml
performance:
  scope: components
```

Each component then has separate metrics, workload, telemetry and execution
statistics in the report's `components` map, with no combined metrics. Both
scopes write one report per build profile. Core reports must hold the metrics
[`metrics.json`](../tools/model_report/metrics.json) marks `required`, and a speech recognition report `rtfx`, average latency, and average SoM power in their place. Decoder selection and measurement settings stay in the script, which
customers can copy and run with PyNeat; YAML does not duplicate them.

LLMs and VLMs use [MoLE workloads](benchmarking.md#llima-text-and-image-performance)
with TTFT and token rates. A model whose build profiles declare a
`benchmark_baseline` may measure a seeded random subset of each speculative
benchmark dataset instead of every prompt:

```yaml
performance:
  samples:
    text: 50       # prompts per text dataset
    image: 25      # prompts per image dataset; omit to measure every image prompt
```

`text` is required. The baseline measures the same prompts. Omitted, both
deployments measure every prompt. Changing it measures
that model's performance again.

See [Accuracy and fidelity](local-accuracy-development.md) and [DevKit
performance](benchmarking.md) for the scripts and reports, and [what a change
reruns](adding-a-model.md#9-know-what-a-change-reruns) for how each section
feeds the fingerprints.

## Reference metrics

`reference_metrics` lists reference scores for these weights. Each entry has an
`origin`:

- `baseline`: what the source model scores on the package's own inputs,
  measured on a host by the model's `scripts/baseline_accuracy.py` from the
  verified conversion output, the pinned source graph, or for a deployment folder the
  pinned checkpoint ([baseline](local-accuracy-development.md#baseline)). An ONNX
  model runs in FP32. An LLM or VLM runs its original checkpoint in BF16
  ([GenAI baseline](local-accuracy-development.md#genai-baseline)).
  Copy the entry from a reviewed `reference-metrics.yaml`. Each ONNX model
  that declares `accuracy` needs one per dataset, as its only reference score. Record the precision and protocol in `conditions`.
- `published` (the default): scores the source model's authors published,
  copied by hand from a pinned page. They are engineering diagnostics of
  conversion, surgery or runtime differences: the model browser never shows them,
  and an ONNX model's checks never use them.

Match the deployment's protocol when possible. When a baseline uses a different one,
such as OpenAI beam decoding beside a greedy deployment, set `accuracy_gate` as the table
below describes. Baseline measurement is a separate manual step. Editing the script
does not trigger compilation or a DevKit benchmark.

The model page shows each measured score with its difference from the baseline on
the same dataset, and no difference when the dataset has no baseline. The developer
UI also lists the baseline entries under **Baseline**. When no build has an accuracy
report yet, the page shows the baseline scores on their own. Each entry has:

| Field | Meaning |
| --- | --- |
| `origin` | `published` or `baseline`; `published` when left out. |
| `source` | For a published entry: HTTPS URL of the page that prints the scores, pinned to a commit or revision. |
| `script` | For a baseline, the script that measured it: `scripts/baseline_accuracy.py`. |
| `dataset` | `id` and `split` of the evaluation set, such as `{id: coco-2017, split: val}`. |
| `conditions` | How the scores were measured, such as input size, preprocessing, and precision. |
| `note` | Optional caveat a reader needs, such as a split the source does not name. Required when `accuracy_gate` is `false`. |
| `accuracy_gate` | Optional boolean, `true` when omitted. Set `false` (with a `note` and code owner approval) only when the reference uses a different protocol from the deployment and should display without gating the 8% reference check. |
| `metrics` | A map from accuracy metric names to values, in each metric's unit from `tools/model_report/metrics.json`. |

```yaml
reference_metrics:
- source: https://huggingface.co/Ultralytics/YOLO26/blob/<revision>/README.md
  dataset: {id: coco-2017, split: val}
  conditions: 640x640, NMS-free one-to-one head
  metrics: {coco_keypoint_map: 0.572, coco_keypoint_ap50: 0.833}
- origin: baseline
  script: scripts/baseline_accuracy.py
  dataset: {id: coco-2017, split: val}
  conditions: FP32 ONNX Runtime, 2346 samples, 640x640 letterbox, top 300, threshold 0.001, no NMS
  metrics: {coco_keypoint_map: 0.5686643751875842, coco_keypoint_ap50: 0.8249793130054385}
```

The example shows two of the baseline metrics YOLO26n Pose records.

Metric names are accuracy metrics from `tools/model_report/metrics.json`, the
names `accuracy.py` reports, and every value is in its metric's unit. Record
only numbers the source or the script prints, not values derived from them. Two
entries of one origin may not give the same metric for the same dataset. A
baseline names one of the model's `accuracy` datasets, and a dataset has at most
one baseline. A baseline appears
beside a measured score only when both name the same dataset `id`. The field
feeds no fingerprint, so editing it reruns nothing. `model-registry validate` and
the DevKit accuracy test compare each build profile's accuracy with it, as
[comment out a variant far below its reference score](adding-a-model.md#comment-out-a-variant-far-below-its-reference-score)
describes. The matched baseline on a dataset is that comparison's reference. An
ONNX dataset without a recorded baseline has no 8% check until one is recorded.
A model that is not ONNX, such as a deployment folder, still falls back to the
published score for the evaluated split until it has a baseline. The model browser
shows only measured baselines.

For a model that is not ONNX, when a published entry scores a metric the package
measures on the same dataset `id` but comes from a different test, such as other
preprocessing or another protocol, comment it out so that the fallback does not
compare the two. Put it after
`reference_metrics`, under the line
`# The published table, kept for reference and not shown:` and a commented
`# reference_metrics:` line, and say why in the comment above `reference_metrics`. When no
comparable published score remains for that dataset, keep or add its
`baseline` entry ([baseline](local-accuracy-development.md#baseline)), so that the accuracy check
keeps a reference.

## Validation

Run both checks from the repository root:

```bash
model-registry validate models/<model-id>
model-registry validate-models --repository .
```

Validation proves that the source-controlled contract is coherent. Developers
must still compile and measure every supported build locally before submitting
it.


## LLiMa checkpoint and deployment formats

A Hugging Face model uses `compilation.format: huggingface` and the
conventional `scripts/compile.sh`. Its source is a file set with `config.json`
as `main_file`. Declare the public `entrypoint: generate` or `transcribe`
separately; do not copy prompt/image/text tensor inventories into YAML. A
complete LLiMa deployment is one component, `model`, including its vision
encoder when present.
For speculative decoding, the source file set includes target and draft files
under their existing checkpoint folder names. `main_file` names the target's
nested `config.json`, and `parameters.draft_model_path` selects the draft folder.
Each deployed checkpoint retains its own `devkit/` and `elf_files/` folders.

The compiled component is a `deployment/` folder with a sibling
`deployment-manifest.json`. The manifest lists each deployment file's `path`,
`artifact` name, `sha256`, and `size_bytes`. The package is that folder, delivered
as individual files with `manifest.json` at its root. No LLiMa build produces a ZIP.
CI rejects a deployment file larger than 5 GiB.
[LLiMa language and vision-language models](adding-a-model.md#llima-language-and-vision-language-models)
describes the recipe and how to check a deployment folder.
