# Concepts

This page defines the terms the other pages use, starting with the ones you meet first
when you reproduce or add a model. Look here when a page, a script, or a CI message uses a name
you do not know. Each example comes from
[`models/resnet_50`](../models/resnet_50/model.yaml).

Two tools appear in every definition. The Model Compiler turns an ONNX model into the
file a board runs. A Modalix DevKit is the board that runs the compiled model.

## Model

A model is one folder under `models/`, and the folder name is the model ID. Its
`model.yaml` declares the model, and its `scripts/` folder holds the code that converts,
compiles, and measures it.

Example: `models/resnet_50` is the model with the ID `resnet_50`. The Model Browser shows
it under its `display_name`, ResNet-50.

## Build profile

A build profile is one named way to compile a model. `model.yaml` lists the build
profiles under `build_profiles`, and each sets the parameters its components compile
with, such as the precision.

Example: `resnet_50` has three build profiles. `w8a8` stores weights and activations as
8-bit integers (INT8). `w8a16` keeps INT8 weights and stores activations in BF16, a 16-bit
float format. `w16a16` uses BF16 for both. The model page shows one tab per build
profile, such as **W8A8**.

## Build

A build is one build profile of one model. It compiles in one compile invocation, which
has the same name as the build profile.

Example: `resnet_50` has three builds, one per build profile. The scripts name the `w8a8`
build with `--build-profile w8a8`, and the compile invocation takes the same name.

## Stage

A stage is one step a build passes through. There are three: `compile`, `performance`,
and `accuracy`. Every build compiles. The performance and accuracy stages run when
`model.yaml` declares them.

| Stage | Where it runs | Model script | What it produces |
| --- | --- | --- | --- |
| compile | Model Compiler | `scripts/compile.py` | one [MPK](#mpk) per [model component](#model-component), plus `fidelity.json` when `model.yaml` declares `numerical_fidelity`, a comparison of the quantized graph's outputs, run in the Model Compiler, with the original's |
| performance | Modalix DevKit | `scripts/performance.py` | a model report with the performance of the whole model |
| accuracy | Modalix DevKit | `scripts/accuracy.py` | a model report with the accuracy on each declared dataset |

A model that LLiMa compiles, such as an LLM, a VLM or Whisper, uses `scripts/compile.sh`
instead, and its compile stage produces a deployment folder instead of MPKs.

Example: `resnet_50` declares `performance` and `accuracy` in `model.yaml`, so each of its
builds passes through all three stages.

## Inference

Inference runs a compiled model on input and returns a prediction. When a model
provides `scripts/inference.py`, you can [try one input](getting-started.md#run-inference-on-one-image)
or import the class in your application. Each class takes one unzipped
[model package](#model-package). A command that uses two models, such as
[image matching](getting-started.md#match-two-images), takes both package
folders in execution order. Keep the component archives compressed. Running the example creates no stage or model report.

The model class owns preprocessing, execution and decoding. In
[YOLO26n](getting-started.md#how-a-model-produces-a-result), the example and
both benchmarks use the same class defaults. Each caller chooses its inputs
and what to do with the predictions. Performance repeats a fixed frame for
timing. Accuracy scores predictions across the dataset. An application can
filter the results for display.

`infer()` is synchronous: it waits for the result of one input before it returns.
To process several inputs, open the class once and call `infer()` in a loop, as the
[YOLO26n example](getting-started.md#run-several-frames) shows. An accuracy script may
overlap independent samples on the class's components, but it scores the same
predictions ([schedule predictions](local-accuracy-development.md#schedule-predictions)).

## Benchmark

The benchmarks are the performance and accuracy stages. Both run on a DevKit and measure
a compiled build.

Example: the benchmarks of the `resnet_50` `w8a8` build are a performance run and an
accuracy run on the dataset `imagenet-2012-val`.

## Model component

A model component is a separately compiled part of a model. A model with one component
names it `model`. A model with several components lists them in `model.yaml` in the order
they run.

Example: `resnet_50` has the one component `model`. By contrast, `rf_detr_nano` has two,
`backbone` and `decoder`.

## MPK

MPK is the file format of a compiled model component: a `.tar.gz` archive that a DevKit
loads and runs. The compile stage writes one MPK per model component.

Example: the `w8a8` build of `resnet_50` compiles to `resnet_50_w8a8_mpk.tar.gz`.

## Model package

A model package is what a build profile ships. It is one ZIP file with the MPK of each
model component and the supporting files an application needs, such as the license file
that `model.yaml` pins under `resources`. The package of a model that LLiMa compiles is its
deployment folder instead. The download on a model page is the model package of the selected build
profile.

Example: the package of the `w8a8` build is `resnet_50_w8a8_default.zip`. It holds
`resnet_50_w8a8_mpk.tar.gz` and the license file `licenses/LICENSE`.

## Conversion

Conversion makes the official model ready for the compiler. It exports the official
checkpoint to ONNX, the format the compile stage reads, and rewrites the graph with the
model's `scripts/surgery.py` when the compiler needs a rewrite. The model's
`scripts/convert.py` does it, started by `scripts/run_model_conversion.sh`. A model needs
no conversion when its `model.yaml` pins an ONNX file that compiles as it is.

Example: `resnet_50` has no conversion. Its `compilation.source` pins `onnx/model.onnx`
from a Hugging Face repository, with the file's SHA-256 and size.

## Calibration

Calibration runs sample inputs through the model so that the compiler can choose value
ranges for quantization. INT8 activations need them. Some 16-bit builds calibrate too, such as
NetVLAD's `w16a16`. `model.yaml` pins each calibration dataset under
`calibrations`, and a build profile names the one it uses.

Example: the `w8a8` build profile of `resnet_50` sets
`calibration_dataset: imagenet-2012-cal` and `calibration_samples: 20`. The `w8a16` and
`w16a16` build profiles use no calibration dataset.

## Quantization

Quantization converts the floating-point ONNX model into the formats the build profile
names, such as INT8 or BF16, during the compile stage. The model's `scripts/quantize.py`
gives the compiler's settings for each precision the model supports. When a build profile
keeps some operations at a higher precision than the rest, as SegFormer B0's `w8a8_mixed`
keeps attention, normalization and GELU in BF16, the same module marks them on a copy of
the ONNX, and the ONNX that conversion wrote stays unchanged.

Example: for the `w8a16` build profile of `resnet_50`, the compiler keeps the weights in
INT8 and the activations in BF16. `resnet_50` marks no operations.

## Fingerprint

A fingerprint is a SHA-256 of every input that decides the result of a stage, such as the
source, the scripts, and the compiler version. CI reruns a stage only when one of its
inputs changed, which it detects from a changed fingerprint. A `sha256` field is
different: it is the SHA-256 of one file.

Example: a change to `models/resnet_50/scripts/performance.py` changes only the
performance fingerprint, so CI measures performance again without compiling. A change to
`compile.py` changes the compile fingerprint, so CI compiles again and then reruns both
benchmarks. [What a change reruns](adding-a-model.md#9-know-what-a-change-reruns) lists
the inputs of each fingerprint.

## Model report

A model report is the file `model-report.json` that a benchmark writes. A performance
report holds one number per metric under `metrics`. An accuracy report holds, under
`datasets`, the metrics measured on each dataset.
[`model-report.schema.json`](../schemas/model-report.schema.json) defines the format.

Example: the performance report of `resnet_50` holds `metrics.throughput_fps`. Its
accuracy report holds `top1_accuracy` and `top5_accuracy` for `imagenet-2012-val`.

## Metric

A metric is what a benchmark measures, with its unit and the direction that is better.
[`metrics.json`](../tools/model_report/metrics.json) names every metric a model report
may hold.

Example: `throughput_fps` counts inferences per second, and higher is better.
`top1_accuracy` is a ratio from 0 to 1, and higher is better.

## Measurement

A measurement is one measured value of a metric, for one build.

Example: `models/resnet_50/tests/tests.yaml` records 1508.0 as the expected
`throughput_fps` of the `w8a8` build. That number is a measurement of the metric
`throughput_fps`.

## Reference score

A reference score is the accuracy of the source model before compilation, which
`reference_metrics` in `model.yaml` records. For an ONNX model it is the FP32 baseline
that `scripts/baseline_accuracy.py` measured on the package's own inputs and a person
reviewed (`origin: baseline`). For an LLM or VLM the same script measures the original
checkpoint in BF16 ([GenAI baseline](local-accuracy-development.md#genai-baseline)).
The [reference check](adding-a-model.md#comment-out-a-variant-far-below-its-reference-score)
allows up to 8% degradation on the primary metric. For example, a score of 50% may
drop to 46%, while an error of 0.50 may rise to 0.54. Validation checks the expected
value. The DevKit accuracy test checks the measured value.

The Model Browser shows only measured baselines. Scores the authors published
(`origin: published`) help diagnose conversion, surgery or runtime differences.
Only a non-ONNX model can fall back to a published score for the evaluated split
when it has no baseline.

The separate regression check compares each measured accuracy metric against the
build's own DevKit expectation in `tests/tests.yaml`. It allows up to 5% degradation.

Example: `yolo26l` records a baseline `coco_map` of 0.5287 on COCO val2017. Its
`w16a16` build expects 0.5294 in `tests/tests.yaml`, so it passes both checks.

## Representative model

A representative model is a model that
[`representative-models.yaml`](../representative-models.yaml) lists. CI builds and
benchmarks the representative models on every push, and every other model when a change
touches it ([which models a push builds](contributing.md#which-models-a-push-builds)).

Example: the file lists `resnet_18` and not `resnet_50`. A push to your branch that changes
only shared code therefore builds `resnet_18`, and `resnet_50` keeps its previous build.

## On-demand build

An on-demand build belongs to a model that sets `build-on-demand: true` in `model.yaml`.
CI checks such a model on every push, but compiles and benchmarks it only when a
maintainer starts the build for chosen build profiles. Only a model that LLiMa compiles
sets it: an LLM, a VLM, or Whisper. [Promote a model](model-promotion.md) describes how
such a build becomes available for download.

Example: `resnet_50` does not set the field, and its default is `false`. CI therefore
compiles and benchmarks its builds without a request, when a push builds the model.
