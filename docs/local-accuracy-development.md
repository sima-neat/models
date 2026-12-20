# Accuracy and fidelity

`model.yaml` declares two kinds of quality evidence for a build profile's
whole model:

| Section | Question it answers | Measured by | Stage |
| --- | --- | --- | --- |
| `numerical_fidelity` | Does the quantized graph produce the same numbers as the source model? | `scripts/compile.py` | compile |
| `accuracy` | How well does the compiled model do its task? | `scripts/accuracy.py` on a DevKit | accuracy |

Fidelity is a numerical diagnostic, not task accuracy. Neither is calibration:
calibration data feeds quantization and proves nothing about quality.

Complete [Datasets for local model development](datasets.md) first. Fidelity
and accuracy datasets resolve through Dataset Registry and need working
Artifactory access.

## Compile-time fidelity

`numerical_fidelity` asks the recipe to compare every build profile's quantized
graph, run in the Model Compiler, with the ONNX source. The MPK does not run in
this measurement. The recipe compares on a fixed sample of a registered dataset:

```yaml
numerical_fidelity:
  status: diagnostic
  dataset: {id: imagenet-2012, variant: cal, sha256: e6c18b28…, size_bytes: 112710756}
  selection: {method: seeded_random_without_replacement, seed: 42, offset: 0, samples: 5}
  outputs: [logits]
```

`dataset` pins a Dataset Registry archive, `outputs` names outputs of the model, and
`status` is `diagnostic`, `provisional`, or `ready`; see
[`numerical_fidelity`](metadata-schema.md#numerical_fidelity). The section is
a compile input: changing it recompiles the model's builds.

`scripts/run_model_compilation.sh` resolves the dataset with
`model-registry fetch-fidelity-dataset` and passes it to the recipe as
`--fidelity-dataset`. The recipe selects the declared samples, runs the
reference and the candidate, and writes `fidelity.json` in the profile's
output directory, beside the component directories.

The report follows
[`numerical-fidelity.schema.json`](https://github.com/sima-neat/models/blob/develop/schemas/numerical-fidelity.schema.json).
For each declared output it records cosine similarity, normalized RMSE, and
mean and maximum absolute error. The profile's `default` package carries the
report, and CI publishes it with the build. A build must write the report when
`model.yaml` declares `numerical_fidelity`, and must not write one when it
does not. CI rejects the package otherwise.

## Accuracy on the DevKit

Use DevKit accuracy when a task metric needs the model's own decoding and
scoring, such as top-1 accuracy for a classifier or COCO mAP for a detector.
The model's `scripts/accuracy.py` runs every compiled MPK of a build profile
on a DevKit with PyNeat, on each dataset `accuracy` names:

```yaml
accuracy:
  datasets:
  - {id: imagenet-2012, variant: val, sha256: 018bf95e…, size_bytes: 6666407650}
```

Each `datasets` entry pins a Dataset Registry archive, which goes by its
source ID, here `imagenet-2012-val`. The metrics the report must hold come from
`datasets/<registry id>.yaml` for the model's `tasks`; see
[Required accuracy metrics](datasets.md#required-accuracy-metrics).
Without `build_profiles`, every build profile is measured; see
[`accuracy`](metadata-schema.md#accuracy). Record the source model's published
scores in the top-level [`reference_metrics`](metadata-schema.md#reference-metrics),
not in `accuracy`, so the model page shows them before the first DevKit run.

Optional `scripts/requirements-accuracy.txt` pins extra wheels. They install
into a separate folder beside PyNeat's environment, never into it.

### The accuracy script

`scripts/accuracy.py` receives:

- `--mpk <component>=<path>` once for each component, `model=<path>` for a
  single-component model;
- `--dataset <source id>=<directory>` for each dataset `accuracy` pins, the
  extracted archive;
- `--resources <directory>` when the compile declares supporting `runtime_files`,
  the verified profile root with the same relative asset paths as the package;
- `--output <directory>`; and
- `--limit <samples>`, optional, the number of samples to score.

It scores the whole model on each dataset and hands the scores to
`tools/model_report`, keyed by the dataset source IDs. When the application
and benchmarks share a pipeline, score the predictions the model class returns
with its default settings: the predictions its synchronous `infer()` returns.
[YOLO26n](getting-started.md#8-measure-accuracy) runs each original RGB image
through the class and maps the results to COCO rows. Native BoxDecode already
returns coordinates in image pixels. Applying the inverse resize again would
move the boxes.

RF-DETR Nano also takes the original RGB image. Neat stretches it to 384×384
and applies ImageNet normalization. `RfDetrNano.infer()` returns corners in
original image pixels and COCO category IDs. Convert the corners to
`x, y, width, height` and keep the IDs unchanged. To reproduce an older score
that used Pillow for resizing, use the scripts from that revision.

DETR ResNet-50 returns COCO category IDs directly. YOLO-World S returns
indices into the prompt list. Encode the 80 COCO category names in order of
category ID once and map each predicted index back to the corresponding ID.
Keep the saved BF16 prompt archive for the independent FP32 detector run.

DETR ResNet-50 and SegFormer B0 keep the Pillow RGB reader used in their
earlier evaluations. Their standalone examples use OpenCV. Both readers
ignore EXIF rotation. When checking a JPEG for exact agreement, compare
the decoded RGB pixels before comparing inference results.

SegFormer B0 returns a 1280×720 class map by default. Align it to each label
image with nearest-neighbor sampling before counting pixels. Interpolating
class indices would introduce labels that the model never predicted. The FP32
script resizes logits before choosing the highest-scoring class. These two
orders of operations can give different predictions near boundaries.

In [ResNet-18](../models/resnet_18/scripts/accuracy.py), `main()` opens the
verified package once. The script's `predict()` prepares images on CPU workers
and queues the tensors on the class's configured model. It counts top-1 and
top-5 hits in sample order. Its `save_report()` writes the scores, sample
counts and prediction time to `model-report.json`.

```python
from inference import Resnet18
from model_inputs.package import model_package

labels, names, available = load_dataset(args.dataset_dir, args.limit)
mpk = parse_mpks(args.mpk)
with model_package("resnet_18", {"model": mpk}) as package:
    with Resnet18(package) as model:
        metrics, seconds = predict(model, args.dataset_dir, names, labels)

save_report(args, metrics, len(names), available, seconds)
```

### Schedule predictions

```text
verified model package (--mpk, --resources)
  └─ model class from inference.py, with its defaults
       └─ its configured component handles and existing operations
            ├─ infer()         one input, synchronous: applications and examples
            ├─ accuracy.py     bounded CPU prefetch in sample order
            │                    → push() / pull() on runners built from those handles
            │                    → results in sample order → the model's own metrics
            └─ performance.py  its own timed passes, unchanged by accuracy work
```

An accuracy script may overlap reading and preparing the next samples, device
execution and scoring. Scheduling changes how long the run takes, never what
it scores:

- Prefetch in sample order on a small worker pool and limit how many samples
  wait. Keep each prepared buffer alive until the model consumes it.
- To queue independent samples, build the runner from the class's configured
  component and use the class's existing operations to prepare inputs and
  decode outputs. A second `pyneat.Model`, rebuilt options or a copied decoder
  would score a graph the package does not run.
- Pair each result with its sample ID and conversion context, and compare the
  queued predictions with `infer()` on a short run. Fail on a rejected push or
  a missing result. Close input after the final push, drain the remaining
  outputs and close runners on every exit. Copy any output another thread reads.
- Stateful models keep their order. Speech calls `transcribe()` once per
  recording with fresh state. Only reading the next recordings may run ahead.
- When a queue would copy substantial model logic, share mutable state or add
  code without a measured gain, call `infer()` in sample order and say why in
  the script.

Score every sampled ID, including samples with no prediction, keep the error
checks and the existing timing fields in `details`. Set `RunOptions.queue_depth` for a queued
runner. The default overflow policy blocks until space is available.
`pull()` returns no tensors
both at the end of the stream and on a timeout, so count results against
pushed samples. [YOLO26n](../models/yolo26n/scripts/accuracy.py) queues
independent frames. [SuperPoint Open](../models/superpoint_open/scripts/accuracy.py)
keeps feature extraction synchronous and scores each pair on the CPU while
the next image runs.

How the script evaluates each dataset is up to the model. It lists the
population its evaluation protocol scores in a fixed order and passes it to
`sample` from [`tools/model_inputs/subset.py`](../tools/model_inputs/subset.py)
with `--limit`. Without a limit, `sample` returns the whole population. With
one, it returns that many, drawn with the same fixed seed for every model, so
`model.yaml` declares each subset a published score covers. A protocol that
counts classes or pairs passes those to `sample` and scores each drawn one
whole. Every score is
named as an accuracy metric in
[`tools/model_report/metrics.json`](../tools/model_report/metrics.json) and
given in that metric's unit: a ratio from 0 to 1 for most metrics, a
nonnegative ratio without an upper bound for `abs_rel`, `wer`, `wer_as_written` and `cer`, a percentage from 0 to 100
for `d1_all`, and pixels for `epe`. Each dataset's
result must hold every metric its requirements file lists for
the model's tasks. Other known accuracy metrics are allowed. Pass `--limit`
yourself for a quick local check on a subset.

The script prints progress with `log()` from `model_report`, which writes to standard
error. It prints one JSON line with the scores as the last line of standard output.

Report the population you draw from in `available_samples` and the number
you scored in `evaluated_samples`. Without [`accuracy.samples`](metadata-schema.md#accuracy),
CI expects the two counts to match. When a model declares a sample count, CI
passes it as `--limit`. ONNX models must score exactly that many samples
without exceeding the population. Speech models that score multiple datasets
use the whole split when it has fewer recordings than the limit. Deployment
tests handle recordings that exceed the input window separately.

[Parakeet TDT](../models/parakeet_tdt_0_6b_v3/scripts/accuracy.py) scores
both datasets with the same open model. This example takes the extracted
model package, a mapping from dataset names to directories and an optional
limit. It caps the sample separately for each dataset.

```python
from inference import ParakeetTdt_0_6b_V3
from model_inputs import fleurs, librispeech, subset
from model_report import speech_accuracy, speech_error_rates, speech_timing

readers = {"fleurs-en-us-test": fleurs, "librispeech-val": librispeech}
with ParakeetTdt_0_6b_V3(model_package_dir) as model:
    transcribe = speech_timing.timed_transcribe(model.transcribe)
    results = {}
    for name, dataset in datasets.items():
        reader = readers[name]
        available = reader.recordings(dataset)
        recordings = subset.sample(available, None if limit is None else min(limit, len(available)))
        audio = (reader.read_audio(dataset, recording) for recording in recordings)
        transcripts, seconds = speech_accuracy.transcribe_recordings(transcribe, audio, total=len(recordings))
        references = [recording.transcription for recording in recordings]
        results[name] = speech_error_rates.error_rates(references, transcripts, "en")
```

The class starts each recording
with fresh state and yields cumulative text. The wrapper times each step.
A `Step` holds
the text so far and the seconds the whole step took. When the model can time
its stages apart, it also holds the seconds of the step's audio features,
encoder call, and decoding. The performance stage reports these times. A model
behind a server, such as Whisper, times only the whole step. The last step's
text is the recording's transcript.
[`tools/model_inputs/fleurs.py`](../tools/model_inputs/fleurs.py) and
[`tools/model_inputs/librispeech.py`](../tools/model_inputs/librispeech.py) read
the recordings in filename order, `subset.sample` draws the `--limit` sample,
[`tools/model_report/speech_accuracy.py`](../tools/model_report/speech_accuracy.py)
runs them, and
[`tools/model_report/speech_error_rates.py`](../tools/model_report/speech_error_rates.py)
scores the transcripts.

`wer` and `cer` normalize both texts for the spoken language first. English
uses Whisper's normalizer, the one published English error rates are commonly
scored with: "15" matches "fifteen", "it's" matches "it is", and "travellers"
matches "travelers". Unlike Whisper's, it keeps the words inside brackets, which
FLEURS speakers read aloud. LibriSpeech's references are upper case without
punctuation and with numbers written as words, so they match a model's text
after the same normalization. Any other language uses a plain rule: Unicode NFKC,
lowercase, punctuation and symbols replaced by spaces, and whitespace collapsed.
`wer_as_written` applies the plain rule in every language, so "15" and "fifteen"
count as an error there. A published score is comparable only when its source
used the same normalizer.

A rate is a corpus total, the edits of every recording over the reference words
of every recording, and can exceed 1 when a model inserts many words.
`char_error_rate` scores characters with whitespace removed, for languages
written without spaces. Strip the model's own special tokens, such as a language
tag, before scoring. A model whose accuracy datasets require `wer`,
`wer_as_written` or `cer` hashes these shared modules (`SPEECH_ACCURACY_TOOLING`)
into its accuracy fingerprint, so a change to one of them reruns only those
models.

### Run it on a DevKit

`scripts/run_model_accuracy.sh` runs the stage the way CI does, against the
output of `scripts/run_model_compilation.sh`:

```bash
REGISTRY_PYTHON=<python with model-registry and dataset-registry> \
PYNEAT_PYTHON=~/pyneat/bin/python \
  scripts/run_model_accuracy.sh models/<model-id> <build-profile> <compile-output-root> <result-directory>
```

`<compile-output-root>` holds `<model-id>/<build-profile>/compile-outputs.json`
and the MPKs it lists. The script does this:

1. It unpacks each declared dataset into `DATASET_DIR`, by default
   `WORK_DIR/datasets`, with `scripts/unpack_benchmark_datasets.sh`
   ([benchmark input](benchmarking.md#benchmark-input)).
2. It lists each component's MPK with `model-registry model-component-mpks`.
3. It finds the build's supporting files with `model-registry
   model-runtime-directory`. When the compile declared `runtime_files`, it
   passes the verified profile root to `accuracy.py` as `--resources`.
4. It installs `requirements-accuracy.txt` beside PyNeat, in `WORK_DIR`, which
   it removes when it exits with the datasets unpacked there. The default
   `WORK_DIR` is a folder for this run under `/media/nvme/neat-tests/`, which a
   local run names `model-accuracy-local-1`. Set `WORK_DIR` before the command
   to use another folder.
5. It runs `accuracy.py` with `--dataset <source id>=<directory>` for each
   dataset, `--limit` when `model.yaml` sets `accuracy.samples`, and
   `PYTHONPATH` including `tools`. The script writes `model-report.json`, and
   the runner saves its output to `accuracy.log`.
6. It runs `model-registry check-report`, which validates the report against
   [`model-report.schema.json`](../schemas/model-report.schema.json), requires
   a result for exactly the declared datasets, each with its required metrics,
   and writes the board's installation to `environment.json`.
7. It runs `model-registry check-accuracy-samples`, which fails a run that
   scored part of a dataset without `accuracy.samples` or evaluated the wrong
   number of samples for an ONNX model, as [the accuracy script](#the-accuracy-script)
   describes.

`REGISTRY_PYTHON` needs the full `model-registry` tooling from this checkout
(`python -m pip install .`) and Dataset Registry, because the dataset
resolution and report checks are not in the author-only `model-registry`
package. It exits without running anything when the build profile is not
measured.

For a 500-image check, extract ImageNet on the DevKit. Copy the model folder,
`tools/model_report` and `tools/model_inputs` as in [Getting started](getting-started.md#6-copy-the-build-and-the-dataset-to-the-devkit).
From the folder containing `models/` and `tools/`, install the model's accuracy
dependencies and run

```bash
~/pyneat/bin/python -m pip install --no-deps --only-binary=:all: \
  --target site-packages -r models/resnet_50/scripts/requirements-accuracy.txt
export PYTHONPATH="$PWD/tools:$PWD/site-packages${PYTHONPATH:+:$PYTHONPATH}"
~/pyneat/bin/python models/resnet_50/scripts/accuracy.py \
  --mpk model=build/resnet_50/w8a8/model/resnet_50_w8a8_mpk.tar.gz \
  --dataset imagenet-2012-val=/media/nvme/datasets/imagenet-2012-val \
  --output results/accuracy --limit 500
```

Omit `--limit` for ResNet-50's full validation score. To reproduce a model
page result, match `accuracy.samples` in `model.yaml`. Check the conditions in
`reference_metrics` before comparing with the reference. It may use a different
subset or the whole split.
For another model, run its `accuracy.py --help` after the export for the arguments it takes.

### FP32 baseline

When no published score matches the package's setup, such as SuperGlue's 512
keypoints from a 640x480 image, the model page can show an FP32 baseline instead:
what the unquantized source model scores on the same inputs (and normally the same
protocol). Run the model's baseline script on a host. Check the samples,
preprocessing, decoding and scorer before attributing a score difference to
quantization. A shared scorer alone does not establish that the predictions
were produced the same way.

A new baseline is `scripts/baseline_accuracy.py`, as YOLO26 S, M, L and X have. It
runs the pinned conversion output with the same graph topology, sample IDs, inputs,
decoding rules and scorer as `accuracy.py`, with host operations standing in for Neat
kernels such as BoxDecode. It runs in FP32 with ONNX Runtime: on CUDA with TF32 disabled
when `onnxruntime-gpu` is installed, otherwise on the CPU. It needs no PyNeat. From
the repository root, with `$dataset` the extracted COCO val2017 directory:

```bash
scripts/run_model_conversion.sh models/yolo26s default build/yolo26s/onnx
python -m pip install -e '.[dev]' -r models/yolo26s/scripts/requirements-accuracy.txt
python models/yolo26s/scripts/baseline_accuracy.py --model-dir build/yolo26s/onnx \
  --dataset "coco-2017-val=$dataset" --output build/yolo26s/baseline --validate-only
python models/yolo26s/scripts/baseline_accuracy.py --model-dir build/yolo26s/onnx \
  --dataset "coco-2017-val=$dataset" --output build/yolo26s/baseline
```

`--validate-only` runs one selected image and writes nothing. The full run scores the
images `accuracy.py` scores, `accuracy.samples` of them or the whole split, and refuses an `--output` that already holds results. It writes:

- `reference.json`: the sha256 and provider of each graph, the package versions, the
  declared dataset, the sample counts and a sha256 of the image IDs, for review.
- `reference-metrics.yaml`: a candidate `reference_metrics` entry with
  `origin: baseline` and `script: scripts/baseline_accuracy.py`.

Review both before copying the entry into `model.yaml`: the graph sha256 against the
conversion output the builds compiled, the sample count against `accuracy.samples`, and the conditions.
The script never edits `model.yaml`. A GenAI model packaged as a deployment folder has
no graph to run; its baseline may run the pinned source checkpoint in the dtype its
authors evaluate, recorded in `conditions`.

Earlier models keep `scripts/fp32_baseline_accuracy.py` and its `fp32_baseline` entry.
The rest of this section covers those scripts, which take `--limit` instead of reading
`accuracy.samples`.

For Nemotron 320 ms, pass `--limit 1000` to the baseline script. For Parakeet
TDT 0.6B v3 and both Fluid Speech Pro modes, pass `--limit 2000`. These limits
select that many of the 2,939 LibriSpeech recordings and all 647 FLEURS recordings.

Some published baselines score more than the accuracy stage does. For RF-DETR Seg
Nano and Small, the published baseline scores all 5,000 COCO val2017 images, and the
accuracy stage scores a seeded sample of 2,000. For Nemotron 80 ms, the published
baseline scores all 647 FLEURS recordings, and the accuracy stage scores a seeded
sample of 200. Omit `--limit` to reproduce the published baseline. Pass the
`accuracy.samples` value as `--limit` to score the accuracy stage's sample.

SuperGlue Outdoor runs the converted graph with ONNX Runtime and reuses
scoring from `accuracy.py`. In a host environment with ONNX Runtime and the
model's accuracy dependencies installed, run from the repository root.
Set `dataset` to the extracted YFCC100M keypoints directory.

```bash
python -m pip install --no-deps -e .
python models/superglue_outdoor/scripts/fp32_baseline_accuracy.py \
  --onnx build/superglue_outdoor/onnx/model.onnx --dataset "yfcc100m-keypoints-val=$dataset" \
  --output fp32-baseline.json
```

Run it with the package versions `scripts/requirements-accuracy.txt` pins, because a new
release of an image library can change the resized pixels and move the score.

Copy its metrics into a `reference_metrics` entry with `origin: fp32_baseline`,
or `origin: baseline` for `baseline_accuracy.py`
([reference metrics](metadata-schema.md#reference-metrics)), and give the command and
its output in the pull request. When a published score in `model.yaml` comes from a
different test, keep it commented out with the reason, as
[reference metrics](metadata-schema.md#reference-metrics) describes. When the baseline uses a different decoding
protocol from the deployment (such as Whisper's OpenAI standard decoding beside
a greedy deployment), record that protocol in `conditions`, set
`accuracy_gate: false`, and explain the difference in `note` (which requires
code owner approval) so the score displays without gating the 8% reference
check. No stage runs the script and no fingerprint includes it, so adding or
editing it reruns nothing. An `fp32_baseline_accuracy.py` run on a local conversion need
not match the sha256 of the file Vulcan Model Convert published; `reference.json` records
the sha256 `baseline_accuracy.py` ran, so a reviewer can compare it.

### Report and publication

`model-report.json` follows
[`model-report.schema.json`](../schemas/model-report.schema.json): the stage,
the PyNeat version and build, and `datasets`, which gives for each dataset source
ID its evaluated split and sample counts, one number per metric, and free-form
`details`. The model, build profile, MPK digests, and board are not report
fields. CI records them when it publishes the report.

On the DevKit, `scripts/run_model_tests.sh` runs the model's
`tests/benchmark/test_accuracy.py` on the report, which compares each dataset's
metrics with the build profile's expected values for that dataset in
`tests/tests.yaml` ([set up
`tests/tests.yaml`](adding-a-model.md#set-up-teststestsyaml)). It also compares
them with the model's reference score for that dataset ([comment out a variant
far below its reference score](adding-a-model.md#comment-out-a-variant-far-below-its-reference-score)). CI then
publishes the report with the test outcome: `passed`, `failed`, or `skipped`.
A failed test still publishes the report, then fails the workflow run. See [CI
and registry publication](benchmarking.md#ci-and-registry-publication) for the
shared flow.

The model browser shows each dataset's result as a row of the
[Accuracy table](model-browser.md#the-model-page). The catalog and the Compare page
use the first declared dataset.
