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
on a DevKit with PyNeat, on each dataset `accuracy` names. An LLM or VLM runs
with MoLE instead ([LLMs and VLMs](#llms-and-vlms)):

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
[`accuracy`](metadata-schema.md#accuracy). Record reference scores in the top-level
[`reference_metrics`](metadata-schema.md#reference-metrics), not in `accuracy`. For an
ONNX model that is the measured [baseline](#baseline), which the model page shows
before the first DevKit run.

Optional `scripts/requirements-accuracy.txt` pins extra wheels. They install
into a separate folder beside PyNeat's environment, never into it.

### The accuracy script

`scripts/accuracy.py` receives:

- `--mpk <component>=<path>` once for each component, `model=<path>` for a
  single-component model, or `--deployment <directory>` for a model packaged as a
  deployment folder, such as Whisper;
- `--dataset <source id>=<directory>` for each dataset `accuracy` pins, the
  extracted archive;
- `--resources <directory>` when the compile declares supporting `runtime_files`,
  the verified profile root with the same relative asset paths as the package;
- `--output <directory>`; and
- `--limit <samples>`, optional, the number of samples to score. An LLM or VLM
  takes `--limit <source id>=<samples>` for each dataset instead.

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
Use the converted FP32 text encoder for the baseline. Earlier detector-only measurements used saved BF16 prompts.

DETR ResNet-50 and SegFormer B0 keep the Pillow RGB reader used in their
earlier evaluations. Their standalone examples use OpenCV. Both readers
ignore EXIF rotation. When checking a JPEG for exact agreement, compare
the decoded RGB pixels before comparing inference results.

SegFormer B0 returns a 1280×720 class map by default. Align it to each label
image with nearest-neighbor sampling before counting pixels. Interpolating
class indices would introduce labels that the model never predicted. The baseline
resizes logits to 1280×720 before choosing the highest-scoring class, then
aligns that class map to the label. Earlier scores resized logits directly to
the label dimensions, which can change predictions near boundaries.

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
with model_package("resnet_18", {"model": mpk}) as package, Resnet18(package) as model:
    metrics, seconds = predict(model, args.dataset_dir, names, labels)

save_report(args, VALIDATION_SPLIT, metrics, len(names), available, seconds)
```

`Resnet18` resizes and center-crops each image to 224×224 on the CPU with Pillow before Neat
normalizes it, so any ImageNet image size fits the class's default constructor.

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
you scored in `evaluated_samples`. When a dataset in `model.yaml` sets no
[`samples`](metadata-schema.md#accuracy), CI expects the two counts to match.
When it sets `samples`, an ONNX model must score exactly that many without
exceeding the population. PyNeat scripts take one `--limit` for all datasets, so
every dataset that sets `samples` sets the same count. Speech models cap that
limit at each dataset's size, so a smaller dataset that sets no `samples` is still
scored whole. MoLE takes a separate limit for each dataset
([LLMs and VLMs](#llms-and-vlms)). Deployment tests handle recordings that exceed
the input window separately.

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
after the same normalization. Japanese first writes digits as kanji numerals and
"%" as パーセント, so "15%" matches "十五パーセント" and a model that writes
numerals in kanji is not counted wrong against a reference that writes digits.
Its other choices between kanji, kana and Latin letters count as written. Any
other language uses a plain rule: Unicode NFKC, lowercase, punctuation and
symbols replaced by spaces, and whitespace collapsed. Japanese applies that
rule after rewriting digits and "%".
`wer_as_written` applies the plain rule in every language, so "15" and "fifteen"
count as an error there. A published score is comparable only when its source
used the same normalizer.

A rate is a corpus total, the edits of every recording over the reference words
of every recording, and can exceed 1 when a model inserts many words.
`char_error_rate` scores characters with whitespace removed, for languages
written without spaces. For such a language `error_rates` returns `cer` alone,
because its text marks no word boundaries, and the dataset's
`datasets/<id>.yaml` requires `cer` alone, as `datasets/fleurs-ja-jp.yaml` does
for FLEURS Japanese. A script that scores more than one language passes each
dataset's language to `error_rates`, and a model that takes a language prompt
runs each dataset with its own. Strip the model's own special tokens, such as a language
tag, before scoring. A model whose accuracy datasets require `wer`,
`wer_as_written` or `cer` hashes these shared modules (`SPEECH_ACCURACY_TOOLING`)
into its accuracy fingerprint, so a change to one of them reruns only those
models.

A text-to-speech model is scored by transcribing its audio. BlueV3 synthesizes
100 seeded FLEURS prompts, each distinct text once, and a Wav2Vec2 recognizer
on the CPU writes down what it hears. `wer` compares that transcript with the
prompt, so it holds the recognizer's errors too. Compare it only with the FP32
baseline of the same prompts, voice, seed and recognizer. It does not measure
how natural the voice sounds, so listen to a few clips as well.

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
   dataset, `--limit` when the datasets in `model.yaml` set `samples`, and
   `PYTHONPATH` including `tools`. The script writes `model-report.json`, and
   the runner saves its output to `accuracy.log`.
6. It runs `model-registry check-report`, which validates the report against
   [`model-report.schema.json`](../schemas/model-report.schema.json), requires
   a result for exactly the declared datasets, each with its required metrics,
   and writes the board's installation to `environment.json`.
7. It runs `model-registry check-accuracy-samples`, which fails a run that
   scored part of a dataset that sets no `samples` or evaluated the wrong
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
page result, match the dataset's `samples` in `model.yaml`. Check the conditions in
`reference_metrics` before comparing with the reference. It may use a different
subset or the whole split.
For another model, run its `accuracy.py --help` after the export for the arguments it takes.

### LLMs and VLMs

A model that LLiMa compiles and that generates text is scored with MoLE in place
of PyNeat. For models with an accuracy stage, `scripts/accuracy.py` passes
the datasets `model.yaml` declares to `evaluate` in
[`genai_accuracy.py`](../tools/model_report/genai_accuracy.py). It scores each
dataset in turn on the deployment's MoLE server on the DevKit and writes one
report. It scores these datasets:

| Dataset | Task | Metric |
| --- | --- | --- |
| `gsm8k-val`, the 1,319 GSM8K test questions | Zero-shot, in the model's chat template with thinking off: the question, then `Please reason step by step, and put your final answer within \boxed{}.` Up to 512 answer tokens. | `gsm8k_exact_match`: lm-eval's exact match on the last number of the answer, as its `flexible-extract` filter scores it, with a pattern that requires a digit, since lm-eval's also matches the `$$` around a boxed answer |
| `realworldqa-val`, the 765 RealWorldQA test questions | lmms-eval's `realworldqa` task through MoLE's image accuracy | `realworldqa_accuracy`: lmms-eval's exact match |
| `ifeval-val`, the 541 IFEval prompts | lm-eval's `ifeval` task, in the model's chat template with thinking off, up to 1,280 answer tokens | `ifeval_prompt_strict_accuracy`: the share of prompts whose every instruction lm-eval's strict checks pass |
| `ocrbench-val`, the 1,000 OCRBench questions | lmms-eval's `ocrbench` task through MoLE's image accuracy | `ocrbench_accuracy`: OCRBench's points over the questions scored. lmms-eval divides by all 1,000, so the scorer rescales a subset's score |
| `mmstar-val`, the 1,500 MMStar questions | lmms-eval's `mmstar` task through MoLE's image accuracy | `mmstar_accuracy`: the mean of MMStar's six category accuracies. Six questions name several images, which MMStar joins into one, so the scorer writes their `<image N>` tags as plain text: MoLE reads each tag as a separate image and stops the run otherwise |

```yaml
accuracy:
  datasets:
  - {id: gsm8k, variant: val, sha256: 76827afa…, size_bytes: 365032, samples: 80}
```

The DevKit job gives an LLM or VLM 4 hours for each accuracy dataset. That
scores a full image split, but not every model's full text split: Gemma 4 E4B
takes about 49 seconds for each of IFEval's 541 prompts. A dataset's `samples`
makes a smaller seeded subset. The scorer draws that many questions with
`sample` from `tools/model_inputs/subset.py`, so models
that declare the same `samples` answer the same questions. Models may declare
different `samples` when the smaller subset falls inside the larger one, so
their scores share those questions. `tests/test_genai_accuracy.py` fails when
they do not. On a
Modalix DevKit at 1 GHz, a GSM8K answer takes about 3 seconds on Qwen3-0.6B
and 24 on Qwen3-8B, and a RealWorldQA question about 4 seconds on Qwen3.5-9B.

`run_model_accuracy.sh` runs the script in MoLE's Python, with `--deployment`
in place of `--mpk`, offline, and with Hugging Face's cache in `WORK_DIR`. To run
it by hand, install MoLE as
[`install_mole_benchmark_runtime.sh`](../scripts/install_mole_benchmark_runtime.sh)
does and unpack the dataset archive. From the folder on the DevKit that contains
`models/` and `tools/`, run

```bash
export PYTHONPATH="$PWD/tools${PYTHONPATH:+:$PYTHONPATH}"
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 /media/nvme/llima/mole-venv/bin/python \
  models/qwen3_1_7b/scripts/accuracy.py --deployment <deployment folder> \
  --dataset gsm8k-val=<extracted dataset> --limit gsm8k-val=80 --output /media/nvme/neat-tests/qwen3-accuracy
```

Each `--limit` must name a supplied dataset and fit its split. For text generation,
the scorer preserves the checkpoint’s end tokens alongside the task’s stops.
Compare the same prompts with the same stopping rules on both devices.

The report names LLiMa and MoLE in place of PyNeat. Beside it, each dataset gets
a folder named after it with MoLE's server log: the script saves each GSM8K
prompt, answer and extracted number to `gsm8k-val/gsm8k-answers.jsonl`, and MoLE
saves each RealWorldQA answer to `realworldqa-val/accuracy-answers.jsonl`. Speculative
builds have no accuracy stage: MoLE scores no image task on a speculative build,
and their answers match their ordinary model's.

### Baseline

A baseline measures the source model before quantization on the same samples as the
DevKit. For ONNX models, CI uses this score for the 8% accuracy check. The Model
Browser compares the DevKit result with the same baseline. Scores published by the
model's authors help diagnose differences in conversion, graph surgery or inference.

```text
Host     ONNX graph    → baseline_accuracy.py → reviewed reference in model.yaml
DevKit   model package → accuracy.py          → score compared with that reference
```

If your branch still uses `scripts/fp32_baseline_accuracy.py`, rename it to
`scripts/baseline_accuracy.py`. In `reference_metrics`, set `origin: baseline` and
`script: scripts/baseline_accuracy.py`. The browser still reads `fp32_baseline` in
older catalogs. The rename alone needs no new measurement. Remeasure when the graph,
sample selection, preprocessing, decoding or scoring changes.

For an LLM or VLM, follow [GenAI baseline](#genai-baseline). For ONNX, use the same graph
you compiled. The host runs it in FP32 with ONNX Runtime. It uses CUDA with TF32 disabled
when `onnxruntime-gpu` is installed, otherwise it uses the CPU. No DevKit or PyNeat is
required. Host preprocessing and decoding approximate the Neat kernels. Check the sample
IDs, transforms, decoder settings and scorer before attributing a difference to quantization.

Keep the evaluation steps and model choices in the model's `baseline_accuracy.py`,
and reuse `accuracy.py`'s sample selection and scorer together with shared ONNX,
math and report utilities in `model_report`. Use portable OpenCV, Pillow or NumPy
transforms that match the evaluation protocol, and match native BoxDecode ranking,
top-K and NMS where upstream evaluators differ. For example, YOLO26n keeps the
best class per cell and the top 300 detections without NMS, as its native decoder
does. An upstream evaluator that keeps several classes per cell answers a
different question. Score predictions before any display top-K or score filter
so display limits do not reduce recall.

Host-only changes do not rerun DevKit benchmarks. When shared math changes
predictions, rerun the affected baselines and review their saved references.

For YOLO26n, start in the repository root in a fresh host shell. Use the
[converted graph](getting-started.md#4-convert-the-checkpoint-to-onnx) at
`build/yolo26n/onnx/model.onnx`. Set `dataset` to the directory containing both
`val2017/` and `annotations/instances_val2017.json`. Use a separate environment so the
scoring dependencies leave the Model Compiler installation unchanged.

```bash
python3.12 -m venv build/baseline-venv
source build/baseline-venv/bin/activate
python -m pip install -e '.[dev]' -r models/yolo26n/scripts/requirements-accuracy.txt
dataset=/path/to/coco
python models/yolo26n/scripts/baseline_accuracy.py --model-dir build/yolo26n/onnx \
  --dataset "coco-2017-val=$dataset" --output build/yolo26n/baseline --validate-only
python models/yolo26n/scripts/baseline_accuracy.py --model-dir build/yolo26n/onnx \
  --dataset "coco-2017-val=$dataset" --output build/yolo26n/baseline
```

Pass one `--dataset NAME=DIRECTORY` for each dataset the model declares. The script
reads the sample counts from `model.yaml`. `--validate-only` runs one selected sample
and writes nothing. The full run scores the samples `accuracy.py` scores,
each dataset's `samples` or its whole split, and refuses an `--output` that already
holds results. It writes:

- `reference.json`: the sha256 and provider of each graph, the package versions, the
  declared datasets, the sample counts and a sha256 of the sample IDs, for review.
- `reference-metrics.yaml`: a candidate `reference_metrics` entry with
  `origin: baseline` and `script: scripts/baseline_accuracy.py`.

Before copying the entry into `model.yaml`, check the dataset pin, sample IDs, count
and evaluation conditions. The graph digest identifies the exact file scored. For a
fresh export, check the source revision, conversion recipe and output checks too.
An exporter can embed the time of conversion, so two runs can produce different file
digests. When a maintainer measures the baseline on a GPU in CI, the run therefore scores
the published conversion and does not export again. That run needs a
[published conversion](conversion-artifacts.md#publish-a-conversion).
The script never edits `model.yaml`.

ResNet-50 already supplies an ONNX file. After installing the repository, use
`model-registry fetch models/resnet_50 --json` and pass the reported `root` directory
as `--model-dir`.

For speech, pass each declared dataset. With Nemotron 320 ms's converted files in
`converted/` and its datasets extracted, run

```bash
python models/nemotron_3_5_asr_streaming_0_6b_320ms/scripts/baseline_accuracy.py \
  --model-dir converted --dataset "fleurs-en-us-test=$fleurs" \
  --dataset "librispeech-val=$librispeech" --dataset "fleurs-ja-jp-test=$japanese" \
  --output results
```

A model packaged as a deployment folder, such as Whisper, has no graph to run on a
host. Its baseline takes no `--model-dir`; it runs the checkpoint `model.yaml` pins in
the precision that checkpoint declares, with the same `--dataset`, `--output` and
`--validate-only` and the same two output files. Run its `--help` for how it finds the
checkpoint. For Whisper, check the checkpoint identity, file hashes and device in
`reference.json`. Check the precision and decoding settings in `conditions`.

A baseline scores the same samples as the accuracy stage. RF-DETR Seg Nano and Small, for
example, score the same seeded 2,000 COCO val2017 images on both sides. The model browser and
the 8% check match baselines by dataset ID. They cannot tell whether the sample
draw or decoding changed. Review those differences before recording a new score.

Copy the reviewed `reference-metrics.yaml` entry into `model.yaml`
([reference metrics](metadata-schema.md#reference-metrics)), and give the command and
its output in the pull request. The DevKit regression values in `tests/tests.yaml`
come from the compiled build's own reports, never from the baseline. When the baseline uses a different decoding protocol from the deployment (such as
beam search beside a greedy deployment), record that protocol in `conditions` and
explain the difference in `note`. Keep the 8% reference gate enabled where the
deployment stays within 8%, and either omit datasets past 8% or set
`accuracy_gate: false` with code owner approval so the score displays ungated. Automatic builds and benchmarks do not run these scripts or include
them in their fingerprints.

### GenAI baseline

A GenAI baseline measures the original checkpoint in BF16 on a host GPU. It uses
the sample counts, image dimensions and context length of the W4A16 deployment.
To compare results, use the same dataset archives, chat template, generation
settings and scoring rules as the DevKit. Different GPUs and library versions
can affect the generated tokens.

1. From the repository root, create a Python 3.12 environment on a Linux host
   with a GPU that supports BF16. Install the evaluation packages and this clone,
   so that the script finds `model_report` and `model_inputs`. Install
   lmms-eval separately to use the same task definitions as the DevKit.

   ```bash
   python3.12 -m venv .venv-reference
   source .venv-reference/bin/activate
   python -m pip install -r tools/model_report/requirements-genai-baseline.txt
   python -m pip install --no-deps -e .
   python -m pip install --no-deps lmms-eval==0.7.3
   python -m nltk.downloader -q punkt_tab
   ```

2. Extract each archive that the model's `accuracy.datasets` declares.
   Pass the folder containing `source.json` for each one. The script downloads
   the source revision it pins. For a gated checkpoint, sign in with an approved
   Hugging Face account or pass `--checkpoint <folder>` with your own copy of that
   revision. Check the revision yourself when using a local folder.

3. Check one input per dataset before scoring. For example, run Qwen3 1.7B on GSM8K.

   ```bash
   python models/qwen3_1_7b/scripts/baseline_accuracy.py \
     --dataset gsm8k-val=<extracted-directory> --output reference --validate-only
   ```

4. Repeat the command without `--validate-only`. Choose a fresh output directory
   if it already holds scores. Check the model revision,
   package versions and sample counts in `reference/reference.json`. The
   `reference/reference-metrics.yaml` file holds the [reference metrics](metadata-schema.md#reference-metrics)
   to review and copy into `model.yaml`, with `origin: baseline`. Keep the per-question answers local.

Measure again if the source revision, dataset, sample selection or evaluation
method changes. A new compilation alone does not change the source baseline.

### Report and publication

`model-report.json` follows
[`model-report.schema.json`](../schemas/model-report.schema.json): the stage,
the PyNeat version and build, or the LLiMa and MoLE versions for an LLM or VLM, and `datasets`, which gives for each dataset source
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
