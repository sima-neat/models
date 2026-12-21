# Accuracy

Accuracy asks how well the compiled model does its task, such as top-1 accuracy
for a classifier or COCO mAP for a detector. It needs the model's own decoding
and scoring, so a model's `scripts/accuracy.py` runs every compiled MPK of a
build on the DevKit with PyNeat. A language or vision-language model is scored
with MoLE instead ([accuracy of an LLM or VLM](generation-accuracy.md)). Two
other measurements are not accuracy:

- Numerical fidelity compares the quantized model's numbers with the source
  model's during compilation, before the MLA compile. It is a numerical
  diagnostic.
- Calibration data feeds quantization and proves nothing about quality.

[Accuracy and fidelity](https://github.com/sima-neat/models/blob/main/docs/local-accuracy-development.md)
holds the full rules.

## Get the dataset

A dataset goes by its source ID, `<id>-<variant>`, such as `coco-2017-val`. The
model's `model.yaml` pins each one under `accuracy.datasets` with its `id`,
`variant`, `sha256`, and `size_bytes`. Extract it on the DevKit under
`/media/nvme/datasets/<source id>`.

- **From the original dataset.** This route needs no SiMa access. Download the
  original dataset and arrange it the way the model's scripts read it.
  YOLO26n's scripts read `val2017/` and `annotations/instances_val2017.json` for
  COCO 2017, as
  [Getting started](https://github.com/sima-neat/models/blob/main/docs/getting-started.md#3-get-the-datasets)
  shows. Results match the published ones only when the scripts read the same
  samples.
- **From the Dataset Registry, on SiMa's network.** The Dataset Registry is the
  SiMa.ai store of the exact dataset archives CI uses. It needs a connection to
  the SiMa private network or VPN and read access to SiMa's Artifactory, as
  [Datasets](https://github.com/sima-neat/models/blob/main/docs/datasets.md#set-up-artifactory-access-first)
  describes. `dataset-registry resolve` downloads and verifies the archive, then
  prints JSON whose `path` names it. Stream it onto the DevKit without storing
  the archive there, so a dropped connection leaves no half-copied file:

  ```bash
  archive="$(dataset-registry resolve <id> --variant <variant> | jq -r .path)"
  ssh <user>@<devkit-address> 'mkdir -p /media/nvme/datasets/<source id> && tar -xzf - -C /media/nvme/datasets/<source id>' < "$archive"
  ```

Check the result with `ls`. If it prints one folder instead of the split
folders, that folder is the dataset directory to pass.

## The accuracy script

`scripts/accuracy.py` receives:

| Argument | Value |
| --- | --- |
| `--mpk <component>=<path>` | once for each component, `model=<path>` for a single-component model |
| `--dataset <source id>=<directory>` | once for each dataset, the extracted archive |
| `--resources <directory>` | when the compile declared supporting `runtime_files`, the profile's output folder with the same relative paths as the package |
| `--output <directory>` | where the report goes |

Every script also accepts `--limit <samples>` to score a subset, such as for a
quick check. CI passes it only when the datasets in `model.yaml` set `samples`, so
compare a run with the same limit, or none when the field is unset.

The script lists the population its evaluation protocol scores, such as each
image that has keypoint labels, in a fixed order. It passes the population and
the limit to `sample` from `model_inputs.subset`. Without a limit, `sample`
returns the whole population. With one, it returns that many, drawn with
`random.Random(0)` and kept in the population's order, the same draw in every
model. A speech model that scores one dataset draws its recordings with
`fleurs.sample`, which selects the same way; one that scores several passes each
dataset's recordings and the limit to `subset.sample`, clamped to that dataset's
size (speech recognition, below). A protocol that counts classes or pairs passes those to `sample`
and scores each drawn one whole, so a DINO model's limit is a multiple of the
50 images in an ImageNet class. Draw no subset any other way, such as the first
n samples or a fixed number of classes, because `model.yaml` then no longer
declares what the published score covers. When a dataset sets no `samples`, CI fails
an accuracy run when its `evaluated_samples` is below its
`available_samples`, so count in `available_samples` the population the script
draws from. Keep the limit at or below the dataset's sample count, because
`sample` stops with an error when the dataset holds fewer; only the clamped
multi-dataset speech scripts take a limit above a dataset's size.

Optional `scripts/requirements-accuracy.txt` pins extra wheels, which
install into a separate folder beside PyNeat's environment and never into it.
A script that imports another file under `scripts/`, such as ResNet-50's
`calibration.py`, needs that file beside it. Every script imports
`model_inputs`, so a run needs `tools/model_inputs` on `PYTHONPATH`.

The script scores the whole model on each dataset and hands the scores to
`model_report.from_accuracy()`, keyed by the dataset source IDs:

```python
from model_inputs import subset
...
dataset_id, dataset_dir = args.dataset.split("=", 1)  # imagenet-2012-val, <directory>
labels = validation_labels(Path(dataset_dir))
available = sorted(labels)
names = subset.sample(available, args.limit)  # every image, or the seeded --limit sample
...
report = model_report.from_accuracy({
    dataset_id: {
        "metrics": {"top1_accuracy": top1 / len(names), "top5_accuracy": top5 / len(names)},
        "split": VALIDATION_SPLIT,
        "evaluated_samples": len(names),
        "available_samples": len(available),
        "details": {"inference_seconds": round(time.monotonic() - started, 1)},
    },
})
report.save(args.output)
```

How the script evaluates each dataset is up to the model. ResNet-50's
[`accuracy.py`](https://github.com/sima-neat/models/blob/main/models/resnet_50/scripts/accuracy.py)
builds a runner from the first input tensor and runs every validation image
through it:

```python
model = pyneat.Model(str(parse_mpks(args.mpk)))
runner = None
for image in images:
    tensor = pyneat.Tensor.from_numpy(image, copy=False)
    if runner is None:
        runner = model.build([tensor])
    logits = runner.run([tensor], timeout_ms=120000)[0].to_numpy(copy=False).reshape(-1)
```

When scoring one sample on the CPU takes longer than running the model, score finished
samples on a `ThreadPoolExecutor` while the model runs the next one, and read the
results back in sample order. The executor's queue has no limit, so wait for the oldest
result once two samples per thread are pending. Pass `to_numpy(copy=True)` for an output another thread
reads, because `copy=False` returns memory the runner owns. When the scorer multiplies
matrices with NumPy, set `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` before NumPy
is imported, so that the threads do not compete for the same cores.

`from_accuracy()` checks each dataset's result:

- It needs `metrics`, `split`, `evaluated_samples`, and `available_samples`, and
  allows only `details` besides them.
- Every metric must be an accuracy metric of `metrics.json`, inside its bounds,
  as [metrics](metrics.md#accuracy-metrics) describes.
- `evaluated_samples` must be positive and at most `available_samples`.

`report.save(output)` writes `model-report.json` with the stage, the PyNeat
version and build, and `datasets`, which gives for each source ID its split,
sample counts, one number per metric, and `details`. The model, build profile,
MPK digests, and board are not report fields.

## Required metrics

Each dataset that models evaluate has a file `datasets/<id>.yaml` in the Models
repository's [`datasets`](https://github.com/sima-neat/models/tree/main/datasets)
folder. It lists, per model task, the metrics every accuracy report on that
dataset must hold. A result must hold the metrics listed for any of the model's
tasks, and may hold other known accuracy metrics. The files list these today:

| Dataset | Task | Required metrics |
| --- | --- | --- |
| ImageNet 2012 | image classification, image-text embedding | `top1_accuracy` |
| ImageNet 2012 | image embedding | `knn_top1_accuracy` |
| COCO 2017 | object detection | `coco_map` |
| COCO 2017 | instance segmentation | `coco_mask_map` |
| COCO 2017 | pose estimation | `coco_keypoint_map` |
| ADE20K | semantic segmentation | `miou` |
| DAVIS 2017 | video object segmentation | `jf_mean`, `j_mean`, `f_mean` |
| DOTA v1.0 | oriented object detection | `dota_obb_map50` |
| FLEURS | automatic speech recognition | `wer` |
| GSM8K | text generation | `gsm8k_exact_match` |
| HPatches | feature point detection | `keypoint_repeatability`, `homography_accuracy` |
| IFEval | text generation | `ifeval_prompt_strict_accuracy` |
| LibriSpeech | automatic speech recognition | `wer` |
| MMStar | visual question answering | `mmstar_accuracy` |
| NYU Depth V2 | depth estimation | `abs_rel`, `delta1` |
| OCRBench | visual question answering | `ocrbench_accuracy` |
| Pittsburgh 30k | loop closure | `recall_at_1`, `recall_at_5`, `recall_at_10` |
| RealWorldQA | visual question answering | `realworldqa_accuracy` |
| Scene Flow | depth estimation | `epe` |
| YFCC100M | feature matching | `pose_auc_5`, `pose_auc_10`, `pose_auc_20` |
| YFCC100M (SuperPoint Open keypoints) | feature matching | `pose_auc_5`, `pose_auc_10`, `pose_auc_20` |

A speech recognition model measures with the shared speech modules, so every
model is scored the same way. `model_inputs.fleurs` reads the FLEURS recordings
and `model_inputs.librispeech` the LibriSpeech ones, each in filename order, and
each takes the seeded `--limit` sample. A model that scores both takes one
`--dataset <name>=<directory>` per dataset, maps the name to its reader, and
clamps `--limit` to each dataset's size, so FLEURS's 647 recordings stay whole
beside a capped LibriSpeech test-other sample. A model behind Neat's GenAI
server leaves out a recording longer than its 30 s window, which the server
would cut, and records the count in the dataset's `details` as
`longer_than_window`. test-other holds 7 such recordings.
`model_report.speech_accuracy.transcribe_recordings(transcribe, audio, total=...)`
runs them and returns the transcripts with the seconds they took. `transcribe`
is the model's own function: it takes one recording's samples, starts from fresh
model state, and yields a `Step` after each step, with the text so far. The last
step's text is the transcript. `model_report.speech_error_rates.error_rates(references,
transcripts, language)` returns `wer`, `wer_as_written` and `cer` together.
`wer` and `cer` normalize both texts for the spoken language first, and English
uses Whisper's English normalizer. `wer_as_written` lowercases and strips
punctuation only, so it also counts a number written as digits against one
written as words.

FLEURS and LibriSpeech references are word for word. A model mode that edits its text, for
example one that rewrites numbers and units and drops asides, therefore scores
worse on them than the same model's word-for-word mode. Score an
editing mode against references edited the same way, or report it beside the
word-for-word mode. Fluid Speech Pro's FP32 baselines on the 647 English FLEURS
test recordings show the gap: `wer` 0.0492 in clean mode and 0.0462 in verbatim
mode.

## A model that takes one object's crop

When a model takes a crop around one object, such as a single-person landmark
model behind a detector, crop each labelled object from its ground-truth box
with the scale the application that runs the model uses. Score each crop by the
model's presence or confidence output, and state the scale. The scale moves the
score. The score also leaves out detection, so it does not compare with a
detector's score on the same split.
[BlazePose GHUM Heavy](https://github.com/sima-neat/models/tree/develop/models/blazepose_ghum_heavy)
crops each labelled COCO val2017 person as a square 1.65 times its box's longer
side, as the Apps example that runs it does. It scores keypoint mAP 0.2234 in
FP32 there, and 0.2037 at 1.25 times.

If average precision drops, count tied confidence scores. To isolate the
effect of ranking, keep the DevKit predictions fixed and break ties with the
FP32 scores for the same inputs. On BlazePose GHUM Heavy, breaking only the
ties at 1 raised COCO keypoint mAP from 0.2093 to 0.2213. This diagnostic
uses a second model run. Report the deployed model’s own score separately.

## GenAI baseline

Run the model's `scripts/baseline_accuracy.py` on a BF16 GPU with the original
source checkpoint. The deployment's quantized weights would measure a different
reference. Supply one `--dataset name=directory` per declared dataset. Each
directory holds the extracted archive and its `source.json`. The script reads
the sample counts from `model.yaml`. Check the pinned revision before passing
a local `--checkpoint`. Follow the [host setup and example](https://github.com/sima-neat/models/blob/main/docs/local-accuracy-development.md#genai-baseline).
Check the sample counts and versions in `reference.json` before comparing
with the DevKit. A run with `--validate-only` produces no scores.

## FP32 baseline

When no published score matches the package's setup, a model can report an FP32
baseline: what the unquantized source model scores on the same inputs and
protocol. The baseline is also what the DevKit accuracy test judges the package
against. Without one, the published score on the evaluated split is, so declare
the baseline before the first run on a dataset whose published score comes from
a protocol the package cannot match, such as offline decoding of whole
recordings against a streaming package. A standalone `scripts/fp32_baseline_accuracy.py` runs an FP32 ONNX
with ONNX Runtime on a host and scores it with the model's own `accuracy.py`, so
only the model execution differs from the DevKit measurement. Its docstring
names the ONNX it reads. Measure the baseline with the same `--limit` the stage
uses, because a model whose greedy decoder loops on a few recordings scores the
whole split differently from the sample: Whisper Small's FP32 WER on LibriSpeech
test-other is 0.1148 on the 2,939 recordings and 0.0957 on the seeded 2,000.

A model packaged as a deployment folder has no ONNX to run on a host. Its
`fp32_baseline_accuracy.py` runs the pinned checkpoint in FP32 with
`transformers`. For free-running seq2seq speech models such as Whisper, bare
greedy decoding can get trapped in a repetition loop on isolated recordings:
in Whisper Medium on FLEURS, one of 647 recordings repeated until the decoder's
last position, adding 216 errors and raising corpus WER from 0.048 to 0.062
(above the quantized DevKit build's 0.048). Whisper's `fp32_baseline_accuracy.py`
therefore uses OpenAI's standard decoding (beam size 5, timestamps, automatic
language detection, and temperature fallback) over the same 30 s window and
scorer, and sets `accuracy_gate: false` with a `note` because the deployment
uses greedy decoding.

Run the baseline with the package versions `scripts/requirements-accuracy.txt`
pins. A library that decodes or resizes images can change the pixels between
releases. With Pillow 13.0.0 in place of 12.3.0 and every other package equal,
the FP32 baseline of
[DINO ResNet-50](https://github.com/sima-neat/models/tree/develop/models/dino_resnet_50)
on 5,000 ImageNet validation images moved from 0.8002 to 0.8000, because one
image's k-NN result changed.

OpenCV changes a crop's pixels the same way: its bilinear `warpAffine` rounds
differently in 4.x and 5.x. The OpenCV in a DevKit's PyNeat environment differs
between boards and over time. When the accuracy script uses OpenCV, pin
`opencv-python-headless` in `scripts/requirements-accuracy.txt`, and run the
FP32 baseline with the same version. The same BlazePose GHUM Heavy `w16a16` MPK
scored keypoint mAP 0.2077 with OpenCV 5.1 and 0.2093 with the pinned 4.11.

Before you record a speech baseline, read the transcripts with the most errors
to verify that no recording hit a decoding failure or truncation.
