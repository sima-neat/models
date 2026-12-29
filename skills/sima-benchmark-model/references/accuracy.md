# Accuracy

Accuracy asks how well the compiled model does its task, such as top-1 accuracy
for a classifier or COCO mAP for a detector. It scores the final predictions of
the class in `inference.py`, whose Neat graph
[performance](performance-script.md#what-one-sample-covers) measures. A model's
`scripts/accuracy.py` runs every compiled MPK of a build on the DevKit with PyNeat. A language or vision-language model is scored
with MoLE instead ([accuracy of an LLM or VLM](generation-accuracy.md)). Two
other measurements are not accuracy:

- Numerical fidelity compares the quantized model's numbers with the source
  model's during compilation, before the MLA compile. It is a numerical
  diagnostic.
- Calibration data feeds quantization and proves nothing about quality.

[Accuracy and fidelity](https://github.com/sima-neat/models/blob/main/docs/local-accuracy-development.md)
holds the full rules.

[Dataset](#get-the-dataset) · [Script](#the-accuracy-script) ·
[Metrics](#required-metrics) · [Baseline](#baseline) ·
[GenAI baseline](#genai-baseline)

Build each input tensor as
[Copy arrays into Neat tensors](performance-script.md#copy-arrays-into-neat-tensors)
shows. An axis added with `rows[None]` fails with
`standard DMA-BUF payload copy failed` even with `copy=True`.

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

Every PyNeat script also accepts one `--limit <samples>` to score a subset, such
as for a quick check. A MoLE script takes `--limit <source id>=<samples>` for
each dataset. CI passes it only when the datasets in `model.yaml` set `samples`,
so compare a run with the same limit, or none when the field is unset.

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
A script that imports another file under `scripts/`, such as `inference.py`
(see [the inference script](inference-script.md)), ResNet-18's `calibration.py`,
or its own `utils/accuracy_helpers.py`, needs that file beside it. Import from
`calibration.py` only preprocessing and constants. It must load without the Model
Compiler, which a DevKit does not have. Keep `accuracy.py` focused on the
evaluation protocol: dataset split, `subset.sample`, metrics and denominators,
`load_dataset`, `predict`, `evaluate`, and a short final `main()`. Reuse
`model_report.accuracy` for generic CLI and `--mpk` parsing, single-runner
`RunnerQueue`, `prefetched`, `log_progress`, and `save_accuracy_report`. Put
only remaining task- or model-specific mechanics (such as format conversion,
dataset and geometry I/O, or custom multi-component runner queues) into optional
`utils/accuracy_helpers.py`, keeping it free of `pyneat` and Model Compiler
imports at module level and never placing it in a compile-side file such as
`calibration.py`, so that editing it reruns only the accuracy stage.

Use the same class defaults as performance, and score the predictions the
class's synchronous `infer()` would return. YOLO26n and RF-DETR Nano take each
original RGB image, and Neat handles resizing. Both classes
return corners in original image pixels. Convert them to COCO
`x, y, width, height` and keep all detections for scoring so display top-K or
score filters do not reduce recall. A second resize correction or display filter
changes the result.

```python
# Bad: the display threshold and the extra rescale change what COCO scores.
boxes = detector.infer(image)
boxes = boxes[boxes[:, 4] >= 0.25]
boxes[:, :4] *= scale
```

```python
# Good: every returned box, already in image pixels, goes to the scorer. YOLO26n maps its
# zero-based class indices to the sorted COCO category IDs.
boxes = detector.infer(image)
x1, y1, x2, y2, scores, labels = boxes.astype(np.float64).T
rows = np.column_stack((x1, y1, x2 - x1, y2 - y1, scores, categories[labels.astype(int)]))
```

- YOLO26n, YOLOv8, YOLO11 and YOLOX box detectors return zero-based class
  indices. Map them to sorted COCO category IDs.
- RF-DETR Nano returns COCO category IDs. Keep them unchanged. The class
  already ranks the 300 best box-class pairs and removes unused categories.

- DETR ResNet-50 and D-FINE N return COCO category IDs and original pixel coordinates.
- YOLO-World returns prompt indices. Encode all 80 names in ascending category
  ID order, then look up each index in that ordered list of IDs. Run the
  converted FP32 text encoder once to obtain the baseline prompts.

For SegFormer B0, resize the predicted index map to the label dimensions with
nearest-neighbor sampling before counting pixels. In the baseline, interpolate
logits to 1280×720 and select one class per pixel before this alignment.

Keep dataset loading, scheduling, scoring, timing and reporting in
`accuracy.py`. Follow the [DevKit setup](../SKILL.md) so the benchmark can import
`model_inputs` and `model_report` alongside PyNeat.

When checking a center crop, include an image whose resized side leaves an odd
margin. For a 343-pixel side and a 224-pixel crop, rounding the offset to the
nearest even integer starts at pixel 60. Rounding down starts at 59. Compare
the resulting pixels with the checkpoint's evaluation transform.

When changing a detector's resize, check AP and recall by object size. On
DETR ResNet-50 w16a16 over 5,000 COCO validation images, switching from
native stretch to Pillow bilinear at 640×640 moved overall AP from 0.3631
to 0.3636, but small-object AP from 0.1322 to 0.1388. Keep normalization
and decoding fixed and map boxes back to the original image size.

When changing a YOLO box decoder, replay the same outputs with class
selection and coordinate rounding changed separately. On 5,000 COCO
validation images with YOLOv8n w8a8, keeping only the best class per
location reduced small-object recall by 4.02 percentage points. Rounding
the box coordinates alone reduced it by 0.49 points. Check each build
before changing its expected scores.

### Choose a score threshold

A detector's score threshold decides how many anchors its decoder processes, so it can change
throughput as well as accuracy. If a detector with softmax class scores runs much slower than
its MLA time suggests, sweep the threshold before you accept that speed:

1. Run the FP32 model once over the full split and save its raw outputs.
2. Decode them at several thresholds. For each one, record mAP, AR100, AR for small objects,
   and the mean number of anchors whose best class passes.
3. Choose the highest threshold whose accuracy loss you accept. Judge recall too, because mAP can
   stay the same while recall falls.
4. Count the passing anchors of the benchmark image as well. If its count differs from the
   mean, its speedup differs from the one an average image gets.
5. Use the same threshold in inference, performance, accuracy, and the FP32 baseline, then
   measure throughput and accuracy again on the DevKit.

SSD-MobileNet V3 in FP32 on the 5,000 COCO val2017 images, with one class per anchor and the
best 300 boxes:

| Score threshold | mAP | AR100 | AR small | Mean anchors passing |
| --- | --- | --- | --- | --- |
| 0.001 | 0.2099 | 0.3180 | 0.0390 | 3,129 |
| 0.02 | 0.2099 | 0.3159 | 0.0382 | 1,300 |
| 0.05 | 0.2093 | 0.3031 | 0.0326 | 473 |
| 0.2 | 0.1952 | 0.2363 | 0.0056 | 35 |

From 0.001 to 0.02, the mean falls 2.4 times, but the benchmark image's count falls from
3,186 to 296, which is 10.8 times. On a DevKit, the same compiled models ran that image at 918
instead of 379 FPS in W8A8 and at 673 instead of 162 FPS in W16A16, with COCO mAP within 0.0001.
Expect a smaller gain on an average image.

### Schedule predictions

```text
verified model package (--mpk, --resources)
  └─ model class from inference.py, with its defaults
       └─ its configured component handles and existing operations
            ├─ infer()         one input, synchronous: applications and examples
            ├─ accuracy.py     bounded CPU prefetch in sample order
            │                    → push() / pull() on runners built from those handles
            │                    → results in sample order → the model's own metrics
            └─ performance.py  Core's benchmark of the same handles, unchanged by accuracy work
```

Accuracy may overlap reading and preparing the next samples, device execution,
and scoring. The scheduling changes how long the run takes, never what it
scores. Choose the boundary per model:

- **Prefetch.** Read and prepare the next samples in sample order on a small
  `ThreadPoolExecutor`. Its queue has no limit, so wait for the oldest result
  once about two samples per worker are pending. Keep each prepared buffer
  alive until the model has consumed it. Measure wall time and peak memory
  on the full split before increasing the worker count. On DenseNet-169,
  eight threads prepared the images faster than four, but peak process
  memory grew by about 256 MiB.
- **Queue independent samples.** Build the runner from the class's configured
  component handle and set only `RunOptions.queue_depth`. The default
  `overflow_policy` already blocks a full queue under the default preset.
  Prepare inputs and decode outputs with the class's existing operations.
  One thread can push up to the depth limit, then pull a result before each
  further push. Reuse the configured model and decoder so the graph and
  outputs match the application.
- **Reuse fixed inputs.** For zero-shot classification, normalize and check
  the class embeddings once when preparing them. Rechecking every row for
  every image can cost more CPU time than computing the cosine scores.
  Check each new image embedding and compare scores with `infer()`.
- **Pair and check.** Keep each pushed sample's ID and the context its
  conversion needs, such as the source image size, in a first-in, first-out
  list. Compare the queued predictions with `infer()` on a short run before
  trusting the order. Fail when `push()` returns `False`. `pull()` returns no
  tensors both at the end of the stream and on a timeout, so count results
  against pushed samples and fail on a shortfall:

  ```python
  # Bad: a timeout ends the loop like the end of the stream, so fewer images are scored.
  while (sample := runner.pull(timeout_ms)) is not None:
      outputs.append(sample.tensors)

  # Good: pull once per pushed sample, as YOLO26n's accuracy.py does, and fail on a gap.
  sample = runner.pull(timeout_ms)
  image_id, tensor = in_flight.popleft()  # keep the input referenced until its result arrives
  if sample is None or not sample.tensors:
      raise RuntimeError(f"no result for image {image_id} within {timeout_ms} ms")
  ```
- **Release shared buffers.** In D-FINE, queued decoder inputs retain
  backbone outputs. When the decoder queue fills, pull a decoder result
  and release its inputs before the next backbone push or pull. Otherwise
  the backbone can run out of free output buffers.
- **Clean up.** Call `close_input()` after the last push and drain the remaining
  results. If a separate thread is waiting for input, signal it on failure. Close the
  runners on success, failure or early exit. Pass `to_numpy(copy=True)` for an
  output another thread reads, because `copy=False` returns memory the runner
  owns, and drop each pulled output before the next pull.
- **Overlap independent scoring.** When extraction and decoding belong
  together, keep `infer()` intact. For example, SuperPoint Open scores one
  pair of owned feature arrays on the CPU while extracting the next image.
  Bound the number of pending pairs and collect scores in sample order.
- **Overlap mask decoding.** In RF-DETR Seg, resizing masks and encoding
  them for COCO can hold up the runner. Copy the decoder outputs before
  handing them to worker processes started with `spawn`. Reuse the model's
  decode method, keep at most two pending images per worker and collect
  results in image order. Time through the last decoded image and compare
  both box and mask metrics with the synchronous loop. Check memory across
  all the workers and their parent. A single process's peak memory misses
  buffers held by other workers.
- **Tile only for the evaluation.** DOTA scores large aerial images, so an oriented
  detector's evaluation cuts each image into overlapping windows, runs them as independent
  inputs and merges their boxes once all of an image's windows have returned. The
  [performance script](performance-script.md#what-one-sample-covers) runs one whole
  1280x720 frame instead.
- **Keep stateful order.** A speech model still calls the class's
  `transcribe()` once per recording, in order, with fresh state, and only
  reading the next recordings may run ahead. A tracker keeps each sequence's
  frames in order.
- **Keep the synchronous loop when queuing costs more than it saves.** If a
  queue would need a copy of substantial model logic, shared mutable state,
  or more code without a measured gain, call `infer()` in sample order and say
  why in the script.

Whatever the schedule, score every sampled ID, including samples with no
prediction, on the full split or the seeded `--limit` sample. Keep the error
checks and the `details` timing fields: `inference_seconds` still covers
predicting the whole sample. Compare total stage time as well. A faster
prediction loop saves less time overall when dataset scoring dominates.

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

ResNet-18's
[`accuracy.py`](https://github.com/sima-neat/models/blob/main/models/resnet_18/scripts/accuracy.py)
prepares each image with `model.image_inputs()` (CPU Pillow bilinear resize and center crop,
followed by Neat normalization) on a worker thread.
Its helper `queued_logits()` in `utils/accuracy_helpers.py` builds a runner on `model.model`, pairs
each output with its filename and uses `model.logits()` to read it.
The scoring loop uses a stable sort so equal scores favor the lower class index.

When scoring one sample on the CPU takes longer than running the model, score finished
samples on a `ThreadPoolExecutor` while the model runs the next one, bounded the same
way as prefetch, and read the results back in sample order. When the scorer multiplies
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
| Drone airfield renders (SuperPoint Open MagicLeapDemoV1 keypoints) | feature matching | `pose_auc_5`, `pose_auc_10`, `pose_auc_20` |
| FLEURS English | automatic speech recognition | `wer` |
| FLEURS Japanese | automatic speech recognition | `cer` |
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
`accuracy.py` draws the seeded sample with `subset.sample`. A model that scores
several datasets takes one `--dataset <name>=<directory>` per dataset, maps each
name to its reader, and clamps `--limit` to each dataset's size so any dataset
smaller than `--limit` stays whole. A model behind Neat's GenAI
server leaves out a recording longer than its 30 s window, which the server
would cut, and records the count in the dataset's `details` as
`longer_than_window`. test-other holds 7 such recordings.
`model_report.speech_accuracy.transcribe_recordings(transcribe, audio, total=...)`
runs them and returns the transcripts with the seconds they took. Pass
`speech_timing.timed_transcribe(transcribe)` when the inference class yields
cumulative text. A Whisper deployment's `transcribe` yields a `Step` itself, with
`clock.step_without_stages(text)` once per request. Whisper starts
the server on the first request. The first dataset's `inference_seconds`
includes server startup and model loading. Later datasets reuse the running
server. The performance benchmark warms it up before timing.

For both Nemotron window sizes, bind each dataset's language prompt with
`functools.partial` (such as `en-US` for English sets and `ja-JP` for FLEURS
Japanese) and record it in the dataset's `details`. Start each recording with
fresh state. The last step's text is the transcript.
`model_report.speech_error_rates.error_rates(references, transcripts, language)`
returns `wer`, `wer_as_written` and `cer` together, or `cer` alone for a
language written without spaces such as Japanese, where whitespace-separated
word error rate would score whole sentences as single words. `wer` and `cer`
normalize both texts for the spoken language first: English uses Whisper's
English normalizer, and Japanese writes digits and the percent sign as spoken,
so "15%" matches "十五パーセント". `wer_as_written` lowercases and strips
punctuation only, so it also counts a number written as digits against one
written as words. A model that scores several languages passes each dataset's
language, so FLEURS Japanese (`fleurs-ja-jp-test`, read by
`model_inputs.fleurs`) is scored with `ja` beside English datasets with `en`.
Pass `--limit` to score a seeded subset of each dataset when you want a shorter
DevKit run. Datasets smaller than `--limit` stay whole.

FLEURS and LibriSpeech references are word for word. A model mode that edits its text, for
example one that rewrites numbers and units and drops asides, therefore scores
worse on them than the same model's word-for-word mode. Score an
editing mode against references edited the same way, or report it beside the
word-for-word mode. Fluid Speech Pro's baselines, measured in FP32, on the 647 English FLEURS
test recordings show the gap: `wer` 0.0492 in clean mode and 0.0462 in verbatim
mode.

## A model that takes one object's crop

When a model takes a crop around one object, such as a single-person landmark
model behind a detector, crop the labelled object from its ground-truth box
with the scale the application that runs the model uses. Score each crop by the
model's presence or confidence output, and state the scale. The scale moves the
score. The score also leaves out detection, so it does not compare with a
detector's score on the same split.

Before you choose the images and write the decoding, read two things:

- The model card's scope. Leave out inputs it excludes, and state the filter.
  A model that returns one pose cannot say which of two people in a crop it
  found.
- The original pipeline's postprocessing. Port each step that moves a result,
  even when it needs an output your application would otherwise drop.

[BlazePose GHUM Heavy](https://github.com/sima-neat/models/tree/develop/models/blazepose_ghum_heavy)
crops a COCO val2017 person as a square 1.65 times its box's longer side, as the
Apps example that runs it does. Its FP32 keypoint mAP shows both effects:

| Images | Raw landmarks | Refined with the model's heatmap, as MediaPipe does |
|---|---|---|
| every image with a labelled person (2,346) | 0.224 | 0.259 |
| images that annotate exactly one person (921) | 0.308 | 0.360 |

If average precision drops, count tied confidence scores. To isolate the
effect of ranking, keep the DevKit predictions fixed and break ties with the
FP32 scores for the same inputs. On BlazePose GHUM Heavy over every labelled
person, without the heatmap, breaking only the ties at 1 raised
COCO keypoint mAP from 0.2093 to 0.2213. This diagnostic
uses a second model run. Report the deployed model’s own score separately.

## Baseline

The model page compares DevKit accuracy only with a baseline measured with the
unquantized source model on a host; it does not show scores the model's authors
published. For an ONNX model, use a published score only to diagnose conversion,
surgery or runtime differences. Check the
model's `scripts/baseline_accuracy.py` for the source and scoring protocol. For example, SuperGlue
Outdoor runs the FP32 graph with ONNX Runtime and reuses scoring from `accuracy.py`.

For ONNX models, `baseline_accuracy.py` runs the pinned or converted graph in FP32 with ONNX
Runtime, on CUDA with TF32 disabled when `onnxruntime-gpu` is installed and
otherwise on the CPU, without PyNeat. It takes `--model-dir`, `--dataset NAME=DIR`
and `--output`. Repeat `--dataset` for each dataset. Use `--validate-only` to check a small sample without writing scores. It
writes `reference.json`, which records each graph's sha256 and the evaluated
sample count, and `reference-metrics.yaml`, a candidate `reference_metrics` entry.
Check both before trusting the score; the script does not edit `model.yaml`.

Keep the evaluation steps and model choices in `baseline_accuracy.py`, while reusing
`accuracy.py`'s sample selection and scorer together with shared ONNX, math and report
utilities in `model_report`. Use portable OpenCV, Pillow or NumPy transforms matching
the evaluation protocol, and match native BoxDecode ranking, top-K and NMS where
upstream evaluators differ. Check interpolation, antialiasing, padding and normalization:
plain bilinear downsampling can differ from an antialiased resize. Evaluate before any
display top-K filter so recall stays intact, and report material differences before
interpreting the gap as quantization loss.

For example, YOLO26 S, M, L and X use native BoxDecode on the DevKit. Their host baseline picks
one class per cell, ranks candidates across all three scales and keeps up to 300
without NMS. Ranking every class at every cell can raise small-object recall even
with the same network outputs. Compare both paths on the same images before
attributing a change in recall to the model.

Use the same seeded sample and limit for the baseline and the DevKit. RF-DETR Seg Nano and
Small score the same 2,000 COCO images on both. When a greedy
decoder loops on a few recordings, including those recordings can shift the score.
For example,
Whisper Small's FP32 word error rate on LibriSpeech test-other is 0.1148 for all
2,939 recordings and 0.0957 for the seeded sample of 2,000. When a published
score uses a different protocol, measure a matched baseline before the first run.

A model packaged as a deployment folder has no ONNX to run on a host. Its
`baseline_accuracy.py` takes no `--model-dir` and runs the pinned checkpoint in
the precision the checkpoint declares, such as FP32 for Whisper, and writes the
same two files. An LLM or VLM runs in BF16 ([GenAI baseline](#genai-baseline)).
Record that precision and the device type that ran it in `conditions`; a score
from one device type does not establish the score on others. For free-running
seq2seq speech models such as Whisper, bare greedy decoding can get trapped in a
repetition loop on isolated recordings: in Whisper Medium on FLEURS, one of 647
recordings repeated until the decoder's last position, adding 216 errors and
raising corpus WER from 0.048 to 0.062 (above the quantized DevKit build's
0.048). Whisper's `baseline_accuracy.py` therefore uses OpenAI's standard
decoding (beam size 5, timestamps, automatic language detection, and temperature
fallback) over the same 30 s window and scorer, noting the decoding difference
because the deployment uses greedy decoding.

Run an ONNX baseline with the package versions `scripts/requirements-accuracy.txt`
pins. A library that decodes or resizes images can change the pixels between
releases. With Pillow 13.0.0 in place of 12.3.0 and every other package equal,
the baseline of
[DINO ResNet-50](https://github.com/sima-neat/models/tree/develop/models/dino_resnet_50)
on 5,000 ImageNet validation images moved from 0.8002 to 0.8000, because one
image's k-NN result changed.
ONNX Runtime and NumPy count too. On the same ONNX, pairs and script, the FP32
pose AUC of
[LightGlue (SiMa)](https://github.com/sima-neat/models/tree/develop/models/lightglue_sima)
on `yfcc100m-superpoint-open` val is 0.1471 / 0.2791 / 0.4304 with ONNX Runtime
1.32.0 and NumPy 2.5.5, and 0.1470 / 0.2789 / 0.4302 with 1.21.1 and 1.26.4.

OpenCV changes a crop's pixels the same way: its bilinear `warpAffine` rounds
differently in 4.x and 5.x. The OpenCV in a DevKit's PyNeat environment differs
between boards and over time. When the accuracy script uses OpenCV, pin
`opencv-python-headless` in `scripts/requirements-accuracy.txt`, and run the
baseline with the same version. The same BlazePose GHUM Heavy `w16a16` MPK
scored keypoint mAP 0.2077 with OpenCV 5.1 and 0.2093 with the pinned 4.11.

When OpenCV estimates camera pose from matched points, compare the pose
metrics after an upgrade even if the matches agree. On 3,978 image pairs,
OpenCV 4.11.0.86 and 4.14.0.94 produced the same 553,779 matches and
confidence values with
[SuperGlue Outdoor](https://github.com/sima-neat/models/tree/develop/models/superglue_outdoor).
The area under the pose error curve at 20° rose from 0.66475024 to 0.66489674.

Before you record a speech baseline, read the transcripts with the most errors
to verify that no recording hit a decoding failure or truncation.

## GenAI baseline

Run the model's `scripts/baseline_accuracy.py` on a BF16 GPU with the original
source checkpoint. The deployment's quantized weights would measure a different
reference. Supply one `--dataset name=directory` per declared dataset. Each
directory holds the extracted archive and its `source.json`. The script reads
the sample counts from `model.yaml`. Check the pinned revision before passing
a local `--checkpoint`. Follow the [host setup and example](https://github.com/sima-neat/models/blob/main/docs/local-accuracy-development.md#genai-baseline).
Check the sample counts and versions in `reference.json` before comparing
with the DevKit. A run with `--validate-only` produces no scores.
