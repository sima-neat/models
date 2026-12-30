# `baseline_accuracy.py`

## Contents

- [Purpose](#purpose)
- [Interfaces](#interfaces)
- [Shape](#shape)
- [Mistakes to avoid](#mistakes-to-avoid)
- [Exceptions](#exceptions)
- [Failure](#failure)
- [Sharing host code](#sharing-host-code)
- [Checks](#checks)

## Purpose

Every baseline is `scripts/baseline_accuracy.py`, and its `reference_metrics` entry has origin
`baseline` and `script: scripts/baseline_accuracy.py`. A model needs no other baseline script.
An ONNX model that declares `accuracy` needs this script before `model.yaml` records a score,
so the GPU run can produce the first `reference-metrics.yaml` for review.

Use the original evaluation to choose the dataset, sample unit, metric and sensible defaults.
The [host reference](../../../rules.md#benchmark) measures the converted graph before quantization.
Make its predictions comparable with the ones `accuracy.py` scores. Reuse that script's sample
selection and scorer, and the inference class's portable CPU operations.

Use OpenCV, Pillow or NumPy for Neat operations on the host. Match the color order, resize mode,
interpolation, antialiasing, padding and normalization. For example, plain OpenCV bilinear resize
can differ from antialiased bilinear downsampling. Use a matching filter where available. Explain
residual differences and check their effect on a small matched sample before a full run. There is
no need to reproduce a device kernel instruction by instruction.

Take a letterbox from `model_report.preproc.letterbox`, which holds Neat's geometry, also when
`calibration.py` has a letterbox of its own. A round-to-nearest letterbox and Neat's, which rounds
the shorter side up, resize a 1024-pixel-wide image to different sizes for about half of its
possible heights. Map the predictions back with the same geometry and one gain per axis.

For a native decoder, reproduce its selection rules before tuning accuracy. For example,
YOLO26 uses the highest-scoring class per cell, the inference class's threshold and top K,
and no NMS. Keep the same letterbox geometry and round origin and extent separately.
Pass the boxes to `accuracy.coco_rows` and use the same COCO scorer. Ranking every
cell–class pair instead can raise recall even when the network outputs are identical.

## Interfaces

A graph baseline keeps the interface
[`tools/model_report/onnx_baseline.py`](../../../../tools/model_report/onnx_baseline.py) defines,
as [YOLO26s](../../../../models/yolo26s/scripts/baseline_accuracy.py) shows:
`--model-dir DIR --dataset NAME=DIR --output DIR [--validate-only]`. `--model-dir` holds the
converted ONNX files, or the pinned source graph for a model without a conversion, such as
ResNet-50. Repeat `--dataset` for each declared dataset. Read the sample counts from
`model.yaml`. The archive variant can differ from the evaluation split. For example,
`pitts30k-val` contains the official test split, so pass `split=accuracy.SPLIT` to `save()`.
Run the graph in FP32 with ONNX Runtime (CUDA with TF32 disabled when available, otherwise
the CPU, never a silent fallback). Write `reference.json` and a candidate
`reference-metrics.yaml` for a person to review. It never edits `model.yaml`.

A model packaged as a deployment folder has no graph to run on a host. Its baseline omits
`--model-dir` and runs the pinned source checkpoint in the precision the checkpoint declares,
such as FP32 for Whisper or BF16 for a generative checkpoint published in BF16. It takes the
same `--dataset`, `--output` and `--validate-only` and writes the same two files. Record the
precision and the device type that ran it in `conditions`. One run on one device does not
establish the score on other GPUs.

An LLM or VLM baseline pins its checkpoint's repository and revision and calls `run` from
[`genai_reference.py`](../../../../tools/model_report/genai_reference.py), which reads the sample
counts and image size from `model.yaml` and scores the same questions as `genai_accuracy.py`.
It also takes `--checkpoint` for a local copy of the pinned revision. Follow the
[GenAI baseline](../../../../docs/local-accuracy-development.md#genai-baseline) steps.

When migrating a model's baseline, read its `--help` and docstring first. Preserve its dataset
arguments, dependencies, sample count and any prepared inputs such as prompt embeddings. Check
the sample IDs before attributing a score difference to quantization. A full split and a seeded
subset can produce different scores even on the same FP32 model.

The baseline imports names from `accuracy.py`, `inference.py` and `calibration.py`: graph
constants, preprocessing, defaults, proposal selection, decoding, dataset readers and scoring.
Those names and their host imports are its interface. Keep them importable without PyNeat or the
Model Compiler, and keep declared subset and full-set evaluation working. Rename or move one only
together with every baseline that imports it.

## Shape

Keep the module docstring short: one sentence on what the baseline scores, a pointer to
`docs/local-accuracy-development.md`, and the steps it shares with `accuracy.py` versus the
host steps replacing Neat (no duplicated setup steps or shell commands). `main` comes last and reads as the evaluation: select the samples with
`accuracy.load_dataset`, open the converted graphs, predict, score with `accuracy.evaluate`, and
save with `onnx_baseline.save`. The script holds the evaluation steps and the model's choices. The math
and the ONNX and report utilities come from `tools/model_report/`. A one-graph detector such as
YOLO26n supplies a transform and decoder to a shared image loop. The loop prepares each
HWC image as an NCHW batch and converts the detections to COCO rows.

```python
from functools import partial

from model_report import yolo_detection_baseline as baseline

SELECTION = boxdecode.Selection(top_k=Yolo26n.TOP_K, score_threshold=Yolo26n.SCORE_THRESHOLD)
CONDITIONS = f"{IMAGE_SIZE}x{IMAGE_SIZE} letterbox, best class per cell, {SELECTION}"


def preprocess(content: bytes) -> np.ndarray:
    """Return the RGB letterbox scaled to [0, 1], as HWC float32."""
    image = preproc.letterbox(decode_image(content), IMAGE_SIZE)
    return image.astype(np.float32) / np.float32(255)


def detect(session: ort.InferenceSession, image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Return [x1, y1, x2, y2, score, class] rows in the pixels of the original width x height image."""
    # bbox_0..2 then class_logit_0..2, from stride 8 to 32.
    heads = onnx_baseline.run_heads(session, surgery, image)
    boxes = boxdecode.decode_ltrb(heads[:3], heads[3:], surgery.STRIDES, SELECTION)

    return boxdecode.restore(boxes, IMAGE_SIZE, width, height)


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    ground_truth, image_ids, available, categories = accuracy.load_dataset(args.dataset_dir, args.limit)
    records = onnx_baseline.coco_records(ground_truth, image_ids, validate_only=args.validate_only)

    graph = args.model_dir / "model.onnx"
    session = onnx_baseline.open_session(graph)

    detections = baseline.predict(args.dataset_dir, records, categories, accuracy, preprocess, partial(detect, session))

    if args.validate_only:
        return 0

    if not len(detections):
        raise SystemExit(f"{args.model_id} produced no detections on the selected COCO images")

    metrics, _ = accuracy.evaluate(ground_truth, detections, image_ids)
    onnx_baseline.save(args, {graph: session}, image_ids, available, metrics, CONDITIONS)

    return 0
```

A model with several graphs opens each one in `main` and runs the CPU steps between them in `predict`,
as [D-FINE Nano](../../../../models/dfine_n/scripts/baseline_accuracy.py) does with its backbone and decoder.

[Nemotron 320 ms](../../../../models/nemotron_3_5_asr_streaming_0_6b_320ms/scripts/baseline_accuracy.py)
keeps the class and replaces only where the tensors go:

```python
class FP32Transcriber(Nemotron_3_5_AsrStreaming_0_6b_320ms):
    ...
    def encode(self, inputs: dict[str, np.ndarray]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        ...
```

Its windowing, frontend, greedy decoding, language prompt, recording order and scorer are those of
`accuracy.py`.

[DETR ResNet-50](../../../../models/detr_resnet_50/scripts/baseline_accuracy.py) keeps
`accuracy.py`'s image selection, reader and scorer, and stands host steps in for Neat's native
preprocessing and box decoder. Its docstring says where resize rounding can differ.
Name a multi-step image loader inside `predict`, as
[`coding-style.md`](../../../coding-style.md#make-intermediate-results-visible) shows.

## Mistakes to avoid

```python
# Bad: sample selection, the empty-result rule and the scorer call are hidden in a shared module.
return baseline.score(args, accuracy, dataset, {graph: session}, preprocess, detect, CONDITIONS)
```

The good form is the `predict` and `main` in [Shape](#shape). Moving steps into the script must not
change the samples, checks, metrics or scores.

```python
# Bad: a second copy of the scorer can drift from the DevKit's.
detections.append([image_id, x1, y1, x2 - x1, y2 - y1, score, category])
```

```python
# Good
rows.append(accuracy.coco_rows(boxes, record["id"], categories))
```

```python
# Bad: a different resize and hand-written limits. The gap to the DevKit no longer measures quantization.
image = cv2.resize(decode_image(content), (IMAGE_SIZE, IMAGE_SIZE))
SELECTION = boxdecode.Selection(top_k=100, score_threshold=0.05)
```

```python
# Good: the host version of the class's letterbox, with the class's decoder settings.
image = preproc.letterbox(decode_image(content), IMAGE_SIZE)
SELECTION = boxdecode.Selection(top_k=Yolo26n.TOP_K, score_threshold=Yolo26n.SCORE_THRESHOLD)
```

## Exceptions

- An LLM or VLM baseline has no converted graph. It keeps the shared protocol in
  `genai_reference.py`, as [Interfaces](#interfaces) describes.
- For a tiled protocol such as DOTA, import the window and merge functions `accuracy.py` uses
  and score whole images, as the DevKit evaluation does.
- For a speech baseline with the same `transcribe` interface, pass the reference transcriber to
  `accuracy.predict()`. This preserves prompt selection, recording order and timing.
  [The speech tests](../../../../tests/test_speech_models.py) check the shared path.
- Keep a stand-in that only one model needs in its baseline script. For example, SegFormer
  interpolates logits to 1280×720 and selects the class there. Then it calls the same
  label alignment as `accuracy.py`. Resizing directly to label dimensions changes the score.

## Failure

- Pushes do not run the baseline. After moving a helper in `accuracy.py` or `inference.py`,
  check its imports and run the baseline locally or through [manual GPU evaluation](../../../references/ci-flow.md#reference-accuracy).
- No stage fingerprint includes `preproc.py`, `boxdecode.py` or a `*_baseline.py` module, so a push
  reruns nothing after an edit there. List the callers with
  `grep -rnw <function> models tools tests`, including shared modules that call it. Rerun each
  affected baseline on the same samples and compare its scores. If a score changes, refresh that model's
  reference for review. If a rerun is not possible, report which references are unverified.
- A change to its methodology changes the published reference. Keep methodology and results
  unchanged unless the change is about them, and state the new result in the pull request.
- A changed `model.yaml` score comes from a reviewed `reference-metrics.yaml`, never from an
  estimate or a published score. For an ONNX model the baseline is the only reference of the
  model browser and the 8% check. A published score that differs from it is a diagnostic of
  conversion, surgery or runtime differences, not a reason to change the baseline.

## Sharing host code

Share mechanisms and keep the evaluation in the model's script, even when sibling scripts then
repeat a few lines:

| In `tools/model_report/` | In each `baseline_accuracy.py` |
|---|---|
| letterbox, crop and normalize math (`preproc.py`) | which preprocessing runs, with the model's size, mean and scale |
| box, keypoint and mask decoding math (`boxdecode.py` and the family modules) | which decoder runs, with the inference class's threshold and top K |
| ONNX sessions, output checks and file hashes (`onnx_baseline.py`) | which graphs run and what connects them |
| image reading and prefetching, and the reference files (`onnx_baseline.save`) | sample selection, the empty-result rule, the call to `accuracy.evaluate` and `CONDITIONS` |

The baseline can use the model's [accuracy helpers](accuracy-helpers.md), which load without PyNeat.
Only host scripts import the shared baseline modules. When a shared function loses its last caller,
confirm that with the `grep` in [Failure](#failure), then delete it.

```python
# Bad, in tools/model_report/boxdecode.py: the shared decoder knows a model.
if model_id == "yolo26n":
    top_k = 300

# Good, in the model's baseline_accuracy.py: pass the settings of the inference class.
top_k, score_threshold = Yolo26n.TOP_K, Yolo26n.SCORE_THRESHOLD
```

Keep the graph’s batch size unless it accepts a dynamic batch. Before using larger
batches, check the last partial batch, compare predictions and metrics on the same
samples and measure the speedup on the target device.

## Checks

- Run it on the same sample as `accuracy.py` and compare with the declared `reference_metrics`.
- Run `--validate-only` first, then check that `reference.json` records each graph's or
  checkpoint's sha256 or revision and the expected sample count.
- Import the baseline with PyNeat, AFE and `sima_utils` blocked, as
  [host imports](../../models-write-tests/references/model-tests.md#host-imports) shows. After
  changing a shared helper, check that the intermediate files and results still match.
- Explain each difference from the compiled path in the docstring.
