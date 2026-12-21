# `baseline_accuracy.py`

## Purpose

Every baseline is `scripts/baseline_accuracy.py`, and its `reference_metrics` entry has origin
`baseline` and `script: scripts/baseline_accuracy.py`. A model needs no other baseline script.
An ONNX model that declares `accuracy` needs this script before `model.yaml` records a score,
so the GPU run can produce the first `reference-metrics.yaml` for review.

Run the original FP32 model on the host as a [separate reference](../../../rules.md#benchmark).
Follow the DevKit prediction as closely as possible: import the sample draw and scoring from
`accuracy.py` and the CPU steps from the model class, rather than copying them. Where the
DevKit uses Neat's preprocessing or BoxDecode, use their generic host versions in
`tools/model_report/preproc.py` and `boxdecode.py`. The model's script chooses the
parameters, taking them from its inference class where it has them. The two runs are comparable,
not bit-identical: a host version may round differently, so explain each difference. See the [baseline](../../../../skills/sima-benchmark-model/references/accuracy.md#baseline).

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
precision and the device type that ran it in `conditions`; one run on one device does not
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

The module docstring names the steps it shares with `accuracy.py` and those it replaces, and how to
run it. Then the same parse → load → predict → evaluate → save order as
[`accuracy.md`](accuracy.md#shape), importing the shared steps rather than copying them.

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
preprocessing and box decoder; its docstring says where resize rounding can differ.
Name a multi-step image loader inside `predict`, as
[`coding-style.md`](../../../coding-style.md#make-intermediate-results-visible) shows.

## Exceptions

- For a speech baseline with the same `transcribe` interface, pass the reference transcriber to
  `accuracy.predict()`. This preserves prompt selection, recording order and timing.
  [The speech tests](../../../../tests/test_speech_models.py) check the shared path.
- Keep a stand-in that only one model needs in its baseline script. For example, SegFormer
  interpolates logits to 1280×720 and selects the class there. Then it calls the same
  label alignment as `accuracy.py`. Resizing directly to label dimensions changes the score.

## Failure

- Pushes do not run the baseline. After moving a helper in `accuracy.py` or `inference.py`,
  check its imports and run the baseline locally or through [manual GPU evaluation](../../../references/ci-flow.md#reference-accuracy).
- No stage fingerprint includes `preproc.py`, `boxdecode.py` or another host scorer. After
  changing one, find every baseline that imports it and rerun those references by hand.
- A change to its methodology changes the published reference. Keep methodology and results
  unchanged unless the change is about them, and state the new result in the pull request.
- A changed `model.yaml` score comes from a reviewed `reference-metrics.yaml`, never from an
  estimate or a published score. For an ONNX model the baseline is the only reference of the
  model browser and the 8% check. A published score that differs from it is a diagnostic of
  conversion, surgery or runtime differences, not a reason to change the baseline.

## Sharing host code

Keep graph names, transformations and model settings with the recipe. Share an identical
scoring loop in `tools/model_report/` when several models can use it without branching
on model IDs. For example, each ImageNet model passes its own preprocessing function
to `imagenet_baseline.score`. Only the host scripts import these helpers.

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
