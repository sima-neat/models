# `baseline_accuracy.py` and `fp32_baseline_accuracy.py`

## Purpose

A new baseline is `baseline_accuracy.py` with a `reference_metrics` entry of origin `baseline`.
Earlier models keep `fp32_baseline_accuracy.py` and origin `fp32_baseline`; leave them unless
the change is about them. Both follow this guide.

Run the source model on the host as a [separate reference](../../../rules.md#benchmark).
Follow `accuracy.py` as closely as possible: import its sample draw, preprocessing,
postprocessing and scoring, and the model class's host steps, rather than copying them.
If the host cannot run a Neat kernel, use the closest available host operation and
explain the difference. Shared steps make the two runs comparable, not bit-identical:
a host operation standing in for a Neat kernel may round differently. See the [FP32 baseline](../../../../skills/sima-benchmark-model/references/accuracy.md#fp32-baseline).

For a native decoder, reproduce its selection rules before tuning accuracy. For example,
YOLO26 uses the highest-scoring class per cell, the inference class's threshold and top K,
and no NMS. Keep the same letterbox geometry and round origin and extent separately.
Pass the boxes to `accuracy.coco_rows` and use the same COCO scorer. Ranking every
cell–class pair instead can raise recall even when the network outputs are identical.

## Interfaces

`baseline_accuracy.py` keeps the interface
[`tools/model_report/onnx_baseline.py`](../../../../tools/model_report/onnx_baseline.py) defines,
as [YOLO26s](../../../../models/yolo26s/scripts/baseline_accuracy.py) shows:
`--model-dir DIR --dataset NAME=DIR --output DIR [--validate-only]`. Repeat `--dataset` for each declared
dataset. Read the sample counts from `model.yaml`. The archive variant can differ from
the evaluation split. For example, `pitts30k-val` contains the official test split, so
pass `split=accuracy.SPLIT` to `save()`. Run the pinned graph or conversion output in FP32 with
ONNX Runtime (CUDA with TF32 disabled when available, otherwise the CPU, never a silent
fallback). Write `reference.json` and a candidate `reference-metrics.yaml` for a person to
review. It never edits `model.yaml`. A GenAI model packaged as a deployment folder may instead
run the pinned source checkpoint in the dtype its authors evaluate; record that in `conditions`.

For `fp32_baseline_accuracy.py`, read this model’s `--help` and docstring before editing. A graph-based run uses
the converted ONNX files and their runtime assets. Whisper uses `--checkpoint`
and a framework model. Preserve the existing dataset arguments, dependencies,
sample limit and any prepared inputs such as prompt embeddings. Give a copyable command with
that limit. Check the sample IDs before attributing a score difference to quantization. A full
split and a seeded subset can produce different scores even on the same FP32 model.

The baseline imports names from `accuracy.py`, `inference.py` and `calibration.py`: graph
constants, preprocessing, defaults, proposal selection, decoding, dataset readers and scoring.
Those names and their host imports are its interface. Keep them importable without PyNeat or the
Model Compiler, and keep declared subset and full-set evaluation working. Rename or move one only
together with every baseline that imports it.

For `fp32_baseline_accuracy.py`, `--output` names a standalone JSON **file** with the baseline
metrics and model-specific details. Keep its keys and any stdout summary intact. The
DevKit runner writes `model-report.json` separately.

## Shape

The module docstring names the steps it shares with `accuracy.py` and those it replaces, and how to
run it. Then the same parse → load → predict → evaluate → save order as
[`accuracy.md`](accuracy.md#shape), importing the shared steps rather than copying them.

[Nemotron 80 ms](../../../../models/nemotron_3_5_asr_streaming_0_6b_80ms/scripts/fp32_baseline_accuracy.py)
keeps the class and replaces only where the tensors go:

```python
class FP32Transcriber(Nemotron_3_5_AsrStreaming_0_6b_80ms):
    ...
    def encode(self, inputs: dict[str, np.ndarray]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        ...
```

Its windowing, frontend, greedy decoding, language prompt, recording order and scorer are those of
`accuracy.py`.

[DETR ResNet-50](../../../../models/detr_resnet_50/scripts/fp32_baseline_accuracy.py) replaces
Neat's preprocessing and native decoder with the reference steps the published baseline used.
Name a multi-step image loader inside `predict`, as
[`coding-style.md`](../../../coding-style.md#make-intermediate-results-visible) shows.

## Exceptions

- For a speech baseline with the same `transcribe` interface, pass the FP32 transcriber to
  `accuracy.predict()`. This preserves prompt selection, recording order and timing.
  [The speech tests](../../../../tests/test_speech_models.py) check the shared path.
- Processing only the reference needs, such as SegFormer's bilinear interpolation of logits to each
  label map's size, lives in this script, not in `accuracy.py` or `inference.py`.

## Failure

- Pushes do not run the baseline. After moving a helper in `accuracy.py` or `inference.py`,
  check its imports and run the baseline locally or through [manual GPU evaluation](../../../references/ci-flow.md#reference-accuracy).
- A change to its methodology changes the published reference. Keep methodology and results
  unchanged unless the change is about them, and state the new result in the pull request.
- A changed `model.yaml` score comes from a reviewed `reference-metrics.yaml` or the script's
  printed output, never from an estimate. When the new baseline is not comparable with a
  published score, keep that score commented out with the reason, as
  [reference metrics](../../../../docs/metadata-schema.md#reference-metrics) describes. The
  8% reference check applies unchanged.

## Checks

- Run it on the same sample as `accuracy.py` and compare with the published `reference_metrics`.
- For `baseline_accuracy.py`, run `--validate-only` first, then check that `reference.json`
  names the conversion output's sha256 and the expected sample count.
- Import the baseline with PyNeat, AFE and `sima_utils` blocked, as
  [host imports](../../models-write-tests/references/model-tests.md#host-imports) shows. After
  changing a shared helper, check that the intermediate files and results still match.
- Explain each difference from the compiled path in the docstring.
