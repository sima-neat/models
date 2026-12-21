# `accuracy.py`

## Contents

- [Purpose](#purpose)
- [Interfaces](#interfaces)
- [Evaluation protocol](#evaluation-protocol)
- [Shape](#shape)
- [Scheduling](#scheduling)
- [Example](#example)
- [Sampling](#sampling)
- [Exceptions](#exceptions)
- [Failure](#failure)
- [Checks](#checks)

## Purpose

`accuracy.py` scores the model's public predictions on the DevKit with the dataset's own protocol.
It owns dataset selection, conversion to the scorer's format and scoring. The model class owns the
prediction ([`rules.md` "Benchmark"](../../../rules.md#benchmark)). The customer reference is
[the accuracy script](../../../../skills/sima-benchmark-model/references/accuracy.md#the-accuracy-script).

Use the Neat preprocessing and decoder selected in `inference.py` wherever supported.
A queue can overlap predictions. It must keep the same transforms, thresholds and postprocessing
as a single call to `infer()`. Compare both paths on the same input before scoring a full split.

## Interfaces

| In | Out |
|---|---|
| the [accuracy arguments](../../../../docs/local-accuracy-development.md#the-accuracy-script): `--mpk <component>=<path>`, `--dataset <id>=<dir>`, `--output`, `--limit`, and `--resources` when declared | `model-report.json` with, per dataset, `metrics`, `split`, `evaluated_samples`, `available_samples` and `details` with the stage's existing timing fields |
| `scripts/requirements-accuracy.txt`, pinning every extra package the run imports, including through siblings | the rounded metrics as one JSON object, the last line on stdout |
| | progress and scorer messages on stderr through `log()` from `model_report` |

## Evaluation protocol

After the command, give a short protocol and its source. Omit setup steps and
implementation details like function names. Keep the training
conventions that affect evaluation, the split and sampling unit, the transforms, the decoding,
the metric definitions, and every intentional deviation from the reference protocol.

Choose the inference defaults from the original evaluation protocol. Check that the
candidate limit and score threshold preserve recall before comparing precision profiles.
For example, limiting a detector to one displayed box can hide most objects in a crowded
scene. Use the same settings for performance and the host baseline. Document any
difference from the published evaluation.

## Shape

Keep scoring helpers available to the baseline on hosts without PyNeat.

Parse arguments and verified component paths → load and sample the dataset → open the model on
the staged package → predict → evaluate → save. Prefer these functions, each named for its step:

- `parse_args(argv)` and `parse_mpks(values)`. `parse_mpks` accepts exactly the component IDs
  `model.yaml` declares and exits with them:
  `--mpk must name exactly backbone=<path> and decoder=<path>`.
- `load_dataset(...)` builds the population the protocol scores, in a fixed order, and draws from
  it ([sampling](#sampling)).
- `prefetched(...)`, where useful, prepares the next samples on a local bounded CPU pool
  ([scheduling](#scheduling)).
- `predict(model, ...)` runs the model's predictions on every sampled ID, including those with no
  prediction, and reports progress. It schedules them as [scheduling](#scheduling) describes.
  For speech, transcribe one recording at a time with fresh state (see [Exceptions](#exceptions)).
- `evaluate(...)` applies the evaluation policy. Convert results to the dataset format once, either as predictions arrive or before scoring.
- A short `main(argv=None) -> int` that returns 0 to `raise SystemExit(main())`. `performance.py`
  differs: its `main()` returns `None` ([shape](performance.md#shape)).

Keep the inference loop and the scorer call in this file, so a reader follows the evaluation in
one place. Dataset mapping, progress, category conversion and evaluation policy stay local, not in
a shared helper. Preserve seeded limits, counts and score semantics.

Move support code to `scripts/utils/accuracy_helpers.py` only when it hides the evaluation, such as
custom result pairing or runner failure handling. Keep the helper private to accuracy and
[test stage isolation](helpers.md#stage-ownership).

## Scheduling

```text
verified package → inference class → configured component handles
    ├─ infer()          synchronous, one input: the customer path
    ├─ accuracy.py      local CPU prefetch → local bounded push/pull → ordered metrics
    └─ performance.py   times the same steps
```

Accuracy scores the predictions a customer gets from `infer()`, but need not call `infer()` per
sample. The contract is **prediction parity and graph parity**: the same tensors, component
transfers, preprocessing, decoding and defaults as the synchronous path, on the class's own
configured handles.

- **Reuse, never rebuild.** Open the class on the staged package and use its configured handles
  (such as `model.model`) and existing operations (such as `Yolo26n.frame_tensor` and
  `Yolo26n.detections`). Never construct a second `ModelOptions` or graph, copy a decoder into
  accuracy, or add a model method, flag or shared helper for scheduling.
- **Prefetch on the CPU.** Prepare independent samples ahead on a bounded worker pool: reading,
  decoding and expensive host transforms that are safe off the main thread. Keep each owned
  buffer alive until the model has consumed it. Size workers and depth to the workload.
- **Queue independent predictions.** Prefer a local bounded `push`/`pull` loop on the configured
  runner over per-sample `infer()` or `run()`. Pair each result with its sample ID, source
  geometry and any other context the decoder needs. Verify output order before relying on it.
  Check every `push`, use a timeout on `pull`, compare pulled with pushed counts, call
  `close_input()` and drain the tail. Release the runner on completion, failure and early exit.
  Keep valid empty predictions. Keep one production path, with no switch back to a slower one.
- **Stay synchronous when justified.** Keep the existing operation, and say why in a comment or
  the description, when queues would duplicate substantial model logic, share unsafe state or add
  complexity without a measured benefit. Stateful sequences keep their task methods:
  `transcribe()` starts each recording with fresh state, and tracking keeps per-object memory in
  order. Only independent inputs, such as whole recordings, may be prepared ahead.
  For local FLEURS recordings, keep the simple WAV reader unless overlapping reads saves
  measurable stage time.

For a detector such as YOLO26n, build the runner on the first frame tensor. Set
`RunOptions.queue_depth` to the local bound and leave `overflow_policy` at its default, which
blocks a full queue under the default preset. Keep the frame
tensor and its image ID together until the corresponding output arrives. At the bound, pull
one result before pushing another. After the last push, close input and collect the remaining
results. Pass the tensors to `model.detections` and the boxes to `coco_rows`. Close the runner
in a `finally` block.

`pull()` returns nothing both at the end of the stream and on a timeout, so the pushed count
decides when the loop ends:

```python
# Bad: a timeout ends the loop like the end of the stream, and the score silently covers fewer images.
while (sample := runner.pull(PULL_TIMEOUT_MS)) is not None:
    rows.append(coco_rows(model.detections(sample.tensors), next_id(), categories))
```

```python
# Good: YOLO26n's collect() pairs each result with the oldest frame in flight and fails on a gap.
sample = runner.pull(PULL_TIMEOUT_MS)
record, _ = in_flight.popleft()  # the tensor stayed referenced until now
if sample is None or not sample.tensors:
    raise RuntimeError(f"no result for image {record['id']} within {PULL_TIMEOUT_MS} ms")
rows.append(coco_rows(model.detections(sample.tensors), record["id"], categories))
```

For a multi-component model, draw the dependencies for one sample first. RF-DETR can
queue the next frame on `model.backbone` while scoring the previous frame. For each
frame, pass its backbone outputs through `model.decoder_inputs` before using `model.decoder`.
Keep those tensors alive until the decoder finishes. Leave the class's private runners
alone. When a component depends on the previous step's state, keep those steps in order.

When decoder inputs share backbone buffers, a full decoder queue can hold every
backbone output buffer. Drain one decoder result and release its inputs before
the next backbone push or pull, as D-FINE N does. Test with a bounded buffer pool.

If a queue would duplicate the decoder, check whether scoring can overlap the next prediction.
[SuperPoint Open](../../../../models/superpoint_open/scripts/accuracy.py) passes owned features
to a CPU worker, bounds the number of pending pairs and collects scores in order.

## Example

For a detector such as YOLO26n, pass every prediction to the scorer before applying any display filter.
Use every sampled image ID when scoring, including images for which the model found nothing.

```python
def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    mpk = parse_mpks(args.mpk)

    ground_truth, image_ids, available, categories = load_dataset(args.dataset_dir, args.limit)
    records = ground_truth.loadImgs(image_ids)

    with model_package("yolo26n", {"model": mpk}) as model_package_dir, Yolo26n(model_package_dir) as model:
        detections, inference_seconds = predict(model, args.dataset_dir / IMAGES, records, categories)

    stats, scoring_seconds = evaluate(ground_truth, detections, image_ids)

    details = {
        "detections": len(detections),
        "inference_seconds": round(inference_seconds, 1),
        "scoring_seconds": round(scoring_seconds, 1),
    }
    save_report(args, stats, len(image_ids), available, details)
    return 0
```

`predict` names its image loader so the reader sees each worker's job and where the clock starts,
as [`coding-style.md`](../../../coding-style.md#make-intermediate-results-visible) shows.
The class's decoder returns boxes in image pixels, the same boxes `model.infer(image)` returns.
`predict` converts corners to widths and heights and class indices to COCO category IDs, and
applies no second decoder, resize undo or display filter.

```python
# Bad: a display threshold and a second resize undo change what COCO scores.
boxes = boxes[boxes[:, 4] >= 0.25]
boxes[:, :4] *= scale
```

```python
# Good: every box the class returns, already in image pixels, goes to the scorer.
rows.append(coco_rows(model.detections(sample.tensors), record["id"], categories))
```

## Sampling

- Score `subset.sample(population, args.limit)` from `model_inputs`. Without `--limit` that is the
  whole population. With it, every model draws the same seeded sample, and CI passes
  the datasets' `samples` as `--limit`, so the draw decides the published score.
- Each entry of `accuracy.datasets` in `model.yaml` declares its own `samples`. A PyNeat script
  takes one `--limit`, so every dataset that declares `samples` declares the same number
  (`validate_benchmark_declarations` checks it), and a dataset without `samples` must be no larger
  than that. A MoLE script takes one `--limit <name>=<count>` per dataset, so each may differ.
- The population is every sample the protocol scores. A constant such as a fixed number of classes
  hides a subset from `model.yaml`.
- A protocol that counts larger units passes those units to `subset.sample` and scores each drawn
  unit whole. DINO draws ImageNet classes, so `samples: 5000` scores 100 classes of 50
  images. Check the units before setting a limit. For example, SuperPoint's local `--limit`
  counts sequences and its report counts five pairs per sequence. Its declared run uses every
  sequence. A declared subset must use the same unit as `evaluated_samples`.
- `available_samples` counts the population and `evaluated_samples` what was scored. A model whose
  full split would run past the job limit sets `samples` on its
  [accuracy datasets](../../../../docs/metadata-schema.md#accuracy).

## Exceptions

- Segmentation keeps incremental scoring: SegFormer accumulates a confusion matrix per image
  instead of holding every map.
- RF-DETR Nano starts from original RGB frames and keeps its COCO category IDs unchanged.
  The class keeps the 300 highest-scoring box-class pairs before filtering unused categories, and
  the output limit applies only to valid detections.
- Stateful sequences stay synchronous within the sequence ([scheduling](#scheduling)).
- Map each speech dataset to its reader (`model_inputs.fleurs` or `model_inputs.librispeech`).
  Apply the seeded limit to each dataset separately, capped at its size. The model
  transcribes with `speech_accuracy.transcribe_recordings`, and scores with
  `speech_error_rates.error_rates`. It wraps the class's `transcribe` with
  `speech_timing.timed_transcribe()`. Bind the language with `functools.partial` only when
  the benchmark requires a specific prompt, as Nemotron does.
- An LLM or VLM that MoLE scores has no model class. It parses `--deployment`, one
  `--dataset <name>=<path>` per dataset, `--output`, and one `--limit <name>=<count>` per dataset
  that sets `samples`, and passes them to `evaluate` from `model_report.genai_accuracy`. That
  module draws each dataset's seeded subset with `subset.sample`, prompts, scores and saves the
  report, so the script writes nothing on stdout. Every such script holds the same code, which
  `tests/test_genai_accuracy.py` checks, and `tests/test_accuracy_selection.py` accepts the
  `evaluate` call as its draw ([the shared module rule](../../../rules.md#benchmark)).
- When accuracy needs the same host processing as calibration, import it from
  [`calibration.py`](calibration.md). Its compiler imports stay inside `prepare_calibration_data`,
  so the import works on a DevKit.

## Failure

- Check the shapes of MPK outputs and reject nonfinite values in the function that converts them to
  scorer rows.
- Fail when the model produced no prediction at all, or when a declared metric has nothing to
  score, naming the metric.
- A queued loop fails on a rejected `push`, a `pull` timeout or fewer results than samples pushed,
  naming the sample or the count. A worker exception stops the stage. None of them is skipped.
- Before dropping a dependency, check every import, including through siblings. RF-DETR Nano uses
  Pillow for calibration, but its accuracy script reads images with OpenCV.

## Checks

- `tests/test_accuracy_selection.py` fails a script that slices the first n or seeds its own
  `random.Random`.
- `model-registry check-accuracy-samples` fails a run when a dataset without `samples` scored
  fewer than `available_samples`, or when an ONNX model's dataset scored a different number than
  its `samples` declares.
- Compare the old and new paths on the same package and inputs for every declared build before
  adopting a change ([`rules.md` "Benchmark"](../../../rules.md#benchmark)). For a scheduling
  change, compare ordered predictions with the synchronous path, every metric and report field,
  and end-to-end stage wall time including startup, preparation and scoring. Report prediction
  time and peak memory too. Keep the change only for equal predictions and a reproducible net gain.
- Test the scheduling contract as [Accuracy scheduling](../../models-write-tests/references/model-tests.md#accuracy-scheduling)
  says, and the [host imports](../../models-write-tests/references/model-tests.md#host-imports) the
  baseline and a DevKit rely on.
- Before changing a helper, check whether the [baseline script](baseline-accuracy.md)
  imports it.
