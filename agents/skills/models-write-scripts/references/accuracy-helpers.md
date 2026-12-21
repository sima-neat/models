# `utils/accuracy_helpers.py`

This helper holds all non-SiMa plumbing behind [`accuracy.py`](accuracy.md): CLI argument and
`--mpk` parsing, `RunnerQueue`, CPU prefetching, progress logging, report assembly, dataset file
parsing, format conversion (such as COCO row/stat builders), and scoring geometry (such as DOTA
label parsing, Shapely overlap indexing, or YFCC100M intrinsics/pair readers). Pack those
mechanics here across simple and complex models alike so `accuracy.py` stays short and shows only
the evaluation protocol: dataset selection with `subset.sample`, the Neat prediction loop on the
inference class's graph, scoring, and `main()`. It queues work on the graph `inference.py`
configured and never configures one.

## Interface

| | |
|---|---|
| Callers | `accuracy.py` and [`baseline_accuracy.py`](baseline-accuracy.md) |
| Import | `from utils.accuracy_helpers import RunnerQueue, coco_rows, parse_args, prefetched, save_report` |
| May import | the standard library, NumPy, `model_report`, and pure-host geometry packages such as Shapely. No PyNeat, ONNX, Torch or AFE at module level, because the baseline loads it on a host |
| Takes | component handles, run options, loaders, classes, metric names and counts as arguments |
| Returns | ordered results, parsed arguments, dataset records, converted rows or a saved report |
| Reruns | accuracy if `accuracy.py` imports the file, even if only the baseline calls the edited function |

## What goes here

| Move | Preferred name |
|---|---|
| CLI argument parsing and `--mpk` validation | `parse_args`, `parse_mpks` |
| push, pull and pair results with their samples on one runner | `RunnerQueue` |
| ordered loading on a bounded worker pool | `prefetched(load, items)` |
| progress on stderr | `log_progress(count, total, started)` |
| report assembly and stdout summary | `save_report` |
| dataset file/manifest parsing, row conversion and low-level scoring geometry | `coco_rows`, `coco_stats`, `ground_truth`, `best_overlaps`, `window_image`, `merge`, `read_pairs`, `read_images` |

`RunnerQueue` takes the configured component and the `RunOptions` as arguments. It never builds a
`ModelOptions` or imports PyNeat.

```python
# Bad, in accuracy_helpers.py: a second graph whose settings can drift from inference.py's.
self.model = pyneat.Model(str(mpk), detector_options())
```

```python
# Good, in accuracy.py: the helper queues on the class's graph.
with RunnerQueue(model.model, options) as queue:
    queue.push(model.frame_tensor(image), record)
```

## What stays in `accuracy.py`

- the dataset, split, annotation file and seeded limit
- the metric names and what each one means, such as D-FINE's `METRICS` and `MAX_DETECTIONS`
- a dataset's tiling and merge, such as DOTA's windows
- the prediction loop, including which results it keeps and how it treats an empty prediction
- the conversion to the scorer's format, the scorer call and every denominator
- `evaluated_samples` and `available_samples`

The baseline scores with the same functions, so a hidden rule here changes both scores without
showing in either script.

## Example

```python
# Bad, in accuracy.py: which images count, and what happens to an image without detections, is hidden.
stats = run_evaluation(model, args)
```

```python
# Good, in accuracy.py: the helper queues and pairs. The script shows the protocol.
def collect_boxes() -> None:
    """Decode the oldest decoder result into COCO rows."""
    record, sample = decoder.pull()
    boxes = model.decode_boxes(sample.tensors, record["width"], record["height"])
    rows.append(coco_rows(boxes, record["id"]))
    log_progress(len(rows), len(records), started)
```

## When to omit it

- Several models need the same metric calculation without model-specific branches. It belongs in
  `tools/model_report/`, as `speech_error_rates` does. The dataset loop that calls it stays in the script.
- `performance.py` needs the code. Each benchmark keeps its own helper, even when a few lines
  match, so an accuracy edit never reruns performance.
- The code decodes or preprocesses. That belongs to the model class in
  [`inference.py`](inference.md), or to [`calibration.py`](calibration.md) for host preprocessing.

## Checks

- Read `accuracy.py` alone. The split, limit, metrics, empty results and denominators are visible.
- The helper imports with PyNeat, AFE and `sima_utils` blocked
  ([host imports](../../models-write-tests/references/model-tests.md#host-imports)).
- When changing a queue, check that rejected inputs, timeouts and worker errors cannot produce
  a partial score. Reuse an existing failure test when the queue behavior is the same.
- `tests/test_script_helpers.py` passes, and an edit changes only the accuracy fingerprint.
