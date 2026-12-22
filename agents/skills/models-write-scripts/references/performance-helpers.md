# `utils/performance_helpers.py`

This optional helper holds model- or pipeline-specific non-timing plumbing behind
[`performance.py`](performance.md) beyond `model_report.performance` and
`model_inputs.frame.load_frame`: custom dataset or feature loading, runtime-file discovery and
package staging, and for [dependent components](performance.md#dependent-components) (such as
RF-DETR and D-FINE) the runner and thread handling behind overlapped throughput. Reuse
`model_report.performance` (`parse_performance_args`, `parse_multi_performance_args`, `parse_mpk`,
`parse_mpks`) and `model_inputs.frame.load_frame` directly for generic CLI, `--mpk`, and 720p
frame loading so `performance.py` stays short and shows only how SiMa runs the precheck, configures
`pyneat.BenchmarkOptions` and `model.benchmark()` (or the timed clock with `TelemetryMonitor`), and
describes the workload.

## Interface

| | |
|---|---|
| Caller | `performance.py` only |
| Import | `from model_report.performance import parse_performance_args` and `from model_inputs.frame import load_frame` directly, plus `from utils.performance_helpers import component_inputs, core_report, drain, push, queued_runners, run_together` for dependent pipelines or custom staging |
| May import | the standard library, PyNeat, NumPy, `inference.py`, `model_inputs` and `model_report`. No ONNX, Torch or AFE |
| Takes | CLI arguments, dataset paths, the model, frame, queue depth, timeout and stage functions as arguments |
| Returns | parsed arguments, the selected input frame, open runners, drained outputs, or Core's report filled from measured values |
| Reruns | performance, when `performance.py` imports it |

## What goes here

Reuse `model_report.performance` for standard CLI/`--mpk` parsing and `model_inputs.frame.load_frame`
for standard 720p dataset-frame loading. Put only model- or pipeline-specific plumbing here:

| Move | Preferred name |
|---|---|
| custom sample selection or non-720p dataset/feature loading beyond `frame.load_frame` | `load_inputs` |
| runtime-file discovery and package staging (such as Supertonic's voice/runtime layout) | `find_runtime_data`, `stage_package` |
| open runners on the class's configured components and close them on every exit | `queued_runners(...)`, `build_runner(...)` |
| push one input and raise when it is rejected | `push(runner, inputs, name)` |
| yield outputs to the end of the stream and detect a stall | `drain(runner, name, pushed, timeout_ms)` |
| run the stages on threads and raise the first failure | `run_together(*stages, runners=...)` |
| hold the measured frames, seconds and telemetry | `Throughput`, `InFlight` |
| fill Core's report format and percentiles from measured seconds, or format summary output | `core_report(latencies, throughput)`, `percentile_ms`, `save_report` |

## What stays in `performance.py`

- the input, and the one `infer()` call that checks it before timing
- warmup and measured frame counts, minimum duration and queue depth
- every `perf_counter()` call, and where telemetry starts and stops
- the operations inside the timed span, and the point where a frame counts as finished
- the `workload` text, including what is `Not timed:`

## Example

```python
# Bad, in performance.py: the reader cannot tell whether warmup, decoding or draining is timed.
throughput = run_pipeline(detector, frame)
```

```python
# Good, in performance.py: the helper drains the runner. The script starts the clock.
for outputs in drain(decoder, "decoder", pushed, TIMEOUT_MS):
    detector.detections(outputs, width, height)
    decoded += 1
    # Return the decoder's output buffers before the next pull.
    del outputs

    if decoded == WARMUP_FRAMES:
        monitor.start()
        started = time.perf_counter()
```

## When to omit it

- `model_report.performance` and `model_inputs.frame.load_frame` already cover the script's CLI,
  `--mpk`, and 720p frame loading (typical for single-component image models). Omit
  `utils/performance_helpers.py` altogether rather than adding a forwarding wrapper.
- Core's `BenchmarkOptions` and `model.benchmark()` call always stay visible in `performance.py`
  (never wrap them behind a generic `run_benchmark` helper).

  ```python
  # Bad: the wrapper hides the input and the settings, and repeats Core's timer.
  report = run_benchmark(model, frame)

  # Good: generic CLI/frame calls come from model_inputs, while BenchmarkOptions and
  # model.benchmark() stay visible in performance.py.
  model = detector.model
  options.inputs = [detector.frame_tensor(frame)]
  report = model_report.from_performance(model.benchmark(options), {"model": model}, workload=workload)
  ```
- Speech recognition models that call the shared `speech_performance.measure_transcription` and
  `speech_performance.report` already keep `performance.py` short and need no helper unless
  argument/package staging adds clutter.
- The helper would build a `pyneat.Model` or its options. The class in `inference.py` owns them.
- `accuracy.py` needs the queue too. Each benchmark keeps its own, because one shared file would make
  an accuracy change rerun performance.
- The code repeats an operation of the model class, such as `decoder_inputs`. Call the class.

## Checks

- Read `performance.py` alone. The start, stop, warmup, counts and excluded work are visible.
- Tests cover a stage that raises, a runner that stalls, and release of every runner in both cases.
- After moving code into the helper, compare the timed operations with the version before the move.
  A move that changes a measured value needs the comparison
  [`rules.md` "Benchmark"](../../../rules.md#benchmark) asks for.
- `tests/test_script_helpers.py` passes, and an edit changes only the performance fingerprint.
