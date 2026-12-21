# `performance.py`

## Contents

- [Purpose](#purpose)
- [Interfaces](#interfaces)
- [Shape](#shape)
- [Example](#example)
- [Preprocessing options](#preprocessing-options)
- [Exceptions](#exceptions)
- [Failure](#failure)
- [Checks](#checks)

## Purpose

`performance.py` measures the configured package on real inputs and states what the
timing covers. It follows the [canonical script](../../../../docs/benchmarking.md#the-performance-script)
and the [benchmark input](../../../../docs/benchmarking.md#benchmark-input), or the
[multi-component script](../../../../docs/benchmarking.md#multi-component-models). The customer
reference is the shipped
[performance script](../../../../skills/sima-benchmark-model/references/performance-script.md).

## Interfaces

| In | Out |
|---|---|
| `--mpk`, `--dataset <id>=<dir>`, `--output`, and `--resources` when declared | `model-report.json` from `model_report.from_performance` |
| `read_rgb`, `letterbox_to_720p` and the frame size from `model_inputs.frame` | `workload`: one line naming the dataset, the image, the frame, the preprocessing and the decoder settings |
| the model class from `inference.py`, with its defaults | `Not timed:` at the end of `workload`, naming each step outside timing |

## Shape

Name the timed input and what the measurement excludes. Avoid narrating every
function call or repeating the DevKit setup. Keep the example reproducible.

Image models with `inference.py` select one real input, call `infer()`, close the runners, measure and save. Prefer
`load_inputs` and `benchmark` when they name a real step. There is no mandatory helper list and no
generic dataset runner. Use a `save_report` only when it does more than forward one call.

- Pick the measured image with a fixed seed and identify it in the report. Keep selection
  inside `load_inputs` unless another caller needs it.
- Open the package once and keep it alive through timing. Resolve files with
  `model_inputs.package` outside the measured workload.
- Inside the model context, call `infer()` once on the selected frame, with any prepared input
  built once. The class's own output checks run, so a runner failure, a wrong shape or a nonfinite
  value stops the stage before timing. This call is outside the report.
- Close the runners, then measure the exposed components with Core's benchmark, or run a
  specialized pipeline that owns its runners. The timed loop need not call `infer()`.
- Move support code to `scripts/utils/performance_helpers.py` only when it hides the timing
  boundary, such as the threads, pushes and drains behind RF-DETR's overlapped throughput.
  Keep the helper private to performance and [test stage isolation](helpers.md#stage-ownership).
- Existing module-level scripts are valid. For new or refactored scripts, call `main()` under
  `if __name__ == "__main__":`. Avoid `raise SystemExit(main())`, because
  `tests/test_model_report.py` runs each single-component script with `runpy` and checks its
  options.

## Example

For YOLO26n, the order is: infer once on the selected frame, then benchmark the configured model
after its runners close, while the package files stay in place:

```python
def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    image, frame = load_inputs(args.dataset_dir)

    with model_package("yolo26n", {"model": args.mpk}) as model_package_dir:
        with Yolo26n(model_package_dir) as yolo:
            yolo.infer(frame)

        # The runners are closed. Core can benchmark the model while its package is still available.
        report = benchmark(yolo, frame, f"{args.dataset_id} {image.name}")

    report.save(args.output)
```

`model_package` uses the supplied directory when it matches the package layout. Otherwise it
stages a temporary directory. Keep it open through Core's benchmark.

```python
# Bad: the timer includes copies, and the temporary package may be gone before the benchmark.
with model_package("yolo26n", {"model": args.mpk}) as model_package_dir:
    with Yolo26n(model_package_dir) as yolo:
        started = time.monotonic()
        yolo.infer(frame)
        latency_s = time.monotonic() - started
report = benchmark(yolo, frame, name)
```

```python
# Good: the check runs once, the runners close, and Core times the configured model in the package.
with model_package("yolo26n", {"model": args.mpk}) as model_package_dir:
    with Yolo26n(model_package_dir) as yolo:
        yolo.infer(frame)
    report = benchmark(yolo, frame, name)
```

## Preprocessing options

The Neat options here and in `accuracy.py` ask for each preprocessing step with the settings that
describe it: a color format, a preset or `normalize.has_explicit_stats = True`, and `resize.mode` or
`pad_value` with `resize.enable = AutoFlag.On`. They set no `preprocess.enable`, no
`color_convert.enable` or `normalize.enable` On, no resize size (Neat reads it from the MPK), and no
`scaling_type`. On the image route, normalization with neither a preset nor explicit statistics
stays off, so a model that takes raw pixels says so with `normalize.enable = AutoFlag.Off`.

```python
# Bad: legacy switches and a fixed size that can disagree with the MPK.
options.preprocess.enable = True
options.preprocess.normalize.enable = pyneat.AutoFlag.On
options.preprocess.resize.width, options.preprocess.resize.height = 640, 640
```

```python
# Good: YOLO26n's constructor names each step by its settings. Neat reads the size from the MPK.
options.preprocess.kind = pyneat.InputKind.Image
options.preprocess.resize.mode = pyneat.ResizeMode.Letterbox
options.preprocess.resize.enable = pyneat.AutoFlag.On
options.preprocess.normalize.has_explicit_stats = True  # pixels / 255
```

## Exceptions

- When the model prepares a tensor on the CPU, reuse that transform for the
  selected input. Name the excluded work in the report. Keep independent
  image and text measurements separate from cosine scoring.
- A tracker checks a prompted frame and the next frame before timing.
  Only the image encoder may work ahead of state updates.
- For synthesis, use real text and a packaged voice. Feed predicted durations
  and masks into denoising and the vocoder. State whether timing includes WAV output.
- A multi-component pipeline such as RF-DETR Nano keeps its own runners, CPU stage and timing
  boundary. Its latency pass runs one frame at a time. Its throughput pass overlaps Neat's
  preprocessing and the backbone, the proposal selection on the CPU, and the decoder. It samples
  board telemetry over the same span, and its timing ends at the decoder outputs, before CPU box
  decoding. It then measures each component alone with Core.
- When another model supplies the inputs, check one prepared sample with
  `infer()` and time the consumer alone. For example, a matcher uses a pair
  of stored feature sets for both runs. Its benchmark needs no extractor.
- A prepared input, such as YOLO-World S's `prompt_embeddings`, is built once before the single
  `infer()` call and the timed passes. The CPU work it needs, such as tokenization, is named after
  `Not timed:`. YOLO-World S reads the selected RGB image at its original size,
  prepares a 640×640 tensor on the CPU and times the text encoder and detector separately.
- An LLM or VLM that MoLE measures has no model class. Its `main(argv=None) -> int` parses
  `--deployment` and `--output`, a speculative one also `--baseline`, calls `measure` from
  `model_report.generation_benchmark`, and returns 0 to `raise SystemExit(main())`, because no
  `runpy` test reads its options. Every ordinary and every speculative one holds the same code,
  which `tests/test_llima_benchmark.py` checks ([the shared module rule](../../../rules.md#benchmark)).
- Speech recognition skips the image check. The shared measurement warms up on recordings
  and starts each transcription from fresh state. The script reads recordings with
  `model_inputs.fleurs` and measures with
  `measure_transcription` and `report` from `model_report.speech_performance`. It wraps the class's `transcribe` with
  `speech_timing.timed_transcribe()` and binds per-recording options such as the language with
  `functools.partial`. Its `pipeline` sentence names the dataset and what runs on each recording,
  with each size read from the runtime files.
- A script runs each MPK through `pyneat.Model`. A hand-built `Graph` names a checkable reason in
  the module docstring, as Nemotron's names Core's missing execution plan and MLA stats.

## Failure

If the precheck fails, stop before timing, close the runners and replay the selected input
through the standalone class with the same package and defaults.

- A failure of the single `infer()` call fails the stage, even when `tests.yaml` skips the report
  test.
- An empty dataset directory fails with the directory and the expected subfolder.
- A specialized pipeline that pulls fewer outputs than it pushed fails with the component and the
  count, rather than reporting a rate from a stalled run.
- A missing telemetry value is reported with its reason, as Nemotron reports MLA stats it cannot
  collect, never dropped silently.

## Checks

- `tests/test_model_report.py` fails each legacy or redundant preprocessing setting in every model
  script and runs each single-component script with `runpy`.
- `tests/test_speech_models.py` enforces both speech shapes.
- Test the check before timing and the timed workload as
  [Model tests](../../models-write-tests/references/model-tests.md#what-to-check) says.
- Check the MLA clock first. Match the CPU clock and SoM variant (`cat /proc/device-tree/model`)
  to the reference. Compare both paths on the same board with the same package and inputs
  ([`rules.md` "Benchmark"](../../../rules.md#benchmark)).
