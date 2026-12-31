# `performance.py`

## Contents

- [Purpose](#purpose)
- [Interfaces](#interfaces)
- [What to time](#what-to-time)
- [Shape](#shape)
- [Example](#example)
- [Dependent components](#dependent-components)
- [Preprocessing options](#preprocessing-options)
- [Exceptions](#exceptions)
- [Failure](#failure)
- [Checks](#checks)

## Purpose

`performance.py` measures how fast the model's configured Neat graph turns a real input into its result.
It follows the [canonical script](../../../../docs/benchmarking.md#the-performance-script)
and the [benchmark input](../../../../docs/benchmarking.md#benchmark-input), or the
[multi-component script](../../../../docs/benchmarking.md#multi-component-models). The customer
reference is the shipped
[performance script](../../../../skills/sima-benchmark-model/references/performance-script.md).

## Interfaces

| In | Out |
|---|---|
| `--mpk`, `--dataset <id>=<dir>`, `--output`, and `--resources` when declared | `model-report.json` from `model_report.from_performance` |
| `read_rgb`, `letterbox_to_720p`, `load_frame`, and the frame size from `model_inputs.frame`, plus generic CLI and `--mpk` helpers from `model_report.performance` | `workload`: one line naming the dataset, the image, the frame, the preprocessing and the decoder settings |
| the model class from `inference.py`, with its defaults and its configured `pyneat.Model` | `Not timed:` at the end of `workload`, naming all CPU work outside timing, such as reading the file or restoring masks |

## What to time

Measure the Neat graph that `inference.py` configures. The script imports the model class and passes
its `pyneat.Model` to Core with one real input. It builds no `ModelOptions`, graph or timer of its
own.

`Model.benchmark(options)` returns everything the report needs:

- **Latency:** a warmed-up loop with one input in flight.
- **Throughput:** a separate asynchronous pass, so preprocessing, the MLA and decoding overlap.
- **Telemetry:** power and board readings over the throughput pass.
- **MLA stats:** layer and stage times, when both `include_mla_*_stats` options are set.

| Model | Measure it with |
|---|---|
| one component, such as YOLO26n, a classifier, a segmenter or an oriented detector | `model.benchmark` on one real input |
| independent components, such as CLIP's and SigLIP 2's encoders or YOLO-World's text encoder and detector | `model.benchmark` on each one's real tensors, joined with `from_component_performance` and no combined rate |
| components that feed each other in one prediction, such as RF-DETR's | an [overlapped end-to-end measurement](#dependent-components), then `model.benchmark` on each component |
| speech recognition | RTFx and step latency from the [shared speech module](#exceptions) |

Prefer Neat preprocessing and decoding. Keep any [necessary CPU step](inference.md#check-the-graph)
in the inference class. List it after `Not timed:` in `workload` when it runs outside the graph.

```python
# Bad: the benchmark alone skips the resize that customers run.
options.inputs = [cpu_crop(frame)]

# Good: the same class prepares inputs for infer(), accuracy and Core's benchmark.
options.inputs = [model.frame_tensor(frame)]
```

```python
# Bad: predictions run one after another, so the rate is 1 / latency and hides the overlap Neat provides.
started = time.perf_counter()
for _ in range(1_000):
    segmenter.infer(frame)
fps = 1_000 / (time.perf_counter() - started)
```

```python
# Good, as YOLO26n-seg does: Core measures the configured graph, and the CPU work left is named.
options.inputs = [segmenter.frame_tensor(frame)]
report = model_report.from_performance(
    segmenter.model.benchmark(options),
    {"model": segmenter.model},
    workload=f"{image_name} in a 1280x720 RGB frame, ... Not timed: ... restoring masks to frame pixels on the CPU.",
)
```

## Shape

Keep the module docstring to 1–2 lines pointing to `docs/getting-started.md` (no duplicated
setup steps or shell commands). In `workload`, name the timed input and list excluded CPU work
after `Not timed:`. Avoid narrating every function call.

Image models with `inference.py` select one real input, call `infer()`, measure and save. Prefer
`model_inputs.frame.load_frame` for standard 720p dataset-frame loading (or `load_inputs` for
custom input selection) and `benchmark` for configuring and calling Core.
Use `save_report` only when it does more than forward one call.

- Pick the measured image with a fixed seed and identify it in the report. Reuse `frame.load_frame`
  for standard image datasets, or keep custom selection inside `load_inputs`.
- Open the package once and keep it alive through timing. Resolve files with
  `model_inputs.package` outside the measured workload.
- Inside the model context, call `infer()` once on the selected frame, with any prepared input
  built once. The class's own output checks run, so a runner failure, a wrong shape or a nonfinite
  value stops the stage before timing. This call is outside the report.
- Close the class's runners after that call. Core builds its own runners, and the MLA stats need an
  idle DevKit. The configured `pyneat.Model` stays usable.
- Build the benchmark input with the class's own operation, such as `frame_tensor`, `image_inputs` or
  `text_inputs`, so the benchmark and `infer()` run the same tensor.
- Reuse `model_report.performance` (`parse_performance_args`, `parse_multi_performance_args`,
  `parse_mpk`, `parse_mpks`) and `model_inputs.frame.load_frame` for generic CLI, `--mpk`, and 720p
  frame loading. Move the remaining model- or pipeline-specific mechanics (such as custom runtime
  staging or overlapped runner/thread handling for dependent components) to
  [`utils/performance_helpers.py`](performance-helpers.md) so `performance.py` stays short and
  shows only the precheck, `BenchmarkOptions` and `model.benchmark()` (or the timed clock with
  `TelemetryMonitor`), sample counts, warmup and exclusions.
- Put the command in `main()`, last in the file, so a caller can import the model without starting a benchmark.

## Example

For a single-component detector such as YOLO26n, the order is: infer once on the selected frame,
then benchmark the configured model after its runners close, while the package files stay in place:

```python
def main(argv: list[str] | None = None) -> None:
    args = parse_performance_args(__doc__, argv)
    image, frame = load_frame(args.dataset_dir, IMAGES)

    with model_package("yolo26n", {"model": args.mpk}) as model_package_dir:
        with Yolo26n(model_package_dir) as yolo:
            yolo.infer(frame)

        # The runners are closed. Core can benchmark the model while its package is still available.
        report = benchmark(yolo, frame, f"{args.dataset_id} {image.name}")

    report.save(args.output)
```

`benchmark` hands Core the real tensor and asks for both MLA stats:

```python
def benchmark(yolo: Yolo26n, frame: np.ndarray, image_name: str) -> model_report.Report:
    options = pyneat.BenchmarkOptions()
    options.num_samples = 1_000
    options.min_duration_ms = 60_000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    options.inputs = [yolo.frame_tensor(frame)]

    postprocess = yolo.model.info().selection.selected_post_kind

    return model_report.from_performance(
        yolo.model.benchmark(options),
        {"model": yolo.model},
        workload=(
            f"{image_name} in a {FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame, Neat preprocessing, "
            f"YoloV26 box decoder, top {yolo.top_k} above {yolo.score_threshold}, {postprocess} post-processing. "
            "Not timed: CPU image decoding and 720p letterboxing, unpacking detections, copying them to NumPy and "
            "validating them."
        ),
    )
```

```python
# Bad: a second topology. It can drift from the one customers run and accuracy.py scores.
options = pyneat.ModelOptions()
options.decode_type = pyneat.BoxDecodeType.YoloV26
model = pyneat.Model(str(args.mpk), options)
```

```python
# Good: the class owns the topology.
yolo.model.benchmark(options)
```

`model_package` uses the supplied directory when it matches the package layout. Otherwise it
stages a temporary directory. Keep it open through Core's benchmark.

## Dependent components

Core benchmarks one `pyneat.Model` at a time. When one prediction needs several components with work
between them, the script measures the whole prediction itself, as
[RF-DETR Nano](../../../../models/rf_detr_nano/scripts/performance.py) does.
RF-DETR warms up for 100 frames and measures at least 1,000 frames over at least 60 seconds
per pass. Its throughput queue holds four frames.

1. **Latency.** Time `infer()` on one frame at a time, after a warm-up. Use these times for latency
   only.
2. **Throughput.** Run the stages at the same time on different frames: Neat preprocessing and the
   backbone, the proposal selection on the CPU, the decoder, and the final box decoding. For
   two-output RF-DETR and D-FINE models, the decoder runs native `BoxDecodeType.DetrFocal` on a
   `65536x65536` virtual canvas (whereas DETR `detr_resnet_50` and `detr_resnet_101` use
   `BoxDecodeType.Detr` with no virtual canvas). For `rf_detr_seg_*`, keep full-frame CPU mask
   resizing outside the timed pipeline loop and name it under `Not timed:` so pipeline throughput
   matches `yolo*_seg` consistently. Push and pull on the class's configured components and call
   its own operations, such as `decoder_inputs`. Count a frame when its final result exists.
3. **Telemetry.** Start `pyneat.TelemetryMonitor` with the throughput clock and stop it with the last
   counted frame. Pass the result to `from_performance` as `telemetry`.
4. **Components.** After those runners close, call `model.benchmark` on each component with real
   sample inputs (`options.inputs = ...`) and both MLA stats on, and pass the reports as
   `components` (`dfine_n`, `rf_detr_*`, `rf_detr_seg_*`). Never rely on synthetic inputs for
   detector or segmenter components, because synthetic inputs can fail `DetrFocal` box decode and
   hide input-size resize cliffs. Only stateful or diffusion components whose isolated inputs
   cannot be fed directly (`edgetam` for 3 of 4 stateful components and `supertonic_3` for both
   components) use synthetic inputs in isolated component benchmarks. When copying real
   intermediate tensors between components for isolated decoder benchmarking, strip mismatched
   image metadata while preserving layout with
   `pyneat.Tensor.from_numpy(tensor.to_numpy(copy=True), copy=True, layout=tensor.layout)`. Name
   the input in each component's `workload`. Keep the pipeline rate separate.
   When `infer()` hands BF16 tensors from one component to the next through its own graphs,
   `model.benchmark` adds an input cast the request never runs. Time each component through the
   class's runners, take only the MLA stats from `model.benchmark`, and say so in `workload`.

```python
# Bad: the rate comes from the latency loop, although the two components can run at the same time.
fps = len(latencies) / sum(latencies)
```

```python
# Good: the overlapped pass gives the rate, and each component is measured alone on real inputs afterwards.
latencies, throughput = benchmark(detector, frame)
inputs = component_inputs(detector, frame, timeout_ms=TIMEOUT_MS)
components = {name: measure_component(name, model, inputs[name]) for name, model in models.items()}
```

The runner and thread mechanics can move to [performance helpers](performance-helpers.md). A model
whose components share no data in one prediction does not use this form.

## Preprocessing options

Set preprocessing once in `inference.py`. Use the source color format, a normalization
preset or explicit statistics, and the required resize mode. Enable the resize and let
Neat read its target size from the MPK. Leave redundant switches at their defaults.
For raw pixels, check that the graph applies no normalization.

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

- An oriented detector takes one 1280x720 RGB frame. On INT8 builds, Neat letterboxes it to
  1024x1024 inside the graph, runs the MPK and decodes the rotated boxes. On BF16 builds (detected
  via `preprocess_requirements().output_dtype == "EVXX_BFLOAT16"`), `frame_tensor()` letterboxes on
  the CPU to 1024x1024, Neat normalizes, runs the MPK and decodes the rotated boxes, and `workload`
  lists CPU letterboxing under `Not timed:`. YOLO26 Pose follows the same BF16 rule at 640x640.
  One sample is that one run. Cutting a DOTA image into windows and merging them belongs to the
  [evaluation](accuracy.md#exceptions).

  ```python
  # Bad: an evaluation step becomes part of the speed. One frame costs several runs and a CPU merge.
  model_input = [detector.frame_tensor(tile) for tile in tiles(frame)]
  ```

  ```python
  # Good, as YOLO26n-obb does: the whole frame is one input.
  options.inputs = [detector.frame_tensor(frame)]
  ```
- A dual image-text encoder, such as CLIP or SigLIP 2, answers two independent requests.
  Set `performance: {scope: components}` in `model.yaml`. Benchmark each encoder on real tensors, `model.image_inputs(frame)` and `model.text_inputs(TEXT_PROMPT)`. Name
  the CPU resize, crop, tokenization, token lookup and embedding normalization that remain under
  `Not timed:`.

  ```python
  # Good: options holds the counts and both MLA stats, as in the example above.
  options.inputs = model.text_inputs(TEXT_PROMPT)
  text_encoder = model_report.from_performance(
      model.text_encoder.benchmark(options), {"text_encoder": model.text_encoder}, workload=text_workload
  )
  report = model_report.from_component_performance({"image_encoder": image_encoder, "text_encoder": text_encoder})
  ```
- A tracker checks a prompted frame and the next frame before timing.
  Its components [depend on each other](#dependent-components), and only the image encoder may work
  ahead of state updates.
- Synthesis is also a dependent pipeline. Use real text and a packaged voice. Feed predicted
  durations and masks into denoising and the vocoder. Overlap different sentences for throughput, and
  state whether timing includes WAV output.
- When another model supplies the inputs, check one prepared sample with `infer()` and benchmark the
  consumer alone. For example, a matcher passes the tensors of one stored pair of feature sets to
  `model.benchmark` and names its match extraction under `Not timed:`. Its benchmark needs no
  extractor.
- YOLO-World builds its `prompt_embeddings` once before the `infer()` check. Benchmark the detector on
  the prepared image, prompt vectors and mask from `detector_inputs`, and the text encoder on
  `text_inputs`. Name the CPU letterbox and box mapping under `Not timed:`.
- An LLM or VLM that MoLE measures has no model class. Its `main(argv=None) -> int` parses
  `--deployment` and `--output`, a speculative one also `--baseline`, calls `measure` from
  `model_report.generation_benchmark`, and returns 0 to `raise SystemExit(main())`, because no
  `runpy` test reads its options. Every ordinary and every speculative one holds the same code,
  which `tests/test_llima_benchmark.py` checks ([the shared module rule](../../../rules.md#benchmark)).
- Speech recognition skips the image check. The shared measurement warms up on recordings
  and starts each transcription from fresh state. It reports RTFx and the latency of one step, never
  frames per second, because a step holds a different amount of audio in each model. The script reads recordings with
  `model_inputs.fleurs` and measures with
  `measure_transcription` and `report` from `model_report.speech_performance`. It wraps the class's `transcribe` with
  `speech_timing.timed_transcribe()` and binds per-recording options such as the language with
  `functools.partial`. Its `pipeline` sentence names the dataset and what runs on each recording,
  with each size read from the runtime files. Parakeet and Fluid Speech also pass the first
  recording's real encoder inputs to `Model.benchmark` for MLA statistics. Keep the encoder
  timing separate from transcription speed.
- A script runs each MPK through `pyneat.Model`. A hand-built `Graph` names a checkable reason in
  the module docstring, as Nemotron's names Core's missing execution plan and MLA stats.

## Failure

If the precheck fails, stop before timing, close the runners and replay the selected input
through the standalone class with the same package and defaults.

- A failure of the single `infer()` call fails the stage, even when `tests.yaml` skips the report
  test.
- An empty dataset directory fails with the directory and the expected subfolder.
- An overlapped measurement that pulls fewer outputs than it pushed fails with the component and the
  count, rather than reporting a rate from a stalled run.
- A missing telemetry value is reported with its reason, as Nemotron reports MLA stats it cannot
  collect, never dropped silently.

## Checks

- Follow the tensor into the configured model. Check that the report uses Core's latency and
  throughput from separate passes. For [dependent components](#dependent-components), check
  when a complete prediction counts and when the telemetry monitor starts and stops.
- For a real-input Core run, inspect the saved input mode, both MLA statistics and telemetry.
  Explain any unavailable readings.
- Every CPU step of `infer()` is either inside the measured graph or named after `Not timed:`.
- Check the saved report with `tests/test_model_report.py`. Confirm that a failed prediction
  stops the benchmark before it writes a result.
- `tests/test_speech_models.py` enforces both speech shapes.
- Test the check before timing and the timed workload as
  [Model tests](../../models-write-tests/references/model-tests.md#what-to-check) says.
- Check the MLA clock first. Match the CPU clock and SoM variant (`cat /proc/device-tree/model`)
  to the reference. Compare both paths on the same board with the same package and inputs
  ([`rules.md` "Benchmark"](../../../rules.md#benchmark)).
