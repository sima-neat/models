# The performance script

A performance script normally measures every compiled component and the CPU
work between components on a DevKit. For `scope: components`, it reports each
component separately. YOLO-World S times one prepared prompt and the detector
with 80 prepared class vectors. Neither rate describes the complete application. It loads each MPK with
`pyneat.Model`, and a single-component script measures with shared code, most
often Neat Core's benchmark API. That code owns warm-up, timing, board
telemetry, and runner lifetime. A model whose result needs CPU steps that its
Model does not run, such as a keypoint matcher's keypoint encoding or match
extraction, still measures the Model alone with one `Model.benchmark()` call,
and its `workload` names those steps as not timed. The script hands the results
to `model_report`, which writes the report.

The script needs PyNeat, and `tools/model_report` and `tools/model_inputs` on
`PYTHONPATH`. It needs no registry installation or YAML configuration.
For an image model with an [inference class](inference-script.md#use-the-class-in-an-application),
[check inference before timing](#check-inference-before-timing). Once the runners
close, benchmark the exposed models. RF-DETR Nano times the backbone, CPU
proposal selection and decoder. Final CPU box decoding is part of the check
and stays outside the timed interval. Nemotron 80 ms warms up on recordings
instead. Each transcription starts with fresh state.

`model_inputs.frame` reads an image and letterboxes it into the 720p benchmark frame. Every
published model's script is in its folder in the Models repository, such as
[ResNet-18's](https://github.com/sima-neat/models/blob/main/models/resnet_18/scripts/performance.py),
and [DevKit performance](https://github.com/sima-neat/models/blob/main/docs/benchmarking.md)
holds the full rules.

[Arguments](#arguments) · [Single component](#single-component-shape) ·
[Execution check](#check-inference-before-timing) · [Input](#benchmark-input) ·
[Report](#what-from_performance-takes-and-writes) · [Multiple components](#multi-component-models) ·
[Independent components](#independent-components) · [CPU stages](#models-with-cpu-stages-around-one-mpk) ·
[MLA profiling](#mla-profiling)

## Arguments

| Argument | Value |
| --- | --- |
| `--mpk` | the MPK, or `<component>=<path>` once per component for a multi-component model, in `model.yaml` order |
| `--dataset <source id>=<directory>` | the model's accuracy dataset, extracted, as `accuracy.py` takes it. A model without an accuracy dataset takes none. |
| `--resources <directory>` | the files a model declares as `resources`, in the layout its package installs. A model whose only resource is its license takes the argument and reads nothing from it. |
| `--output <directory>` | where the report goes |

## Single-component shape

If the class exposes a configured `model`, call `benchmark()` on that handle
after the [execution check](#check-inference-before-timing) where applicable.
Use the class's input preparation and report the settings it used.

ResNet-18 uses the same center crop and normalization as accuracy. This
excerpt starts with the original RGB image selected by the script. Keep the
package open while Core measures the configured model.

```python
import model_report
import pyneat
from inference import Resnet18
from model_inputs.package import model_package

with model_package("resnet_18", {"model": args.mpk}) as package:
    with Resnet18(package) as classifier:
        classifier.infer(image)

    options = pyneat.BenchmarkOptions()
    options.num_samples = 1000
    options.min_duration_ms = 60000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    options.inputs = classifier.image_inputs(image)
    report = model_report.from_performance(
        classifier.model.benchmark(options),
        {"model": classifier.model},
        workload=(
            f"{image_name}, ResNet-18 on a prepared 224x224 RGB tensor. "
            "Not timed: image decoding, resize, center crop, normalization and logits validation."
        ),
    )
report.save(args.output)
```

The script also prints the mean CPU transform time for that image separately.

The settings follow the published scripts:

- `num_samples = 1000` measures at least 1000 samples per pass, in place of Core's default of 100.
- `min_duration_ms = 60000` keeps each pass, latency and throughput, running for
  at least 60 seconds, in place of Core's default of 10. Sentinel samples every 2
  seconds, so it records about 30 readings of the loaded board instead of about 5.
- `include_mla_layer_stats` and `include_mla_stage_stats` request MLA
  profiling, as [MLA profiling](#mla-profiling) describes.
- Check the script and any class it imports for decoder settings. YOLO26n uses
  the [same defaults](inference-script.md#run-a-detector) for `BoxDecodeType.YoloV26`
  in both benchmarks. `Model.benchmark()` times the configured pipeline through
  native decoding. The CPU decodes the image and fits it into a 720p frame
  before timing. The benchmark also excludes unpacking detections, copying
  them to NumPy and validating them. Timing `infer()` includes those last three steps.
- Keep the steps that decide what is timed in `performance.py`: the input, the
  warm-up, the pass settings, and the timed call. Support code that only this
  script uses, such as managing worker processes, can move to
  `scripts/utils/performance_helpers.py`. Editing that file reruns only the
  performance stage. Editing `inference.py` reruns every benchmark that
  imports it.

## Check inference before timing

If the check fails, close the runners and stop before timing. Replay the same input through
the standalone class with the same package to isolate prediction errors.

Inside the model context, pass the selected [benchmark frame](#benchmark-input)
to the class's `infer()` once, with any prepared inputs such as YOLO-World S's
`prompt_embeddings`. The call proves that the class loads every component, prepares
the frame and decodes a result. If it raises, the script stops before timing.
Then close the class's runners and measure the configured models, or time the
pipeline from the same components. Keep this call outside the timed passes. It does
not score predictions against labels. It uses one resolution, so test
other input sizes separately.

## Benchmark input

A keypoint matcher checks one prepared feature pair with `infer()` before
timing the matcher alone. SuperPoint and SuperPoint Open prepare a 640×480
grayscale tensor on the CPU before timing. Their measurements include
native keypoint and descriptor decoding.

YOLO-World uses tensor input. It prepares the selected COCO image at its
original size with CPU letterboxing to 640×640 and scaling by 1/255 before
timing the detector.

For the image route, repeat one prepared 720p frame. Timing includes Neat
preprocessing. Check the last timed operation in `workload` before comparing
throughput with an application that also runs CPU postprocessing.

1. Pick one image from the dataset's validation split with `random.Random(0)`.
   Pose models pick among the images with labelled people.
2. Read it as RGB and letterbox it into a 1280x720 frame: scaled to fit,
   centered, and padded with grey (114).
3. Pass the frame to Core in `BenchmarkOptions.inputs` as an RGB `pyneat.Tensor`
   on the image route (`preprocess.kind = InputKind.Image`). Neat's
   preprocessing then resizes, normalizes, quantizes, and tessellates the frame
   in every timed inference.
4. Set `preprocess.input_max_width` and `input_max_height` to the frame size.
   Otherwise Neat sizes its input buffers for 1920x1080, and the execution plan
   shows that size as the model's input.

Set the model's own resize and normalization:

| Model | Resize | Normalization |
| --- | --- | --- |
| YOLO26n detector | `ResizeMode.Letterbox` | `normalize.has_explicit_stats = True`, which marks the default mean 0 and standard deviation 1 as explicit: pixels / 255 |
| NetVLAD, RF-DETR Nano's backbone | `ResizeMode.Stretch` | `preprocess.preset = NormalizePreset.ImageNet` |

Ask for each step with the settings that describe it:

- Normalization turns on only from a preset or from
  `normalize.has_explicit_stats = True`. Without either, Neat does not
  normalize the frame.
- Color conversion turns on from `color_convert.input_format` or
  `output_format`.
- Set `resize.enable = AutoFlag.On` beside `resize.mode` or
  `resize.pad_value`, so the resize runs with that mode. Leave `resize.width` and `height` unset, so Neat takes the size from the MPK.
- Leave `preprocess.enable` unset, and `color_convert.enable` and
  `normalize.enable` at their default, `Auto`: the settings above already turn
  each step on. Set one of them to `AutoFlag.Off` only to turn its step off, as
  the tensor route below does.

Use one frame size throughout the measurement because Core builds the benchmark
runner for the frame it receives.

When moving a resize to the CPU, time it on the original frame and compare
the two workloads on the same board. On a Modalix DevKit, resizing one
720p frame for DETR ResNet-50 with Pillow took 36 ms. The prepared frame
reduced model latency by only 6 ms on w16a16. Report the two times separately
so readers can account for any overlap in their application.

Other inputs:

- Preserve the accuracy transform. For example, ResNet-50 uses a center crop,
  which a stretch would change. ViT-B/16 stretches to 224×224 on the CPU
  and normalizes each channel with mean and standard deviation 0.5. CLIP ViT-B/16 and SigLIP 2 ViT-B/16 also
  prepare 224×224 tensors on the CPU. Report the transform cost separately
  and exclude it from the encoder timings. Time each encoder independently.
- Matching the output dimensions alone can change accuracy. DINOv3 ViT-S/16
  and RF-DETR Seg Nano use the same antialiased Pillow resize for accuracy
  and inference. Benchmark the prepared tensor and name the excluded work.
- For EdgeTAM, check a prompted frame and a subsequent frame before timing.
  For Supertonic 3, use a packaged voice and the predicted duration for the
  masks and denoising inputs. Keep `supertonic_runtime_data.npz` beside the MPKs.
- For oriented YOLO detectors, count one 1024×1024 window per timed sample.
  Report the number of windows per image and the cost of merging separately.
- YOLO segmentation and pose benchmarks stop at raw outputs. Check their
  dtype before comparing rates. On YOLOv8n-seg w8a8, the ten int8 outputs
  carry one quarter of the bytes of their float32 equivalents. Keep the
  downloaded archive name so the script can identify the w8a8 build.
  It sets `InferenceTerminalPolicy.mla_only` to `True` and passes that
  policy as `ModelOptions.inference_terminal`. This raised measured graph
  throughput from 396 to 1,266 FPS on a Modalix DevKit at 1 GHz. Accuracy
  workers dequantize the outputs while the next image runs. Include
  dequantization and mask decoding when timing a whole prediction.
  To check this change on another build, compare each
  output with the float32 result for the same image, then check the boxes,
  scores, classes and masks.
- LightStereo joins the 960×540 left and right views side by side and
  normalizes them on the CPU before timing the prepared tensor.
- RAFT Stereo passes one pair from the dataset's test list, picked with
  `random.Random(0)`, as one side-by-side frame with the left view beside the
  right one. It skips the letterbox, stretches, and sets the ImageNet preset.
- A model whose inputs are not images, such as a keypoint matcher, measures one
  sample of its accuracy dataset, picked with `random.Random(0)`. It prepares the
  arrays once, passes them as `pyneat.Tensor` inputs on the tensor route
  (`preprocess.kind = InputKind.Tensor`, with resizing, color conversion, and
  normalization off), and measures them with one `Model.benchmark()` call. The
  result covers the Model only: `workload` names each CPU step the application
  runs before or after it, such as a matcher's match extraction, which the
  measurement leaves out. Build each array as
  [Copy arrays into Neat tensors](#copy-arrays-into-neat-tensors) shows.
- A model without an accuracy dataset builds a fixed, realistic input in its
  own script and takes no `--dataset`. An image model passes one 1280x720 RGB
  frame on the image route.

The `workload` line names the dataset, the image or sample, the frame, and the
decoder settings. Only preprocessing inside the measured pipeline can limit the reported throughput.

### Copy arrays into Neat tensors

Pass `pyneat.Tensor.from_numpy` a writable array with a real stride on every
axis. An axis added with `[None]` has stride 0, although NumPy calls the array
C-contiguous, and `np.ascontiguousarray` returns it unchanged. PyNeat 0.6.2
under NumPy 2.5 fails on it with `standard DMA-BUF payload copy failed`, even
with `copy=True`, because PyNeat may first try to export the array through
DLPack. Reshaping a read-only array keeps it read-only.

```python
# Bad: strides (0, 0, ...) survive ascontiguousarray.
tensor = pyneat.Tensor.from_numpy(np.ascontiguousarray(features[None, None]), copy=True)
```

```python
# Good: reshape gives each axis a real stride, and copy() makes the array writable.
tensor = pyneat.Tensor.from_numpy(features.reshape(1, 1, *features.shape).copy(), copy=True)
```

## What `from_performance()` takes and writes

```python
model_report.from_performance(
    benchmark,              # Core's BenchmarkReport, or a pyneat.BenchmarkReport the script filled
    models,                 # {component: pyneat.Model}, in execution order
    workload="...",         # one line that says what ran
    telemetry=None,         # a TelemetryMonitor.stop() result, when the script timed the model itself
    mla_layer_stats=None,   # {component: stats}, when the script filled benchmark itself
    mla_stage_stats=None,   # {component: stats}, when the script filled benchmark itself
    components=None,        # {component: report of that component measured alone}, one per entry of models
)
```

Without `telemetry`, `from_performance()` reads the telemetry in `benchmark`.
Without the MLA stats or `components`, it reads the MLA stats from `benchmark` too,
which works for one component only. A script that fills `benchmark` itself passes
the MLA stats from a separate Core run. A model of several components passes
`components` instead, because publication rejects its report without them: each
component's MLA stats, `metrics`, `workload` and `telemetry` then come from its
report measured alone. It records each Model's
execution plan, from the same Model the script benchmarks, so the plan reflects
the script's options. It rejects a Core result that holds a non-finite number.

`report.save(output)` writes:

| File | Contents |
| --- | --- |
| `model-report.json` | `schema` (`sima.model-report`), `schema_version` (1), `stage` (`performance`), `runtime` (the PyNeat version and build), `workload`, `metrics`, Core's whole `telemetry`, and `components`, which holds each component's `execution_plan`, `mla_layer_stats`, and `mla_stage_stats`, and with `components=` its `metrics`, `workload`, and `telemetry` measured alone |
| `benchmark-report.json` | Core's own report, kept as evidence |
| `<component>-benchmark-report.json` | with `components=`, Core's report of each component measured alone |

[Metrics](metrics.md) explains how `metrics` is filled.

## Multi-component models

For a pipeline measurement, time the MPKs and the CPU work between them together. RF-DETR Nano's
[script](https://github.com/sima-neat/models/blob/main/models/rf_detr_nano/scripts/performance.py)
does it in this order:

1. After the [inference check](#check-inference-before-timing) closes the class's
   runners, it builds new runners from the same backbone and decoder. Neat stretches the 720p frame
   to 384×384 and applies ImageNet normalization. Both passes reuse
   `RfDetrNano.decoder_inputs()` to select 300 proposals on the CPU and copy
   them to EV74 memory.
2. A latency pass calls `run()` one frame at a time. A throughput pass uses
   `push()` and `pull()` with a queue depth of four and one thread
   per stage, so the backbone, the CPU step, and the decoder each work on a
   different frame. Each pass measures at least 1000 frames over at least 60
   seconds after 100 warm-up frames.
3. One `pyneat.TelemetryMonitor` samples the board over the throughput window.
4. Once the runners close, it measures each component alone: Core's benchmark of
   the Model the whole model ran, with the same options, with Core's synthetic
   inputs, 1000 samples, a latency and a throughput pass of at least 60 seconds
   each, and the MLA stats on. Loading the MPK again would drop the options and
   measure a route the model never runs.
5. It fills a `pyneat.BenchmarkReport` with what it timed and passes it to
   `from_performance()` with the monitor's telemetry, each component's Model,
   and each component's report measured alone:

```python
options = pyneat.BenchmarkOptions()
options.num_samples = 1000
options.min_duration_ms = 60000
options.include_mla_layer_stats = True
options.include_mla_stage_stats = True
benchmark = pyneat.BenchmarkReport()
benchmark.latency_ms = float(np.mean(latencies) * 1000)
benchmark.latency_p50_ms = percentile_ms(latencies, 50)
benchmark.latency_p95_ms = percentile_ms(latencies, 95)
benchmark.latency_p99_ms = percentile_ms(latencies, 99)
benchmark.fps = throughput.fps
benchmark.throughput_duration_ms = throughput.seconds * 1000
benchmark.throughput_samples = throughput.frames
report = model_report.from_performance(
    benchmark,
    models,  # {"backbone": backbone_model, "decoder": decoder_model}, with their options
    workload=workload,
    telemetry=throughput.telemetry,
    components={
        name: model_report.from_performance(model.benchmark(options), {name: model}, workload=f"{name} alone: ...")
        for name, model in models.items()
    },
)
report.save(output)
```

The report's top-level scores are the whole model's. Each component's scores
measured alone sit under `components`, and are never added together, averaged,
or used to change the whole model's. They keep each component's route, Neat
preprocessing included, and leave out the CPU work between components. Throughput cannot exceed `1 / Σ (n_i / fps_i)`, where
`fps_i` is component i's throughput alone on the same board and `n_i` the inferences
of it one output needs, counting each item of a batch, because the MLA runs one MPK
at a time. RF-DETR needs one backbone and one decoder inference per frame; Supertonic 3
needs 16 vector-estimator inferences, eight batch-2 steps, and one vocoder inference
per sentence. A result near that rate is limited by the MLA, and one well below it
by the CPU work or the pipeline.

A model that carries state from one input to the next cannot give every stage a
different input. EdgeTAM's throughput pass lets only the image encoder work
ahead, while one thread runs the stateful stages in order.

## Independent components

Components that run independently, such as CLIP's image and text encoders, are
measured one at a time. `model.yaml` declares `performance: {scope: components}`,
and the script builds one result per component, then saves one report:

```python
reports[component] = model_report.from_performance(
    model.benchmark(options), {component: model}, workload=workload,
)
model_report.from_component_performance(reports).save(output)
```

Each entry must be a performance report of exactly that component, and every
component must use the same runtime. The report has `scope: components` and a
`components` map whose entries hold their own `metrics`, `workload`,
`telemetry`, execution plan, and MLA stats. It has no top-level combined
metrics, and timings, power, memory, and energy are never added or averaged.
Core's evidence files are named `<component>-benchmark-report.json`.

## Models with CPU stages around one MPK

A speech recognition model runs a log-mel frontend and a token decoder on the
CPU around its encoder MPK. Its `performance.py` times the whole path from audio
to text with the shared speech measurement, as Parakeet TDT 0.6B v3 does:

```python
from inference import ParakeetTdt_0_6b_V3
from model_inputs import fleurs
from model_report import speech_performance, speech_timing

recordings = fleurs.performance_recordings(dataset)
audio = [fleurs.read_audio(dataset, recording) for recording in recordings]
with ParakeetTdt_0_6b_V3(model_package_dir) as transcriber:
    measured = speech_performance.measure_transcription(
        speech_timing.timed_transcribe(transcriber.transcribe), audio, sample_rate=fleurs.SAMPLE_RATE
    )
    report = speech_performance.report(
        measured,
        {"model": transcriber.model},
        recordings=[recording.filename for recording in recordings],
        pipeline="One sentence that names the recordings and what the model runs on them.",
        mla_layer_stats={"model": layer_stats},
        mla_stage_stats={"model": stage_stats},
    )
report.save(output)
```

- `fleurs.performance_recordings` selects the first FLEURS test recordings in
  filename order that together hold at least 30 s of audio.
- `measure_transcription` runs two warm-up passes, then at least 10 timed passes
  over at least 60 s, with board telemetry over the timed passes. One pass
  transcribes each recording once, each from fresh model state.
- `report` saves `asr-timings.json` beside the report, with the time of each
  pass and each step, and the last pass's transcript of each recording by file
  name.
- The callable passed to `measure_transcription` yields a `Step` with the text so
  far, elapsed seconds and any observable stage times. The last step's text is the transcript. A transcript
  without visible text stops the measurement.
- The report holds `rtfx`, the latency of one step, and the feature, encoder,
  and decoder latency of that step when the model times them. It holds no
  `throughput_fps` ([metrics](metrics.md#speech-recognition-metrics)). The
  latencies leave out each recording's first step unless the script passes
  `first_step_includes_setup=False`. `report` fails when the recordings give
  fewer than two steps for the latencies.
- The MLA stats come from `Model.benchmark` on the encoder MPK. They are the
  encoder-only timing, separate from the CPU stages. `Model.benchmark` fails
  with `tensor-set envelope exceeds GStreamer's memory-slot limit` on an MPK
  with many tensors, such as Nemotron 3.5 ASR Streaming's encoder with its
  cache tensors. Such a report sets each stats `status` to the reason and
  leaves the lists empty.
- If the inference class yields text, pass
  `speech_timing.timed_transcribe(transcribe)` to `measure_transcription`.
  For both Nemotron window sizes, import `functools` and bind the FLEURS language first with
  `transcribe = functools.partial(transcriber.transcribe, language="en-US")`. The wrapper creates
  a fresh `StageClock` for each recording and converts updates into timed steps.
  Count mel padding as feature extraction. Mark the encoder complete after
  feeding its output state back into the next call's inputs.
- A model the script cannot time from inside, such as a Whisper deployment
  behind Neat's GenAI server, marks no stage and yields
  `clock.step_without_stages(text)` once per request. Its report holds `rtfx`
  and the latency of one step, which is one whole request, and no stage
  latencies. A model that transcribes one fixed window per request measures
  requests that fill it. Whisper reads its window, 30 s, from `n_samples` and
  `sampling_rate` in the deployment's `devkit/preprocessor_config.json`, and
  joins consecutive recordings with
  `fleurs.window_clips(dataset, transcriber.window_seconds, count)`, because its
  server pads each request to the window. Its script also stops for a recording
  longer than the window, which the server would cut. Such a step sets nothing up, so the script passes
  `first_step_includes_setup=False` to `measure_transcription`, and every step
  counts toward the latency.
- A streaming model's second audio window reaches back before the recording
  when the first call's mel frames times the hop are fewer samples than half
  the FFT size. Nemotron 3.5 ASR Streaming at 80 ms reads 1 frame of 160
  samples against an FFT of 512, so its second window starts 96 samples before
  sample 0. Fill those samples with zeros, as the centered STFT does. A Python
  slice from a negative start reads from the end of the recording instead.
- Run the MPK through `pyneat.Model`, so the report holds its execution plan.
  Core exports no execution plan for a hand-built `Graph`. Nemotron 3.5 ASR
  Streaming runs a hand-built `Graph` anyway, because its state tensors go back
  in as the next call's inputs without leaving the device. It passes
  `speech_performance.ModelWithoutExecutionPlan(reason)` in place of the Model,
  and its report says that no plan exists.

### An encoder whose state stays on the device

A streaming encoder returns state tensors that are the next call's inputs.
Through `Model.build`, each call would cast every state to float32 on the CPU
and back. Nemotron 3.5 ASR Streaming runs its encoder MPK through a `Graph` it
builds itself, which takes and returns the MLA's BF16 tensors unchanged:

```python
import pyneat as pn

options = pn.ModelOptions()
terminal = pn.InferenceTerminalPolicy()
terminal.mla_only = True                 # no cast stages before or after the MLA
options.inference_terminal = terminal
model = pn.Model(mpk, options)

graph = pn.Graph("speech_encoder")
ingress = pn.InputOptions()
ingress.payload_type = pn.PayloadType.Tensor
ingress.format = pn.Format.BF16          # the tensors arrive as BF16
graph.add(pn.nodes.input("features", ingress))
graph.add(model.inference())
graph.add(pn.nodes.output("encoded"))

run_options = pn.RunOptions()
run_options.output_memory = pn.OutputMemory.ZeroCopy   # outputs stay in device memory
run_options.startup_preflight = False                  # do not run the first chunk twice
run = graph.build(first_inputs, run_options)
outputs = run.run(inputs, timeout_ms)
```

- The script converts each float32 input to BF16 itself: it keeps the upper 16
  bits of each value, rounded to nearest with ties to even, builds the tensor
  with `memory=pn.TensorMemory.EV74`, and sets its dtype to
  `pn.TensorDType.BFloat16`.
- Each state output goes into the next call's input list as the tensor `run`
  returned, without a copy. Only the output the decoder reads is converted
  back to float32.
- `startup_preflight` pushes the tensors given to `build` through the pipeline
  once to validate them. For a model with state that is one more encoder call,
  so the script turns it off. A first call that fails still raises from `run`.
- A recording starts from zero states. One zero allocation can back all of
  them, each state a view at its own offset.

## MLA profiling

With `include_mla_layer_stats` and `include_mla_stage_stats`, Core profiles each
MLA stage with MLA-RT after latency and throughput measurement:

- `mla_layer_stats` gives each compiled layer's `stage_index`, `name`, and
  `latency_us`. Names describe compiled layers, which may fuse or split source
  ONNX operators.
- `mla_stage_stats` gives each MLA stage's `stage_index` and mean `latency_us`.

Each has a `status`: `ok`, `not requested`, or why Core could not profile. A
stage index counts all executable stages, including CPU (`A65`) stages, so MLA indices
can have gaps. Profile on an idle DevKit with `mla-rt` in `PATH`. The profile is
a separate pass with MLA-RT's default inputs, so its summed time is not the
model's end-to-end latency.

`mla-rt --stats` writes two averages per stage. `tile.lat` is the time the MLA
spends executing the stage: reports hold it as `latency_us`, and the Model
Browser shows a component's sum as its accelerator-only
latency. `api.lat` is one
synchronous MLA-RT run call, 54 µs longer for YOLO26n w8a8 on a Modalix
DevKit with the MLA clock at 1 GHz: 836 against 782 µs. Compare your own
`tile.lat` with `latency_us`.
