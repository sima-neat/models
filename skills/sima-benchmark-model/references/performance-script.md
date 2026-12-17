# The performance script

A performance script measures a build's whole model on the DevKit: every
compiled MPK and the CPU work between them. It loads each MPK with
`pyneat.Model`, and a single-component script measures with shared code, most
often Neat Core's benchmark API. That code owns warm-up, timing, board
telemetry, and runner lifetime. When a script measures one MPK with
`Model.benchmark()`, its `workload` names the CPU steps it leaves out.
The script hands the results to `model_report`, which writes the report.

The script needs PyNeat, and `tools/model_report` and `tools/model_inputs` on
`PYTHONPATH`. It needs no registry installation or YAML configuration.
`model_report` writes the report, and `model_inputs.frame` reads an image and
letterboxes it into the 720p benchmark frame. Every
published model's script is in its folder in the Models repository, such as
[ResNet-50's](https://github.com/sima-neat/models/blob/main/models/resnet_50/scripts/performance.py),
and [DevKit performance](https://github.com/sima-neat/models/blob/main/docs/benchmarking.md)
holds the full rules.

## Arguments

| Argument | Value |
| --- | --- |
| `--mpk` | the MPK, or `<component>=<path>` once per component for a multi-component model, in `model.yaml` order |
| `--dataset <source id>=<directory>` | the model's accuracy dataset, extracted, as `accuracy.py` takes it. A model without an accuracy dataset takes none. |
| `--resources <directory>` | the root of the extracted package when the model needs supporting files. Keep the CPU files in their original folders beside the MPKs. |
| `--output <directory>` | where the report goes |

## Single-component shape

This is ResNet-50's script, shortened. It measures one ImageNet validation
image in a 720p frame:

```python
import argparse, random
from pathlib import Path

import model_report
import pyneat
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH, letterbox_to_720p, read_rgb


parser = argparse.ArgumentParser()
parser.add_argument("--mpk", required=True)
parser.add_argument("--dataset", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--resources")
args = parser.parse_args()
dataset_id, dataset_dir = args.dataset.split("=", 1)
# One image, chosen with a fixed seed so every run measures the same input.
image = random.Random(0).choice(sorted((Path(dataset_dir) / "val2012").glob("*.JPEG")))

options = pyneat.ModelOptions()
options.preprocess.kind = pyneat.InputKind.Image
options.preprocess.input_max_width = FRAME_WIDTH
options.preprocess.input_max_height = FRAME_HEIGHT
options.preprocess.resize.mode = pyneat.ResizeMode.Stretch
options.preprocess.resize.enable = pyneat.AutoFlag.On
options.preprocess.preset = pyneat.NormalizePreset.ImageNet
model = pyneat.Model(args.mpk, options)

benchmark_options = pyneat.BenchmarkOptions()
benchmark_options.num_samples = 1000
benchmark_options.min_duration_ms = 60000
benchmark_options.include_mla_layer_stats = True
benchmark_options.include_mla_stage_stats = True
# The image as RGB, scaled to fit a 1280x720 frame, centered, and padded with grey (114).
frame = letterbox_to_720p(read_rgb(image))
benchmark_options.inputs = [pyneat.Tensor.from_numpy(frame, copy=True, image_format=pyneat.PixelFormat.RGB)]

report = model_report.from_performance(
    model.benchmark(benchmark_options),
    {"model": model},
    workload=f"{dataset_id} {image.parent.name}/{image.name} in a 1280x720 RGB frame, "
    "Neat preprocessing stretched to the model input",
)
report.save(args.output)
```

The settings follow the published scripts:

- `num_samples = 1000` measures at least 1000 samples per pass, in place of Core's default of 100.
- `min_duration_ms = 60000` keeps each pass, latency and throughput, running for
  at least 60 seconds, in place of Core's default of 10. Sentinel samples every 2
  seconds, so it records about 30 readings of the loaded board instead of about 5.
- `include_mla_layer_stats` and `include_mla_stage_stats` request MLA
  profiling, as [MLA profiling](#mla-profiling) describes.
- The script contains the exact model selection and decoder settings. YOLO26
  boxes select `BoxDecodeType.YoloV26` and keep the top 10 detections that
  score above 0.25, as an application would.

## Benchmark input

An image model repeats one real camera-sized frame, so its throughput is what an
application gets from a 720p frame to decoded results, not the MPK alone:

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
| YOLO26 | `ResizeMode.Letterbox` | `normalize.has_explicit_stats = True`, which marks the default mean 0 and standard deviation 1 as explicit: pixels / 255 |
| ResNet-50, RF-DETR's backbone | `ResizeMode.Stretch` | `preprocess.preset = NormalizePreset.ImageNet` |
| ViT-B/16, CLIP ViT-B/16, SigLIP 2 ViT-B/16 | `ResizeMode.Stretch` | their own `preprocess.normalize.mean` and `stddev` (0.5 for ViT-B/16), with `normalize.has_explicit_stats = True` |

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

Give a Model one frame size only, because Core builds the benchmark runner for
the frame it receives.

Other inputs:

- A stereo model passes one pair from the dataset's test list, picked with
  `random.Random(0)`, as one side-by-side frame with the left view beside the
  right one. It skips the letterbox, stretches, and sets the ImageNet preset.
- A single-component keypoint matcher measures one sample of its accuracy
  dataset, picked with `random.Random(0)`. It prepares the arrays once,
  passes them as `pyneat.Tensor` inputs on the tensor route
  (`preprocess.kind = InputKind.Tensor`, with resizing, color conversion, and
  normalization off), and measures them with one `Model.benchmark()` call. The
  result covers the Model only: `workload` names each CPU step the application
  runs before or after it, such as a matcher's match extraction, which the
  measurement leaves out. An array whose leading axes come from `[None, None]`
  has stride 0 there, and PyNeat 0.6.2 under NumPy 2.5 fails to copy it
  (`standard DMA-BUF payload copy failed`); pass `array.copy()`, because
  `np.ascontiguousarray` keeps the zero stride.
- A model without an accuracy dataset builds a fixed, realistic input in its
  own script and takes no `--dataset`. An image model passes one 1280x720 RGB
  frame on the image route.

The `workload` line names the input selection, the settings and which steps
the script times. For images, include the frame size and decoder settings.
For [text to speech](#text-to-speech), specify where timing starts and ends.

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

A multi-component script measures every MPK and the CPU work between them as one
pipeline. RF-DETR's
[script](https://github.com/sima-neat/models/blob/main/models/rf_detr_nano/scripts/performance.py)
does it in this order:

1. It feeds the benchmark frame to the backbone on the image route, and runs
   each Model through its runner (`Model.build`, `push`, `pull`).
2. A latency pass sends one frame at a time. A throughput pass runs one thread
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
at a time. RF-DETR needs one backbone and one decoder inference per frame.
BlueV3 and Supertonic 3 need 16 vector-estimator inferences, eight batch-2 steps, and one vocoder inference
per sentence. A result near that rate is limited by the MLA, and one well below it
by the CPU work or the pipeline.

When ONNX Runtime sessions share CPU cores, idle threads in one session can
keep checking for work while another session needs those cores. Test one
session at a time with
`options.add_session_config_entry("session.intra_op.allow_spinning", "0")`
before creating it. Compare throughput and single-request latency on the
same inputs because waking sleeping threads can add latency.

On a Modalix DevKit with nine logical CPUs available to three workers, each
BlueV3 CPU session used four threads. Letting only the duration predictor's
idle threads sleep raised throughput from 8.41 to 9.92 sentences/s over
1,008 sentences. Mean latency over 36 single requests went from 360 to 362 ms.

A model that carries state from one input to the next cannot give every stage a
different input. EdgeTAM's throughput pass lets only the image encoder work
ahead, while one thread runs the stateful stages in order.

### Text to speech

For BlueV3, extract the full package ZIP and pass the folder containing both
MPKs and `blue_v3/` as `--resources`. The two MPKs alone lack the CPU graphs,
voice and generated tables.

Use the same 12 English FLEURS prompts in both passes. Time from phoneme
IDs to peak-limited audio, including CPU duration prediction, text encoding
and guidance. Keep normalization, phonemization and scoring outside that
interval. Run complete cycles of the prompts because sentence lengths vary.
Count completed sentences and their valid audio samples after peak limiting.
For example, the vocoder always decodes 192 frames, but a sentence with 100
valid frames contributes only `100 × 3072` samples.

Record both counts and the elapsed time together before draining the queue.
Otherwise, a sentence that finishes after the timer stops can inflate the
result. Divide the sentence count by the elapsed seconds for `throughput_fps`.
For `tts_rtfx`, divide the sample count by the sample rate (44,100 Hz for
BlueV3) and then by the same elapsed seconds.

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
from model_inputs import fleurs
from model_report import speech_performance

recordings = fleurs.performance_recordings(dataset)
audio = [fleurs.read_audio(dataset, recording) for recording in recordings]
with Transcriber(mpk, package) as transcriber:
    measured = speech_performance.measure_transcription(
        transcriber.transcribe, audio, sample_rate=fleurs.SAMPLE_RATE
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
- `transcriber.transcribe(audio)` is the model's own. It yields a `Step` after
  each step, such as a window or a chunk: the text so far, the seconds the step
  took, and the seconds its stages took. The last step's text is the transcript. A transcript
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
- Time the stages inside `transcribe` with a `StageClock`, so every speech
  model cuts a step at the same places:

  ```python
  from model_report.speech_transcript import StageClock

  clock = StageClock()
  for chunk in chunks:
      features = log_mel(chunk)
      clock.mark("features")           # the audio frontend on the CPU
      encoded = self.encode(features)  # builds the input tensors and reads the outputs
      clock.mark("encoder")
      decoder.step(encoded)
      yield clock.step(self.tokenizer.decode(decoder.tokens))  # ends the decoder stage
  ```

  A streaming model marks `encoder` after it has fed the state outputs back as
  the next call's inputs, so that work counts as the encoder's.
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
- `performance.py` and `accuracy.py` each hold the code that runs the model, such
  as the frontend, the encoder calls, and the decoder. Keep the two copies the
  same, so the timed model is the scored one.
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
