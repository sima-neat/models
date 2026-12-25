# The performance script

A performance script measures how fast a model's configured Neat graph runs on a real input
on a DevKit. The model class in `inference.py` configures that graph: Neat's preprocessing,
the MPK and native decoding. The script imports the class and passes its `pyneat.Model` to
Core's `Model.benchmark()`, so the benchmark measures the graph the application runs.
`accuracy.py` scores the predictions of the same class. The script hands the results to
`model_report`, which writes the report.

The script needs PyNeat, and `tools/model_report` and `tools/model_inputs` on
`PYTHONPATH`. It needs no registry installation or YAML configuration.
For an image model with an [inference class](inference-script.md#use-the-class-in-an-application),
[check inference before timing](#check-inference-before-timing). Nemotron 80 ms warms up on recordings
instead. Each transcription starts with fresh state.

`model_inputs.frame` selects, reads, and letterboxes an image into the 720p benchmark frame
(`load_frame`), and `model_report.performance` provides generic CLI and `--mpk` parsing. Every
published model's script is in its folder in the Models repository, such as
[ResNet-18's](https://github.com/sima-neat/models/blob/main/models/resnet_18/scripts/performance.py),
and [DevKit performance](https://github.com/sima-neat/models/blob/main/docs/benchmarking.md)
holds the full rules.

[Sample](#what-one-sample-covers) · [Arguments](#arguments) · [Single component](#single-component-shape) ·
[CPU work](#cpu-work-around-the-graph) ·
[Execution check](#check-inference-before-timing) · [Input](#benchmark-input) ·
[Report](#what-from_performance-takes-and-writes) · [Multiple components](#multi-component-models) ·
[Independent components](#independent-components) · [CPU stages](#models-with-cpu-stages-around-one-mpk) ·
[MLA profiling](#mla-profiling)

## What one sample covers

```text
RGB image
  → inference.py: configures one Neat graph (preprocessing, MPK, native decoding)
      ├─ infer()         one input at a time, plus the CPU work the result still needs
      ├─ accuracy.py     the same graph with queued inputs → scoring
      └─ performance.py  the same graph in Model.benchmark()
                           → latency with one input in flight
                           → throughput in a separate asynchronous pass, with telemetry
                           → MLA layer and stage stats

host: baseline_accuracy.py → original FP32 model, equivalent preprocessing and decoding in Python → same scoring
```

- **Count one input as one sample.** For an image model, that is one 1280x720 RGB frame.
- **Prefer Neat operations.** Use the class's native resize, crop, normalization and
  BoxDecode where supported. Use a CPU fallback only when a native operation is missing,
  or when a matched comparison on the same DevKit, package and inputs shows that moving
  one step to the CPU in `inference.py` makes completed predictions faster including CPU
  cost and accuracy holds. Record that comparison separately from Core's graph measurements.
- **Name the CPU work outside timing** after `Not timed` in `workload`: reading the file,
  fitting the image into the 720p frame, a crop Neat cannot reproduce, mask restoration,
  match extraction, and copying results to NumPy.
- **Never report the rate of a serial loop.** It waits for each result, so it hides the
  overlap Neat gives an application that queues its inputs.

| Model | Measure |
| --- | --- |
| one MPK, such as a classifier, detector, segmenter or matcher | [Core's benchmark](#single-component-shape) of the configured model on one real input |
| an oriented detector | the same. INT8 builds letterbox the 1280x720 frame to 1024x1024 in Neat and decode the rotated boxes. BF16 builds letterbox on the CPU before timing (listed under `Not timed:`) and decode in Neat. Cutting large DOTA images into windows and merging them belong to `accuracy.py`. |
| independent components, such as CLIP's encoders or YOLO-World's text encoder and detector | [each one alone](#independent-components) on its real input, with no combined rate |
| components that feed each other in one prediction, such as RF-DETR and D-FINE | the [whole pipeline](#multi-component-models) with its stages overlapped, then each component alone |
| speech recognition | [RTFx and step latency](#models-with-cpu-stages-around-one-mpk) over whole recordings |

```python
# Bad: windows from the accuracy evaluation. One frame costs several inferences.
options.inputs = [detector.frame_tensor(tile) for tile in tiles(frame)]

# Good, as YOLO26n-obb does: one 1280x720 frame (letterboxed in Neat on INT8, or on the CPU before timing on BF16).
options.inputs = [detector.frame_tensor(frame)]
```

Compare two results only when their `workload` lines cover the same steps.

## Arguments

| Argument | Value |
| --- | --- |
| `--mpk` | the MPK, or `<component>=<path>` once per component for a multi-component model, in `model.yaml` order |
| `--dataset <source id>=<directory>` | the model's accuracy dataset, extracted, as `accuracy.py` takes it. A model without an accuracy dataset takes none. |
| `--resources <directory>` | the files a model declares as `resources`, in the layout its package installs. A model whose only resource is its license takes the argument and reads nothing from it. |
| `--output <directory>` | where the report goes |

## Single-component shape

Every model with one MPK uses this shape, except speech recognition. Call `benchmark()` on
the class's `model` after the [execution check](#check-inference-before-timing), and report
the settings it used. Keep the package open while Core measures. Build the input with the
class's own operation, such as `frame_tensor()`, and never configure a second `pyneat.Model`
in the benchmark, because it can drift from the one `infer()` runs. `frame` is the 720p RGB
[benchmark frame](#benchmark-input).

```python
import model_report
import pyneat
from inference import Yolo26n
from model_inputs.package import model_package

with model_package("yolo26n", {"model": args.mpk}) as package:
    with Yolo26n(package) as detector:
        detector.infer(frame)

    options = pyneat.BenchmarkOptions()
    options.num_samples = 1000
    options.min_duration_ms = 60000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    options.inputs = [detector.frame_tensor(frame)]
    report = model_report.from_performance(
        detector.model.benchmark(options),
        {"model": detector.model},
        workload=(
            f"{image_name} in a 1280x720 RGB frame, Neat preprocessing, MPK and YoloV26 BoxDecode. "
            "Not timed: image decoding, 720p letterboxing and copying detections to NumPy."
        ),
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
- Check the script and any class it imports for decoder settings. YOLO26n uses
  the [same defaults](inference-script.md#run-a-detector) for `BoxDecodeType.YoloV26`
  in both benchmarks. `Model.benchmark()` times the configured pipeline through
  native decoding. The CPU decodes the image and fits it into a 720p frame
  before timing. The benchmark also excludes unpacking detections, copying
  them to NumPy and validating them. Timing `infer()` includes those last three steps.
- Keep what shows how SiMa measures the model in `performance.py`: the sample
  input choice, the untimed `infer()` precheck, `pyneat.BenchmarkOptions` and
  `model.benchmark(options)` (or `perf_counter()` and `pyneat.TelemetryMonitor`
  for dependent multi-component pipelines), `workload` with `Not timed:`, and a
  short final `main()`. Reuse `model_report.performance` for generic CLI and
  `--mpk` parsing and `model_inputs.frame.load_frame` for standard 720p frame
  loading. Put only remaining model- or pipeline-specific mechanics (such as
  custom package staging or overlapped runner and thread plumbing for dependent
  components) into optional `scripts/utils/performance_helpers.py`, skipping
  one-line forwarding wrappers. Editing that file reruns only the performance
  stage. Editing `inference.py` reruns every benchmark that imports it.

## CPU work around the graph

`Model.benchmark()` measures the graph only. When the prediction still needs a CPU step, keep
the step in the class, benchmark the graph and name the step. YOLOv8n Seg decodes boxes and
masks in Neat, and the CPU restores the masks to frame pixels:

```python
# Bad: one prediction at a time, reported as throughput.
started = time.perf_counter()
for _ in range(1000):
    segmenter.infer(frame)
fps = 1000 / (time.perf_counter() - started)
```

```python
# Good: Core measures the graph, and the report names the CPU step.
options.inputs = [segmenter.frame_tensor(frame)]
report = model_report.from_performance(
    segmenter.model.benchmark(options),
    {"model": segmenter.model},
    workload="... Not timed: ... restoring masks to frame pixels on the CPU.",
)
```

An application that runs the CPU step on every frame can be slower than this rate. To know its
speed, time the application itself and [report that number apart](comparability.md#when-your-own-timing-disagrees).

## Check inference before timing

If the check fails, close the runners and stop before timing. Replay the same input through
the standalone class with the same package to isolate prediction errors.

Inside the model context, pass the selected [benchmark frame](#benchmark-input)
to the class's `infer()` once, with any prepared inputs such as YOLO-World S's
`prompt_embeddings`. The call proves that the class loads every component, prepares
the frame and decodes a result. If it raises, the script stops before timing.
Then close the class's runners and measure the configured models. Core builds its own runners,
and MLA profiling needs an idle DevKit. Keep this call outside the timed passes. It does
not score predictions against labels. It uses one resolution, so test
other input sizes separately.

## Benchmark input

A new frame benchmark starts from one 1280x720 RGB frame and repeats it:

1. Pick one image from the dataset's validation split with `random.Random(0)`.
   Pose models pick among the images with labelled people.
2. Read it as RGB and letterbox it into a 1280x720 frame: scaled to fit,
   centered, and padded with grey (114).
3. When Neat can reproduce the model's transform, pass the frame to Core in
   `BenchmarkOptions.inputs` as an RGB `pyneat.Tensor` on the image route (`preprocess.kind = InputKind.Image`). Neat's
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
| DINO, DINOv3, ViT-B/16 | `ResizeMode.Stretch` with `resize.interpolation = ResizeInterpolation.Bilinear` | `preprocess.preset = NormalizePreset.ImageNet` (or mean and std 0.5 for ViT-B/16) |
| RF-DETR Seg's backbone | `ResizeMode.Stretch` with `resize.interpolation = ResizeInterpolation.BilinearAntialiased` (width clamped below `4 * IMAGE_SIZE` with `cv2.INTER_AREA` when needed) | `preprocess.preset = NormalizePreset.ImageNet` |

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

Keep a resize in Neat when it reproduces the model's transform. A resize on the CPU leaves
the timed graph, so the report looks faster while the application gets slower. On a Modalix
DevKit, resizing one 720p frame for DETR ResNet-50 with Pillow took 36 ms. The prepared frame
reduced model latency by only 6 ms on w16a16.

Other inputs:

- Preserve the accuracy transform, including its filter, because matching the output
  dimensions alone can change accuracy. On Core 0.6.2, fast cropped ImageNet classifiers (such as
  ResNet-18, ResNet-50, DenseNet, Inception v3, ResNeXt, DLA-34, HRNet-W32, Wide ResNet and VGG)
  run their shorter-side resize and center crop on the CPU with Pillow (`requirements-performance.txt`)
  before timing, because native `ResizeMode.Crop` bottlenecks fast classifiers or lacks bicubic
  interpolation. `image_inputs(frame)` returns the exact `CROP x CROP` uint8 RGB crop as the
  benchmark input, Neat normalizes it (`input_max_width = CROP`, `input_max_height = CROP`,
  `preset = NormalizePreset.ImageNet`), and `workload` lists the CPU resize and crop under
  `Not timed:`.
- On Core 0.6.2, `ResizeInterpolation.BilinearAntialiased` drops sharply in throughput when
  horizontal downscaling exceeds `4x` (`width > 4 * model_width`, such as `1280 -> 224` or
  `1280 -> 312`). Models where plain bilinear preserves accuracy (ViT-B/16, DINO and DINOv3) use
  `ResizeInterpolation.Bilinear` instead. Models where antialiasing preserves accuracy
  (`rf_detr_seg_{nano,small,medium}`) keep `BilinearAntialiased` and pre-downscale horizontally
  with `cv2.INTER_AREA` only when `width > 4 * IMAGE_SIZE`.
- CLIP ViT-B/16 and SigLIP 2 ViT-B/16 have independent encoders, so [benchmark each one
  separately](#independent-components) on the tensors of a real image and a real prompt. The
  CPU resize and crop, tokenization, token lookup and embedding normalization are not timed.
- For EdgeTAM, check a prompted frame and a subsequent frame before timing.
  For Supertonic 3, use a packaged voice and the predicted duration for the
  masks and denoising inputs. Include per-sentence noise generation and
  count a sentence only after validating and trimming its audio. Keep `supertonic_runtime_data.npz` beside the MPKs.
  For BlueV3, extract the complete package and pass its root, which holds both MPKs and `blue_v3/`, as `--resources`.
- YOLO segmentation, pose and oriented detection decode with Neat (`YoloV8Seg` or
  `YoloV26Seg`, `YoloV26Pose`, `YoloV8Obb` or `YoloV26Obb`) and keep up to 300 results.
  Core benchmarks all three on one 1280x720 frame. Never parse build-profile names from MPK
  filenames: probe `probe = pyneat.Model(str(mpk))` and check
  `probe.preprocess_requirements().output_dtype == "EVXX_BFLOAT16"` (then `del probe`). On BF16
  builds of high-resolution OBB (`1024x1024`) and YOLO26 Pose (`640x640`) models, where CPU uint8
  letterboxing improves inclusive throughput and accuracy, `frame_tensor()` letterboxes non-target
  frames on the CPU, `detections()` / `people()` un-letterbox coordinates, and `workload` lists CPU
  letterboxing under `Not timed:`. INT8 (`w8a8`) builds and all YOLO-Seg models keep native
  letterboxing, because CPU letterboxing lowers YOLO-Seg inclusive throughput. Segmentation
  restores its masks to frame pixels on the CPU, which is not timed. Do not compare these
  rates with one that stops at the raw outputs.
- Two-output RF-DETR and D-FINE decoders use native `BoxDecodeType.DetrFocal` on a
  `65536x65536` virtual canvas (`boxdecode_original_width = 65536`,
  `boxdecode_original_height = 65536`, `ResizeMode.Stretch`) and rescale decoded boxes to
  `(width, height)`. DETR (`detr_resnet_50`, `detr_resnet_101`) uses `BoxDecodeType.Detr` with no
  virtual canvas. In `rf_detr_seg_*`, `decode()` deduplicates repeated query indices with
  `np.unique` before resizing float32 mask logits, and `performance.py` keeps full-frame CPU mask
  resizing outside the timed pipeline loop under `Not timed:`, matching `yolo*_seg`.
- LightStereo and RAFT Stereo prepare two 1280×720 RGB views and join them on the
  CPU with the left view first, before timing. Core times Neat's stretch to 1920×540, ImageNet
  normalization, and inference through the final disparity map.
- A model whose inputs are not images, such as a keypoint matcher, measures one
  sample of its accuracy dataset, picked with `random.Random(0)`. It passes the
  arrays as `pyneat.Tensor` inputs on the tensor route
  (`preprocess.kind = InputKind.Tensor`, with resizing, color conversion, and
  normalization off). Name the CPU steps `Model.benchmark()` leaves out, such as a matcher's keypoint
  encoding and match extraction. Build each array as
  [Copy arrays into Neat tensors](#copy-arrays-into-neat-tensors) shows.
- A model without an accuracy dataset builds a fixed, realistic input in its
  own script and takes no `--dataset`. An image model passes one 1280x720 RGB
  frame on the image route.

The `workload` line names the dataset, the image or sample, the frame, the
decoder settings, and any step left out.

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
    telemetry=None,         # a TelemetryMonitor.stop() result, when the script timed a pipeline itself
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

Use this shape only when one prediction needs several components in order, as in RF-DETR and
D-FINE. Core benchmarks one `pyneat.Model` at a time, so the script times the MPKs and the CPU
work between them together. Components that never feed each other are
[measured one at a time](#independent-components). RF-DETR Nano's
[script](https://github.com/sima-neat/models/blob/main/models/rf_detr_nano/scripts/performance.py)
does it in this order:

1. After the [inference check](#check-inference-before-timing) closes the class's
   runners, it builds new runners from the same backbone and decoder. Neat stretches the 720p frame
   to 384×384 and applies ImageNet normalization. Both passes reuse
   `RfDetrNano.decoder_inputs()` to select 300 proposals on the CPU and copy
   them to DSP memory.
2. A latency pass calls `infer()` one frame at a time. A separate throughput pass uses
   `push()` and `pull()` with a queue depth of four and one thread
   per stage, so the backbone, the CPU step, and the decoder with its box decoding each work on a
   different frame. Each pass measures at least 1000 frames over at least 60
   seconds after 100 warm-up frames.
3. One `pyneat.TelemetryMonitor` samples the board over the throughput window.
4. Once the runners close, it measures each component alone: Core's benchmark of
   the Model the whole model ran, with the same options, real sample inputs in
   `options.inputs`, 1000 samples, a latency and a throughput pass of at least 60 seconds
   each, and the MLA stats on (`dfine_n`, `rf_detr_*`, `rf_detr_seg_*`). Loading the MPK
   again would drop the options and measure a route the model never runs. Pass real sample
   inputs rather than relying on synthetic inputs for detector and segmenter components,
   because synthetic inputs can fail `DetrFocal` box decode and hide input-size resize
   cliffs. Only stateful or diffusion components whose isolated inputs cannot be fed
   directly (`edgetam` for 3 of 4 stateful components and `supertonic_3` for both
   components) use synthetic inputs in isolated component benchmarks. When copying real
   intermediate tensors between components for isolated decoder benchmarking, strip
   mismatched image metadata while preserving layout with
   `pyneat.Tensor.from_numpy(tensor.to_numpy(copy=True), copy=True, layout=tensor.layout)`.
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
at a time. RF-DETR needs one backbone and one decoder inference per frame; BlueV3 and
Supertonic 3 need 16 vector-estimator inferences, eight batch-2 steps, and one vocoder inference
per sentence. A result near that rate is limited by the MLA, and one well below it
by the CPU work or the pipeline.

A model that carries state from one input to the next cannot give every stage a
different input. EdgeTAM's throughput pass lets only the image encoder work
ahead, while one thread runs the stateful stages in order.

### Text to speech

Sentences differ in length, so measure the same fixed mix of prompts in both passes and
run whole cycles of it. Take the finished sentences, their valid audio samples and the
elapsed time at the same moment, before the sentences still in flight finish. BlueV3's
vocoder always decodes 192 frames, and a sentence of 100 valid frames counts
`100 × 3072` samples. `throughput_fps` is sentences per second. `tts_rtfx` is the
seconds of valid audio per second: samples divided by the sample rate and by the same
elapsed time.

A denoising loop runs one sentence's steps in order, so overlap different sentences.
BlueV3 keeps up to four on the vector estimator, one step each, applies one sentence's CPU
update while the MLA runs another, and prepares the next texts on worker threads.

### CPU work beside the MLA

Time each CPU step before you change the loop. For BlueV3 the two ONNX Runtime text models
took 213 of the 363 ms of one sentence, more than the MLA. Four changes removed most of
the CPU cost on a Modalix DevKit at 1 GHz. None of them changed a sample of the waveform.

- **Build each input tensor once.** `pyneat.Tensor.from_numpy(..., copy=True)` allocates
  device memory, and the same tensor can go into any number of calls. Only the latent changes
  between BlueV3's eight steps, so its other seven inputs are built once per sentence or
  once per voice. Preparing the inputs fell from 17.6 to 2.7 ms per sentence.
- **Rewrite a slow CPU operator.** ONNX Runtime 1.29.0 ran the `Einsum` nodes of the text
  encoder's relative-position attention slowly. The same products written as `MatMul` with a transpose
  returned identical values, and the encoder fell from 185 to 120 ms on four threads.
- **Try more threads after the rewrite.** With three text workers, throughput went from
  11.4 sentences/s on four threads per session to 12.4 on six and 13.1 on eight.
- **Let idle threads sleep.** When several sessions share the cores, the idle threads of one
  keep polling while another needs those cores. Set
  `options.add_session_config_entry("session.intra_op.allow_spinning", "0")` before creating
  the session. With four threads per session, this raised BlueV3 from 8.41 to 9.92
  sentences/s, and the mean latency of single requests went from 360 to 362 ms. Measure both,
  because waking a thread takes time.

## Independent components

Components that run independently, such as CLIP's image and text encoders, are
measured one at a time, each on its real input. `model.yaml` declares `performance: {scope: components}`,
and the script builds one result per component, then saves one report:

```python
# Bad: calls the encoders in turn and reports one rate, which matches neither encoder.
for _ in range(1000):
    clip.infer(frame, clip.encode_text([prompt]))
```

```python
# Good: benchmark() sets options.inputs and calls model.benchmark(options), as in the single-component shape.
reports = {
    "image_encoder": benchmark(clip.image_encoder, "image_encoder", clip.image_inputs(frame), image_workload),
    "text_encoder": benchmark(clip.text_encoder, "text_encoder", clip.text_inputs(prompt), text_workload),
}
model_report.from_component_performance(reports).save(output)
```

YOLO-World S measures its text encoder on one prompt's token vectors, and its detector on one
prepared image with 80 prompt embeddings encoded beforehand. Tokenization, prompt encoding and
the detector's CPU letterbox are not timed. Neither rate describes the whole application.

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

- Measure recordings of the first dataset `model.yaml` lists under `accuracy`, which
  `accuracy.py` also scores. Whisper follows this too. MoLE measures only models that
  generate text from a prompt.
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
- When the decoder stage dominates the latency, profile one decoder step on the
  DevKit before changing the graph. Time the ONNX Runtime session alone at 1, 2,
  4 and 8 intra-op threads, then run it with `SessionOptions.enable_profiling`
  and sum each node's `kernel_time` by `op_name`. Cohere Transcribe 2.0 Nano's
  step spent 55% of its time in `Einsum` and 9% in `Split`. The CPU decoder
  layout in the `sima-compile-model` skill's model recipe took its RTFx on single
  FLEURS recordings from 3.3 to 9.3. Name the thread count the script uses beside
  the step times that chose it.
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
