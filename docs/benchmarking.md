# DevKit performance

For LLMs and VLMs, see [LLiMa performance](#llima-text-and-image-performance).

To see predictions for one image, start with the
[inference example](getting-started.md#run-inference-on-one-image).

On a Modalix DevKit, `performance.py` measures the Neat graph that
`inference.py` configures. Core measures **latency** by waiting for one result
before sending the next input. It measures **throughput** in a separate pass
with several inputs in flight. You cannot calculate one from the other, and a
serial loop around `infer()` cannot supply asynchronous throughput.

Read the report's `workload` to see [what one sample covers](#what-one-sample-covers).
The `Not timed` part names work your application may also need to do.

Speech models time transcription on recordings. Nemotron 80 ms reports the
seconds of audio transcribed per second (RTFx). Its streaming graph cannot use
Core's layer profiler. Each script uses `tools/model_report` to write the report
the registry publishes.

## Set up a DevKit

The DevKit must run the platform version that
[`deps/manifest.json`](../deps/manifest.json) pins as `platform-version`. It must
also hold the Core package that `neat-core.install_target` names in that file.

CI installs Core from production with
`sima-cli neat install --env production --type minimal core@<branch>:<tag>`. For a
target that names only a branch, such as `core@develop`, CI uses the newest published
tag of that branch. Install the same package on your DevKit, so that your numbers
compare with the published ones.

Core's board installer also installs Sentinel, the DevKit telemetry daemon.
Core's benchmark reads power, temperature, CPU usage, and memory from Sentinel
over the throughput pass. Without Sentinel the benchmark still measures speed,
and the report names why the board telemetry is missing.

Results are measured with the MLA at 1 GHz, the highest clock its devfreq
governor offers. Throughput and power depend on the clock, while model outputs
do not. Before measuring, `scripts/run_model_performance.sh` reads
`/sys/class/devfreq/5000000.mla/cur_freq`; when the clock is lower, it writes
1 GHz to `userspace/set_freq` with `sudo -n`. When the clock is still not 1 GHz,
the stage fails without measuring.

The CPU feeds the MLA and runs postprocessing, so its clock also bounds
throughput: YOLO26n W8A8 with the box decoder ran about 12% slower at 1.2 GHz
than at 1.4 GHz. One cpufreq policy covers every Modalix
core. When `/sys/devices/system/cpu/cpufreq/policy0/scaling_cur_freq` is not
1.4 GHz, the script writes 1.4 GHz to `scaling_setspeed`, which requires the
`userspace` governor, and fails without measuring when the clock still differs.

The runner user therefore needs passwordless `sudo` for both writes.

Read `cat /proc/device-tree/model` with the two clocks, and check it against the
DevKit on the model page. An 8 GB single-DRAM board and a 16 GB board can give
different throughput at the same clocks. Compare versions on the same board.

## The performance script

Every model that declares `performance` includes `scripts/performance.py` in
its own GitHub folder. CI runs that same script. If the model has a standalone
`scripts/inference.py`, the benchmark reuses the class and owns the workload,
timing and report. The [standalone example](getting-started.md#run-inference-on-one-image)
takes an unzipped model package. The benchmarks take the component archives
and runtime files explicitly so they can also run on a local build.

Most image benchmarks [run the selected frame through the model class once](#check-inference-before-timing)
before timing. Nemotron 80 ms uses recordings instead. It warms up with two passes over the
recordings before timing. Each transcription starts with fresh state.

Keep what shows how SiMa measures the model in `performance.py`: the sample
input choice, the untimed `infer()` precheck, `pyneat.BenchmarkOptions` and
`model.benchmark(options)` (or `perf_counter()` and `pyneat.TelemetryMonitor`
for dependent pipelines), `workload` with `Not timed:`, and a short final
`main()`. Pack supporting mechanics that do not teach that workflow (such as
CLI argument parsing, seeded frame loading boilerplate, runner and thread
plumbing, package staging, and report assembly) into
`scripts/utils/performance_helpers.py`, skipping one-line forwarding wrappers.
Editing that file reruns only the performance stage. Editing `inference.py`
reruns every benchmark that imports it.

Copy the model folder, `tools/model_report` and `tools/model_inputs` to the
DevKit. Extract the model's accuracy dataset and install `requirements-performance.txt`
into a separate directory when the model declares one (ResNet-18 uses Pillow for
CPU resize and center crop, like ResNet-50). From the directory containing
`models/` and `tools/` on the DevKit, run

```bash
site=$(mktemp -d)
~/pyneat/bin/python -m pip install --no-deps --only-binary=:all: --target "$site" \
  -r models/resnet_18/scripts/requirements-performance.txt
export PYTHONPATH="$site:$PWD/tools${PYTHONPATH:+:$PYTHONPATH}"
~/pyneat/bin/python models/resnet_18/scripts/performance.py \
  --mpk /workspace/resnet_18_w8a8_mpk.tar.gz \
  --dataset imagenet-2012-val=/media/nvme/datasets/imagenet-2012-val \
  --output /workspace/performance
```

The script takes:

- `--mpk` for one MPK. For a [multi-component model](#multi-component-models),
  pass `--mpk <component>=<path>` once per component.
- `--dataset <source id>=<directory>` for a build that PyNeat measures for accuracy.
  Use the [first accuracy dataset](adding-a-model.md#the-benchmark-dataset),
  extracted as for [accuracy](local-accuracy-development.md#the-accuracy-script).
- `--resources <directory>` for a model that [uses supporting files](metadata-schema.md#packages-and-pipeline).
- `--output <directory>` for the report.

A model packaged as a deployment folder, such as Whisper, takes
`--deployment <directory>` in place of `--mpk`.

If a model's `scripts/` folder holds `requirements-performance.txt`, as ResNet-50's does,
install it before you run the benchmark:

```bash
~/pyneat/bin/python -m pip install --only-binary=:all: --no-deps --target ./site-packages \
  -r models/resnet_50/scripts/requirements-performance.txt
export PYTHONPATH="$PWD/tools:$PWD/site-packages${PYTHONPATH:+:$PYTHONPATH}"
```

For another model, run its `performance.py --help` after the export for the
arguments it takes. Check the script and any model class it imports for the exact settings.
For example, `models/yolo26n/scripts/inference.py` selects
`BoxDecodeType.YoloV26` with `top_k=300` and `score_threshold=0.001` for
both benchmarks and the standalone example. The performance benchmark times
Neat preprocessing, the MPK and native decoding. The CPU decodes the image
and fits it into a 720p frame before timing. The report's `workload` also
excludes unpacking detections, copying them to NumPy and validating them.
A timer around `infer()` includes those last three steps.

Single-component image models request at least 1,000 samples and 60 seconds
per pass, plus MLA layer and stage statistics. Set these in
`pyneat.BenchmarkOptions` and pass the prepared input in `options.inputs`.

For Core timing, the script passes the result to `model_report.from_performance()`:

```python
report = model_report.from_performance(
    model.benchmark(benchmark_options),
    {"model": model},
    workload=f"{dataset_id} {image.name} in a 1280x720 RGB frame, Neat preprocessing, ...",
)
report.save(args.output)
```

`report.save()` writes `model-report.json`, the whole-model report the
registry publishes unchanged and the model browser reads, and Core's own
`benchmark-report.json` beside it as evidence.
[`model-report.schema.json`](../schemas/model-report.schema.json) defines the
report. Its `metrics` hold one number per measured metric, named as
[`tools/model_report/metrics.json`](../tools/model_report/metrics.json)
defines them. It also keeps Core's whole `telemetry` and, for each component,
its execution plan and MLA layer and stage stats. `workload` is one line that says what
ran, such as the selected decoder and postprocessing.

`model.yaml` declares that the model is measured and, optionally, which build
profiles:

```yaml
performance: {}
```

Without `build_profiles`, every build profile is measured. Every Core report must
hold the metrics [`metrics.json`](../tools/model_report/metrics.json) marks
`required`: average latency, throughput, average SoM power, and energy per
inference. A speech recognition report must hold `rtfx`, average latency, and
average SoM power instead, and holds no throughput
([speech recognition](#benchmark-input)). An LLM or VLM report is checked per workload instead. Each workload must
hold `ttft_ms` and `decode_tps`, a text workload also `prefill_tps`, and each
workload's telemetry must give `avg_power_watts`. Read decoder and measurement
settings in `performance.py` and the model class it imports.

Core warms up before measuring latency and throughput. With a 60-second
minimum for each pass, Sentinel can collect about 30 readings at two-second
intervals during the throughput pass.

The report records each component's execution plan: each step, the processor
it runs on, and the tensors between steps. The plan comes from the same Model
the script benchmarks, so it reflects that script's options, such as a box
decoder. The model page draws it as the component's execution graph.
Core writes each step's processor as `MLA`, `EV74`, or `A65`, and the model
page shows `EV74` as DSP and `A65` as CPU.

A failed call exits unsuccessfully. Keep the log: a missing report is not a
successful benchmark. Keep archives and results outside Git.

The script runs once per benchmarked build profile, with every component's MPK.

### What one sample covers

Build the model once in `inference.py`. Prefer native Neat preprocessing,
resize, crop, normalization and BoxDecode where they implement the model's
transform. Use a CPU fallback only when a native operation is missing or a
measured comparison on the same DevKit shows the full prediction gets faster
including CPU cost and accuracy holds. Both measurement scripts import that
class and use the same settings.

- **Performance** runs one untimed `infer()` check, then calls
  `model.benchmark(options)` on the configured graph. This includes native
  preprocessing and decoding. State the input unit, such as one 1280×720 RGB
  frame, and list reading the file, creating input tensors and processing the
  result in Python after `Not timed` in `workload`.
- **Accuracy** scores the final predictions. It may read samples ahead and
  queue independent inputs on the same graph. Preserve the correspondence
  between each input, prediction and label.
- **Baseline accuracy** runs the converted graph on the host. Match the
  preprocessing, selection rules and scoring used for DevKit accuracy.

For example, an oriented detector benchmarks one 1280×720 RGB frame. INT8
builds letterbox it to 1024×1024 inside Neat, run the model and decode the
rotated boxes. BF16 builds letterbox on the CPU before timing (listed under
`Not timed:`), then normalize, run the model and decode in Neat.
For DOTA accuracy, both evaluators split the original image into overlapping
windows and merge their detections. Those steps are outside the benchmark.

When one component feeds another, measure the [whole pipeline](#multi-component-models)
and each component separately. For [independent encoders](#independent-components),
report one Core benchmark per encoder.

Compare two reports only when their `workload` lines cover the same steps.

### Check inference before timing

An image benchmark that imports the model class from `inference.py` first runs the
selected [benchmark frame](#benchmark-input) through `infer()` once. This call proves
that the class loads every component, prepares the frame and decodes a result before
any timing starts. If it fails, the script stops without measuring. This check exercises the model without
scoring the result against labels.

EdgeTAM checks a click on the first frame and tracks it on the next.
Supertonic 3 synthesizes one sentence with a packaged voice before timing.
Each timed sentence includes noise generation and ends with the validated
audio trimmed to its predicted duration. Saving a WAV file is outside timing.
A keypoint matcher checks one pair of stored feature sets with `infer()`.
Neither matcher benchmark runs the extractor. To run both models on two photos,
see [Match two images](getting-started.md#match-two-images).

Close the check's runner before calling `model.benchmark()`. Keep the configured
model and its package available for both passes. YOLO-World measures the text
encoder on prepared prompt tensors. Its detector uses the prepared frame and
80 encoded COCO prompts. Neither rate includes tokenization or prompt lookup.

The report excludes the check. If CI reuses a completed performance result, it skips
the entire script.

### Benchmark input

CI passes `--dataset` with the model's first accuracy dataset, and only for a build
profile that accuracy measures.

`scripts/unpack_benchmark_datasets.sh` unpacks each dataset into a dataset folder and
reuses a complete unpack. It reads the archive from a shared folder when one is mounted and
holds it. Otherwise the Dataset Registry downloads the archive into a cache on the NVMe.
Either way, the script checks the archive's SHA-256 and size against `model.yaml`.

On your own DevKit, `scripts/run_model_performance.sh`
and `scripts/run_model_accuracy.sh` each unpack the datasets into their own work folder
and remove it when they end. To unpack once for both, set `DATASET_DIR` to a folder
outside that work folder, and delete it when you are done.

These environment variables set the locations:

| Variable | Default | Holds |
|---|---|---|
| `DATASET_DIR` | `$WORK_DIR/datasets` | the unpacked datasets |
| `DATASET_CACHE` | `/media/nvme/datasets/artifacts` | the archives the Dataset Registry downloads |
| `DATASET_LOCK` | `/media/nvme/datasets/locks/prepare.lock` | the lock that lets one run at a time download an archive |
| `SHARED_DATASET_ARCHIVES` | `/mnt/dataset-private/current` | the shared archive folder. Without it, each archive comes from the Dataset Registry |

`NVME_MOUNT`, by default `/media/nvme`, moves `DATASET_CACHE` and `DATASET_LOCK` together.

A new image benchmark starts from one 1280×720 RGB frame and repeats it. The script
prepares and submits the frame as follows.

1. The script picks one image from the dataset's validation split with
   `random.Random(0)`, so every run measures the same image. Pose models pick
   among the images with labelled people.
   A model without an accuracy dataset gets no `--dataset` and builds a fixed
   1280×720 frame in its own script instead. The frame may be synthetic only
   when Core's timed path ends at the model's raw heads, so what the frame shows
   cannot change the time. A model whose timed path decodes on the device needs
   a real image, because the detections set the decoder's time. The frame takes
   the image route only when Neat's preprocessing matches the model's transform,
   as step 3 says. The `yoloe_26*_seg_pf` models, whose 4585 names no dataset
   scores, time a frame of smooth colors from a fixed seed, letterboxed on the
   CPU and passed as a tensor, because Neat's letterbox rounds the resized side
   differently from Ultralytics'. On a DevKit,
   YOLOE-26s-seg-pf ran 139.9 images/s on that frame and 140.8 on the
   validation image above for `w16a16`, and 208.8 and 209.2 for `w8a8_mixed`.
2. It reads the image as RGB with `read_rgb` and letterboxes it into a
   1280x720 frame with `letterbox_to_720p`: scaled to fit, centered, and padded
   with grey (114). Both come from `model_inputs.frame`, a shared module of
   OpenCV and NumPy code under `tools/`.
3. When Neat's preprocessing matches the model's transform, it passes the frame to
   Core in `BenchmarkOptions.inputs` as an RGB
   `pyneat.Tensor`. The Model uses the image route
   (`preprocess.kind = InputKind.Image`), so Neat's preprocessing resizes,
   normalizes, quantizes and tessellates the frame in every timed inference.
   It sets `preprocess.input_max_width` and `input_max_height` to the frame
   size. Otherwise Neat sizes its input buffers for 1920x1080, and the
   execution plan shows that size as the model's input.
   The YOLO26n detector resizes with `ResizeMode.Letterbox` and scales pixels to [0, 1]
   with `normalize.has_explicit_stats = True`, which marks the default mean 0
   and standard deviation 1 as explicit. NetVLAD and the RF-DETR detection backbones
   resize with `ResizeMode.Stretch` and set `preprocess.preset =
   NormalizePreset.ImageNet`. Without a preset or explicit statistics,
   Neat does not normalize the frame.
   On Core 0.6.2, `ResizeInterpolation.BilinearAntialiased` drops sharply in throughput
   when horizontal downscaling exceeds `4x` (`width > 4 * model_width`). Models where plain
   bilinear preserves accuracy, such as ViT-B/16, DINO and DINOv3, use
   `ResizeInterpolation.Bilinear`. RF-DETR Seg keeps `ResizeInterpolation.BilinearAntialiased`
   and clamps input width below `4 * IMAGE_SIZE` with `cv2.INTER_AREA` when needed.
   Each script sets `resize.enable = AutoFlag.On` beside the resize mode, so
   the resize runs with that mode. It leaves the other `enable` switches at `Auto` and the resize
   size unset: the formats, the preset and the statistics turn their steps
   on, and Neat takes the size from the MPK.

The report's `workload` names the dataset, the image, the frame, and the
decoder settings. Preprocessing is part of the measurement and can bound
throughput. Use one frame size throughout the measurement because Core builds
the benchmark runner for the frame it receives.

If the inference class prepares a tensor on the CPU, use its method and name that
step in `workload`. To compare two implementations, also time the complete
prediction from the same frame, including the CPU step. For example,
cropped ImageNet classifiers such as ResNet-18 and ResNet-50 use Pillow for the
shorter-side resize and 224×224 center crop (`image_inputs(frame)`), because
native `ResizeMode.Crop` bottlenecks fast classifiers or lacks bicubic
interpolation. Timing starts with the crop and includes Neat ImageNet
normalization, and `workload` lists the CPU resize and crop under `Not timed:`.
High-resolution OBB (`1024x1024`) and YOLO26 Pose (`640x640`) models probe
`preprocess_requirements().output_dtype == "EVXX_BFLOAT16"` instead of parsing
MPK filenames: BF16 builds letterbox on the CPU in `frame_tensor()` and list it
under `Not timed:`, while INT8 builds and all YOLO-Seg models keep native
letterboxing.

LightStereo and RAFT Stereo use a pair from Scene Flow's test list. The CPU
fits each view into a 1280×720 RGB frame and joins the views, left first.
Neat stretches the joined frame to 1920×540 and applies ImageNet normalization
inside the measured graph.

A keypoint matcher takes a pair of feature sets from its accuracy dataset.
For example, SuperGlue uses two images with 512 keypoints each. Core measures
the matcher on the prepared tensors. Feature extraction, LightGlue's CPU
keypoint encoding and match selection, and SuperGlue's CPU Sinkhorn iterations
are outside their respective benchmarks.

A speech recognition model, Whisper included, measures recordings of the first dataset
`model.yaml` lists under `accuracy`. Its accuracy stage scores that dataset too, and any
others listed. MoLE measures neither. Every speech model times its recordings with the
same shared code. Parakeet TDT 0.6B v3, Nemotron 3.5 ASR Streaming 0.6B 320 ms,
Fluid Speech Pro, Cohere Transcribe 2.0 Nano and Whisper Large v3 Turbo read
FLEURS en-US test here, while
Whisper Small and Whisper Medium read FLEURS Japanese test. Nemotron 80 ms scores
FLEURS alone. Nemotron 320 ms, Whisper Small, and Whisper Medium also score FLEURS
Japanese test, by character error rate alone.
For Parakeet, Nemotron and Fluid Speech Pro, `performance_recordings` in
[`tools/model_inputs/fleurs.py`](../tools/model_inputs/fleurs.py) selects the
first recordings in filename order that together hold at least 30 s of audio,
and each recording stays whole. Cohere and Whisper measure clips made from
whole recordings, as described below.
[`tools/model_report/speech_performance.py`](../tools/model_report/speech_performance.py)
then times them. One pass transcribes each recording once, one after another,
each from fresh model state, as fast as the model allows. Two warm-up passes run
first. The measurement then runs at least 10 passes and at least 60 s.
`rtfx` is the seconds of audio transcribed per second, end to end, so a value
above 1 is faster than real time. `latency_avg_ms` and its percentiles are the
time for one step whose audio is ready, such as one Parakeet window or one
Nemotron chunk. `feature_latency_ms`, `encoder_latency_ms`, and
`decoder_latency_ms` are the mean time of that step's log-mel features, its
encoder call with its tensors, and its token decoding. When a recording's first
step sets up the model, as for Parakeet and Nemotron, only `rtfx` includes it.

For Cohere and Whisper, `window_clips` in `fleurs.py` joins consecutive recordings
in filename order while they fit in one window. The script times the first 10
clips. A FLEURS recording lasts about 10 s, so timing one recording per request
would mostly measure padding. Each clip takes one step, which counts toward both
`rtfx` and latency. Cohere uses a 35 s window and times the frontend, encoder and
decoder separately.

A Whisper model runs behind Neat's GenAI server, which takes one whole recording
per request and transcribes it in one 30 s window. Shorter audio is padded with
silence, and audio past 30 s is dropped. Both Whisper scripts read the window
from `n_samples` and `sampling_rate` in the deployment's
`devkit/preprocessor_config.json`, and send each request through
[`tools/model_inputs/genai_transcription.py`](../tools/model_inputs/genai_transcription.py).
Whisper reports no stage latencies because the script cannot time the stages
separately from outside the server. Both Whisper scripts stop with an
error for a recording longer than the window, whose transcript would miss the rest.
The report holds no `throughput_fps` and no `energy_per_inference_joules`,
because a step of one model holds a different amount of audio from a step of
another. Compare speech models by `rtfx`. The script passes one sentence that names what the model
runs on each recording, such as Parakeet's 14 s windows of 10 s past, 2 s new,
and 2 s lookahead audio, or Nemotron's 320 ms cached chunks. The workload holds
that sentence with the number of recordings or clips and the audio they hold.

A model without an accuracy dataset takes no `--dataset` and builds its
1280x720 frame in its own script, as step 1 of [Benchmark input](#benchmark-input)
describes. The shared fixed-frame test in `tests/test_model_report.py` checks
that every run benchmarks the same non-blank frame.

A model whose application also reads files beyond its MPKs, such as Supertonic's
text models and voices, declares them as `resources` in `model.yaml`, and its
script takes `--resources <directory>`. The runner passes the directory to
every model that declares resources, so a model whose only resource is its
[license](metadata-schema.md#license-files-in-the-package) takes the argument
and reads nothing from it. For Supertonic 3, unzip the complete package into
`/workspace/supertonic_3`. Keep `supertonic_runtime_data.npz` and the
`supertonic-3/` folder beside both MPKs. Each timed sentence runs from its text
to the trimmed waveform, including the CPU text models and the initial noise.
Loading the voice and writing a WAV file are outside the measurement.

```bash
resources=/workspace/supertonic_3
~/pyneat/bin/python -m pip install --no-deps --only-binary=:all: \
  --target /workspace/site -r models/supertonic_3/scripts/requirements-performance.txt
export PYTHONPATH="$PWD/tools:/workspace/site${PYTHONPATH:+:$PYTHONPATH}"
~/pyneat/bin/python models/supertonic_3/scripts/performance.py \
  --mpk vector_estimator="$resources"/supertonic_3_w8a16_w16a16_vector_estimator_mpk.tar.gz \
  --mpk vocoder="$resources"/supertonic_3_w8a16_w16a16_vocoder_mpk.tar.gz \
  --resources "$resources" --output /workspace/performance
```

## Multi-component models

When components depend on each other, as in RF-DETR and D-FINE, measure
synchronous pipeline latency and overlapping end-to-end throughput with
`pyneat.TelemetryMonitor`, including the CPU work between them. Also benchmark
each component alone with `Model.benchmark()`. Pass one
`--mpk component=<archive>` per component, in `model.yaml` order:

```bash
export PYTHONPATH="$PWD/tools${PYTHONPATH:+:$PYTHONPATH}"
~/pyneat/bin/python models/rf_detr_nano/scripts/performance.py \
  --mpk backbone=/workspace/rf_detr_nano_w8a16_w16a16_backbone_mpk.tar.gz \
  --mpk decoder=/workspace/rf_detr_nano_w8a16_w16a16_decoder_mpk.tar.gz \
  --dataset coco-2017-val=/media/nvme/datasets/coco-2017-val \
  --output /workspace/performance
```

RF-DETR Nano reuses the backbone and decoder that ran the
[inference check](#check-inference-before-timing). Neat stretches the
[benchmark frame](#benchmark-input) to 384×384 and applies ImageNet
normalization. In both timed passes, the same `decoder_inputs()` used by
`infer()` selects 300 proposals on the CPU and copies them to DSP memory.
The decoder runs Neat's `BoxDecodeType.DetrFocal`, and timing includes the
final box scaling and category filtering.
Each pass measures at least
1000 frames over at least 60 seconds after 100 warm-up frames. The latency pass
sends one frame at a time with `infer()`. The throughput pass uses `push()` and
`pull()` with a queue depth of four and one thread per stage, so the backbone, the
CPU step, and the decoder each work on a different frame, and each stage ends
the next one's input when it finishes. One `pyneat.TelemetryMonitor` samples
the board over the throughput window.

Once the whole model's runners close, the script measures each component alone:
Core's benchmark of the Model the whole model ran, with the same options, real
sample inputs in `BenchmarkOptions.inputs`, 1000 samples, a latency and a
throughput pass of at least 60 seconds each, and the MLA layer and stage stats
(`dfine_n`, `rf_detr_*`, `rf_detr_seg_*`).
That run keeps the component's route, Neat preprocessing included for the first
component, and leaves out the CPU work between components, so it answers how fast
the component is on its own on the route the model runs. Pass real sample inputs
rather than relying on synthetic inputs for detector and segmenter components,
because synthetic inputs can fail `BoxDecodeType.DetrFocal` and hide input-size
resize cliffs. Only stateful or diffusion components whose isolated inputs cannot
be fed directly (`edgetam` for 3 of 4 stateful components and `supertonic_3` for
both components) use synthetic inputs in isolated component benchmarks. When
copying real intermediate tensors between components for isolated decoder
benchmarking, strip mismatched image metadata while preserving layout with
`pyneat.Tensor.from_numpy(tensor.to_numpy(copy=True), copy=True, layout=tensor.layout)`.
For RF-DETR Seg, full-frame CPU mask resizing stays outside the timed pipeline
loop under `Not timed:`, matching YOLO segmentation models.

The script fills a `pyneat.BenchmarkReport` with what it timed and passes it
to `model_report.from_performance()` with the monitor's telemetry, each component's
Model, and each component's report measured alone:

```python
options = pyneat.BenchmarkOptions()
options.num_samples = 1000
options.min_duration_ms = 60000
options.include_mla_layer_stats = True
options.include_mla_stage_stats = True
components = {}
for name, model in models.items():  # the Models the whole model ran, with their options
    components[name] = model_report.from_performance(
        model.benchmark(options), {name: model}, workload=f"{name} alone: ...",
    )
report = model_report.from_performance(
    benchmark, models, workload=workload, telemetry=throughput.telemetry, components=components,
)
```

The report's top-level `metrics`, `workload` and `telemetry` are the whole
model's, and stay its headline. Each `components.<id>` entry adds the component's
own `metrics`, `workload` and `telemetry`, and its MLA stats come from that run.
Component numbers are never added together, averaged, or used to change the whole
model's. Core's report of each run alone is saved as `<component>-benchmark-report.json`.
A single-component model reports only the whole model, which is its one component.
`model-registry check-report` rejects a report of several components measured as a
whole unless each component also carries `metrics`, `workload` and `telemetry`
measured alone, so the model's publication fails without them.
The model page keeps the whole-model result as the headline and lists each
component's own latency and throughput in the Performance card, under the whole
model's Pipeline throughput and Pipeline latency rows, in both the customer and developer views.

Throughput cannot exceed `1 / Σ (n_i / fps_i)`, where `fps_i` is component i's
throughput alone on the same board and `n_i` the inferences of it one output needs,
counting each item of a batch, because the MLA runs one MPK at a time. RF-DETR needs
one backbone and one decoder inference per frame; Supertonic 3 needs 16
vector-estimator inferences, eight batch-2 steps, and one vocoder inference per
sentence. A result near that rate is limited by the MLA, and one well below it by
the CPU work or the pipeline.

`tests/tests.yaml` may also expect each component's throughput alone, beside the
whole model's, and the same 10% limit applies to each:

```yaml
performance:
  run_tests: true
  expected:
    w8a16_w16a16:
      throughput_fps: 7.0
      components:
        vector_estimator: {throughput_fps: 257.0}
        vocoder: {throughput_fps: 72.8}
```

When `components` is given it names every component. Publication sends each
component's measurements with a `component_id` dimension; the whole model's carry none.

A model that carries state from one input to the next cannot give every stage
a different input. EdgeTAM tracks an object through a video, and a frame's
memory attention reads the memory the previous frame wrote. Its script clicks
an annotated object on the first frame of one DAVIS 2017 val sequence, then
measures tracked frames on repeats of that frame. In the
throughput pass only the image encoder works ahead, on the next frames, while
one thread runs the memory attention, the mask decoder, the CPU steps and the
memory encoder in order.

### Independent components

Components that can run independently, such as CLIP's image and text encoders,
use this declaration instead of a composed pipeline benchmark:

```yaml
performance:
  scope: components
```

Omitting `scope` keeps the whole-model behavior (`scope: model`), including for
RF-DETR, whose report also measures each component alone beside the whole model.
Both modes publish one performance run per build profile and require
all declared components. Independent components are measured one at a time;
their timings, power, memory and energy are not added or averaged, and there is no
whole-model result.

CLIP prepares a real image and a prompt with the same methods as inference.
Each call uses the encoder's own input tensors and benchmark settings.

```python
options.inputs = clip.image_inputs(frame)
image_report = clip.image_encoder.benchmark(options)

options.inputs = clip.text_inputs(prompt)
text_report = clip.text_encoder.benchmark(options)
```

Wrap each result with `model_report.from_performance()`, then save them together
with `model_report.from_component_performance()`.

A component report has `scope: components` and a `components` map. Every entry
contains its own `metrics`, `workload`, `telemetry`, execution plan and MLA stats.
There are no top-level combined metrics. The required metrics and regression
limits apply to every component; `tests/tests.yaml` declares expectations under
`performance.expected.<profile>.components.<component>.throughput_fps`.
Core's evidence files are named `<component>-benchmark-report.json`.

The model page shows a component selector and the selected component's
metric cards. The catalog table lists each component separately. CSV downloads
identify the selected component and contain its readings.

CLIP ViT-B/16 and SigLIP 2 ViT-B/16 prepare a 224×224 crop before timing.
CLIP resizes the shorter side to 224 with bicubic interpolation. SigLIP 2
resizes to 256×256 with bilinear interpolation and no antialiasing. Neat
normalizes the crop in the timed pass. The text encoder receives token
embeddings padded to 77 tokens for CLIP or 64 for SigLIP 2. CPU tokenization,
lookup, embedding normalization and cosine scoring stay outside the timer.
YOLO-World also uses `scope: components`. Its text encoder runs on one prompt's
token vectors, and its detector runs on a prepared image with 80 encoded COCO
prompts. Tokenization, prompt lookup, CPU letterboxing and box mapping stay
outside timing, with no combined rate.

## MLA profiling

The model scripts enable `BenchmarkOptions.include_mla_layer_stats` and
`include_mla_stage_stats` explicitly. A multi-component script requests them in
each component's run alone. After latency and throughput measurement, Core profiles each MLA
stage with MLA-RT. Its BenchmarkReport holds two results, which the model report
keeps under each component:

- `mla_layer_stats`: each compiled layer's `stage_index`, `name` and
  `latency_us`. Zero-time entries are kept in compiler order. Names describe
  compiled layers, which may fuse or split source ONNX operators.
- `mla_stage_stats`: each MLA stage's `stage_index` and mean `latency_us`, the
  time the MLA spends executing the stage, which MLA-RT's `--stats` file reports
  as `tile.lat`. The model browser shows a component's sum as its
  [accelerator-only latency](model-browser.md#the-model-page).

Each also has a `status`: `ok`, `not requested`, or why Core could not profile.
A stage index counts all executable stages, including CPU (`A65`) stages, so MLA
indices can have gaps.

Use an idle DevKit with `mla-rt` in `PATH`. Core runs profiling after its
benchmark runners close. The profile is a separate pass with MLA-RT's default
inputs; its summed time is not the model's end-to-end latency or a breakdown of
throughput-pass telemetry. Ordinary inference can resume when it returns.

`model_report` keeps each component's stats unchanged, and each model's
performance stage test requires both statuses to be `ok`, nonempty stage stats,
and at least one nonzero layer. Changing a performance script remeasures
existing builds without invalidating their compile fingerprints.

### MLA utilization

After an MPK compile, `scripts/run_model_compilation.sh` runs
`model-registry simulate-mla-stages`. It runs the Model Compiler's `mla-msim
--dry-run` on each MLA stage's ELF and writes `mla-stage-simulation.json` beside
`compile-outputs.json`: for each component, each MLA stage's `stage_index`
(numbered as Core numbers it), `effective_ops`, `total_ops`, and
`simulated_latency_us`. A missing or failing `mla-msim` is recorded in the
component's `status` rather than failing the build.
[`mla-stage-simulation.schema.json`](../schemas/mla-stage-simulation.schema.json)
defines the file. The package carries it, and CI publishes it with the package.

The model browser's developer mode compares it with the measured
`mla_stage_stats` as **MLA Utilization**. Effective TOPS divides a stage's
effective operations by its measured latency; packing is
`effective_ops / total_ops`; and utilization is its effective TOPS as a share of
the MLA's peak: 50 TOPS at INT8, and 12.5 TOPS for a stage with BF16
activations (w16a16, w8a16, w4a16), because the MLA multiplies only INT8 or
BF16 operands and a BF16 multiply takes four times the cycles.

The model browser's **Runtime Layer Analysis** shows the profiled MLA time, layer
count, and share in the ten slowest layers. **Duration** displays a ranked chart
of measured execution times in microseconds, with colors inferred from compiled
layer names and a fixed time axis. **Table** shows names, execution time and
share in compiler order, without bars. Only the selected view is displayed.
Both views share name search and a minimum-execution-time slider. Filtering
preserves the component totals, percentage denominator and time axis; a zero
threshold includes zero-time layers. Stage indices remain visible per layer.
**Download CSV** includes every layer in compiler order, regardless of filters.

## Workload and measurements

The workload is the script's [benchmark input](#benchmark-input) on the image
route, or on the tensor route for a model whose inputs are not images, with the
script's model and benchmark options; the report's `workload`
states both. Results measured before scripts took a dataset image used Core's
synthetic inputs without image preprocessing, and YOLO26 decoded up to 100
detections at any score. Do not compare those results with current ones.

Core reports mean latency and its p50, p95, and p99 percentiles, throughput in
logical inferences per second, and average SoM power. A dependent pipeline counts
[finished predictions](#what-one-sample-covers) after the last stage. A rotated
detector processes one frame per benchmark sample. DOTA tiling and merging are
part of accuracy evaluation. Core's throughput counts every inference in a batch, so
`model_report` derives energy per inference by dividing average power by throughput alone. Core writes 0 for a headline value
it did not measure, and Sentinel provides 0 samples for a reading it did not
take; those metrics are absent from the report and the browser shows them as
unavailable. A missing required metric fails the stage before
publication.

`model_report` reads these Sentinel metrics from the telemetry, each over the
throughput pass:

| Metric | Reading |
| --- | --- |
| `peak_power_watts` | Peak SoM power; the browser's developer view shows each power rail from the report's telemetry |
| `avg_mla_power_watts`, `peak_mla_power_watts` | MLA rail power |
| `avg_die_temperature_c`, `peak_die_temperature_c` | SoC temperature: the hottest on-die sensor at each sample |
| `avg_board_temperature_c`, `peak_board_temperature_c` | SoM temperature: the hotter of the top-side and bottom-side board sensors |
| `avg_cpu_usage_pct`, `peak_cpu_usage_pct` | CPU usage averaged over all cores |
| `avg_cpu_core_usage_pct`, `peak_cpu_core_usage_pct` | The busiest CPU core: the highest per-core average, and the highest per-core peak, which can be different cores |
| `mla_memory_avg_mib`, `mla_memory_peak_mib` | MLA memory: buffers from the MLA memory pool, plus shared buffers only the MLA uses |
| `ev74_memory_avg_mib`, `ev74_memory_peak_mib` | DSP memory: buffers the DSP holds, such as the frames it preprocesses for the MLA |
| `avg_linux_memory_mib`, `peak_linux_memory_mib` | Memory the whole board uses (Linux `MemTotal - MemAvailable`) |

Sentinel gives each buffer one owner, so MLA and DSP memory add up to the
model's accelerator memory: a shared buffer the DSP also uses counts as DSP, and
frames a video decoder or camera ISP produced count as neither. Linux memory
covers every process on the board and includes the DSP's buffers, so it is board
context, not the model's memory, and does not add to the other two. DSP
memory needs Sentinel with `ev74_mem_allocated_mb`. With an older daemon, the
report has no DSP memory. Reports measured before that change carried the
whole contiguous memory (CMA) pool in use instead; the browser no longer shows
it, and their MLA memory also counted the buffers the DSP hands to the MLA. The
individual temperature sensors and CPU cores are not registry metrics; they
stay in the report's `telemetry`, where the browser reads the per-core load.

`tools/model_report/metrics.json` is the one metric vocabulary: each metric's
label, unit, direction, Vulcan measurement name (`registry_name`), and the Core report field or
telemetry statistic it comes from. Add a reading by adding a row there and its
display entry in the browser's `metrics.js`; a test keeps the labels, units,
and directions of the two in step. It appears under **Other measurements**
until `DETAIL_CARDS` in `performance-section.js` gives it a row in one of the
Performance Details cards.

Initialization timings and MLA memory before and after the run are not exported
by this Core API, so reports do not carry them. Adding them belongs in Core
before Models consumes them.

## CI and registry publication

Model authors do not publish benchmark results directly. After a build profile's
package publishes, CI measures each declared stage on a DevKit with the model's own
`performance.py` and `accuracy.py`. It then runs the model's benchmark tests on each
report and publishes the report.

What you see after a push:

- CI measures the builds of the models the push builds
  ([which models a push builds](contributing.md#which-models-a-push-builds)).
- CI measures a stage only when no published result matches its benchmark
  [fingerprint](concepts.md#fingerprint), a hash of every input that decides the
  result.
- CI does not measure an on-demand build on a push. A maintainer starts that
  benchmark by hand.
- A failed benchmark test still publishes its report, marked `failed`, and then
  fails the CI run. CI does not measure that build again until its fingerprint
  changes. [Set up `tests/tests.yaml`](adding-a-model.md#set-up-teststestsyaml)
  describes the tests.
- A measurement that fails publishes nothing, and the next push that builds the
  model measures it again.
- Performance and accuracy publish separately. When one stage fails, CI still
  publishes the other's report.
- The model browser shows "Not measured at this revision." for a build profile with
  no published result.

The performance stage has its own fingerprint. Editing the model's `performance.py`,
its `performance` declaration, the shared report and publication tooling, or the
DevKit runtime pin therefore measures performance again from the published MPKs
without recompiling. See
[what a change reruns](adding-a-model.md#9-know-what-a-change-reruns).

## LLiMa text and image performance

LLMs and VLMs declare `performance: {}`. The stage uses Core's LLiMa runtime and
MoLE from the LLiMa release that `deps/manifest.json` pins. It is the release of the
same version as the Core release, such as `llima@v0.6.2` beside `core@v0.6.2`. Installing
Core puts LLiMa's runtime packages of its version on the DevKit, but not MoLE, which the
LLiMa pin installs and which drives that runtime. `resolve-benchmark-runtime`
rejects any other LLiMa pin.

| Deployment | Workloads |
| --- | --- |
| Ordinary LLM | Text input buckets |
| Ordinary VLM | Text buckets, plus one encoder-sized image with “Describe what you see in the image.” |
| Speculative LLM | GSM8K, BFCL v3 simple/multiple and AlpacaEval |
| Speculative VLM | Those text datasets, plus RealWorldQA, DocVQA validation and ChartQA at dataset image resolution |

Text buckets double from 128 through `max_context - 1024`, including that
boundary: 128, 256, 512, 1024, 2048 and 3072 for 4K context. Ordinary workloads
use one warmup and five measurements; datasets use one warmup and one measurement
per prompt. Warmup is excluded, and caches reset before every request. Image and
dataset requests allow up to 256 generated tokens; ordinary text measures the
first token plus 256 decode steps.

Speculative profiles declare an ordinary model/profile in `benchmark_baseline`.
Both deployments measure every prompt, with the same dataset sources, context
and output budgets, unless the model declares
[`performance.samples`](metadata-schema.md#performance). Then both measure the
same seeded random subset of each dataset, and the report records each
dataset's full and measured counts. The datasets come from
their Dataset Registry archives, which `generation_benchmark.py` pins and reads
from the DevKit dataset share, and MoLE reads them with Hugging Face offline. BFCL is skipped for both deployments if either lacks a native tool
template; the reason is recorded in the log and JSON report.
Reports include TTFT (time to first token), text prefill TPS, decode TPS excluding the first
token, draft contribution (accepted draft/generated tokens) and generation speedup (aggregate
speculative/baseline decode TPS, excluding prompt processing and the first token). The browser
labels decode TPS as generation speed and the non-speculative comparison as Baseline.
Power, temperature, CPU and memory are recorded
per workload and deployment. Failed requests prevent publication.
The benchmark assumes exclusive use of the DevKit and stops any existing
Sentinel recording once at startup.

For local runs, export `PYTHONPATH` as for [multi-component
models](#multi-component-models). Then run the model's `performance.py` with
MoLE's Python and `--deployment`, `--output` and, for speculative models,
`--baseline` pointing to the staged baseline receipt. A speculative run needs
the dataset share at `SHARED_DATASET_ARCHIVES`. Results use `model-report.json`;
raw reports retain request and token timings.
