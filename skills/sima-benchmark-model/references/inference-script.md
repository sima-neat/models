# Run inference

Use a model's `scripts/inference.py` to make predictions on a Modalix DevKit.
For [image matching](#match-two-images), keep both scripts and use the module
command below, including for `--help`. For one model, [get the matching
script](#get-the-matching-script). Unzip one
build into an empty folder. Pass that folder as `--model-package-dir` or
as the first argument of the Python class. Leave the MPKs compressed (for
multi-component models keep each component suffix such as `_backbone_mpk.tar.gz`)
and keep the runtime folders in place. Copy the script
separately. Each example uses the script for that model. You do not need
the Models tools, a dataset or a report writer.

For a local build with one MPK and no runtime assets, copy the folder
containing the MPK to the DevKit. For example, from a YOLO26n build copied
with its directory structure intact, run:

```bash
~/pyneat/bin/python inference.py --model-package-dir build/yolo26n/w8a8/model --input frame.jpg
```

If the build writes `compile-outputs.json`, use it to assemble the package. Copy
each `outputs[].mpk_path` file into the top level of one empty directory,
keeping its name. Copy each `runtime_files[].path` file with its relative
path intact. RF-DETR Nano needs both component MPKs. YOLO-World S also
needs `prompt_assets/` beside its MPKs. Nemotron 80 ms needs `model/`
beside its encoder MPK. If `model.yaml` lists resources, fetch them into that
directory on the host. For example, Supertonic 3 needs voices and CPU models.

```bash
model-registry fetch-resources models/supertonic_3 --output-dir "$package_dir"
```

Pass the complete directory to `--model-package-dir` on the DevKit.

[Get the script](#get-the-matching-script) · [Run a detector](#run-a-detector) · [Choose object names](#choose-object-names) ·
[Match two images](#match-two-images) · [Save class maps](#save-class-maps) · [Transcribe a recording](#transcribe-a-recording) ·
[Other inputs](#other-inputs) · [Use the class](#use-the-class-in-an-application) · [Benchmark](#measure-performance-or-accuracy)

## Get the matching script

For a build you compiled, use the script from the checkout that compiled it. For a
downloaded package, open the model in the
[Model Browser](https://developer.sima.ai/models/) and follow the GitHub link in the page
header. Its address holds the 40-character commit after `/tree/`:

```bash
commit="<commit>"
model=yolo26n
scripts="https://raw.githubusercontent.com/sima-neat/models/$commit/models/$model/scripts"
curl -fL -o inference.py "$scripts/inference.py"
```

If `curl` reports error 404, that revision has no `inference.py` for the model. Report
that instead of pairing the package with a script from another revision. When an example
below installs `requirements-performance.txt`, download it from the same `$scripts` address.

## Run a detector

Run single-model examples beside the copied script with your file names. Check the arguments with
`~/pyneat/bin/python inference.py --help`. Each script reads one input, runs it through
the model once and prints or saves the result. To process several inputs, use the
[class in a loop](#use-the-class-in-an-application).

All the image examples on this page need NumPy and OpenCV in PyNeat's Python.
Check with `~/pyneat/bin/python -c 'import pyneat, numpy, cv2'`.
If only `cv2` is missing, install a compatible OpenCV wheel in a separate
folder. Keep PyNeat's NumPy version and check the import again.

```bash
~/pyneat/bin/python -m pip install --only-binary=:all: --no-deps --target ./vision opencv-python-headless
export PYTHONPATH="$PWD/vision${PYTHONPATH:+:$PYTHONPATH}"
~/pyneat/bin/python -c 'import pyneat, numpy, cv2'
```

For benchmark commands that set `PYTHONPATH` explicitly, include this folder
alongside `tools` and any stage dependencies.

PyNeat's NumPy on a DevKit with Core 0.6.2 is the system's NumPy 2.2.4, built
against the system's BLAS library (`blas` 3.12.1), and a CPU step that multiplies
large matrices is slow with it.
YOLOE-26s-seg-pf's decode multiplies its proposed cells' class features by a
4585-name vocabulary: 2.0 s for 1016 cells, 3.0 s for the whole decode of one
image. NumPy's own 2.2.4 wheel bundles OpenBLAS. Unpacked into a separate folder
put first on `PYTHONPATH`, as the OpenCV folder above, and with
`OPENBLAS_NUM_THREADS=4`, the same product took 35 ms and the decode 113 ms, and
PyNeat ran two builds of the model on 500 images each with it. Time a heavy CPU step on the
DevKit before you rely on its speed.

The script converts the image to RGB. Pass one image with `--input`.

```bash
# YOLO26n
~/pyneat/bin/python inference.py --model-package-dir yolo26n --input frame.jpg

# RF-DETR Nano
~/pyneat/bin/python inference.py --model-package-dir rf_detr_nano --input frame.jpg
```

Each detection prints one line, such as
`class=15 score=0.912 box=[12.0, 50.5, 318.2, 470.1]`, with the class, the
score from 0 to 1 and the box corners in input pixels. The values here only
show the format. YOLO26n's `class` is the zero-based index of the 80 COCO
classes in category-ID order, so `15` is cat. RF-DETR Nano and DETR ResNet-50
print the COCO category ID. YOLO26n and RF-DETR Nano
use `top_k=300` and `score_threshold=0.001` by default, as their
benchmark scripts do. The command line keeps these defaults. To change them,
pass `top_k` and `score_threshold` to the class constructor. Set `score_threshold`
between 0 and 1 inclusive. For `top_k`, use an integer from 1 to 65,536 for YOLO26n
or 1 to 300 for RF-DETR Nano. RF-DETR Nano always sends 300 proposals to the decoder.
Read other models' limits in their class: YOLOX defaults to `top_k=1000`, and RF-DETR Seg
allows up to 100 for Nano and Small and 200 for Medium.

DETR ResNet-50 uses one MPK. Its native decoder keeps up to 100 detections
at a score threshold of 0.0. Its class IDs are COCO category IDs.

```bash
~/pyneat/bin/python inference.py --model-package-dir detr_resnet_50 --input frame.jpg
```

## Choose object names

YOLO-World S needs both MPKs, NumPy, OpenCV, the package's `prompt_assets/`
directory beside the archives and the tokenizer wheel pinned in the model's
`requirements-performance.txt`. Copy the requirements file with the example.

```bash
site=$(mktemp -d)
~/pyneat/bin/python -m pip install --no-deps --only-binary=:all: \
  --target "$site" -r requirements-performance.txt
export PYTHONPATH="$site${PYTHONPATH:+:$PYTHONPATH}"
~/pyneat/bin/python inference.py --model-package-dir yolo_world_s \
  --prompts '["person", "traffic light"]' --input frame.jpg
```

Pass `--prompts` once with a JSON array of 1 to 80 distinct names.
Each name must fit the 77-token context including the start and end tokens.
A class index selects a name in that order. The default limit
is 300 boxes at a minimum score of 0.001. The constructor takes `top_k`,
`score_threshold` and `iou_threshold`, the overlap above which suppression removes
a weaker box of the same name (default 0.7). Encode the names once and reuse them
for every image. Encode a new list to change the names.

```python
from inference import YoloWorldS

with YoloWorldS("yolo_world_s") as model:
    prompt_embeddings = model.encode_prompts(["person", "traffic light"])
    for frame in frames:
        boxes = model.infer(frame, prompt_embeddings)
        print(boxes)
```

`frames` is a list of HWC `uint8` RGB arrays of any size. `infer()` handles one
image and returns when its result is ready.

## Match two images

LightGlue SiMa finds points that both photos have in common. It needs
SuperPoint Open to find keypoints and describe the area around each one.
Choose two overlapping photos with plenty of detail.

Unzip each build into its own folder. Keep both scripts in their original
locations under `models/` on the DevKit. From the directory containing
`models/`, run the matcher as a Python module.

```bash
~/pyneat/bin/python -m models.lightglue_sima.scripts.inference \
  --model-package-dir ./superpoint_open ./lightglue_sima \
  --input image_a.jpg image_b.jpg
```

Pass the extractor folder first and the matcher folder second. The command
prints `matches=<count>`. Zero matches is a valid result. If either photo has
fewer than 512 keypoints, try a more detailed photo.

Keep `models/superpoint_open/scripts/inference.py` and
`models/lightglue_sima/scripts/inference.py`. For `lightglue_superpoint`
and `superglue_outdoor`, pair the matcher script with `superpoint` instead.
Check availability before downloading. Restricted models need local builds.

When calling an extractor from Python for matching, set `top_k=512`, and use
the decode the matcher was tuned for. `lightglue_sima` takes `superpoint_open`
with `profile=pyneat.SuperPointProfile.MagicLeapDemoV1` and
`score_threshold=0.0005`. `lightglue_superpoint` and `superglue_outdoor` take
`superpoint` with `profile=pyneat.SuperPointProfile.LightGlueV1`. The two
profiles sample descriptors at different points. `MagicLeapDemoV1`'s own score
threshold is 0.015, which can leave too few points even with the same `top_k`.
LightGlue and SuperGlue need 512 real points per image. Never pad a short result.

If you already have features, call `matcher.infer(features_a, features_b)`
directly. The matcher's accuracy and performance scripts use prepared
features and need only the matcher package.

## Save class maps

SegFormer B0 writes a lossless PNG for the image into the `--output` folder,
named after the input file with `.png` added, such as `masks/frame.jpg.png`.
Each byte is an ADE20K class index from 0 to 149. Keep the indices intact when
displaying the map.

```bash
~/pyneat/bin/python inference.py --model-package-dir segformer_b0_ade_512 --input frame.jpg --output masks/
```

`SegformerB0Ade512.infer(frame_rgb)` returns a two-dimensional `uint8` array
with 720 rows and 1280 columns by default. Change the map dimensions with the
constructor's `output_width` and `output_height`. The input buffer limits are independent.

## Transcribe a recording

For Nemotron 3.5 ASR Streaming 80 ms, copy `scripts/requirements-performance.txt`
and unzip the full package into `nemotron/`. Leave its `model/` folder in place.
Keep `runtime_config.json`, `processor_config.json`,
`frontend.npz`, `tokenizer.json`, `predictor_cpu_int8.onnx` and `joiner_cpu_int8.onnx`
together. Use a mono 16 kHz, 16-bit PCM WAV file. Install the pinned wheels,
including SciPy, ONNX Runtime and tokenizers, in a separate directory so the
PyNeat environment stays unchanged.

```bash
site=$(mktemp -d)
~/pyneat/bin/python -m pip install --no-deps --only-binary=:all: \
  --target "$site" -r requirements-performance.txt
PYTHONPATH="$site" ~/pyneat/bin/python inference.py --model-package-dir nemotron --audio recording.wav
```

The example prints the final transcript. The default language is `en-US`.
Use `--language auto` or choose a prompt from `processor_config.json`.

Whisper Small, Medium and Large v3 Turbo have no `inference.py`. Their deployment
folder, with `devkit/preprocessor_config.json`, runs behind Neat's GenAI server,
and both benchmarks take it as `--deployment`. The server detects the language.
Send one recording no longer than the deployment window (30 seconds) per request.

## Other inputs

For RGB images, check [the tensor input requirements](performance-script.md#copy-arrays-into-neat-tensors).
A read-only NumPy view or a one-row image made with `row[None]` can fail even with `copy=True`.

Use the matching `inference.py` and extracted package for each example.
For CLIP, SigLIP 2, ImageNet classifiers that crop on the CPU with Pillow (such as
ResNet-18, ResNet-50, DenseNet and Inception v3), and Supertonic 3, install the model's
`requirements-performance.txt` as in [Transcribe a recording](#transcribe-a-recording)
and set `PYTHONPATH="$site${PYTHONPATH:+:$PYTHONPATH}"` to keep OpenCV available.

- CLIP and SigLIP 2 need both MPKs and `text_encoder/`. Pass an image and
  `--prompts '["a photo of a cat", "a photo of a dog"]'`. Reuse the rows
  from `encode_text()` for all images with the same prompts. The result is
  a cosine score per prompt.
- RAFT Stereo and LightStereo take `--input left.jpg right.jpg --output disparity.npy`.
  Use a rectified pair of one size. Disparity is in pixels on the 960×540 grid.
  For views `W` pixels wide, multiply it by `W / 960`.
- Depth Anything V2 Small takes `--input image.jpg --output depth.npy`.
  It saves inverse depth on the 686×518 grid.
- EdgeTAM takes `--input video.mp4 --click 350 250 --output masks`. Choose
  a foreground pixel on frame one or give a box with `--box X1 Y1 X2 Y2`.
  Compare `track()` with repeated `infer()` calls using a fresh state and
  the same first-frame prompt.
- Supertonic 3 takes `--text "Hello from SiMa." --voice F1 --output speech.wav`.
  Keep `supertonic_runtime_data.npz` and `supertonic-3/` at the package root.
  The default voice is `F1`. The command saves one 44.1 kHz mono WAV file
  with the segments in order. Check audio quality separately.

## Use the class in an application

For one image, call `detector.infer(frame_rgb)` with an HWC `uint8` RGB frame.
Size the input limits for the largest frame.

```python
from inference import Yolo26n

height, width = frame_rgb.shape[:2]
with Yolo26n("yolo26n", max_frame_width=width, max_frame_height=height) as detector:
    boxes = detector.infer(frame_rgb)
```

The detectors return a float32 array with one row per detection. The columns
are `x1, y1, x2, y2, score, class_id`, with coordinates in frame pixels.
YOLO26n, YOLOv8, YOLO11 and YOLOX box detectors return zero-based indices
into the sorted COCO category IDs. RF-DETR, DETR and D-FINE box detectors
return the COCO category IDs directly. YOLO-World returns prompt indices.
You can keep the result across calls and after the context closes. To display
fewer detections while preserving the full result for scoring, use
`visible = boxes[boxes[:, 4] >= 0.25][:10]` after inference.

For several images, open the detector once with input limits for the largest
frame and call `infer()` in a loop. `infer()` returns when the result of its frame
is ready, so each frame finishes before the next one starts. A larger frame needs
a detector opened with larger limits.

```python
with Yolo26n(
    "yolo26n",
    max_frame_width=max(frame.shape[1] for frame in frames),
    max_frame_height=max(frame.shape[0] for frame in frames),
) as detector:
    for frame in frames:
        boxes = detector.infer(frame)
```

For YOLO26n, such a loop runs slower than the throughput a performance report gives. The
benchmark loads the model once, repeats one 720p RGB frame, keeps several frames
in flight and times only the operations its `workload` names. A loop also pays
for reading and decoding each image, converting it to RGB, copying it into a Neat
tensor, the first call that prepares the runner, and the Python steps after decoding.

For Nemotron, pass a one-dimensional 16 kHz mono float32 waveform with full
scale 1. Convert signed 16-bit samples with `pcm16.astype("float32") / 32768.0`.
The WAV reader already does this. Each window after the first depends on state
from the previous window. Choose the language when you start a recording.
The model creates fresh state for each recording. Each update gives the text
so far, and the last update is the transcript.

```python
from inference import Nemotron_3_5_AsrStreaming_0_6b_80ms

with Nemotron_3_5_AsrStreaming_0_6b_80ms("nemotron") as model:
    for text in model.transcribe(audio, language="en-US"):
        print(text)
```

For manual stepping, call `state = model.new_state(language="auto")` once.
Pass each window from `model.audio_windows(audio)` to `model.infer(window, state)`
in order. The model updates that state in place. Starting a new recording or
closing the model invalidates the previous state. Preserve the first window,
overlap and final padding. This script has no live capture mode.

## Measure performance or accuracy

When writing a benchmark, keep model initialization, preprocessing and
decoding in the class. Prefer native Neat preprocessing, resize, crop,
normalization and BoxDecode where supported, and use a CPU fallback only when
a native operation is missing or a measured CPU path is faster including CPU
cost and accuracy holds. Never parse build-profile names from MPK filenames:
probe `pyneat.Model(str(mpk)).preprocess_requirements().output_dtype == "EVXX_BFLOAT16"`
(then `del probe`) when a model distinguishes BF16 from INT8 input behavior.
Two-output RF-DETR and D-FINE decoders use `BoxDecodeType.DetrFocal` on a
`65536x65536` virtual canvas and rescale boxes to `(width, height)`. DETR
(`detr_resnet_50`, `detr_resnet_101`) uses `BoxDecodeType.Detr` with no virtual
canvas. Use the class's defaults for both stages. The benchmark scripts still accept `--mpk`
and, where needed, `--resources`. They make the selected files available to the
class as one package for the entire run.

- In the [performance script](performance-script.md), pass the class's configured `model` and
  one real input to Core's `Model.benchmark()`
  ([what one sample covers](performance-script.md#what-one-sample-covers)).
  In `workload`, name the CPU steps outside the graph.
- In the [accuracy script](accuracy.md), score the predictions `infer()`
  would return. Call it per input, or [queue independent samples](accuracy.md#schedule-predictions)
  on the class's configured components. Speech keeps the recording method.
  Convert predictions to the dataset's format and compute metrics there.

To [compare with a published result](comparability.md#compare-with-the-expected-values),
check which revision of the scripts produced it.

The detector context closes its runners. The configured `model`, or `backbone`
and `decoder`, remain available for benchmarking.
