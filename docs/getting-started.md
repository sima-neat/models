# Getting started

With a compiled model, [run inference on one image](#run-inference-on-one-image)
on a Modalix DevKit and then [use the model from your own Python code](#use-the-model-in-python).
To build a model from its official checkpoint and reproduce the published
measurements, [follow the full walkthrough](#before-you-start).

## What this repository is for

This repository hosts the models you find in the
[Model Browser](https://developer.sima.ai/models/). Each model has a page there with
its measured performance and accuracy on a Modalix DevKit.

You can reproduce every step behind such a page on your own machine. Each model has a
folder, `models/<model id>/`, with the scripts that build and measure it.
The GitHub link in the header of a model page opens that folder.

Some model pages offer no download, because the model's license forbids redistribution.
You can still rebuild every model from its scripts.

## Run inference on one image

Each model with a `scripts/inference.py` can run on one input from the command line.
This section uses YOLO26n, a small object detector, and one photo. It needs a Modalix
DevKit with PyNeat, and no dataset or repository tools.

1. On your machine, work in a folder outside any clone of this repository, and
   [download the model package](downloading-models.md) into it.

   ```bash
   mkdir -p ~/neat-models/try-yolo26n && cd ~/neat-models/try-yolo26n
   sima-cli models download --id yolo26n --variant w8a8 --output .
   ```

2. Download the `inference.py` that matches the package. Open YOLO26n in the
   [Model Browser](https://developer.sima.ai/models/) and follow the GitHub link in the
   page header. Copy the 40-character commit after `/tree/` in its address, and put it in
   place of `<commit>`.

   ```bash
   commit="<commit>"
   curl -fL -o inference.py \
     "https://raw.githubusercontent.com/sima-neat/models/$commit/models/yolo26n/scripts/inference.py"
   ```

   If `curl` reports error 404, that revision has no `inference.py` for the model, so this
   example cannot run with that package.
3. Download one COCO validation photo, of two cats on a couch.

   ```bash
   curl -fL -o frame.jpg https://s3.amazonaws.com/images.cocodataset.org/val2017/000000039769.jpg
   ```

4. Copy the ZIP from `yolo26n/w8a8/`, `inference.py` and `frame.jpg` to one
   folder on the DevKit.

On the DevKit, unzip the package into its own folder. Substitute your ZIP
filename in the first command. The folder then holds `yolo26n_w8a8_mpk.tar.gz`
and `licenses/`. Leave the `.tar.gz` file compressed (multi-component packages
also rely on each archive's component suffix, such as `_backbone_mpk.tar.gz`).

```bash
unzip yolo26n_w8a8_default.zip -d yolo26n
~/pyneat/bin/python -c 'import pyneat, numpy, cv2'
~/pyneat/bin/python inference.py --model-package-dir yolo26n --input frame.jpg
```

If the model page offers no download because its license restricts
redistribution, compile the model first ([step 5](#5-compile-the-model)), copy
the compiled folder (or assembled multi-component folder) and the model's
`scripts/inference.py` to the DevKit, and pass that folder to
`--model-package-dir`. Run `~/pyneat/bin/python inference.py --help` to see a
model's exact CLI flags.

Each detection prints on its own line.

```text
class=15 score=<score> box=[<x1>, <y1>, <x2>, <y2>]
```

`class` is the zero-based index of the 80 COCO classes in category-ID order,
so `0` is person and `15` is cat. `score` runs from 0 to 1. The box corners
are pixels in `frame.jpg`. For this photo, look for the two cats as `class=15`
lines with high scores.

The script reads one image, runs it through the model once, and prints the result.
It keeps up to 300 detections with a score of 0.001 or higher, because COCO scoring
needs low-confidence detections and both benchmarks use the same defaults. This is
why the list also holds many low scores. To change these limits, set them in Python
as [the next section](#use-the-model-in-python) shows. If no detection qualifies,
the command prints no rows.

`--model-package-dir` points to the folder you just created. If you compiled
YOLO26n yourself, use the [folder containing the MPK](#5-compile-the-model).
For models with several components or extra files,
[prepare a local build for inference](local-development.md#prepare-a-local-build-for-inference).
That copies the MPKs and the `runtime_files` that `compile-outputs.json` lists. Files that
`model.yaml` declares under `resources`, such as Supertonic 3's `supertonic-3/`, come from
`model-registry fetch-resources models/<model-id> --output-dir <package-folder>` instead.

The import check succeeds silently. If OpenCV is missing, install
a compatible wheel in a separate folder and try the check again.

```bash
~/pyneat/bin/python -m pip install --only-binary=:all: --no-deps --target ./vision opencv-python-headless
export PYTHONPATH="$PWD/vision${PYTHONPATH:+:$PYTHONPATH}"
~/pyneat/bin/python -c 'import pyneat, numpy, cv2'
```

For another model, also check its `scripts/` folder for `requirements-performance.txt`
(for example, Pillow for classification models) and install it as
[Try another model](#try-another-model) shows.

### Use the model in Python

The model class in `inference.py` loads the model package, prepares each frame,
runs the model and decodes the result. Save this example as `detect.py` beside
`inference.py`. OpenCV reads the image in BGR order, so the example converts it
to RGB before calling `infer()`. Neat resizes and normalizes the frame.

```python
import cv2

from inference import Yolo26n

image = cv2.imread("frame.jpg", cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
if image is None:
    raise SystemExit("could not read image: frame.jpg")
rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
height, width = rgb.shape[:2]

with Yolo26n(
    "yolo26n",
    max_frame_width=width,
    max_frame_height=height,
) as detector:
    boxes = detector.infer(rgb)

print(boxes)
```

Run `~/pyneat/bin/python detect.py` in the same folder. It prints a `float32`
NumPy array of shape `[N, 6]`, one row per detection. Each row holds
`x1, y1, x2, y2, score, class_id`, with the same class index as the command line.
The coordinates refer to pixels in the input image. You can keep the returned
boxes after the `with` block releases the model.

The constructor holds the settings that stay fixed while the model is open:

| Setting | Default | Meaning |
| --- | --- | --- |
| `max_frame_width`, `max_frame_height` | 1280 and 720 | The largest frame `infer()` accepts. Neat sizes its input buffers for it. |
| `top_k` | 300 | The most detections returned for a frame, from 1 to 65,536. |
| `score_threshold` | 0.001 | The lowest score kept, from 0 to 1. |

To keep at most ten detections with scores of 0.25 or higher, add
`top_k=10, score_threshold=0.25` to the constructor call above.
To keep the full result for scoring and show fewer boxes, filter the returned array:

```python
visible = boxes[boxes[:, 4] >= 0.25][:10]
```

### Run several frames

Open the model once and call `infer()` for each frame in a loop. Set the frame
limits to the largest frame you plan to send. A larger frame needs a new model
opened with larger limits. This example sends the photo and its mirror image.
Replace the `with` block and `print(boxes)` in `detect.py` with:

```python
frames = [rgb, cv2.flip(rgb, 1)]
with Yolo26n(
    "yolo26n",
    max_frame_width=max(frame.shape[1] for frame in frames),
    max_frame_height=max(frame.shape[0] for frame in frames),
) as detector:
    for frame in frames:
        boxes = detector.infer(frame)
        print(len(boxes), "detections")
```

`infer()` returns when the result for its frame is ready, so each frame finishes
before the next one starts. Each call returns its own array, which stays valid
after later calls.

### What the published FPS covers

The
[performance benchmark](benchmarking.md#what-one-sample-covers) loads the model
once and repeats one 720p RGB frame. It times the path from that frame to the result,
and the report's `workload` names each step.
For YOLO26n it leaves out these costs, which your application pays:

- Opening the model and the first `infer()` call, which prepares the model to run.
  Open the model once and reuse it, as the loop above does.
- Reading and decoding the image, converting BGR to RGB and fitting it into a 720p frame.
- Copying each frame into a Neat tensor. `infer()` copies the frame so that
  you can reuse your array right away.
- The Python steps after decoding: unpacking the detections, copying them to NumPy and checking them.

Check the workload for other models too. For example, YOLOv8n Seg measures
native mask decoding. Restoring those masks to the original image size in
Python happens after the timed graph.

For YOLO26n, the benchmark also keeps several frames in flight to measure throughput.
The loop above waits for each result, so its frame rate can be lower.
If you process many files, measure how long reading and decoding take.
When those steps leave the device waiting, prepare a few frames ahead on
a worker thread. Keep the queue small so memory use stays bounded.

## Try another model

For a single ONNX model, [download the matching
`inference.py`](#run-inference-on-one-image) with the model's own ID in the address, and
copy it to the DevKit. The script
imports its packages before it reads any argument, so install them before you run
it, even with `--help`. A script that imports `cv2` needs the OpenCV check from the
[one-image example](#run-inference-on-one-image). If the model's `scripts/` folder
also holds `requirements-performance.txt`, copy it beside the script and install it
as the YOLO-World S example below shows. That file pins the other packages, such
as Pillow, `tokenizers`, SciPy or ONNX Runtime. Then run
`~/pyneat/bin/python inference.py --help` from the script's folder to see which
inputs it expects. Pass the unzipped package folder to `--model-package-dir`.

For [image matching](#match-two-images), keep both scripts in their original
folders. Run `~/pyneat/bin/python -m models.lightglue_sima.scripts.inference --help`
from the directory above `models/`.

To process more inputs, use the model class in a loop as in
[Run several frames](#run-several-frames).

**RF-DETR Nano** (`rf_detr_nano`) needs two MPKs from the same build.
The script finds the backbone and decoder in the same folder. For a build you
compiled, [prepare that folder](local-development.md#prepare-a-local-build-for-inference).

```bash
~/pyneat/bin/python inference.py --model-package-dir rf_detr_nano --input frame.jpg
```

The script prints each detection with its COCO category ID and box in
original image pixels. The example and both benchmarks use the same defaults
of up to 300 detections per image and a minimum score of 0.001. In Python,
`RfDetrNano("rf_detr_nano", top_k=10, score_threshold=0.25)` returns fewer
detections. `top_k` runs from 1 to 300, and the decoder still receives 300 proposals.

**DETR ResNet-50** (`detr_resnet_50`) takes a single archive. It returns up to
100 boxes with COCO category IDs and a default score threshold of 0.0.
The native decoder already gives coordinates in the original image.

```bash
~/pyneat/bin/python inference.py --model-package-dir detr_resnet_50 --input frame.jpg
```

**YOLO-World S** (`yolo_world_s`) takes two archives and a list of object names.
Leave `prompt_assets/` beside the two archives. Copy the model's
`scripts/requirements-performance.txt` beside its script. Keep the OpenCV setup
from the [one-image example](#run-inference-on-one-image).

```bash
site=$(mktemp -d)
~/pyneat/bin/python -m pip install --no-deps --only-binary=:all: \
  --target "$site" -r requirements-performance.txt
export PYTHONPATH="$site${PYTHONPATH:+:$PYTHONPATH}"
~/pyneat/bin/python inference.py --model-package-dir yolo_world_s \
  --prompts '["person", "traffic light"]' --input frame.jpg
```

Pass 1 to 80 distinct names in one JSON list. The outer single quotes keep
the list together in the shell. In this example, class 0 means person and
class 1 means traffic light. Each name must fit the 77-token context,
including the start and end tokens.

In Python, encode the names once and reuse them for every image. Encode a new list
to change the names. `frames` is a list of RGB arrays of any size, as in
[Run several frames](#run-several-frames). The constructor also takes `top_k`,
`score_threshold` and `iou_threshold`. `iou_threshold` sets the overlap at which
the decoder removes a weaker box of the same class, and its default is 0.7.

```python
from inference import YoloWorldS

with YoloWorldS("yolo_world_s") as model:
    prompt_embeddings = model.encode_prompts(["person", "traffic light"])
    for frame in frames:
        boxes = model.infer(frame, prompt_embeddings)
        print(boxes)
```

**SegFormer B0** (`segformer_b0_ade_512`) saves a class map as a PNG in the output
folder, named after the input file, such as `masks/frame.jpg.png`. Each pixel stores
an ADE20K class index from 0 to 149. The map can look dark in an image viewer.
Read it as a single channel to preserve the indices.

```bash
~/pyneat/bin/python inference.py --model-package-dir segformer_b0_ade_512 --input frame.jpg --output masks/
```

The default map is 1280 pixels wide and 720 high. In Python, set `output_width`
and `output_height` on `SegformerB0Ade512` to change it. These settings control
the map size, independently of the input image size. `infer()` returns the map as
a two-dimensional `uint8` array.

**Nemotron 80 ms** (`nemotron_3_5_asr_streaming_0_6b_80ms`) needs its encoder MPK,
the package's `model/` folder and a mono 16 kHz, 16-bit PCM WAV file. `model/`
holds the tokenizer, the configuration files and the predictor and joiner
graphs that decode text on the CPU. Copy `scripts/requirements-performance.txt` beside `inference.py`.
Install the extra packages in a separate directory to keep PyNeat's environment
unchanged. Here the package was unzipped into `nemotron/`.

```bash
site=$(mktemp -d)
~/pyneat/bin/python -m pip install --no-deps --only-binary=:all: \
  --target "$site" -r requirements-performance.txt
PYTHONPATH="$site${PYTHONPATH:+:$PYTHONPATH}" ~/pyneat/bin/python inference.py --model-package-dir nemotron --audio recording.wav
```

The script prints the final transcript. It uses the same `en-US` prompt as both
benchmarks. Use `--language` to select another prompt from `processor_config.json`.
In Python, pass one complete recording as a mono 16 kHz `float32` array.
Divide signed 16-bit samples by 32768. Choose the language for each recording.

```python
from inference import Nemotron_3_5_AsrStreaming_0_6b_80ms

with Nemotron_3_5_AsrStreaming_0_6b_80ms("nemotron") as model:
    for text in model.transcribe(audio, language="en-US"):
        print(text)
```

Each update contains the text so far. For manual control, call
`state = model.new_state(language="auto")` and pass each window from
`model.audio_windows(audio)` to `model.infer(window, state)` in order.
Starting another recording invalidates the previous state. The windows
include context and padding, so cutting the waveform into 80 ms slices would
give the wrong input. The example reads a complete file and processes windows
in order. It has no live audio input.

### Compare a photo with text

For CLIP ViT-B/16 or SigLIP 2 ViT-B/16, keep the `text_encoder/` folder
beside both MPKs. Copy the model's `scripts/requirements-performance.txt`
alongside its `inference.py` and install the pinned packages on the DevKit.

```bash
site=$(mktemp -d)
~/pyneat/bin/python -m pip install --no-deps --only-binary=:all: \
  --target "$site" -r requirements-performance.txt
PYTHONPATH="$site${PYTHONPATH:+:$PYTHONPATH}" ~/pyneat/bin/python inference.py --model-package-dir clip_vit_b_16 \
  --input frame.jpg --prompts '["a photo of a cat", "a photo of a dog"]'
```

A higher score means a closer match. The scores are cosine similarities.
For several photos, call `prompts = model.encode_text(names)` once and reuse
`model.infer(image, prompts)` for each RGB image.

### Track an object in a video

With EdgeTAM, choose a point inside the object on the first frame. Replace
`350 250` with its horizontal and vertical coordinates in pixels.

```bash
~/pyneat/bin/python inference.py --model-package-dir edgetam \
  --input video.mp4 --click 350 250 --output masks
```

The script saves one mask per frame, starting with `masks/00000.png`.
For a box, replace `--click` and its coordinates with `--box X1 Y1 X2 Y2`
using the top-left and bottom-right corners. You can also pass the frame
files in order after `--input`.

In Python, `model.track(frames, box=box)` starts a fresh track and yields
mask logits for every frame, including the first. For manual control,
create `state = model.new_state()`, call `model.infer(first_frame, state, box=box)`
and then `model.infer(frame, state)` for each later frame. For the first
object, `logits[0] > 0` selects its pixels.

### Turn text into a WAV file

For Supertonic 3, keep `supertonic_runtime_data.npz` and `supertonic-3/`
beside both MPKs. Install the model's own `requirements-performance.txt`
as in [the CLIP example](#compare-a-photo-with-text).

```bash
PYTHONPATH="$site${PYTHONPATH:+:$PYTHONPATH}" ~/pyneat/bin/python inference.py --model-package-dir supertonic_3 \
  --text "Hello from SiMa." --voice F1 --output speech.wav
```

`F1` is the default voice preset. Choose `F1` through `F5` or `M1` through
`M5`. The script writes a 44.1 kHz mono WAV file. Copy it to your computer
to listen. In Python, load the voice once with `voice = model.load_voice("F1")`.
Use `model.infer(sentence, voice=voice)` for one short sentence or iterate
over `model.synthesize(text, voice=voice)` for longer text.

## Match two images

LightGlue SiMa finds points that both photos have in common. It needs
SuperPoint Open to find keypoints and describe the area around each one.
Choose two overlapping photos with plenty of detail.

Unzip each build into its own folder. Keep both scripts in their original
locations on the DevKit.

```text
models/superpoint_open/scripts/inference.py
models/lightglue_sima/scripts/inference.py
```

From the directory containing `models/`, run the matcher as a Python module.

```bash
~/pyneat/bin/python -m models.lightglue_sima.scripts.inference \
  --model-package-dir ./superpoint_open ./lightglue_sima \
  --input image_a.jpg image_b.jpg
```

Pass the extractor folder first and the matcher folder second. The command
prints `matches=<count>`. Zero matches is a valid result. If either photo has
fewer than 512 keypoints, try a more detailed photo.

In Python, pass the two feature sets directly to the matcher. The row
`[i, j]` in `matches.indices` pairs point `i` in the first photo with point
`j` in the second. Coordinates refer to the 640×480 images.

```python
import pyneat
from models.lightglue_sima.scripts.inference import LightglueSima
from models.superpoint_open.scripts.inference import SuperpointOpen

# image_a and image_b are RGB arrays, as in the one-image example.
with SuperpointOpen(
    "./superpoint_open",
    top_k=LightglueSima.KEYPOINTS,
    profile=pyneat.SuperPointProfile.MagicLeapDemoV1,
    score_threshold=LightglueSima.SCORE_THRESHOLD,
) as extractor:
    features_a = extractor.infer(image_a)
    features_b = extractor.infer(image_b)

with LightglueSima("./lightglue_sima") as matcher:
    matches = matcher.infer(features_a, features_b)
```

LightGlue SuperPoint and SuperGlue Outdoor use the original SuperPoint
instead. Those examples require locally built packages for the models
whose licenses restrict redistribution.

## How a model produces a result

Every model follows the same path. The diagram fills it in for YOLO26n.

```text
model.yaml + official checkpoint
  │ convert.py, which calls surgery.prepare_model to cut the graph at the raw heads
  ▼
ONNX model, checked against PyTorch, still floating point, with no precision marks
  ├── baseline_accuracy.py, run by hand on a host + COCO validation → FP32 score → reference_metrics in model.yaml
  │
  │ compile.py, for one build profile
  │   ← calibration.prepare_calibration_data    20 seeded images as arrays, for w8a8 only
  │   ← quantize.quantization_config            the build profile's precision
  │   → Model Compiler: load, quantize, compile, then audit the MPK
  ▼
Model package folder: the MPK of each component and any runtime files
  │ the model class in inference.py (Yolo26n) configures preprocessing and BoxDecode
  ├── main() or your code + one image       → infer()                       → detections
  ├── performance.py      + one COCO image  → infer() once, then timing     → performance report
  └── accuracy.py         + COCO validation → read ahead, queue predictions → COCO score
```

All three callers use the class with the same defaults, so the benchmarks
measure the predictions your application gets. The [baseline](local-accuracy-development.md#baseline)
scores the source model without an MPK. After a review, its score becomes the reference that
the compiled model's accuracy is compared with.

1. `model.yaml` names the official model and pins its files, so everyone starts from the
   same bytes.
2. `convert.py` downloads the official model and exports it to ONNX. When the compiler
   cannot read that graph as it is, `convert.py` rewrites it with the model's `surgery.py`.
   The [conversion checks](conversion-artifacts.md#what-a-conversion-check-proves) vary
   by model. For YOLO26n, the converter compares the ONNX outputs with PyTorch.
3. `compile.py` quantizes that ONNX as it is and compiles it into an MPK, the archive a
   DevKit runs. It takes the quantization settings of each precision from
   `quantize.py` and, for an 8-bit variant, the calibration images from
   `calibration.py`. A model whose build profile keeps some operations at a higher
   precision, such as SegFormer B0's `w8a8_mixed`, marks them on a copy of the ONNX
   with `quantize.py`'s `apply_mixed_precision`. YOLO26n has no such profile.
4. Choose the script for the result you need. `inference.py` returns detections
   for your application. To reproduce the numbers on the model page, run the
   same two benchmarks as CI. Use `performance.py` for speed and `accuracy.py`
   for the COCO score.

## Reproduce a model: the example

The walkthrough uses YOLO26n, the smallest YOLO26 object detector.
Its folder is `models/yolo26n`.

A model can be compiled in several variants, called build profiles. The commands build
`w8a8`, the 8-bit variant of YOLO26n. For another model, use step 2 to find
its build profiles, then follow the example in its `scripts/compile.py`.
The model may need several input files or a different calibration dataset.
[Concepts](concepts.md) defines the terms this page uses.

## Before you start

| You need | Check it |
| --- | --- |
| A clone of this repository. Run each command from its root. | `ls models/yolo26n/model.yaml` |
| Python 3.12 and internet access, for the conversion. | `python3.12 --version` |
| The Model Compiler, at the version [`deps/manifest.json`](../deps/manifest.json) pins under `model-compiler`. Activate its environment in the shell that runs step 5. In the Neat SDK, run `activate-model-compiler`. | `python -c 'import afe; print("Model Compiler Python APIs available")'` prints that sentence. |
| A Modalix DevKit that your machine reaches over SSH, with PyNeat, NumPy and OpenCV. Step 8 also needs internet access on the DevKit. [DevKit performance](benchmarking.md) describes the setup. | `~/pyneat/bin/python -c 'import pyneat, numpy, cv2; print(pyneat.__version__)'` prints the PyNeat version. |

Steps 4 to 6 run in one clone, because each step reads what the step before wrote to
`build/`.

## Steps

| Step | Runs on | Script in `models/yolo26n/scripts/` | Result |
| --- | --- | --- | --- |
| Convert | a machine with Python 3.12 | `convert.py` | `model.onnx` |
| Compile | the Model Compiler | `compile.py` | one MPK, the archive a DevKit runs |
| [Try an image](#run-inference-on-one-image) (optional) | the DevKit | `inference.py` | a class ID, score and box for each detection |
| Measure performance | the DevKit | `performance.py` | `model-report.json` |
| Measure accuracy | the DevKit | `accuracy.py` | `model-report.json` |

A model without one of these scripts has no such step. A model with `compile.sh` in place
of `compile.py` is a [language model](#language-models).

### 1. Read `model.yaml`

Open [`models/yolo26n/model.yaml`](../models/yolo26n/model.yaml). It declares everything
the scripts use:

| Field | What it tells you | In `yolo26n` |
| --- | --- | --- |
| `upstream` | the official model | the Hugging Face repository `Ultralytics/YOLO26`, at a pinned revision |
| `conversion.source` | the checkpoint `convert.py` downloads | `yolo26n.pt`, with its SHA-256 and size |
| `compilation.source` | where the ONNX to compile comes from | `conversion`, so step 4 produces it |
| `build_profiles` | the variants you can build | `w16a16`, `w8a8`, and `w8a16` |
| `calibrations` | the dataset that calibrates a build profile | `coco-2017-cal`, used by `w8a8` |
| `accuracy.datasets` | the datasets accuracy is measured on | `coco-2017-val` |
| `reference_metrics` | the [reference score](concepts.md#reference-score) of the source model. The entry with `origin: baseline` is measured on the converted ONNX. | a baseline `coco_map` of about 0.391, next to the 0.401 its authors published |

A dataset goes by its source ID, `<id>-<variant>`. The pin with `id: coco-2017` and
`variant: val` is `coco-2017-val`.

### 2. Choose a build profile

The entries under `build_profiles` in `model.yaml` are the variants you can build. Each
name gives the bit widths of the weights and of the activations. YOLO26n declares
`w16a16`, `w8a8`, and `w8a16`.

Check three things before you choose one:

- `compile.py` builds only a declared build profile. For any other name it stops with an error that names the build profile.
- A build profile that is commented out in `model.yaml` is not supported. Leave it commented out.
- A build profile with a `calibration_dataset` line needs that dataset in step 5. In YOLO26n only `w8a8` has one.

The published results differ between build profiles.
`models/yolo26n/tests/tests.yaml` lists the expected values of each one.

### 3. Get the datasets

The `w8a8` build needs two datasets. `coco-2017-cal` calibrates the compile, which means
the compiler runs sample images to choose the INT8 value ranges. `coco-2017-val` supplies
the images for the performance and accuracy measurements.

The Dataset Registry is the SiMa.ai store of the exact dataset archives that CI uses. It is
not public. Take the first route when SiMa.ai gave you access, and the
second when you do not have it.

**With access to the Dataset Registry.** Set up access as [Datasets](datasets.md)
describes, and install `model-registry` as [Qualify locally](local-development.md)
describes. Then resolve both archives in the Model Compiler environment. The commands
need `jq`:

```bash
calibration="$(model-registry fetch-calibration models/yolo26n \
  --build-profile w8a8 --component model --json | jq -r .path)"
validation="$(dataset-registry resolve coco-2017 --variant val | jq -r .path)"
```

Each command downloads one archive, verifies it, and stores its path. `--component model`
names the model's one component, whose ID is `model`.

For another model, use its folder, build profile and component ID in
`fetch-calibration`. If the profile declares `calibration_dataset`, use the first
entry under that profile's `components` in `model.yaml`. The registry stores the
dataset there even when a later component uses it. For YOLO-World S that first
component is `text_encoder`, and for RF-DETR Nano it is `backbone`.
This command fetches the ImageNet calibration archive for ResNet-18.

```bash
model-registry fetch-calibration models/resnet_18 --build-profile w8a8 --component model --json
```

Use the returned `path` as `--dataset`. For the validation archive, substitute the
dataset ID and variant under `accuracy.datasets` in that model's `model.yaml`.
If the profile needs a separate fidelity dataset, see
[local development](local-development.md) and its `compile.py` example.

**Without access.** Download the original dataset and arrange it the way the scripts read
it:

| Script and argument | What it reads |
| --- | --- |
| `compile.py --dataset` | A directory or a `.tar.gz` archive. It takes the `.jpg`, `.jpeg`, and `.webp` images in a folder named `cal2017` and picks 20 of them with a fixed seed. |
| `performance.py --dataset coco-2017-val=<directory>` | The `.jpg` images in `<directory>/val2017/`. It picks one image with a fixed seed, [runs it once](benchmarking.md#check-inference-before-timing) and times it. |
| `accuracy.py --dataset coco-2017-val=<directory>` | `<directory>/val2017/` and `<directory>/annotations/instances_val2017.json`. It scores every image the annotation file lists. |

The COCO 2017 validation download uses the `val2017` and `annotations` names. `cal2017`
is not part of the COCO download. Create it and copy at least 20 COCO images into it,
taken from outside `val2017`, so that calibration and evaluation use different images.
Point `calibration` at the directory that holds `cal2017`:

```bash
calibration=/data/coco-2017-cal
```

Your results match the published ones only when the scripts read the same samples. CI
calibrates `w8a8` from the registered `coco-2017-cal` archive, so other images in
`cal2017` give a different INT8 model. YOLO26n's `w16a16` and `w8a16` build profiles use
no calibration dataset.

Other models differ here:

- A model whose `calibrations` entry names another dataset reads another layout. Read `models/<model id>/scripts/calibration.py` for the files it takes. `calibration_samples` in its `model.yaml` gives the number of samples.
- A model whose `accuracy.datasets` pins another dataset reads another layout there too. Start from `models/<model id>/scripts/accuracy.py` to find the folders and files it reads.
- SuperPoint and SuperPoint Open calibrate `w8a8` from the HPatches sequences, which the rest of this step prepares.

**Without access, for SuperPoint and SuperPoint Open.** Both models pin the same
`hpatches-cal` dataset, and their `calibration.py` files are the same.
[`models/superpoint/scripts/calibration.py`](../models/superpoint/scripts/calibration.py)
reads a directory or a `.tar.gz` archive. It takes each `.ppm` file whose path ends in
`cal/<sequence>/<file>`. In the registered archive, each image sits at
`hpatches/cal/<sequence>/<n>.ppm`. It then picks 20 of the images with a fixed seed. 20 is
the `calibration_samples` value that each model's `model.yaml` sets for `w8a8`.

The images come from the public HPatches sequences release. Check that its terms fit your
use before you download it. The HPatches repository and the Hugging Face dataset that hosts
the release both name the MIT license. Neither says whether that license covers the
sequences HPatches took from earlier datasets. The repository's
[`references.txt`](https://github.com/hpatches/hpatches-dataset/blob/master/references.txt)
credits `i_kurhaus`, `i_lionday`, `i_whitebuilding`, and `i_zion` to the source it tags
`AMOS` and `v_graffiti` to the source it tags `OXF`, and the HPatches README asks you to
cite those sources.

The commands below need about 3.5 GB in `build/hpatches` of your clone, which Git ignores.
Download the release, a 1.3 GB file, from the repository root:

```bash
hpatches="$PWD/build/hpatches"
mkdir -p "$hpatches"
curl -fL -o "$hpatches/hpatches-sequences-release.zip" \
  https://huggingface.co/datasets/vbalnt/hpatches/resolve/594f211e80b75081ad84a396c93960c8653235f8/hpatches-sequences-release.zip
```

The URL names one revision of the Hugging Face dataset, so that a later upload cannot
change the file you get. Check the file's SHA-256:

```bash
echo "99cf7e1ca167896eb4ca2fe3d903beff6566243a3c0c8e07a13a2596648ad670  $hpatches/hpatches-sequences-release.zip" \
  | shasum -a 256 --check
```

The check prints the path of the file, followed by `OK`. The registered `hpatches-cal`
archive holds ten of the release's 116 sequences. Unpack the release. Copy those ten
sequences into the layout. Then archive the layout:

```bash
unzip -q "$hpatches/hpatches-sequences-release.zip" -d "$hpatches"
mkdir -p "$hpatches/hpatches/cal"
for sequence in i_kurhaus i_lionday i_table i_whitebuilding i_zion \
  v_apprentices v_calder v_dogman v_graffiti v_home; do
  cp -R "$hpatches/hpatches-sequences-release/$sequence" "$hpatches/hpatches/cal/"
done
tar -czf "$hpatches/hpatches-cal.tar.gz" -C "$hpatches" hpatches
```

Count the images the archive holds in that layout:

```bash
tar -tzf "$hpatches/hpatches-cal.tar.gz" | grep -c 'hpatches/cal/[^/]*/[1-6]\.ppm$'
```

The command prints `60`, the six images of each of the ten sequences. In the shell that
runs step 5, point `calibration` at the archive from the repository root:

```bash
calibration="$PWD/build/hpatches/hpatches-cal.tar.gz"
```

Then follow steps 4 and 5 with `superpoint` or `superpoint_open` in place of `yolo26n`.
Step 5 passes the archive as `compile.py --dataset`. For these models, steps 7 and 8 read
the `hpatches-val` dataset, which this step does not prepare.

The registered `hpatches-cal` archive holds the same 60 images under the same names, so
`calibration.py` picks the same 20 images from your archive as CI does from the registered
one. `calibration.py` reads no other file, so the other files of an archive change nothing.
Another set of at least 20 `.ppm` files under `hpatches/cal/<sequence>/` also calibrates
the model, but the compiler chooses the INT8 ranges from those images, so that model
differs from the published one.

### 4. Convert the checkpoint to ONNX

Run this on the machine with your clone:

```bash
scripts/run_model_conversion.sh models/yolo26n default build/yolo26n/onnx
```

The runner creates a fresh Python environment in `build/yolo26n/onnx-venv`. It installs
this repository and `models/yolo26n/scripts/requirements-convert.txt` there, then runs
`convert.py`. `convert.py` downloads `yolo26n.pt`, checks it against the SHA-256 in
`model.yaml`, and exports it to ONNX. It then cuts the graph with `surgery.py` at the raw
detection heads, before the box decode, and compares the cut graph with PyTorch on ten seeded
random images. `default` names the model's one conversion.

The last line reads `Synthetic-input PyTorch/ONNX head check passed with seeds 123-132`,
followed by the full path of `build/yolo26n/onnx/model.onnx`. `build/` is in
`.gitignore`, so the outputs stay out of Git.

Other models differ here:

- A model that lists `conversion.outputs` in `model.yaml` writes those files instead of `model.onnx`. `rf_detr_nano`, for example, splits its export with `surgery.py` into `backbone.onnx` and `decoder.onnx`, one graph per model component.
- A model without `surgery.py` writes the export as it is.
- [ResNet-50](../models/resnet_50/model.yaml) pins a compiler-ready ONNX file in
  `compilation.source`. Skip conversion. After the install at the start of step 5, fetch the
  verified file and save its path for the ResNet-50 compile example.

  ```bash
  source="$(model-registry fetch models/resnet_50 --json | jq -r .path)"
  ```

### 5. Compile the model

Use the same clone and a Python environment that can import the Model Compiler (`afe`).
Activate that environment. The first time you use this clone, run these commands from
the repository root to install its tools and check where Python finds them.

```bash
python -m pip install --no-deps -e .
python -c "import model_utils; print(model_utils.__file__)"
```

The check prints a path under this clone's `tools/model_utils/`. The editable install reads
changes directly from the clone, so the commands below need no `PYTHONPATH`. `--no-deps`
leaves the Model Compiler's own packages as they are. It also skips `boto3`, which only
registry publication uses, so compiling does not need it.

The install has the same package name, `sima-neat-model-registry`, as the author package
that `sima-cli neat install` puts in this environment. Installing this clone replaces that
package, and a later `sima-cli` reinstall replaces this clone's install. Run the check again
after either one.

```bash
python models/yolo26n/scripts/compile.py \
  --model build/yolo26n/onnx/model.onnx \
  --output-dir build/yolo26n/w8a8 \
  --build-profile w8a8 \
  --dataset "$calibration"
```

`compile_model` in `compile.py` runs these steps in order:

1. It reads the `w8a8` parameters of the component `model` from `model.yaml`.
2. Because those parameters name `calibration_samples: 20`, it asks `calibration.py` for 20 images, picked with a fixed seed from `cal2017` and letterboxed to 640 × 640.
3. The Model Compiler loads the ONNX that `convert.py` wrote and quantizes it with the settings `quantize.py` gives for `w8a8`: INT8 weights and activations, with ranges chosen from the calibration images.
4. The Model Compiler compiles the quantized model. `compile.py` checks that the whole network runs on the MLA with the declared input and outputs, and copies the MPK out of its temporary directory.

To build `w16a16` instead, pass `--build-profile w16a16`, a new `--output-dir` such as
`build/yolo26n/w16a16`, and no `--dataset`, because YOLO26n's `w16a16` reads no calibration
images.

`compile.py` imports `model_utils`, `model_registry` and `model_inputs` from the
install above. Its last line reads `Compiled MPK:`, followed by the full path of
`build/yolo26n/w8a8/model/yolo26n_w8a8_mpk.tar.gz`. Check that file:

```bash
python -m model_registry verify-mpk build/yolo26n/w8a8/model
```

The command prints `Valid artifact: yolo26n_w8a8_mpk.tar.gz`. Continue with
[step 6](#6-copy-the-build-and-the-dataset-to-the-devkit).

Other models differ here:

- Check the profile’s `calibration_dataset` in `model.yaml`. Pass it with `--dataset` if any component declares `calibration_samples`. [NetVLAD](../models/netvlad/model.yaml)'s `w16a16`, for example, calibrates on 20 `pitts30k-cal` images. The dataset must have the form that model's `calibration.py` reads. [LightStereo-M](../models/lightstereo_m/scripts/calibration.py) requires the `scene-flow-cal` archive as a `.tar.gz` file.
- A model that declares `numerical_fidelity` in `model.yaml` also takes `--fidelity-dataset`, whatever the build's precision and whether or not it calibrates. Pass the archive or directory of the dataset that `numerical_fidelity.dataset` names; without it, `compile.py` stops before it compiles. [ResNet-50](../models/resnet_50/model.yaml), for example, takes the ImageNet 2012 calibration set (`imagenet-2012`, variant `cal`, images under `cal2012/`) as `--fidelity-dataset` in every profile and as `--dataset` in `w8a8`, not a COCO set.
- `scripts/run_model_compilation.sh` is the runner CI uses. For a model whose `compilation.source` is `conversion`, it fetches the conversion outputs that CI published and passes each as a `--model`. That fetch needs CI's registry credentials. Call `compile.py` with your own conversion outputs instead.

#### Optional: a model with two components

RF-DETR Nano's conversion writes one graph per component. Convert it:

```bash
scripts/run_model_conversion.sh models/rf_detr_nano default build/rf_detr_nano/onnx
```

It writes `backbone.onnx` and `decoder.onnx`. Its `w8a16_w16a16` profile
calibrates the decoder on the backbone's results for 20 images and measures
fidelity on 5 others, all from one COCO 2017 calibration set. Pass the same path as `--dataset` and
`--fidelity-dataset`. The script stops if they differ. When it finds images under
`cal2017/`, it uses only those images, including subfolders. Otherwise it uses
all images. The selected set needs at least 55 `.jpg`, `.jpeg` or `.webp` images.
The script shuffles their names with
seed 42, calibrates on positions 0–19 and compares on positions 50–54, so no
image is used for both.

```bash
python models/rf_detr_nano/scripts/compile.py \
  --model build/rf_detr_nano/onnx/backbone.onnx \
  --model build/rf_detr_nano/onnx/decoder.onnx \
  --output-dir build/rf_detr_nano/w8a16_w16a16 \
  --build-profile w8a16_w16a16 \
  --dataset "$calibration" \
  --fidelity-dataset "$calibration"
```

Pass one `--model` per conversion output, in any order. The build holds one
folder and one MPK per component, plus `compile-outputs.json` and
`fidelity.json`. Before you run `inference.py`, put both MPKs in one folder, as
[prepare a local build for inference](local-development.md#prepare-a-local-build-for-inference)
describes.

### 6. Copy the build and the dataset to the DevKit

Set `devkit` to your DevKit's user and address, then copy the model folder, the two
shared modules its scripts import, and the MPK:

```bash
devkit=sima@YOUR_DEVKIT_IP
COPYFILE_DISABLE=1 tar -czf - models/yolo26n tools/model_report tools/model_inputs build/yolo26n/w8a8/model \
  | ssh "$devkit" 'mkdir -p /media/nvme/neat-tests/yolo26n && tar -xzf - -C /media/nvme/neat-tests/yolo26n'
```

On macOS, `COPYFILE_DISABLE=1` keeps metadata files such as `._model.mpk` out of the archive.
Copy the whole model folder because `performance.py` and `accuracy.py` both
import `Yolo26n` from `inference.py`. Use `/media/nvme`
because the NVMe drive keeps large files off the root filesystem.

The validation dataset belongs in `/media/nvme/datasets/coco-2017-val` on the DevKit.
Copy your own directory there, or extract the Dataset Registry archive from step 3
straight onto the DevKit:

```bash
ssh "$devkit" 'mkdir -p /media/nvme/datasets/coco-2017-val && tar -xzf - -C /media/nvme/datasets/coco-2017-val' < "$validation"
```

The command stores no archive on the DevKit, so a connection that drops leaves no
half-copied file. Run it again in that case. Then check the result:

```bash
ssh "$devkit" 'ls /media/nvme/datasets/coco-2017-val'
```

`ls` prints `annotations` and `val2017`. If it prints one folder instead, that folder is
the dataset directory to pass in steps 7 and 8.

To try the build before benchmarking, run this on the DevKit with one of the
validation images.

```bash
cd /media/nvme/neat-tests/yolo26n
images=(/media/nvme/datasets/coco-2017-val/val2017/*.jpg)
~/pyneat/bin/python models/yolo26n/scripts/inference.py \
  --model-package-dir build/yolo26n/w8a8/model \
  --input "${images[0]}"
```

The script prints [detections](#run-inference-on-one-image) for that image.
It writes no benchmark report.

### 7. Measure performance

On the DevKit, read the board variant and the two clocks that throughput depends on:

```bash
cat /proc/device-tree/model
echo
cat /sys/class/devfreq/5000000.mla/cur_freq
cat /sys/devices/system/cpu/cpufreq/policy0/scaling_cur_freq
```

The first line names the board. Compare it with the DevKit on the model page, because
an 8 GB and a 16 GB board can give different throughput at the same clocks.
The clocks print `1000000000` and `1400000`. The first is the clock of the MLA, the
DevKit's machine learning accelerator, at 1 GHz. The second is the CPU clock at 1.4 GHz.
CI measures at these clocks, so a lower clock gives a lower throughput than the model
page shows. [If something fails](#if-something-fails) shows how to raise a lower clock.

From the model folder on the DevKit, tell Python where to find the two folders
you copied in step 6. Repeat the export when you open a new shell or switch models.

```bash
cd /media/nvme/neat-tests/yolo26n
export PYTHONPATH="$PWD/tools${PYTHONPATH:+:$PYTHONPATH}"
~/pyneat/bin/python models/yolo26n/scripts/performance.py \
  --mpk build/yolo26n/w8a8/model/yolo26n_w8a8_mpk.tar.gz \
  --dataset coco-2017-val=/media/nvme/datasets/coco-2017-val \
  --output results/performance
```

The DevKit needs only `model_report` and `model_inputs` from the repository's tools.
The first writes the report. The second fits one `val2017` image into a 1280×720 frame.
The script first [runs that frame through the model once](benchmarking.md#check-inference-before-timing).
Then `Model.benchmark()` times the same frame. Read `workload` in the report to see
[what was timed](benchmarking.md#what-one-sample-covers). The latency pass and the
throughput pass each start with a warm-up, then time at least 1,000 inferences
over at least 60 seconds.
The script writes `results/performance/model-report.json`.

Other models differ here:

- Run the model's `performance.py --help` after the export for the arguments that model takes.
- A speech recognition model times whole recordings instead of one frame: two untimed
  passes, then at least 10 passes over at least 60 seconds
  ([speech recognition](benchmarking.md#benchmark-input)).
- A model with several components takes one `--mpk <component>=<archive>` per component.
- A model without an accuracy dataset takes no `--dataset`.
- For a model with `scripts/requirements-performance.txt`, follow step 8 with that file
  before running the benchmark. Keep `site-packages` on the Python path for that run.
- [DevKit performance](benchmarking.md) covers these cases and the `--resources` argument.

### 8. Measure accuracy

Install the model's accuracy packages on the DevKit if you haven't already.
For another model, use its folder and skip the install if it has no
`requirements-accuracy.txt`. Set the search path in the shell that runs the script.

```bash
cd /media/nvme/neat-tests/yolo26n
~/pyneat/bin/python -m pip install --no-deps --only-binary=:all: \
  --target site-packages -r models/yolo26n/scripts/requirements-accuracy.txt
export PYTHONPATH="$PWD/tools:$PWD/site-packages${PYTHONPATH:+:$PYTHONPATH}"
~/pyneat/bin/python models/yolo26n/scripts/accuracy.py \
  --mpk model=build/yolo26n/w8a8/model/yolo26n_w8a8_mpk.tar.gz \
  --dataset coco-2017-val=/media/nvme/datasets/coco-2017-val \
  --output results/accuracy
```

The `pip` command needs internet access on the DevKit. It installs the packages
`accuracy.py` imports into the separate folder `site-packages`, so that PyNeat's own
packages stay unchanged. In `--mpk model=...`, `model` is the ID of the model's one
component.

`accuracy.py` runs each original RGB image through the `Yolo26n` class with its
defaults, so it scores what `Yolo26n.infer()` returns. The detector returns box
corners in image pixels. The script converts each box to its top-left
corner, width and height and maps each class index to its COCO category ID.
It passes every detection to the COCO evaluator without a display filter.

The script prints its progress every 250 images. It ends with one JSON
line that holds each score, and writes `results/accuracy/model-report.json`.

Add `--limit 100` for a first trial on 100 images. A trial does not compare with the
model page.

Other models differ here:

- Run the model's `accuracy.py --help` after the export for the arguments that model takes.
- A model without `scripts/accuracy.py` has no accuracy stage. Skip this step.
- A model without `scripts/requirements-accuracy.txt` needs no `pip` command.
- A model with several components takes one `--mpk <component>=<archive>` per component.
- When a dataset in a model's `model.yaml` sets `samples`, CI scores that many samples of it. Pass the same number as `--limit` to compare with the model page. Check the reference conditions in `model.yaml` before comparing scores. The reference may use a different sample.
- [Accuracy and fidelity](local-accuracy-development.md) describes the arguments of `accuracy.py`.

### 9. Compare with the model page

Open the model's page in the Model Browser and select the **W8A8** tab.
Use the scripts from the same revision as the report, because a change to the decoding
can move the score even with the same MPK.
Compare these fields of the two reports with the page:

| Report | Field in `model-report.json` | Label on the model page |
| --- | --- | --- |
| `results/performance` | `metrics.throughput_fps` | Pipeline throughput |
| `results/performance` | `metrics.latency_avg_ms` | Pipeline latency |
| `results/accuracy` | `datasets["coco-2017-val"].metrics.coco_map` | mAP 50–95, shown as a percentage |

The page's SoC power tile adds up separate power readings and a fixed 0.5 W estimate, and
matches no single field of the report, so compare throughput, latency, and accuracy.

The page also compares the accuracy with the source model's FP32 score. To measure that
score yourself, run the model's [baseline](local-accuracy-development.md#baseline) on a host.

`models/yolo26n/tests/tests.yaml` lists expected values for regression tests.
Check `run_tests` for each stage to see which checks apply. The expected values
can come from a different revision than the report you are comparing.

## Language models

A model whose `model.yaml` sets `compilation.format: huggingface` is a language,
vision-language, or speech model. It has no `convert.py`. Its `scripts/compile.sh`
compiles the pinned Hugging Face checkpoint, and `scripts/run_llima_compilation.sh` runs
that script:

```bash
scripts/run_llima_compilation.sh models/gemma_4_e2b_it w4a16 w4a16 build
```

The arguments are the model folder, the build profile, the compile invocation, which
repeats the build profile, and the output folder. Run it in a Model Compiler environment
that has `llima-compile` and `llima-deploy`, with your clone installed as in [step
5](#5-compile-the-model) so that the runner can call `model_registry`. The runner
downloads the checkpoint, compiles it, and writes a `deployment/` folder under
`build/gemma_4_e2b_it/w4a16/model/`. [LLiMa language and vision-language
models](adding-a-model.md#llima-language-and-vision-language-models) has the details.

The DevKit commands in steps 7 and 8 expect MPKs. For a deployment folder, pass
`--deployment` instead of `--mpk` to `performance.py` and `accuracy.py`:

- A language or vision-language model takes no dataset for
  [performance](benchmarking.md#llima-text-and-image-performance). Its
  [accuracy](local-accuracy-development.md#llms-and-vlms) takes one `--dataset` per dataset
  in `model.yaml`. A model without `accuracy.py` has no accuracy stage.
- Whisper takes `--dataset` for both. Performance uses the first FLEURS dataset in
  `model.yaml`, and accuracy scores every dataset `model.yaml` declares.

## If something fails

| What you see | Cause | Fix |
| --- | --- | --- |
| `No module named 'cv2'` | PyNeat's Python cannot find OpenCV. | With NumPy already available, run `~/pyneat/bin/python -m pip install --only-binary=:all: --no-deps --target ./vision opencv-python-headless`. Add `$PWD/vision` to `PYTHONPATH` for the import check and each run. Keep any existing entries such as `tools`. |
| `No module named 'PIL'` (or another package `inference.py` imports) | The model's extra runtime packages from `scripts/requirements-performance.txt` are not installed. | Copy the model's `scripts/requirements-performance.txt` beside `inference.py` and install it into a separate folder on `PYTHONPATH`, as [Try another model](#try-another-model) shows. |
| `could not read image: <path>` | OpenCV could not open or decode the image. | Check the path on the DevKit and choose a readable image. |
| `No module named 'inference'` | A benchmark script cannot find its model class. | Copy `inference.py` from the same revision into the folder with both benchmark scripts. |
| `yolo26n: resolve conversion with plan-stages before compilation` | `model-registry fetch` or `scripts/run_model_compilation.sh` looked for the ONNX that CI published. | Pass your own ONNX to `compile.py` with `--model`, as in step 5. |
| `python3.12: command not found` | `scripts/run_model_conversion.sh` starts the conversion with `python3.12`. | Install Python 3.12, or set `CONVERSION_PYTHON` to its path. |
| `FileExistsError` from `convert.py` or `compile.py` | The output directory exists. Both scripts create it themselves. | Delete the directory, or name a new one. |
| `No module named 'afe'` | The command does not run in the Model Compiler environment. | Activate the Model Compiler environment, then run the command again. In the Neat SDK, run `activate-model-compiler`. |
| `argument --build-profile: invalid choice` | That profile is unavailable for this model. | Use a name from the list in the error message. |
| `model.yaml declares numerical_fidelity; pass --fidelity-dataset` | The model measures numerical fidelity during the compile. | Pass `--fidelity-dataset` with the dataset that `numerical_fidelity.dataset` names. |
| `No module named 'model_utils'`, `'model_registry'` or `'model_inputs'` | This clone is not installed in the active Model Compiler environment, or a `sima-cli` reinstall replaced it. | Activate that environment and repeat both commands at the start of step 5. |
| `w8a8 requires --dataset` | `compile.py` ran without `--dataset` for a build whose component declares `calibration_samples`. | Pass the calibration archive or directory from step 3. |
| `cannot select 20 calibration images from 0 cal2017 images` | The calibration input has no folder named `cal2017`, or the folder holds fewer than 20 images. | Put at least 20 images in a folder named `cal2017`. |
| `cannot select 20 calibration images from 0 cal images` | The HPatches calibration input has no `.ppm` files at `hpatches/cal/<sequence>/`, or it holds fewer than 20 of them. | Rebuild the archive as [step 3](#3-get-the-datasets) describes, then count its images again. |
| `pass one --model per conversion output: model.onnx` | The `--model` files do not match the names in `conversion.outputs`. | Pass `build/yolo26n/onnx/model.onnx`. For a model with several conversion outputs, pass one `--model` for each name the message lists. |
| `has no images under val2017/` | The dataset directory does not hold `val2017/` directly. | Pass the folder that contains `val2017/` and `annotations/`. |
| `No module named 'model_report'` | `PYTHONPATH` lacks `tools`, or the command runs outside the folder that holds `tools/`. | Run the export in step 7 or 8 from the model's folder on the DevKit. |
| `No module named 'model_inputs'` | The DevKit folder lacks `tools/model_inputs`, which the model's scripts import. | Copy it as [step 6](#6-copy-the-build-and-the-dataset-to-the-devkit) does. |
| `No module named 'faster_coco_eval'` | The accuracy packages are missing, or `PYTHONPATH` lacks `site-packages`. | Run the commands in step 8 from the same folder. |
| A clock in step 7 prints a lower value | The DevKit runs the MLA or the CPU below the clock CI measures at. | Set both clocks with the commands below, then read them again. |
| The MLA clock stays below `1000000000` after you set it | The DevKit started with a lower limit for the MLA clock. `cat /sys/class/devfreq/5000000.mla/max_freq` prints that limit. | Restart the DevKit with `sudo reboot` and read the clock again. Repeat until it prints `1000000000`. |
| The performance report has no `avg_power_watts` | Sentinel, the DevKit's telemetry service, gave no power readings. | Set up the DevKit as [DevKit performance](benchmarking.md) describes. |
| `dataset-registry` cannot download an archive | The machine has no access to the dataset storage. | Follow the access steps in [Datasets](datasets.md). |

Set the MLA clock to 1 GHz and the CPU clock to 1.4 GHz:

```bash
echo 1000000000 | sudo tee /sys/class/devfreq/5000000.mla/userspace/set_freq
echo 1400000 | sudo tee /sys/devices/system/cpu/cpufreq/policy0/scaling_setspeed
```

The first command prints `1000000000` even when the DevKit keeps the lower clock, so read
both clocks again afterwards.

## Next

To add a model or change one, continue with [Define the model
contract](adding-a-model.md).
