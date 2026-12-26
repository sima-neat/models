# `inference.py`

## Contents

- [Purpose](#purpose)
- [Check the graph](#check-the-graph)
- [Interfaces](#interfaces)
- [Shape of the file](#shape-of-the-file)
- [The model class](#the-model-class)
- [Model operations](#model-operations)
- [CLI](#cli)
- [Composing models](#composing-models)
- [Exceptions](#exceptions)
- [Failure](#failure)
- [Checks](#checks)

## Purpose

`inference.py` is the one prediction path. Its class owns the configured Neat graph: the
`pyneat.Model` objects, their `ModelOptions`, preprocessing and decoding. A customer copies it with the extracted model package to
a DevKit and runs it without repository tooling. `accuracy.py` and `performance.py` import the
same class and never configure a second graph ([`rules.md` "Benchmark"](../../../rules.md#benchmark)).

```text
extracted model_package_dir → standalone model → infer(one logical input) → owned result
main()         → read one input → infer → print or save
accuracy.py    → prefetch samples → queue them on the class's configured models → score
performance.py → infer once on one real input → close → Core benchmarks the class's configured models
               → speech: warm up on recordings → measure transcription
```

## Check the graph

Start with the model's evaluation recipe and a real input. Check color order, value range,
resize, crop, padding, normalization and how the output heads encode predictions.

1. Find the Core version in [the manifest](../../../../deps/manifest.json). Use the Application
   Builder and Optimizer guides when available to identify candidate APIs. Verify the Python
   binding, defaults and supported input layout in the pinned release or its installed package.
   A newer example alone cannot establish support.
2. Prefer native Neat kernels wherever supported. For a detector, check that the decoder
   matches the head order, score activation, ranking, suppression and coordinates. For a
   segmenter, check whether it also returns the mask or query indices you need.
3. Inspect the execution plan and a real prediction. Keep unsupported steps, such as restoring
   masks to image size, in the class. Name work outside Core's timer in `performance.py`.
4. If a native step looks slow, check the board clocks first. On the same board, package and
   inputs, vary one operation at a time. Compare completed predictions, including CPU work
   and transfers. A faster graph on a prepared tensor alone proves nothing about that cost.
   For full-frame single-pass workloads (such as BF16 OBB and YOLO26 Pose letterboxing), move a
   preprocessing step to the CPU in this class only if real end-to-end inclusive throughput
   improves and accuracy holds. For fast cropped classifiers (`resnet_18`, `resnet_50`,
   `densenet_*`, `inception_v3`), where native `ResizeMode.Crop` bottlenecks far below model
   speed or lacks bicubic interpolation, `prepare_image()` / `image_inputs()` prepares the
   `CROP x CROP` crop on the CPU and `performance.py` discloses that CPU work under `Not timed:`.
   Run the CLI, queued accuracy and performance again. Report graph and full-path timings separately.

Verified Core 0.6.2 graph patterns:

- **Antialiased bilinear horizontal downscale limit (`width > 4 * model_width`).**
  `ResizeInterpolation.BilinearAntialiased` drops sharply in throughput when horizontal
  downscaling exceeds `4x` (such as `1280 -> 224` or `1280 -> 312`). Use
  `ResizeInterpolation.Bilinear` where accuracy holds (`vit_b_16`, DINO and DINOv3), or clamp
  input width below `4 * IMAGE_SIZE` with `cv2.INTER_AREA` before native `BilinearAntialiased`
  where antialiasing preserves accuracy (`rf_detr_seg_{nano,small,medium}`).
- **Shorter-side resize and center crop on fast classifiers.** Where native `ResizeMode.Crop`
  bottlenecks fast classifiers below model speed or lacks bicubic interpolation (`resnet_18`,
  `resnet_50`, `densenet_*`, `inception_v3` and the other cropped ImageNet classifiers), run the
  shorter-side resize and center crop on the CPU in `prepare_image()` / `image_inputs()`, feed
  the exact `CROP x CROP` uint8 RGB crop to Neat (`input_max_width = CROP`,
  `input_max_height = CROP`, `preset = NormalizePreset.ImageNet`), pin `pillow` in
  `requirements-performance.txt`, and list the CPU resize and crop under `Not timed:` in
  `performance.py`.
- **BF16 vs INT8 letterbox selection.** Never parse build-profile names from MPK filenames.
  Probe `probe = pyneat.Model(str(mpk))` and check
  `probe.preprocess_requirements().output_dtype == "EVXX_BFLOAT16"`, then `del probe`. Where BF16
  native letterboxing bottlenecks high-resolution models and CPU uint8 letterboxing improves
  real end-to-end inclusive throughput and accuracy (OBB `1024x1024` and YOLO26 Pose `640x640`),
  letterbox non-target frames on the CPU in `frame_tensor()`, un-letterbox decoded coordinates in
  `detections()` or `people()`, and list CPU letterboxing under `Not timed:` in `performance.py`
  when active. Keep native letterboxing on INT8 (`w8a8`) builds and on YOLO-Seg models, where
  CPU letterboxing lowers inclusive throughput.
- **Native `BoxDecodeType.DetrFocal`, `BoxDecodeType.Detr` and mask deduplication.** Two-output
  RF-DETR and D-FINE decoders use `BoxDecodeType.DetrFocal` on a `65536x65536` virtual canvas
  (`boxdecode_original_width = 65536`, `boxdecode_original_height = 65536`, `ResizeMode.Stretch`)
  and rescale decoded boxes to `(width, height)`. DETR (`detr_resnet_50`, `detr_resnet_101`) uses
  `BoxDecodeType.Detr` with no virtual canvas. In `rf_detr_seg_*` `decode()`, deduplicate
  repeated query indices with `np.unique` before resizing float32 mask logits.

```python
# Bad: the customer gets raw heads and must write the decoder.
return [output.to_numpy(copy=True) for output in outputs]

# Good: Neat decodes these heads, so the constructor selects its decoder and infer() returns boxes.
options.decode_type = pyneat.BoxDecodeType.YoloV26
```

`infer()` runs one frame through the graph once. YOLO26n-obb takes one RGB frame, such as 1280x720.
Neat letterboxes it to 1024x1024, runs the MPK and decodes the rotated boxes:

```python
# Bad: infer() cuts the frame, runs the graph once per window and merges on the CPU.
detections = merge([run(window) for window in tile_windows(width, height)])
```

```python
# Good: preprocessing and the oriented decoder are part of the graph.
options.preprocess.resize.mode = pyneat.ResizeMode.Letterbox
options.preprocess.resize.enable = pyneat.AutoFlag.On
options.decode_type = pyneat.BoxDecodeType.YoloV26Obb
```

A dataset protocol that tiles its images, such as DOTA's, does so in
[`accuracy.py`](accuracy.md#exceptions).

[One inference pipeline](../../../references/architecture.md#one-inference-pipeline) shows how the
class and both benchmarks connect.

## Interfaces

| In | Out |
|---|---|
| `model_package_dir`: the directory created by unzipping the downloaded package | a configured class whose PyNeat models are exposed by component ID, such as `model`, or `backbone` and `decoder` |
| keyword settings with defaults, such as input limits and decoder thresholds | defaults shared by the CLI and benchmarks |
| one logical input per synchronous call: an image, an audio window with its state, a prepared prompt set with an image | owned NumPy or Python values that survive the next call and `close()` |

The customer-facing usage lives in the shipped
[inference reference](../../../../skills/sima-benchmark-model/references/inference-script.md).
Change it with any public input or output.

## Shape of the file

If you start from a related model, leave a source comment near the top, for example
`# Copied from models/yolo26n/scripts/inference.py`. The comment is informational.
Edit each script independently and check its package names, defaults and output format.
When fixing a copied script, check the source and every affected variant. Keep a
regression test where it catches a distinct model failure.

1. Follow [`coding-style.md`](../../../coding-style.md#every-script) for docstrings and comments:
   keep the module docstring to 1–2 lines pointing to `docs/getting-started.md`, and give `infer()`
   and public task methods a concise 1–2 line docstring only when signature alone hides shape, dtype,
   coordinate system, or units. Use `import pyneat` without an alias, keep the module usable without
   PyNeat when a baseline imports it, and never store a module on an instance.
2. One public model class named by `class_name_for(model_id)` in
   `tests/test_inference_scripts.py`.
3. Supporting records and private types, with postponed annotations.
4. Short `main(argv=None) -> int` last, and the entry guard. Inline trivial one-use CLI
   helpers (`_read_rgb`, `_parse_args`, `_print_*`, `logits()`).

Keep execution on the model class. Avoid common bases. Never import `tools/` or
sibling scripts. Only [composed examples](#composing-models) may import a second model.

## The model class

Give the class a concise one-line docstring only if helpful. Then, in reading order: shared
architecture constants, lifecycle methods, `infer()`, other public operations, private helpers.

When a class offers several ways to run it, explain when to use each in 1–2 lines on the class
docstring (for example, `transcribe()` for a recording vs `new_state()` and `infer()` for
individual windows).

**Constructor.** `model_package_dir` comes first. Use a 4–8 line `_find_mpk` (glob
`*_mpk.tar.gz`, require `len == 1`) for single-component packages, or `_find_mpks` matching
each component suffix (`*_<component>_mpk.tar.gz`, `len == 1` per component) for
multi-component packages. Leave MPKs compressed. Skip build-prefix matching, mixed-build
heuristics, and `.zip` hints.

Initialize instance attributes in `__init__`. Keep temporary values local and unpack them directly.
The constructor owns the model's settings, such as input limits and native thresholds. It
runs no prediction and leaves runners unbuilt until the first call. These
defaults apply to the model being demonstrated and benchmarked. If the host baseline needs the
same decoder settings, define them once on the class (for example `Yolo26n.TOP_K` and
`Yolo26n.SCORE_THRESHOLD`). Keep validation focused on real runtime footguns: HWC `uint8`
image check, `max_frame_width`/`max_frame_height` capacity, writable positive-stride arrays,
`MAX_SOURCE_SIDE = 4096`, and `np.isfinite` outputs. Skip defensive library trivia (`bool`
checks, `labels != floor`, `UNIT_LENGTH_TOLERANCE`, `setflags(write=False)`).

Configure PyNeat directly in the constructor: set the fields of `pyneat.ModelOptions` the model
needs and pass them to `pyneat.Model`, with no wrapper or settings record in between. Group the
settings so a reader finds preprocessing and decoding at a glance, as the detector constructor in
[`coding-style.md`](../../../coding-style.md#group-related-operations) shows. Ask for each
preprocessing step as [`performance.md`](performance.md#preprocessing-options) describes.

**Dimensions and constants.** Keep fixed dimensions several operations need on the class. Derive
dimensions from validated metadata only when it is available before use. YOLO-World keeps its image
size fixed because detector setup needs it before the query. Put filenames, padding and limits used
once beside their use. Share a timeout only where several calls need the same limit. No settings
record for constants.

**Lifecycle.** Own explicit runners or a Graph run. Implement `__enter__` and `__exit__` with an
idempotent `close()` that releases runners on success, error and early exit. A closed model stays
configured, so a benchmark can measure its components afterwards. Wrap runner execution in a `try`
block whose `except BaseException:` calls `self.close()` and re-raises, so any failure or interrupt
releases cached runners before propagating.

## Model operations

`infer()` runs one logical prediction or sequence step synchronously: preprocessing in Python or
natively, every component transfer, and postprocessing. It returns when the result is ready.
Keep baseline-only decoding (such as raw FP32 `decode_boxes()` never called on a DevKit) in
`baseline_accuracy.py`, not on the inference class. Expose only the thin hooks `performance.py`
and `accuracy.py` actually import. Keep single-use steps inline when that makes `infer()`
easier to follow. A test alone is no reason to expose a method, add an argument or branch on
the environment. Exercise the
[customer command](../../models-write-tests/references/model-tests.md#standalone-inference)
and replace unavailable hardware in the test.

Keep semantic inputs in the signature and derive masks, features and other mechanical tensors
inside. Omit a second entry point for the same step (`forward`, `infer_stream`), batch or queued
variants, reference-mode flags, setters that change what the next call means, and helpers that
only rename one operation.

```python
# Bad: the prompts are hidden state, and the reader cannot see which call uses them.
detector.set_prompts(["person", "dog"])
boxes = detector.infer(image)
```

```python
# Good: the caller prepares the prompts once and passes them to each call.
prompt_embeddings = detector.encode_prompts(["person", "dog"])
boxes = detector.infer(image, prompt_embeddings)
```

**Prepared inputs.** Work that depends only on an input that stays the same across calls is its
own operation, such as tokenizing and encoding prompts. The caller holds the result and decides
when to replace it. Name it by the representation it holds, with the shortest name that tells it
from the raw input, and keep that name at call sites.

| Raw input | Prepared value | Not |
|---|---|---|
| `names` for a prompt-conditioned detector | `prompt_embeddings` | `prompts`, which also names the raw strings, or `encoded_prompt_text_feature_vectors` |
| `texts` for a dual image-text encoder | `text_embeddings` | `text_features` beside a `text`, `cache` |

Use a frozen dataclass for prepared data, such as `PromptEmbeddings` with ordered names, vectors
and an active mask. Disable generated equality for array fields unless the type compares arrays.
The model reads a prepared value and never changes it, and any order
or mask it needs lives in that value.

Give `pyneat.Tensor.from_numpy` a writable C-order array with positive strides,
even with `copy=True`. Check a read-only view and a single row as well as a photo.
A singleton axis added by indexing has stride 0 even though NumPy reports the
array as C-contiguous, and `np.ascontiguousarray` keeps that stride. PyNeat can
reject the array before `copy=True` takes effect.

```python
# Bad: rows[None] has strides (0, ...), and ascontiguousarray returns it unchanged.
tensor = pyneat.Tensor.from_numpy(np.ascontiguousarray(rows[None]), copy=True)
```

```python
# Good: reshape gives the new axis a real stride. Copy too when rows may be read-only.
tensor = pyneat.Tensor.from_numpy(rows.reshape(1, *rows.shape).copy(), copy=True)
# Good: fancy indexing returns a fresh array, as CLIP's token lookup does.
token_embeddings = self._token_table[ids[None, :]]
```

**Sequence state.** A model whose next step needs the previous one keeps that history in a mutable
state object, not on the model. The caller chooses when a sequence starts and passes its semantic
inputs, such as the language, to `new_state(...)` or the task method. The class creates and
updates the state's contents. When a runner holds device caches, prevent a new sequence
from reusing stale state. When state lives entirely in the caller's object,
test independent sequences. Comment state only where responsibility, a dependency, a reset
or a buffer lifetime is not obvious:

```python
# Keep the samples backing the zero-state views alive for the lifetime of the graph.
self.zero_states, self.zero_samples = self._shared_zero_states()
```

**Outputs.** Check the model's own constraints. For example, PyNeat's `decode_bbox` returns
float32 rows of six values, including an empty result with six columns. It cannot tell
which class IDs the model accepts. Check the output count, finite scores and valid IDs
before returning detections. A box head's edge distances can sum below zero, so a CPU decode
that sizes a mask or crop from a box treats one with x2 < x1 or y2 < y1 as empty, as
Ultralytics' crop does. Without that, YOLOE-26m-seg-pf's decode raised "negative dimensions
are not allowed" on one of 500 COCO images. Keep the [validation rule](../../../rules.md#benchmark)
in mind.

Return a single array or string as it is. When a result has parts a caller reuses,
such as keypoints with scores and descriptors, return a frozen dataclass. Unpack component outputs
used once inside the method that consumes them, as RF-DETR's `decoder_inputs()` unpacks
`features, scores, boxes`.

**Task methods.** A method that owns the ordered steps of one whole request keeps the task's name:

- Speech recognition: `transcribe(audio)` creates fresh state with `new_state(...)`, prepares
  windows and yields the cumulative text after each `infer(window, state)`, as Nemotron 80 ms's
  does. It signals observable stage boundaries through `on_stage_end`: finish feature padding
  before marking features, and cache feedback before marking the encoder.
  A server handling one window per request checks the duration before upload,
  yields one transcript and closes the server on exit. If loading or starting the server
  fails, release its resources before propagating the original error.
- For tracking, `track(frames, box=...)` creates fresh state and yields the
  first result and each subsequent result in order. The frame API takes the
  prompt only on the first call. Keep a separate memory per object.
- For synthesis, `infer` returns the waveform for one sentence. Load a voice
  once and pass it to `synthesize`, which splits the request within the model's
  limits and yields one waveform per segment. Write them in order in the CLI.

Keep clocks and reports in the benchmark scripts. A generator yields results in
sequence. It does not by itself overlap the work.

## CLI

`main()` reads as parse, read one input, infer, print or save. Keep simple parsing, image reading
and printing inline. Use private helpers only when a step needs more explanation. Let the
constructor find the package files once. After parsing,
[RF-DETR Nano](../../../../models/rf_detr_nano/scripts/inference.py)'s `main` is:

```python
bgr = cv2.imread(str(args.input), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
if bgr is None:
    raise SystemExit(f"could not read image: {args.input}")

frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
# Size the backbone's input buffer to this image.
height, width = frame.shape[:2]

try:
    detector = RfDetrNano(args.model_package_dir, max_frame_width=width, max_frame_height=height)
except (OSError, ValueError) as error:
    parser.error(str(error))

with detector:
    boxes = detector.infer(frame)

for x1, y1, x2, y2, score, class_id in boxes:
    print(f"class={int(class_id)} score={score:.3f} box=[{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]")
```

- Take `--model-package-dir` and one input. Use `--input` for an image,
  a stereo pair or a video, `--audio` for a recording and `--text` for synthesis.
  Include only the task options the model needs, such as a prompt, language,
  voice or output path.
- Expose no tuning flags, such as `--top-k`, thresholds or queue depth, and no `--async`. The CLI
  uses the consumer's defaults in a [composed example](#composing-models). A display filter applies only when printing, never to scored predictions.
- A single-image CLI may read the image before constructing the model, to size the input limits
  from its width and height.
- A variable-length list takes one JSON array, such as `--prompts '["person", "traffic light"]'`. Check the
  container and element types before model-specific validation.
- Reject invalid options through `parser.error` before loading models. Reuse the class's checks. A
  check that needs package data, such as a prompt's token count, uses the loaded tokenizer once,
  before any runner is built.
- Open the model in a context so a print or save failure still releases the runners.
- An ordered frame list or one video is a single tracking input. Avoid directory scans and live capture. Dataset selection, scoring and timing stay out of
  this file.

## Composing models

When two independently packaged models work together, keep the connection in
the consuming example. Multiple components of one package still belong in
one class.

1. Use the public class from `models.<id>.scripts.inference` in the example.
   Only `main()` constructs the producer. Callers with prepared inputs can omit it.
   Explain any missing dependency when the user runs the two-model example.
   Show how to keep both script paths and run the consumer with
   `python -m models.<id>.scripts.inference` from the directory above `models/`.
2. Take both folders under `--model-package-dir` in execution order. Use
   fixed argument counts and role names in help. One pair of images takes
   `--input A B`. Each class checks its own folder, including similar names.
3. Prepare the inputs with one producer instance. Select settings required
   by the consumer explicitly. Pass the owned results directly to its
   `infer()` without intermediate files or imports inside the class.
4. Validate the fields the consumer reads, including units, count and shape.
   State which inputs are compatible. Identical shapes alone cannot tell
   whether descriptors came from the right extractor.
5. Keep the consumer's benchmark inputs and timing independent. Precheck
   the selected prepared inputs before timing. Measure the combined
   example separately.

For example, LightGlue SiMa uses SuperPoint Open. LightGlue SuperPoint and
SuperGlue Outdoor use SuperPoint. The matcher requests 512 points per image.
The extractor can return fewer. Report which image is short and its count.
An empty set of matches between two valid inputs is a valid result.

## Exceptions

- A hand-built `Graph` needs a reason in the module docstring a reader can check, such as state
  tensors that stay on the device between calls.

## Failure

- A missing or ambiguous archive fails in the constructor with the path (and component role
  for multi-component packages).
- A runner that returns no tensors or times out closes cached runners via
  `except BaseException` and propagates with the component name.
- Compile inputs, including `surgery.py`, `calibration.py`, `quantize.py` and compile helpers, never
  import `inference.py`, because it is outside `compile_fingerprint`.

## Checks

- Run `tests/test_inference_scripts.py`. It discovers each `models/*/scripts/inference.py` and
  checks naming, imports, lifecycle methods and standalone loading. Test the model's own behavior
  as [Standalone inference](../../models-write-tests/references/model-tests.md#standalone-inference) says.
- `grep -nE "from utils|import (calibration|surgery|model_utils|model_inputs|model_report)" inference.py`
  prints nothing. The file runs alone, so it has no helper module.
- Each CPU step has a reason. For a speedup, show the matched timings and accuracy results.
- Trace one input and, for a stateful model, a second input and a reset through `infer()`, the
  CLI and both benchmarks. Compare defaults, color handling, resize, thresholds, coordinates and
  category mapping on each path.
- [Check every consumer](../../../change-map.md#check-every-consumer-of-a-models-inference) before
  changing a public operation.
- On a DevKit, run the CLI on one input with the documented assets.
