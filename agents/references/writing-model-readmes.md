# Writing model READMEs

The writing standard for `models/<model_id>/README.md`: who reads it, what each part must
answer, and how to check it. Read it before you write or review a model README. The
required frame, the limits, and the validator errors are in
[the model README page](../../docs/model-readme.md), and this file does not repeat them.

## Who reads a model README

An application developer who opens a model page to decide two things:

1. Does this model do what my application needs?
2. What do I have to write to use it?

This reader may never have heard of the model. They know what a camera frame and a
tensor are. They do not know the model's architecture, its training, or this
repository's scripts, and they do not need to. The model page links the original model
page for anyone who wants that depth, so the README does not retell it.

Three words decide every choice below: brief, consistent, precise. Clearer never means
more text. A README gets clearer by putting one thing in one place, in the same place on
every model, with its exact value.

## The order of every README

Each part answers one question, in the order the reader asks them.

| Part | Question it answers |
|---|---|
| Overview, sentence 1 | What does the model do? |
| Overview, next | Where would I use it? |
| Overview, next | What do I get back? |
| Overview, last | What would surprise me? |
| `## Inputs`, first sentence or table | What does the model take? |
| `Preprocessing:` steps | How do I prepare it? |
| `## Outputs`, table | What does the model return? |
| `Postprocessing:` steps | How do I turn that into a result? |

The section names and these four parts are the same on every model page, so a reader
finds the same structure everywhere. The sections are always `## Inputs` and `## Outputs`,
in the plural, also for a model with one input or one output. There is no
"Inputs and outputs" section above them, and no bold lead-in stands in for a heading. A part that has nothing
to say is left out: an embedding model whose output needs no decoding has no
postprocessing list.

## Overview

Open with the task in words a non-specialist uses. Then name two or three applications.

| Kind of model | Opening | Uses to name |
|---|---|---|
| Classifier | "sorts an image into one of the 1,000 ImageNet classes" | tagging, sorting, a base for a custom classifier |
| Detector | "finds everyday objects in an image and returns a box, a class, and a score for each" | counting, tracking, monitoring |
| Segmentation, pose, oriented boxes | what it adds to a box: a pixel mask, body keypoints, a rotated box | cutting objects out, activity analysis, aerial images |
| Embedding | "turns an image into embeddings, lists of numbers that describe what it shows" | search, grouping, a base for a small trained head |
| Depth and stereo | "estimates how far away each pixel is" | obstacle avoidance, 3D measurement |
| Keypoints and matching | "finds the same scene points in two images" | visual odometry, mapping, image alignment |
| Language and vision-language | "answers questions and writes text", "answers questions about an image" | assistants, summaries, image description |
| Speech | "turns speech into text", "speaks text" | voice interfaces, dictation |

Rules for the rest of the overview:

- Give the result as the application sees it, not as tensors.
- Do not say who made the model. The model page links the original model and shows its license. The next rule is the only exception.
- Always say when SiMa.ai fine-tuned the model. After the task, state that SiMa.ai fine-tuned it, for which use, and on which data, and what may work less well outside that data, as `lightglue_sima` does. The customer needs it to tell the model from the original and to judge whether it fits.
- Do not restate what the name already says: the size, the family, or the version.
- Do not compare sizes. "The larger sizes are more accurate and slower" is true of every family, so it tells the reader nothing, and it reads wrongly on the largest size.
- Before keeping a sentence, ask what the reader would lose without it. Remove it when the answer is nothing.
- Name a surprise when there is one: the model needs another model first, its result is relative and not metric, it is trained on a fixed class list (write "It is trained on the 80 COCO classes", not "It knows"), it handles a fixed number of items.
- Leave out the architecture, the training method, and the number of components, unless the application has to act on them. A model with a CPU step between two components says so, because the application writes that step.
- Do not make a speed or accuracy claim. The model page shows the measured values.
- The validator wants at least 50 words. An overview that falls short after these cuts needs a use, a result, or a limit the reader lacks, never a filler sentence.

## Inputs and Outputs sections

These two sections describe the model alone: what it takes, how to prepare it, what it
returns, and how to decode it. They are brief, precise, and the same shape on every model.

- Do not name Neat or its options here. `Building applications` links the Neat API, and the first version of this standard was rejected for mixing a "With Neat" path and a "Yourself" path into every section.
- The one exception is the BoxDecode line. A model whose `performance.py` selects a `BoxDecodeType` directly or through its imported inference class names that type in one line between `Postprocessing:` and the steps, with a link to the decode types page, so that a reader does not implement by hand what the decoder already does. Name the type and any option or profile. Say which steps differ if the native decoder and the reference protocol choose different boxes. A YOLO11 model says that it shares the YOLOv8 type.
- For an oriented-box model, describe one whole RGB image first, because `inference.py` and `performance.py` run one frame with no windows. The decoder runs every listed step, back to image pixels. `BoxDecode` needs one resize scale for both sides, so the first preprocessing step pads an image whose resized shorter side would be fractional. Then give the split and merge that `accuracy.py` uses for DOTA as a separate list, introduced as only for much larger images. Its padding differs: a window smaller than 1024 on both sides is centered on a square, while a single image is padded on the right or bottom. [`yolo26n_obb`](../../models/yolo26n_obb/README.md) and [`yolo11n_obb`](../../models/yolo11n_obb/README.md) show both parts.
- Describe the preprocessing that `accuracy.py` uses. Follow the class it imports when the class configures native preprocessing. If calibration differs, describe the accuracy path, as `siglip2_vit_b_16` does with its 256×256 resize and 224×224 crop.
- State steps, not advice. Leave out which path to prefer, why a step exists, and what happens otherwise, unless the application must act on it.
- Never mention the scripts, how a result was measured, or how the model was converted or compiled.
- Keep the exact values: sizes, means, thresholds, counts. Clarity comes from order and layout, never from dropping a value the application needs.
- Write sizes one way: `640×640×3 (height, width, channel)` for an input and plain counts in a table, such as "196 rows of 768 values".
- One step per line, in the order the application performs it. A step that needs a formula gives the formula.
- Write each step so that it works for every input, not only the usual one. Do not tell the reader to cut a token list to the input length, because that drops the end token of a long prompt. Say to set the tokenizer's truncation instead, as `clip_vit_b_16` does.
- Do not squeeze steps to save words. "Repeat step 5's drop across windows with 0.3" is shorter than the full rule and useless to someone implementing it. The limit is 400 words so that dense models can state each step in full.
- A model packaged as a deployment folder has no tensors to show. It keeps the two sections and gives one short list under each: what to supply, and what comes back.

## Keeping a family consistent

Use the same words for the same operation across a family. Verify each variant.
A sibling can use a different decoder, a different threshold or a different input size.

## Checks before a README merges

1. Follow one real input. Check dimensions, channel order, range and padding against
   preprocessing. Trace the component outputs through the decoder to the result the caller
   receives. Separate raw tensors from predictions. Accuracy and performance use the same
   thresholds, limits and decoding. Fix the script when they differ. Compare the
   active profiles in `model.yaml` with the examples before promising a feature.
2. Read only the overview and answer: what does it do, where would I use it, what do I get? If one answer is missing, rewrite it.
3. Follow the preprocessing and postprocessing lists as if implementing them. Fix each step where you would have to guess.
4. Search the README for "Neat", "script", "reference", and "measured". Only `Building applications` may hold one of them.
5. Look at the model page in the local preview, `artifact-browser/preview.py`, before changing the format of many READMEs.
6. Run `model-registry validate-models --repository .` and `python -m pytest tests/test_documentation.py`.

## Examples

For YOLO26n, make it clear which values an application receives:

- **Bad:** "YOLO26n returns boxes and class logits." (Mixes decoded boxes with raw scores.)
- **Good:** "The network returns distances and class logits. The decoder turns them into a box,
  a class, and a score for each detection."

For a model overview, open with task, use, result, and limits instead of architecture hype:

- **Bad:** "Depth Anything V2 Small is a state-of-the-art Vision Transformer depth model built on
  a DINOv2 ViT-S backbone trained with synthetic pseudo-labels. Smaller sizes are faster than
  larger sizes." (Restates architecture and training, makes a generic size comparison, and omits
  what surprises the application.)
- **Good:** "Depth Anything V2 Small estimates how far away every pixel of an image is, from a
  single camera and without a depth sensor, for obstacle avoidance, background separation, or 3D
  effects. It returns a 518×686 depth map where larger values are closer. Values are relative
  disparity with an unknown scale and offset, so your application aligns them to real distances
  when it needs metric depth."

For postprocessing, state each step so an application developer can implement it without guessing:

- **Bad:** "Apply standard NMS across windows with 0.3 and rescale back to original coordinates."
  (Hides the score threshold, box format, and padding removal.)
- **Good:** "Keep detections with score above 0.25, subtract the left and top letterbox pad from
  `(cx, cy)`, divide coordinates and box size by the resize scale, clip to the image bounds, then
  run class-aware NMS with IoU threshold 0.45."

| Kind | README |
|---|---|
| Detector | [`yolo26n`](../../models/yolo26n/README.md) |
| Classifier | [`resnet_50`](../../models/resnet_50/README.md) |
| CPU step between two components | [`rf_detr_nano`](../../models/rf_detr_nano/README.md) |
| Outputs that need no decoding | [`dinov3_vit_b_16`](../../models/dinov3_vit_b_16/README.md) |
| Two inputs with their own preprocessing | [`clip_vit_b_16`](../../models/clip_vit_b_16/README.md) |
| Language model | [`qwen3_4b`](../../models/qwen3_4b/README.md) |
