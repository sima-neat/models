# RF-DETR Seg Small

![RF-DETR Seg Small model hero](hero.png)

## Overview

RF-DETR Seg Small finds everyday objects in an image and returns a box, a class,
a score, and a pixel mask for each. Use it to cut objects out of a scene or
measure their shape and area. It is trained on the 80 COCO classes and learns
to predict each object once, so no step removes overlapping boxes, and a few
duplicate boxes can still appear. Your application picks the 100 best candidate
boxes on the CPU between the model's two parts.

## Inputs

One 384×384×3 (height, width, channel) RGB image, normalized with the ImageNet mean and standard deviation.

Preprocessing:

1. Stretch to 384×384 with Pillow's antialiased bilinear filter, without padding or cropping.
2. Divide by 255.
3. Subtract (0.485, 0.456, 0.406) and divide by (0.229, 0.224, 0.225), per channel.

## Between the components

The backbone returns `backbone_features`, `proposal_scores` (1,024 values), and `proposal_boxes` (1,024 rows of 4 values).

1. Take the 100 highest `proposal_scores`. Break ties by the lower index.
2. Gather those rows of `proposal_boxes` in that order as `proposals`, 100 rows of 4 values.
3. Run the decoder on `backbone_features` and `proposals`.

## Outputs

| Output | Size | Holds |
|---|---|---|
| `dets` | 100 rows of 4 values | boxes as (cx, cy, w, h), fractions of the image |
| `labels` | 100 rows of 91 values | class logits per box |
| `masks` | 96×96×100 (height, width, box) | mask logits per box |

Postprocessing:

1. Apply a sigmoid to `labels`.
2. Rank all 100×91 box-class pairs by that score and keep the 100 best.
3. Drop the pairs with an unused class index or a score below the threshold (0.001 by default).
4. The box corners are (cx - w/2, cy - h/2) and (cx + w/2, cy + h/2).
5. Multiply x by the image width and y by the image height, and clip to the image.
6. Resize each kept pair's mask logits bilinearly to the image size. Pixels above zero belong to the object.
7. Return up to 100 detections in score order. A lower output limit leaves the 100 proposals sent to the decoder unchanged.

Class index i is COCO category ID i. Eleven of the 91 indexes are unused.

## Building applications

Run the package with the [Neat Model
API](https://developer.sima.ai/software/develop-apps/development-workflow/model).
For complete applications, start from the [Neat example
apps](https://developer.sima.ai/examples).
