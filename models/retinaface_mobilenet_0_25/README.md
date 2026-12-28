# RetinaFace MobileNet 0.25

![RetinaFace MobileNet 0.25 model hero](hero.png)

## Overview

RetinaFace MobileNet 0.25 finds faces in an image and returns a box, a score,
and five landmarks for each: both eyes, the nose tip, and both mouth
corners. Use it to count people, blur faces, or align faces
before recognition. The image is scaled to fit 640×640, so small faces
in a large image can be missed.

## Inputs

One 640×640×3 (height, width, channel) BGR image with values from 0 to 255 minus the mean (104, 117, 123).

Preprocessing:

1. Shrink an image over 4096 px by the smallest whole factor (area resampling), then resize bilinearly so the longer side is 640, rounding the shorter side up.
2. Center it on a 640×640 gray (114, 114, 114) frame, with an odd padding pixel on the right or bottom.
3. Keep the blue, green, red channel order and the 0 to 255 values, then subtract the mean.

## Outputs

| Output | Grid | Per cell |
|---|---|---|
| `landmarks_2` to `landmarks_0` | 20×20, 40×40, 80×80 (stride 32, 16, 8) | 2 anchors × 5 landmark offsets (x, y) |
| `bbox_2` to `bbox_0` | same | 2 anchors × (dx, dy, log width, log height) |
| `class_logit_2` to `class_logit_0` | same | 2 anchors × (background logit, face logit) |

Outputs arrive in table order.

Postprocessing:

1. Column c and row r of stride s hold two square anchors centered on ((c + 0.5) × s, (r + 0.5) × s), with sides (16, 32), (64, 128), and (256, 512) at strides 8, 16, and 32.
2. The box center is the anchor center plus (dx, dy) × 0.1 × the anchor side.
3. The width and height are the anchor side × exp(0.2 × log width or log height).
4. The corners are the center minus and plus half that size.
5. Each landmark is the anchor center plus its offset × 0.1 × the anchor side. The order is left eye, right eye, nose, left and right mouth corners, as the image shows them.
6. The score is the softmax of the two logits at the face logit.
7. Keep the 5000 highest-scoring anchors with a score above 0.02.
8. Remove each box that overlaps a higher-scoring box by more than 0.4, then keep the best 750.
9. Subtract the padding, then divide x and y by each side's total scale.

Its one class is face.

## Building applications

Run the package with the [Neat Model API](https://developer.sima.ai/software/develop-apps/development-workflow/model). For complete applications, start from the [Neat example apps](https://developer.sima.ai/examples).
