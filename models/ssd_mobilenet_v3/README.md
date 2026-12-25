# SSD-MobileNet V3

![SSD-MobileNet V3 model hero](hero.png)

## Overview

SSD-MobileNet V3 finds everyday objects in an image, such as people, vehicles, and
animals, and returns a box, a class, and a score for each one. Use it to count,
track, or monitor objects in live camera streams. It is trained on the 80 object
classes of the COCO dataset. The whole image is resized to a small square, so
small or distant objects are often missed.

## Inputs

One 320×320×3 (height, width, channel) RGB image with values from -1 to 1.

Preprocessing:

1. Resize the whole image to 320×320 with bilinear resampling, without keeping its aspect ratio.
2. Divide by 127.5 and subtract 1.

## Outputs

| Output | Grid | Per anchor |
|---|---|---|
| `ssd_loc_0` to `ssd_loc_5` | 20×20, 10×10, 5×5, 3×3, 2×2, 1×1 | encoded x, y, width, height |
| `ssd_confidence_0` to `ssd_confidence_5` | same | 91 class logits |

There are 6 anchors per cell.

Postprocessing:

[BoxDecode](https://developer.sima.ai/software/reference/boxdecode_decode_types) with decode type `Ssd` runs these steps with `top_k=300`, `score_threshold=0.02`, and `nms_iou_threshold=0.55`:

1. The cell in column c and row r of a g×g grid has its anchors centered at ((c + 0.5) / g, (r + 0.5) / g).
2. The six grids have the scales s = 0.2, 0.35, 0.5, 0.65, 0.8, 0.95, followed by 1. Each cell has six anchors, in this order: s×s, a square of √(s × next scale), then width s√a and height s/√a for a = 2, 1/2, 3, 1/3. Limit each side to 1.
3. The box center is the anchor center plus 0.1 × (x, y) × the anchor size. The box size is the anchor size × exp(0.2 × (width, height)).
4. Apply a softmax to the 91 class logits. Class 0 is the background.
5. Keep the highest-scoring class from 1 to 90 for each anchor if its score is at least 0.02.
6. Within each class, remove a box that overlaps a higher-scoring one with an IoU above 0.55. Keep the best 300 boxes.
7. Multiply by the image width and height, and clip to the image.

A decoder that ranks every anchor-class pair in step 5 can return different
detections. TorchVision's own score threshold is 0.001. The higher threshold
leaves fewer anchors to decode, and the FP32 model's mean average precision on
COCO stays at 0.210.

The class index is the COCO category ID.

## Building applications

Run the package with the [Neat Model API](https://developer.sima.ai/software/develop-apps/development-workflow/model).
For complete applications, start from the [Neat example apps](https://developer.sima.ai/examples).
