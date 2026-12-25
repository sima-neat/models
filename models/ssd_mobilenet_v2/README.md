# SSD-MobileNet V2

![SSD-MobileNet V2 model hero](hero.png)

## Overview

SSD-MobileNet V2 finds everyday objects in an image, such as people, vehicles, and
animals, and returns a box, a class, and a score for each one. Use it to count,
track, or monitor objects in live camera streams. It is trained on the 80 object
classes of the COCO dataset. The whole image is resized to a small square, so
small or distant objects are often missed.

## Inputs

One 300×300×3 (height, width, channel) RGB image with values from -1 to 1.

Preprocessing:

1. Resize the whole image to 300×300 with bilinear resampling, without keeping its aspect ratio.
2. Divide by 127.5 and subtract 1.

## Outputs

| Output | Grid | Per anchor |
|---|---|---|
| `ssd_loc_0` to `ssd_loc_5` | 19×19, 10×10, 5×5, 3×3, 2×2, 1×1 | encoded y, x, height, width |
| `ssd_confidence_0` to `ssd_confidence_5` | same | 91 class logits |

There are 3 anchors per cell on the first grid, then 6.

Postprocessing:

[BoxDecode](https://developer.sima.ai/software/reference/boxdecode_decode_types) with decode type `Ssd` runs these steps with `top_k=100`, `score_threshold=1e-8`, and `nms_iou_threshold=0.6`:

1. The cell in column c and row r of a g×g grid has its anchors centered at ((c + 0.5) / g, (r + 0.5) / g).
2. The six grids have the scales s = 0.2, 0.35, 0.5, 0.65, 0.8, 0.95, followed by 1. Each cell has six anchors, in this order: s×s, width s√a and height s/√a for a = 2, 1/2, 3, 1/3, then a square of √(s × next scale). The first grid has three instead: 0.1×0.1, then a = 2 and 1/2.
3. The box center is the anchor center plus 0.1 × (x, y) × the anchor size. The box size is the anchor size × exp(0.2 × (width, height)).
4. Apply a sigmoid to the class logits. Class 0 is the background.
5. Keep the highest-scoring class from 1 to 90 for each anchor if its score is at least 1e-8.
6. Within each class, remove a box that overlaps a higher-scoring one with an IoU above 0.6. Keep the best 100 boxes.
7. Multiply by the image width and height, and clip to the image.

A decoder that ranks every anchor-class pair in step 5 can return different
detections.

The class index is the COCO category ID.

## Building applications

Run the package with the [Neat Model API](https://developer.sima.ai/software/develop-apps/development-workflow/model).
For complete applications, start from the [Neat example apps](https://developer.sima.ai/examples).
