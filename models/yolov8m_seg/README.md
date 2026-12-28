# YOLOv8m-seg

![YOLOv8m-seg model hero](hero.png)

## Overview

YOLOv8m-seg finds everyday objects in an image and returns a box, a class, a
score, and a pixel mask that traces the outline of each one. Use it to cut
objects out, measure their area, or blur them. It is trained on the 80 object
classes of the COCO dataset. It predicts several overlapping boxes for one
object, and decoding removes the duplicates.

## Inputs

One 640×640×3 (height, width, channel) RGB image with values from 0 to 1.

Preprocessing:

1. Resize with bilinear resampling so the longer side is 640.
2. Center it on a 640×640 gray (114, 114, 114) frame.
3. Divide by 255.

## Outputs

| Output | Grid | Per cell |
|---|---|---|
| `bbox_0` to `bbox_2` | 80×80, 40×40, 20×20 (stride 8, 16, 32) | 64 logits: 16 bins for each of the left, top, right, and bottom edge distances |
| `class_logit_0` to `class_logit_2` | same | 80 class logits |
| `mask_coeff_0` to `mask_coeff_2` | same | 32 mask coefficients |
| `mask_proto` | 160×160 (stride 4) | 32 mask patterns (prototypes) |

Postprocessing:

[BoxDecode](https://developer.sima.ai/software/reference/boxdecode_decode_types) with decode type `YoloV8Seg` runs steps 1 to 6 with `top_k=300`, `score_threshold=0.001` and `nms_iou_threshold=0.7`. The application runs step 7:

1. Apply a softmax over each edge's 16 bins. The edge distance in cells is the probability-weighted mean bin index (0 to 15).
2. The cell in column c and row r has its center at (c + 0.5, r + 0.5). The box corners are the center minus the left and top distances, and plus the right and bottom ones, times the stride.
3. Apply a sigmoid to the class logits. Keep only the best class of each cell, when it scores at least 0.001.
4. From the highest score down, drop each box whose intersection over union with a kept box of the same class is more than 0.7. Keep at most 300 boxes.
5. For each box, sum the 32 mask patterns weighted by its mask coefficients. Apply a sigmoid, multiply by 255, and zero the mask outside the box.
6. Remove the padding from the boxes, divide by the resize scale, round to whole pixels, and clip to the image.
7. Remove the padding from each 160×160 mask and resize it bilinearly to the image. Values above 127 inside the box are the mask.

Class index i is the i-th COCO category ID in ascending order.

## Building applications

Run the package with the [Neat Model API](https://developer.sima.ai/software/develop-apps/development-workflow/model).
For complete applications, start from the [Neat example apps](https://developer.sima.ai/examples).
