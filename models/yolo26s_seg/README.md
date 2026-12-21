# YOLO26s-seg

![YOLO26s-seg model hero](hero.png)

## Overview

YOLO26s-seg finds everyday objects in an image and returns a box, a class, a
score, and a pixel mask that traces the outline of each one. Use it to cut
objects out, measure their area, or blur them. It is trained on the 80 object
classes of the COCO dataset. Each object is predicted once, so your application
does not need to remove overlapping boxes.

## Inputs

One 640×640×3 (height, width, channel) RGB image with values from 0 to 1.

Preprocessing:

1. Resize with bilinear resampling so the longer side is 640.
2. Center it on a 640×640 gray (114, 114, 114) frame.
3. Divide by 255.

## Outputs

| Output | Grid | Per cell |
|---|---|---|
| `bbox_0` to `bbox_2` | 80×80, 40×40, 20×20 (stride 8, 16, 32) | distances from the cell center to the left, top, right, and bottom box edges, in cells |
| `class_logit_0` to `class_logit_2` | same | 80 class logits |
| `mask_coeff_0` to `mask_coeff_2` | same | 32 mask coefficients |
| `mask_proto` | 160×160 (stride 4) | 32 mask patterns (prototypes) |

Postprocessing:

[BoxDecode](https://developer.sima.ai/software/reference/boxdecode_decode_types) with decode type `YoloV26Seg` runs steps 1 to 6 with `top_k=300` and `score_threshold=0.001`. The application runs step 7:

1. The cell in column c and row r has its center at (c + 0.5, r + 0.5).
2. The box corners are the center minus the left and top distances, and the center plus the right and bottom distances, times the stride.
3. Apply a sigmoid to the class logits to get class scores.
4. Select the highest-scoring class for each cell. Keep up to 300 detections with the highest scores that meet the 0.001 threshold.
5. For each detection, add up the 32 mask patterns, each multiplied by its mask coefficient. Apply a sigmoid, multiply by 255, and set the mask to zero outside the box.
6. Remove the padding from the boxes, divide by the resize scale, round to whole pixels, and clip to the image.
7. Remove the padding from each 160×160 mask and resize it bilinearly to the image. Values above 127 inside the box are the mask.

Step 4 keeps only the best class of each cell. A decoder that ranks every
cell-class pair instead can give one cell several classes, so it can return
different detections.

Class index i is the i-th COCO category ID in ascending order.

## Building applications

Run the package with the [Neat Model API](https://developer.sima.ai/software/develop-apps/development-workflow/model).
For complete applications, start from the [Neat example apps](https://developer.sima.ai/examples).
