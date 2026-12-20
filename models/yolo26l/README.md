# YOLO26l-det

![YOLO26l-det model hero](hero.png)

## Overview

YOLO26l-det finds everyday objects in an image, such as people, vehicles, and
animals, and returns a box, a class, and a score for each one. Use it to count,
track, or monitor objects in live camera streams. It is trained on the 80 object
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

Postprocessing:

[BoxDecode](https://developer.sima.ai/software/reference/boxdecode_decode_types) with decode type `YoloV26` runs these steps with `top_k=300` and `score_threshold=0.001`:

1. The cell in column c and row r has its center at (c + 0.5, r + 0.5).
2. The box corners are the center minus the left and top distances, and the center plus the right and bottom distances, times the stride.
3. Apply a sigmoid to the class logits to get class scores.
4. Select the highest-scoring class for each cell. Keep up to 300 detections with the highest scores that meet the 0.001 threshold.
5. Remove the padding, divide by the resize scale, and clip to the image.

Step 4 keeps only the best class of each cell. A decoder that ranks every
cell-class pair instead can give one cell several classes, so it can return
different detections.

Use the zero-based class index to look up the COCO category ID in the sorted list of category IDs.

To compare with the converted model on a CPU or GPU, run `scripts/baseline_accuracy.py`
on the same COCO images. It uses NumPy to approximate BoxDecode and shares the
DevKit evaluation's category mapping and scorer. Resizing and rounding can differ.

## Building applications

Run the package with the [Neat Model API](https://developer.sima.ai/software/develop-apps/development-workflow/model).
For complete applications, start from the [Neat example apps](https://developer.sima.ai/examples).
