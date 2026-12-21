# YOLO26n-obb

![YOLO26n-obb model hero](hero.png)

## Overview

YOLO26n-obb finds objects in aerial images, such as planes and ships, and
returns a rotated box, a class, and a score for each one. Use it for aerial
surveys or port monitoring. It is trained on the 15 DOTA aerial classes. Your
application cuts large images into overlapping windows first.

## Inputs

One 1024×1024×3 (height, width, channel) RGB window with values from 0 to 1.

Preprocessing:

1. Cut 1024×1024 windows every 824 pixels in each direction.
2. Move a side's last window back to end at the image edge.
3. A side up to 1024 gets one window.
4. Center each window on a gray (114, 114, 114) square of its longer side.
5. Resize the square to 1024×1024 with bilinear resampling.
6. Divide by 255.

## Outputs

| Output | Grid | Per cell |
|---|---|---|
| `bbox_0` to `bbox_2` | 128×128, 64×64, 32×32 (stride 8, 16, 32) | distances from the cell center to the left, top, right, and bottom edges of the unrotated box, in cells |
| `class_logit_0` to `class_logit_2` | same | 15 class logits |
| `angle_0` to `angle_2` | same | box angle in radians |

Postprocessing:

[BoxDecode](https://developer.sima.ai/software/reference/boxdecode_decode_types) with decode type `YoloV26Obb` runs steps 1 to 7 per window with `top_k=300` and `score_threshold=0.01`:

1. The cell in column c and row r has its center at (c + 0.5, r + 0.5).
2. The box is left + right wide and top + bottom high.
3. Its center is the cell center plus half of (right − left, bottom − top), rotated by the angle.
4. Multiply center, width, and height by the stride.
5. Apply a sigmoid to the class logits to get class scores.
6. Keep the 300 cells with the highest class score, then the 300 best cell-class pairs among them that score above 0.01.
7. Divide by the resize scale.
8. Subtract the square's padding and add the window's offset.
9. Per class, drop every box whose probabilistic IoU with a higher-scoring box from any window is at least 0.3.

Classes 0 to 14: plane, ship, storage-tank, baseball-diamond, tennis-court, basketball-court, ground-track-field, harbor, bridge, large-vehicle, small-vehicle, helicopter, roundabout, soccer-ball-field, swimming-pool.

## Building applications

Run the package with the [Neat Model API](https://developer.sima.ai/software/develop-apps/development-workflow/model).
For complete applications, start from the [Neat example apps](https://developer.sima.ai/examples).
