# YOLO11n-obb

![YOLO11n-obb model hero](hero.png)

## Overview

YOLO11n-obb finds objects in aerial images, such as planes and ships, and
returns a rotated box, a class, and a score for each one. Use it for aerial
surveys or port monitoring. It is trained on the 15 DOTA aerial classes. Split only
much larger images into windows to find small objects.

## Inputs

One 1024×1024×3 (height, width, channel) RGB image with values from 0 to 1.

Preprocessing:

1. If step 2 makes the shorter side fractional, as for 1366×768, pad right or bottom with gray (114, 114, 114) to a square.
2. Resize to fit 1024×1024 with bilinear resampling, centered on gray.
3. Divide by 255.

## Outputs

| Output | Grid | Per cell |
|---|---|---|
| `bbox_0` to `bbox_2` | 128×128, 64×64, 32×32 (stride 8, 16, 32) | 16 logits per unrotated box edge: left, top, right, bottom |
| `class_logit_0` to `class_logit_2` | same | 15 class logits |
| `angle_0` to `angle_2` | same | one angle logit |

Postprocessing:

[BoxDecode](https://developer.sima.ai/software/reference/boxdecode_decode_types) with decode type `YoloV8Obb`, shared with YOLOv8, runs these steps with `top_k=300`, `score_threshold=0.01` and `nms_iou_threshold=0.7`:

1. Each edge's distance in cells is the softmax-weighted mean of bins 0 to 15.
2. The angle is (sigmoid(logit) − 0.25) × π radians.
3. The box is left + right by top + bottom.
4. Its center is the cell's (column, row) + 0.5 plus half of (right − left, bottom − top), rotated by the angle.
5. Multiply both by the stride.
6. Keep each cell's best class when its sigmoid score is above 0.01.
7. Per class, drop every box whose probabilistic IoU with a higher-scoring box is above 0.7. Keep the 300 best.
8. Subtract the centering padding from the center, then divide all by the resize scale.

Classes 0 to 14: plane, ship, storage-tank, baseball-diamond, tennis-court, basketball-court, ground-track-field, harbor, bridge, large-vehicle, small-vehicle, helicopter, roundabout, soccer-ball-field, swimming-pool.

Only for much larger images, as in DOTA evaluation, split and merge:

1. Cut 1024×1024 windows every 824 pixels each way, the last ending at the image edge. A side up to 1024 gets one window.
2. Center a window under 1024 both ways on a gray square of its longer side.
3. Run each window as above. Add its offset minus step 2's padding to each center.
4. Per class, drop every box whose probabilistic IoU with a higher-scoring box is at least 0.3.

## Building applications

Run the package with the [Neat Model API](https://developer.sima.ai/software/develop-apps/development-workflow/model).
For complete applications, start from the [Neat example apps](https://developer.sima.ai/examples).
