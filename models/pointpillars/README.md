# PointPillars

![PointPillars model hero](hero.png)

## Overview

PointPillars finds cars, pedestrians, and cyclists in a LiDAR point cloud and
returns a 3D box, a class, and a score for each. Use it for driver assistance
and traffic monitoring. It is trained on KITTI scans cropped to the front
camera's view. Your application groups the points into pillars, moves features
between the model's two parts, and decodes the boxes.

## Inputs

`pillars`: 12000×32×10 (pillar, point, value) float32 decorated points.

Preprocessing:

1. Read float32 x, y, z, intensity per point: metres, x forward, y left, z up.
2. Keep points your camera calibration projects into the front image, with x in [0, 69.12), y in [-39.68, 39.68), and z in [-3, 1).
3. Group them into 0.16×0.16 m pillars on a 432 (x) by 496 (y) grid, in order of first appearance; keep 12,000 pillars (cropped scans hold 3,000 to 9,000) of 32 points.
4. Give each point 10 values: x, y, z, intensity, its offset from its pillar's point mean, and from its centre (z -1).
5. Zero unused point slots and pillars.

## Between the components

`pfn` returns `pillar_features`, 12000×1×64.

1. Make a zeroed 496×432×64 grid, `bev`.
2. Copy each pillar's 64 features to its cell (y index, x index).

## Outputs

Each output is a 248×216 grid, 6 anchors per cell.

| Output | Per cell | Holds |
|---|---|---|
| `cls` | 18 | class logits, anchor a class k at 3a + k |
| `box` | 42 | 7 deltas per anchor |
| `dir` | 12 | 2 direction logits per anchor |

Postprocessing:

1. Anchor centres: x = column × 69.12/215, y = -39.68 + row × 79.36/247.
2. Anchor a has class a ÷ 2 (0 Car, 1 Pedestrian, 2 Cyclist), yaw 1.57 × (a mod 2), and (length, width, height, bottom z) Car (3.9, 1.6, 1.56, -1.78), Pedestrian (0.8, 0.6, 1.73, -0.6), Cyclist (1.76, 0.6, 1.73, -0.6).
3. Score each anchor by the sigmoid of its best class logit; keep the best 4,096 of at least 0.1.
4. With d = √(length² + width²): x += dx·d, y += dy·d, z = bottom + height/2 + dz·height, sizes × e^delta, yaw += dyaw.
5. Fold yaw - 0.78539 into [0, π), add 0.78539, and add π if the second direction logit is larger.
6. Drop boxes whose rotated bird's-eye-view IoU with a better box exceeds 0.01; keep at most 500.

## Building applications

Run the package with the [Neat Model API](https://developer.sima.ai/software/develop-apps/development-workflow/model).
For complete applications, start from the [Neat example apps](https://developer.sima.ai/examples).
