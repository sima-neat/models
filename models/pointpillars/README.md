# PointPillars

![PointPillars model hero](hero.png)

## Overview

PointPillars finds cars, pedestrians, and cyclists in a LiDAR point cloud,
each with a 3D box and a score. Use it to study driver assistance, robot
navigation, or traffic counting. It is trained on KITTI scans cropped to the
front camera's view. Your application builds pillars, carries features between
the parts, and decodes boxes.

## Inputs

`pillars` is one 12000×32×10 (pillar, point, value) float32 tensor of decorated points in metres, intensity 0 to 1.

Preprocessing:

1. Read each point's float32 x (forward), y (left), z (up), and intensity.
2. Keep points with x in [0, 69.12), y in [-39.68, 39.68), and z in [-3, 1) that the scan's LiDAR-to-camera calibration projects inside the front camera's image.
3. Group them into 0.16×0.16 m pillars on a 432 (x) by 496 (y) grid.
4. Keep the first 12,000 pillars and 32 points per pillar, in arrival order.
5. Give each point 10 values: x, y, z, intensity, offsets from its pillar's point mean and from its centre at z = -1.
6. Zero unused point slots and pillars.

## Between the components

`pfn` returns `pillar_features`, 12000×1×64.

1. Make a zeroed 496×432×64 grid, `bev`.
2. Copy each pillar's features to its (y, x) cell.

## Outputs

| Output | Size | Holds |
|---|---|---|
| `cls` | 248×216×18 | class logits, anchor a class k at 3a+k |
| `box` | 248×216×42 | anchor a delta i at 7a+i: dx, dy, dz, dl, dw, dh, dyaw |
| `dir` | 248×216×12 | direction logits, anchor a bin j at 2a+j |

Postprocessing:

1. Anchor centres: x = column·69.12/215, y = -39.68 + row·79.36/247.
2. Each cell's anchor a (0 to 5) has class a ÷ 2 (0 Car, 1 Pedestrian, 2 Cyclist), yaw 1.57·(a mod 2), and (length, width, height, bottom z) Car (3.9, 1.6, 1.56, -1.78), Pedestrian (0.8, 0.6, 1.73, -0.6), Cyclist (1.76, 0.6, 1.73, -0.6).
3. Score each anchor by its best class logit's sigmoid. Keep the best 4,096 scoring at least 0.1.
4. With d = √(length² + width²), set x += dx·d, y += dy·d, z = bottom + height/2 + dz·height, length ×= e^dl, width ×= e^dw, height ×= e^dh, and yaw += dyaw.
5. Fold yaw - 0.78539 into [0, π), add 0.78539, and add π when direction bin 1 wins.
6. Drop boxes overlapping a better box at rotated bird's-eye-view IoU above 0.01. Keep at most 500.

## Building applications

Run the package with the [Neat Model API](https://developer.sima.ai/software/develop-apps/development-workflow/model).
For complete applications, start from the [Neat example apps](https://developer.sima.ai/examples).
