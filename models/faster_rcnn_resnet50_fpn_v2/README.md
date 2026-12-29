# Faster R-CNN ResNet-50 FPN v2

![Faster R-CNN ResNet-50 FPN v2 model hero](hero.png)

## Overview

Faster R-CNN ResNet-50 FPN v2 finds COCO objects in an image and returns a box,
a class, and a score for each, up to 100 per image. Use it where small and
crowded objects matter more than speed. The model runs in two parts. Between
them, `inference.py` proposes and pools 300 regions on the CPU, in code it
builds with the DevKit's `gcc`. The input is landscape, so portrait images are
shrunk more.

## Inputs

One 800×1344×3 (height, width, channel) RGB image, with the picture top-left.

Preprocessing:

1. Resize bilinearly to the largest size that fits, keeping the aspect ratio.
2. Pad right and bottom with 114.
3. Divide by 255, subtract (0.485, 0.456, 0.406) and divide by (0.229, 0.224, 0.225), per channel.

## Between the components

The backbone returns `map_cells`: one row per cell of maps P2 (200×336) to P6 (13×21), in order, holding 256 map values, three objectness scores (multiply by 16), and four box offsets per anchor (multiply by 2).

Anchors measure 32, 64, 128, 256 and 512 pixels on P2 to P6, with height-to-width ratios 0.5, 1 and 2. Cell (row, column) centers them at row × ⌊800 ÷ map height⌋ and column × 1344 ÷ map width.

1. Per level, move the 1,000 best anchors by their offsets, clip to the picture, and drop overlaps with a better box above 0.7 intersection over union (IoU).
2. Keep the 300 best boxes.
3. Pool each into 7×7 cells with RoIAlign (sampling ratio 2, not aligned) from map ⌊4 + log2(√area ÷ 224)⌋, limited to P2 to P5.
4. Place region i at row i ÷ 12, column i mod 12 of a 25×12 grid of 8×8 cells, zero elsewhere: the 200×96×256 input `regions`.

## Outputs

| Output | Size | Holds |
|---|---|---|
| `class_logits` | 25×12 grid of 91 values | class logits |
| `box_regression` | 25×12 grid of 364 values | four offsets per class |

Postprocessing:

1. Softmax each region and keep region-class pairs above 0.05.
2. Divide the offsets by 10, 10, 5 and 5, move the region's center by the first two, and scale its size by the exponential of the last two.
3. Per class, drop overlaps above 0.5 IoU; keep the 100 best.
4. Divide by the resize scale.

Class index i is COCO category ID i; index 0 is the background.

## Building applications

Run the package with the [Neat Model
API](https://developer.sima.ai/software/develop-apps/development-workflow/model).
For complete applications, start from the [Neat example
apps](https://developer.sima.ai/examples).
