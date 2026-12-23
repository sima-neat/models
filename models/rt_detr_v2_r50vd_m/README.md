# RT-DETRv2 R50vd-m

![RT-DETRv2 R50vd-m model hero](hero.png)

## Overview

RT-DETRv2 R50vd-m finds everyday objects in an image, such as people, vehicles,
and animals, and returns a box, a class, and a score for each one. Use it to
count, track, or monitor objects in camera streams. It is trained on the 80
COCO classes. The model runs in two parts, and your application picks the 300
best candidates on the CPU between them. You can use the results without
removing overlapping boxes.

## Inputs

One 640×640×3 (height, width, channel) RGB image with values from 0 to 1.

Preprocessing:

1. Stretch to 640×640 with bilinear resampling, without padding or cropping.
2. Divide by 255.

## Between the components

| Backbone output | Size |
|---|---|
| `features_80`, `features_40`, `features_20` | 80×80, 40×40, and 20×20 cells of 256 values |
| `scores` | 8,400 values, one per cell |
| `offsets` | 4 values per cell |

The cells are in row order, the 80×80 map first.

1. Take the 300 cells with the highest `scores`, ties to the lower index.
2. Give each cell an anchor (cx, cy, w, h) as image fractions: its center, and a size of 0.05, 0.1, or 0.2 from the finest map to the coarsest.
3. `selected`: the cell's 256 values, or zeros if any anchor value is outside 0.01 to 0.99.
4. `references`: ln(a / (1 - a)) of the anchor values a, plus `offsets`, clipped to ±11.512925. For cells zeroed in step 3, all four values are 11.512925.
5. Run the decoder on the three maps, `selected`, and `references`.

## Outputs

| Output | Size | Holds |
|---|---|---|
| `last_references` | 300 rows of 4 values | boxes before their last two corrections |
| `last_offsets` | 300 rows of 4 values | the sum of those corrections |
| `logits` | 300 rows of 80 values | class logits per box |

Postprocessing:

1. Apply a sigmoid to `logits` to get class scores.
2. Rank all 300×80 box-class pairs by score and keep the 300 best. A box can appear with several classes.
3. Apply a sigmoid to `last_references` + `last_offsets` in 32-bit floating point: the box (cx, cy, w, h) as image fractions.
4. The box corners are (cx - w/2, cy - h/2) and (cx + w/2, cy + h/2).
5. Multiply x by the image width and y by the image height, clip to the image, and drop empty boxes.

Class index i is the i-th COCO category ID in ascending order.

## Building applications

Run the package with the [Neat Model
API](https://developer.sima.ai/software/develop-apps/development-workflow/model).
For complete applications, start from the [Neat example
apps](https://developer.sima.ai/examples).
