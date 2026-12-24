# PatchCore Wide ResNet-50-2

![PatchCore Wide ResNet-50-2 model hero](hero.png)

## Overview

PatchCore Wide ResNet-50-2 finds defects in images of a part by comparing them
with images of good parts, without any images of defects to learn from. Use it
for visual inspection of manufactured parts, surfaces, and assemblies on a line.
It returns a feature vector for each cell of a 28×28 grid. Your application
keeps the vectors of known-good images as a memory bank and scores each new
image by how far its cells are from it: a high score marks a defect, and the far
cells show where. Build the bank again when the camera, framing, or lighting
changes.

## Inputs

One 224×224×3 (height, width, channel) RGB image, normalized with the ImageNet mean and standard deviation.

Preprocessing:

1. Resize straight to 224×224 with a bilinear filter, without cropping or keeping the aspect ratio.
2. Divide by 255.
3. Subtract the mean (0.485, 0.456, 0.406).
4. Divide by the standard deviation (0.229, 0.224, 0.225).

## Outputs

| Output | Size | Holds |
|---|---|---|
| `patch_features` | 28×28 cells of 1,536 values | one 8×8-pixel cell of the input per vector |

Postprocessing:

1. Read the output as 784 rows of 1,536 values: the grid's cells from the top left, row by row.
2. Build the memory bank: stack all known-good images' rows, in file-name order. Project them to 128 dimensions with NumPy's `default_rng(0).standard_normal((1536, 128), dtype=float32)`. Keep row 0, then repeatedly the row whose projection is farthest from every kept one, up to 1% of the rows. The bank holds those rows' original 1,536 values.
3. For a new image, find each row's Euclidean distance to its nearest bank row. These 784 distances, in grid order, are the anomaly map.
4. Take the largest distance s and its nearest bank row m. Find the 9 bank rows nearest to m, m included, and the distances d₁ … d₉ from the image's row to them, d₁ being the distance to m. The image score is s × (1 − e^d₁ ÷ (e^d₁ + … + e^d₉)).
5. Set a threshold from the scores of known-good images outside the bank, such as their 99th percentile. Higher scores mark defects.
6. To locate the defect, set a second threshold the same way from those images' anomaly maps, resize the new map bilinearly to the image size, and outline the area above it.

## Building applications

Run the package with the [Neat Model
API](https://developer.sima.ai/software/develop-apps/development-workflow/model).
For complete applications, start from the [Neat example
apps](https://developer.sima.ai/examples).
