# LightGlue for SuperPoint Open

![LightGlue for SuperPoint Open model hero](hero.png)

## Overview

LightGlue for SuperPoint Open finds which keypoints of two images show the same point of the scene. Use it for visual odometry on a drone, to estimate how a camera moved between two frames, and to stitch images. It returns, for every keypoint pair, the probability that the two match, and your application picks the matches on the CPU. It does not detect keypoints: run SuperPoint Open on each image first. The official LightGlue weights are trained on the descriptors of Magic Leap's SuperPoint, not SuperPoint Open's; these weights are tuned for SuperPoint Open's. It is tuned on renders from a forward camera tilted down over an airfield, and takes exactly 512 keypoints per image.

## Inputs

Four float tensors: a position encoding and the descriptors of 512 SuperPoint Open keypoints for each of two images (0 and 1).

| Input | Size | Holds |
|---|---|---|
| `encoding0`, `encoding1` | 1×1×512×128 | each keypoint's position encoding |
| `descriptors0`, `descriptors1` | 1×1×512×256 | unit-length SuperPoint Open descriptors, in the same keypoint order |

Preprocessing:

1. Resize each image to 640×480 without keeping the aspect ratio, and run SuperPoint Open on it.
2. Decode its keypoints with suppression within 4 pixels, a score threshold of 0.0005, and no keypoints within 4 pixels of an edge. These weights were tuned on keypoints decoded with suppression within 2 pixels and no score threshold.
3. Keep the 512 highest-scoring keypoints, best first. Skip a pair when an image yields fewer than 512.
4. Scale each cell's descriptor to unit length, interpolate it bilinearly at cell coordinates ((x + 0.5) / 8 − 0.5, (y + 0.5) / 8 − 0.5), and scale the result to unit length.
5. Normalize each position as ((x − 320) / 320, (y − 240) / 320).
6. Multiply it by LightGlue's 32×2 keypoint projection, the checkpoint's `positional_encoder.projector.weight`, to get 32 phases.
7. Build the encoding from the 32 cosines followed by the 32 sines, each value repeated twice.
8. Pass the tensors in the order `encoding0`, `descriptors0`, `encoding1`, `descriptors1`.

## Outputs

`assignment` is 1×1×512×512. As a 512×512 matrix, entry (i, j) is the probability that keypoint i of image 0 matches keypoint j of image 1.

Postprocessing:

1. For each keypoint i, take the keypoint j with the highest assignment in row i.
2. Keep the pair when i is also the highest in column j, and its assignment is above 0.1.

## Building applications

Run the package with the [Neat Model API](https://developer.sima.ai/software/develop-apps/development-workflow/model). For complete applications, start from the [Neat example apps](https://developer.sima.ai/examples).
