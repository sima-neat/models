# SuperPoint Open

![SuperPoint Open model hero](hero.png)

## Overview

SuperPoint Open finds distinctive points in an image, such as corners and texture
details, and returns each as a keypoint with a position, a score, and a
256-number descriptor. It has SuperPoint's network and interface, with
independently trained weights. Match the descriptors of two images, such as
consecutive drone frames, to link the same scene points for visual odometry,
mapping, and image alignment. Compare the descriptors in your application, or
use LightGlue (SiMa), a matcher trained on SuperPoint Open's descriptors. It
needs 512 keypoints per image. Use the `MagicLeapDemoV1` profile with
`top_k=512` and `score_threshold=0.0005` for that pairing.

## Inputs

One 480×640×1 (height, width, channel) grayscale image, `image`, with values from 0 to 1.

Preprocessing:

1. Mix the channels to grayscale as 0.299 × red + 0.587 × green + 0.114 × blue.
2. Resize to 640×480 (width × height) with antialiased bilinear resampling, without keeping the aspect ratio.
3. Divide by 255.

## Outputs

Both outputs are on an 80×60 grid, one cell per 8×8 pixels.

| Output | Per cell |
|---|---|
| `logits` | 65 values: one per pixel of the cell plus a "no keypoint" value |
| `descriptors` | 256 values, not yet scaled to unit length |

Postprocessing:

[BoxDecode](https://developer.sima.ai/software/reference/boxdecode_decode_types) with decode type `SuperPoint`, profile `MagicLeapDemoV1` and `top_k=1000` runs these steps for you:

1. Apply softmax over each cell's 65 values, drop the last, and place the other 64 on the cell's pixels, row by row. This gives a 640×480 score map.
2. Keep the pixels scoring above 0.015.
3. Go through the kept pixels from the highest score down. Keep each one as a keypoint and remove every other pixel within 4 pixels of it.
4. Drop keypoints within 4 pixels of an image edge.
5. Keep the 1,000 highest-scoring keypoints.
6. Scale each cell's descriptor to unit length, interpolate it bilinearly at each keypoint, and scale the result to unit length.

## Building applications

Run the package with the [Neat Model API](https://developer.sima.ai/software/develop-apps/development-workflow/model). For complete applications, start from the [Neat example apps](https://developer.sima.ai/examples).
