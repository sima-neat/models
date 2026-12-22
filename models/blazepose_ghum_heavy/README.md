# BlazePose GHUM Heavy 3D

![BlazePose GHUM Heavy 3D model hero](hero.png)

## Overview

BlazePose GHUM Heavy 3D finds 33 body landmarks in a crop of one person.
Use it for fitness feedback, gesture analysis or markerless motion capture.
It returns a pose score, landmark positions and visibility in the crop, 3D
coordinates in meters relative to the hips, and a person mask. Your
application must crop each person first.

## Inputs

One 256×256×3 (height, width, channel) RGB image with values from 0 to 1.

Preprocessing:

1. Take a square centered on the person's box, its side 1.65 times the box's longer side.
2. Fill the parts of the square outside the image by repeating the image's edge pixels.
3. Resize it to 256×256 bilinearly. Input pixel (u, v) samples image point (left + u × s / 256, top + v × s / 256), where (left, top) is the square's top left corner and s its side.
4. Divide by 255.

## Outputs

| Output | Size | Holds |
|---|---|---|
| `Identity` | 195 | 39 records of x, y, z, a visibility logit, and a landmark presence logit |
| `Identity_1` | 1 | the probability of a person in the crop |
| `Identity_2` | 256×256×1 | a mask logit per input pixel |
| `Identity_3` | 64×64×39 | a logit heatmap per record |
| `Identity_4` | 117 | 39 records of x, y, and z in meters from the hip midpoint |

Postprocessing:

1. Keep the crop when `Identity_1` is above 0.5.
2. Keep the first 33 records of `Identity`, `Identity_3` and `Identity_4`.
3. Apply a sigmoid to the visibility, landmark presence, mask and heatmap logits.
4. Around each landmark's cell (x / 4, y / 4), truncated, take the 7×7 cells inside its heatmap. If one reaches 0.5, set x and y to 4 times their probability-weighted mean position. Skip landmarks whose cell is outside.
5. Map input pixels to the image: x to left + x × s / 256, y to top + y × s / 256, and z to z × s / 256. z is depth from the hip midpoint, smaller nearer the camera.

Landmarks, the person's left side first in each pair:

- 0: nose
- 1–3: left eye inner, center, outer
- 4–6: right eye inner, center, outer
- 7–8: ears
- 9–10: mouth corners
- 11–12: shoulders
- 13–14: elbows
- 15–16: wrists
- 17–18: pinkies
- 19–20: index fingers
- 21–22: thumbs
- 23–24: hips
- 25–26: knees
- 27–28: ankles
- 29–30: heels
- 31–32: foot tips

## Building applications

Run the package with the [Neat Model API](https://developer.sima.ai/software/develop-apps/development-workflow/model).
For complete applications, start from the [Neat example apps](https://developer.sima.ai/examples).
