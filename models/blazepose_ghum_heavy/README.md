# BlazePose GHUM Heavy 3D

![BlazePose GHUM Heavy 3D model hero](hero.png)

## Overview

BlazePose GHUM Heavy 3D finds 33 body landmarks in a crop of one person.
Use it for fitness feedback, gesture analysis or markerless motion capture.
It returns a pose score, landmark positions and visibility in the crop, and
3D coordinates in meters relative to the hips. Your application must locate
and crop each person first.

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
| `pose_presence_logit` | 1 | the raw score for a person in the crop, before sigmoid |
| `Identity_4` | 117 | 39 records of x, y, and z in meters from the hip midpoint |

Postprocessing:

1. Apply sigmoid to `pose_presence_logit` on the CPU in float32. Keep the crop when the resulting probability is above 0.5.
2. Keep the first 33 records of `Identity` and `Identity_4`, and drop records 33 to 38.
3. Apply a sigmoid to each landmark's visibility and landmark presence logits.
4. Map each landmark to the image: x to left + x × s / 256, y to top + y × s / 256, and z to z × s / 256. Before it, x and y are input pixels. z is depth from the hip midpoint, on about x's scale, smaller nearer the camera.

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
