# BlazePose GHUM Heavy 3D

![BlazePose GHUM Heavy 3D model hero](hero.png)

## Overview

BlazePose GHUM Heavy 3D finds 33 body landmarks of one person, from the face to
the feet, in an image crop around that person. Use it for fitness and yoga form
feedback, gesture and activity analysis, or markerless motion capture. It
returns each landmark's position in the image with a visibility score, a score
that the crop holds a person, and the same landmarks in 3D, in metres around
the hips. It does not find people: your application first finds each person,
for example with a person detector, and crops around them.

## Inputs

One 256×256×3 (height, width, channel) RGB image with values from 0 to 1.

Preprocessing:

1. Take a square centred on the person's box, its side 1.25 times the box's longer side.
2. Fill the parts of the square outside the image by repeating the image's edge pixels.
3. Resize the square to 256×256 with bilinear resampling.
4. Divide by 255.

## Outputs

| Output | Size | Holds |
|---|---|---|
| `Identity` | 195 | 39 records of x and y in crop pixels, z (depth from the hip midpoint, on about the scale of x), a visibility logit, and a presence logit |
| `Identity_1` | 1 | the probability that the crop holds a person |
| `Identity_4` | 117 | 39 records of x, y, and z in metres from the hip midpoint |

Postprocessing:

1. Keep the crop when `Identity_1` is at least 0.5.
2. Keep the first 33 records of `Identity` and `Identity_4`. The rest only help place the next frame's crop.
3. Apply a sigmoid to the visibility and presence logits.
4. For a square of side s with its top left corner at (left, top), a landmark is at left + x × s / 256 and top + y × s / 256. If you rotated the square, rotate the landmark back around the square's centre by the same angle.
5. If you rotated the square, rotate the world landmarks back by the same angle.

The landmarks, with the person's left side first in each pair, are: 0 nose;
1–3 left eye inner, center, outer; 4–6 right eye inner, center, outer; 7–8
ears; 9–10 mouth corners; 11–12 shoulders; 13–14 elbows; 15–16 wrists; 17–18
pinkies; 19–20 index fingers; 21–22 thumbs; 23–24 hips; 25–26 knees; 27–28
ankles; 29–30 heels; 31–32 foot tips.

## Building applications

Run the package with the [Neat Model
API](https://developer.sima.ai/software/develop-apps/development-workflow/model).
For complete applications, start from the [Neat example
apps](https://developer.sima.ai/examples).
