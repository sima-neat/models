# SegFormer-B0

![SegFormer-B0 model hero](hero.png)

## Overview

SegFormer-B0 labels every pixel of a scene with one of the 150 ADE20K classes,
such as wall, sky, floor, tree, person, and car. Use it to find free floor for a
robot, to separate road, sky, and buildings in outdoor scenes, or to replace a
background. It returns a class index from 0 to 149 for each pixel and does not
tell separate objects of the same class apart.

## Inputs

One 512×512×3 (height, width, channel) RGB image, normalized with the ImageNet mean and standard deviation.

Preprocessing:

1. Stretch to 512×512 with bilinear resampling, without padding or cropping.
2. Divide by 255.
3. Subtract (0.485, 0.456, 0.406) and divide by (0.229, 0.224, 0.225), per channel.

## Outputs

`logits` holds 150 class scores for each cell of a 128×128 grid.

Postprocessing:

1. Resize `logits` bilinearly to the output width and height, such as 1280×720.
2. At each pixel, take the index of the highest score, from 0 to 149, as an 8-bit unsigned integer.
3. To fit the class map to another size, such as the original image, resize it with nearest-neighbor sampling so that class indices are not blended.

Class index i is class i of the standard 150-class ADE20K scene-parsing order, from 0 wall, 1 building, 2 sky, and 3 floor to 149 flag.

## Building applications

Run the package with the [Neat Model
API](https://developer.sima.ai/software/develop-apps/development-workflow/model).
For complete applications, start from the [Neat example
apps](https://developer.sima.ai/examples).
