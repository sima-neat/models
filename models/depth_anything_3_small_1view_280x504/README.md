# Depth Anything 3 Small 504×280

![Depth Anything 3 Small 504×280 model hero](hero.png)

## Overview

Depth Anything 3 Small estimates how far away every pixel of an image is, from a
single camera view. Use it for obstacle avoidance, scene understanding, or
separating near surfaces from far ones. It returns a depth map and a matching
confidence map that marks uncertain regions. The depth is relative: the values
are not meters. This package takes one 280×504 image at a time, which suits a
16:9 camera, and needs no camera pose, focal length, or second view. It does not
return the camera pose or the rays of the original model.

## Inputs

One 280×504×3 (height, width, channel) RGB image, normalized with the ImageNet mean and standard deviation.

Preprocessing:

1. Resize, keeping the aspect ratio, until the image covers 280×504. Use area interpolation when shrinking and bicubic when enlarging.
2. Crop the center 280×504.
3. Divide by 255.
4. Subtract (0.485, 0.456, 0.406) and divide by (0.229, 0.224, 0.225).

## Outputs

| Output | Size | Holds |
|---|---|---|
| `depth` | 280×504 values | relative depth, larger for farther points and not in meters |
| `depth_conf` | 280×504 values | confidence: larger is more certain |

Postprocessing:

1. Reshape `depth` and `depth_conf` to 280×504 each.
2. To read an image pixel, apply the resize scale and crop offset from preprocessing, and take the output pixel that contains it.
3. For metric depth, fit a scale s and an offset t so that s / value + t matches 1 / distance at points of known distance, such as from a depth sensor.
4. Take each pixel's distance as 1 / (s / value + t), capped at the farthest distance your scene can contain.

## Building applications

Run the package with the [Neat Model API](https://developer.sima.ai/software/develop-apps/development-workflow/model). For complete applications, start from the [Neat example apps](https://developer.sima.ai/examples).
