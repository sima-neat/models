# EfficientNet-Lite4

![EfficientNet-Lite4 model hero](hero.png)

## Overview

EfficientNet-Lite4 sorts an image into one of the 1,000 ImageNet classes, such as
animals, vehicles, and household objects. Use it to tag or sort photos, or to
check what a camera is looking at. It returns one score for each class, and your
application reports the most likely ones. It names the main subject of the image
and does not locate it.

## Inputs

One 380×380×3 (height, width, channel) RGB image, with values from −1 to 1.

Preprocessing:

1. Resize with antialiased bilinear resampling so the shorter side is 413.
2. Crop the center 380×380.
3. Divide by 255.
4. Subtract (0.5, 0.5, 0.5) from the red, green, and blue channels.
5. Divide them by (0.5, 0.5, 0.5).

## Outputs

One output, `logits`, with one score for each of the 1,000 classes.

Postprocessing:

1. Rank the logits from highest to lowest. The first class is the prediction and the first five are the top-5.
2. Apply softmax only if you need class probabilities.

Class index i is the i-th ImageNet-1k WordNet ID in sorted order, which is the standard ImageNet-1k class order.

## Building applications

Run the package with the [Neat Model
API](https://developer.sima.ai/software/develop-apps/development-workflow/model).
For complete applications, start from the [Neat example
apps](https://developer.sima.ai/examples).
