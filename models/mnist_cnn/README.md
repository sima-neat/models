# MNIST CNN

![MNIST CNN model hero](hero.png)

## Overview

MNIST CNN recognizes one handwritten digit, 0 to 9, in an image cropped to that digit.
Use it to read digits from forms, meter sheets, or a touch screen, or as a first
small model to try on the board. It returns one score for each digit, and your
application reports the highest. It does not find digits in a larger image, so
crop each one first. It has no class for "not a digit", so any image gets one.

## Inputs

One input, `Input3`: a 28×28×1 (height, width, channel) grayscale image of one digit, white on black, with values from 0 to 1.

Preprocessing:

1. Crop a square around one digit, with a margin of about a fifth of the digit's height on each side.
2. Convert the crop to grayscale.
3. Invert it if the digit is darker than its background.
4. Resize it to 28×28, averaging the pixels it merges.
5. Divide by 255.

## Outputs

One output, `Plus214_Output_0`, with one score for each of the 10 digits.

Postprocessing:

1. Take the index of the highest score. Index i is the digit i.
2. Apply softmax only if you need a probability.

## Building applications

Run the package with the [Neat Model
API](https://developer.sima.ai/software/develop-apps/development-workflow/model).
For complete applications, start from the [Neat example
apps](https://developer.sima.ai/examples).
