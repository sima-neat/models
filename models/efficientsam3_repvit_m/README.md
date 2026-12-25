# EfficientSAM3 RepViT-M

![EfficientSAM3 RepViT-M model hero](hero.png)

## Overview

EfficientSAM3 RepViT-M finds every object a short text prompt names, such as "dog" or "traffic light", and returns a box, a mask, and a score for each. Use it to label images, count objects, or cut them out without training on a fixed class list. Each run answers one prompt for one image. Encode a prompt once and reuse it for every image.

This is not the released EfficientSAM3 network. It uses SAM 3's text encoder instead of the release's MobileCLIP-S0, and a 48×48 image grid instead of 72×72, so its results differ from the original's. Its boxes are slightly less accurate, mostly because of the smaller grid.

## Inputs

| Input | Size | Holds |
|---|---|---|
| `token_one_hot` | 1×16×49408 | one prompt, one row per token |
| `pixel_values` | 1008×1008×3 (height, width, channel) | one RGB image with values from −1 to 1 |

Text preprocessing, once per prompt:

1. Tokenize the prompt with the package's `tokenizer/tokenizer.json`, which adds the start token 49406 and the end token 49407. The prompt must fit in 16 tokens with both.
2. Set row i to one at token i's ID and to zero elsewhere. Leave the remaining rows zero.

Image preprocessing:

1. Resize to 1008×1008 with bilinear resampling, without keeping the aspect ratio.
2. Divide by 127.5 and subtract 1.

## Between the components

The text encoder returns `text_features`, 16 rows of 256 values. Build the image model's second input, `text`, 1×17×256, and keep it for every image:

1. Copy the text features into rows 0 to 15.
2. In row 16, set the first n values to one for a prompt of n tokens, start and end included, and the rest to zero.

## Outputs

| Output | Size | Holds |
|---|---|---|
| `detections` | 200×6 | x1, y1, x2, y2 in 1008×1008 input pixels, the score, and a zero |
| `mask_logits` | 192×192×200 (height, width, detection) | one mask per detection |

Postprocessing:

1. Keep the detections that score at least 0.5.
2. Multiply x1 and x2 by the image width divided by 1008, and y1 and y2 by the image height divided by 1008.
3. Resize each kept mask to the image size with bilinear resampling.
4. The object covers the pixels whose value is above zero.

## Building applications

Run the package with the [Neat Model API](https://developer.sima.ai/software/develop-apps/development-workflow/model). For complete applications, start from the [Neat example apps](https://developer.sima.ai/examples).
