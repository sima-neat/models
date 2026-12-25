# YOLOE-26m

![YOLOE-26m model hero](hero.png)

## Overview

YOLOE-26m finds objects you name in text or like one you mark in an image, and
returns a box, a class, and a score for each. Use it beyond a fixed class list,
without training. Prompts are scored alone, but each location keeps its best
one: prompted with "goat" and "dog", goats can come back as dogs.

## Inputs

| Input | Size | Holds |
|---|---|---|
| `token_embeddings` | 1×1×77×512 | one name's token vectors |
| `eos_selector` | 1×1×77×1 | one-hot at the end-of-text token |
| `images` | 640×640×3 (height, width, channel) | one RGB image with values from 0 to 1 |
| `region_mask` | 80×80×1 | one example region |

Text preprocessing, per name:

1. Tokenize with `prompt_assets/tokenizer.json` into 77 tokens, start and end-of-text included, right-padded with ID 0.
2. Look up each token in `prompt_assets/token_embedding_table.npy`.
3. Set `eos_selector` to one at the end-of-text token, ID 49407.

Image preprocessing:

1. Resize with bilinear resampling so the longer side is 640.
2. Center it on a 640×640 gray (114, 114, 114) frame.
3. Divide by 255.
4. For an example, clip its box to the image, resize and center it alike, and divide by 8.
5. Set to one each `region_mask` cell whose top-left corner lies in the box; along an axis with none, the cell holding it.

## Between the components

1. Encode each name, or example image and `region_mask`, and cache its `class_embedding`, 512 values.
2. Put up to 80 distinct prompts' vectors in `text_embeddings` slots, 1×80×512, zeros elsewhere.
3. Set `prompt_mask`, 1×80, to one for used slots, else zero.

## Outputs

| Output | Grid | Per cell |
|---|---|---|
| `bbox_0` to `bbox_2` | 80×80, 40×40, 20×20 (stride 8, 16, 32) | left, top, right, and bottom edge distances from the cell center, in cells |
| `class_logit_0` to `class_logit_2` | same | one logit per slot |

Postprocessing:

[BoxDecode](https://developer.sima.ai/software/reference/boxdecode_decode_types) with decode type `YoloV26` runs steps 1 to 3:

1. Corners are the cell center (c + 0.5, r + 0.5) minus (left, top) and plus (right, bottom), times the stride.
2. Keep each cell's best class if its sigmoid is at least 0.001.
3. Keep the 300 best boxes, dropping any above IoU 0.7 with a better same-class box.
4. Remove the padding, divide by the resize scale, and clip to the image.

The original model keeps scores above 0.25 and suppresses overlaps across
classes at IoU 0.5. Class index i is slot i.

## Building applications

Run the package with the [Neat Model API](https://developer.sima.ai/software/develop-apps/development-workflow/model).
For complete applications, start from the [Neat example apps](https://developer.sima.ai/examples).
