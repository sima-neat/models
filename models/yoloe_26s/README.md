# YOLOE-26s

![YOLOE-26s model hero](hero.png)

## Overview

YOLOE-26s finds the objects you name in text and returns a box, a class, and a
score for each. Use it to find objects beyond a fixed class list, without
training. Encode names once and reuse their vectors. Names are scored
alone, but each location keeps its best one: prompted with "goat" and "dog",
goats can come back as dogs.

## Inputs

| Input | Size | Holds |
|---|---|---|
| `token_embeddings` | 1×1×77×512 | one name's token vectors |
| `eos_selector` | 1×1×77×1 | one-hot at the end-of-text token |
| `images` | 640×640×3 (height, width, channel) | one RGB image with values from 0 to 1 |

Text preprocessing, per name, with the `prompt_assets` files:

1. Tokenize with `tokenizer.json` to at most 77 tokens, start and end-of-text included, and right-pad to 77 with ID 0.
2. Look each token up in `token_embedding_table.npy` to fill `token_embeddings`.
3. Set `eos_selector` to one at the end-of-text token, ID 49407.

Image preprocessing:

1. Resize with bilinear resampling so the longer side is 640.
2. Center it on a 640×640 gray (114, 114, 114) frame.
3. Divide by 255.

## Between the components

1. Cache each name's `class_embedding`, 512 values.
2. Fill `text_embeddings`, 1×80×512, with up to 80 distinct names' vectors, one per prompt slot, else zeros.
3. Set `prompt_mask`, 1×80, to one for used slots, else zero.

## Outputs

| Output | Grid | Per cell |
|---|---|---|
| `bbox_0` to `bbox_2` | 80×80, 40×40, 20×20 (stride 8, 16, 32) | distances to the left, top, right, and bottom edges, in cells |
| `class_logit_0` to `class_logit_2` | same | one logit per slot |

Postprocessing:

[BoxDecode](https://developer.sima.ai/software/reference/boxdecode_decode_types) with decode type `YoloV26` runs steps 1 to 3:

1. Corners are the cell center (c + 0.5, r + 0.5) minus (left, top) and plus (right, bottom), times the stride.
2. Apply a sigmoid, and keep each cell's best class if it scores at least 0.001.
3. Keep up to 300 boxes by score, dropping any above IoU 0.7 with a kept same-class box.
4. Remove the padding, divide by the resize scale, and clip to the image.

The original model's predictions keep scores above 0.25 and suppress
overlaps across classes at IoU 0.5. Class index i is slot i.

The text encoder and `token_embedding_table.npy` are Model Derivatives of
Apple's MobileCLIP2-B, rebuilt, extended by YOLOE's text projection, and
compiled in BF16.
Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement.

## Building applications

Run the package with the [Neat Model API](https://developer.sima.ai/software/develop-apps/development-workflow/model).
For complete applications, start from the [Neat example apps](https://developer.sima.ai/examples).
