# YOLOE-26m-seg

![YOLOE-26m-seg model hero](hero.png)

## Overview

YOLOE-26m-seg finds objects named in text or like one marked in an image,
returning a box, class, score, and mask for each. Use it to cut out or measure
objects beyond a fixed class list. Prompts are scored alone, but each location
keeps only its best-scoring prompt, so close names compete.

## Inputs

| Input | Size | Holds |
|---|---|---|
| `token_embeddings` | 1×1×77×512 | one name's token vectors |
| `eos_selector` | 1×1×77×1 | one-hot at the end-of-text token, ID 49407 |
| `images` | 640×640×3 (height, width, channel) | one RGB image, values 0 to 1 |
| `region_mask` | 80×80×1 | one example region |

Text preprocessing, per name:

1. Tokenize with `prompt_assets/tokenizer.json` into 77 tokens, start and end-of-text included, right-padded with ID 0.
2. Look up each token in `prompt_assets/token_embedding_table.npy`.

Image preprocessing:

1. Resize bilinearly so the longer side is 640.
2. Center it on a 640×640 gray (114, 114, 114) frame.
3. Divide by 255.
4. Clip an example's box to the image, resize and center it alike, and divide by 8.
5. Set to one each `region_mask` cell whose top-left corner lies in the box; along an axis with none, the cell holding it.

## Between the components

1. Encode each name, or example image and `region_mask`, once into a 512-value `class_embedding`.
2. Put up to 80 distinct prompts' vectors in `text_embeddings`, 1×80×512, and ones in `prompt_mask`, 1×80, at their slots; zeros elsewhere.

## Outputs

| Output | Grid | Per cell |
|---|---|---|
| `bbox_0` to `bbox_2` | 80×80, 40×40, 20×20 (stride 8, 16, 32) | left, top, right, bottom edge distances, in cells |
| `class_logit_0` to `class_logit_2` | same | one logit per slot |
| `mask_coeff_0` to `mask_coeff_2` | same | 32 mask coefficients |
| `mask_proto` | 160×160 | 32 mask patterns |

Postprocessing:

[BoxDecode](https://developer.sima.ai/software/reference/boxdecode_decode_types) with decode type `YoloV26Seg` runs steps 1 to 4:

1. Corners are the cell center (c + 0.5, r + 0.5) minus (left, top) and plus (right, bottom), times the stride.
2. Keep each cell's best class if its sigmoid is at least 0.001.
3. Keep the 300 best boxes, dropping any above IoU 0.7 with a better same-class box.
4. Masks are 255×sigmoid(coefficients·patterns) in the box, else 0.
5. Remove the padding, divide by the resize scale, round, and clip to the image.
6. Resize masks bilinearly to the image; keep values above 127 in the box.

The original model keeps scores above 0.25, suppressing cross-class overlaps
at IoU 0.5. Class index i is slot i.

## Building applications

Run the package with the [Neat Model API](https://developer.sima.ai/software/develop-apps/development-workflow/model).
For complete applications, start from the [Neat example apps](https://developer.sima.ai/examples).
