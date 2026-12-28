# YOLOE-26n-seg-pf

![YOLOE-26n-seg-pf model hero](hero.png)

## Overview

YOLOE-26n-seg-pf finds and outlines the objects in an image without being told what to look for, naming each with
one of 4585 built-in names, from everyday objects to scenes and materials. Use it to tag photos, survey what a
camera sees, or cut out objects outside any fixed class list. It returns a box, a name, a score, and a mask for each
object. Close names merge: a goat can come back as another animal. The application scores each proposed cell's class
features against the 4585 names on the CPU, a matrix product that needs an optimized BLAS library.

## Inputs

One 640×640×3 (height, width, channel) RGB image, values 0 to 1.

Preprocessing:

1. Resize bilinearly so the longer side is 640.
2. Center it on a 640×640 gray (114, 114, 114) frame.
3. Divide by 255.

## Outputs

| Output | Grid | Per cell |
|---|---|---|
| `bbox_0` to `bbox_2` | 80×80, 40×40, 20×20 (stride 8, 16, 32) | left, top, right, bottom edge distances, in cells |
| `proposal_logit_0`, `proposal_logit_1` | 80×80, 40×40 | one object logit |
| `class_feature_0`, `class_feature_1` | 80×80, 40×40 | class features, one per row of `weight_0` |
| `class_logit_2` | 20×20 | one logit per name |
| `mask_coeff_0` to `mask_coeff_2` | 80×80, 40×40, 20×20 | 32 mask coefficients |
| `mask_proto` | 160×160 | 32 mask patterns |

Postprocessing:

1. At strides 8 and 16, keep the cells whose object sigmoid is above 0.001, and score their names as features·`weight_0` + `bias_0` (`weight_1`, `bias_1` at stride 16) from `model/vocabulary.npz`. At stride 32, every cell's name logits are `class_logit_2`.
2. Keep each cell's best name if its sigmoid is above 0.25.
3. Corners are the cell center (c + 0.5, r + 0.5) minus (left, top) and plus (right, bottom), times the stride.
4. Keep the 300 best boxes, dropping any above IoU 0.5 with a better box, whatever its name.
5. Masks are 255×sigmoid(coefficients·patterns).
6. Remove the padding, divide by the resize scale, round up to whole pixels, and clip to the image.
7. Resize masks bilinearly to the image; keep values above 127 in the box, and drop boxes whose mask is empty.

Name index i is `names[i]` in `model/vocabulary.npz`.

## Building applications

Run the package with the [Neat Model API](https://developer.sima.ai/software/develop-apps/development-workflow/model).
For complete applications, start from the [Neat example apps](https://developer.sima.ai/examples).
