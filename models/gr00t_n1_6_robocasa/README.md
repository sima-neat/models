# GR00T N1.6 RoboCasa

![GR00T N1.6 RoboCasa model hero](hero.png)

## Overview

GR00T N1.6 RoboCasa controls a robot arm from camera images and a written task, such as "open the right drawer". It suits research on household manipulation in RoboCasa's simulated kitchens.

Each request returns the next 16 actions for the gripper and the mobile base. Send new images and the new robot state to continue. The model fits RoboCasa's Panda arm with three cameras. Other robots, camera positions or action formats need their own fine-tuning.

## Inputs

| Input | Size | Holds |
| --- | --- | --- |
| `image` | 252×252×3 (height, width, channel) | One RGB image, `(pixel / 255 - 0.5) / 0.5` |
| `text_embeddings` | 1×89×2048 | The padded prompt |
| `text_mask` | 1×1×112 | -10000 for padding, else 0 |
| `state` | 1×1×128 | The normalized state |
| `noisy_actions` | 1×50×128 | Gaussian noise at first |
| `step_modulation` | 1×67×1536 | One row of `step_modulation.npy` per step |

Preprocessing:

1. Take the left, right and wrist images. Center each on a black square. Resize to 256×256 by area, crop the central 243×243, resize to 256×256 by area, then to 252×252 with Pillow's bicubic filter.
2. Lowercase the instruction and remove punctuation. Append it to `<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n`. Tokenize with `tokenizer.json`.
3. Look up the tokens in `token_embeddings.npy` and pad in front to 89 rows.
4. Join gripper position (3) and rotation (4) in the base frame, fingers (2), base position (3) and rotation (4). Scale from `state_low`..`state_high` in `normalization.npz` to -1..1 and clip. A value whose range is empty becomes 0. Pad with zeros.

## Between the components

1. Run `vision` on each image.
2. Run `llm` on `text_embeddings`, the three `image_tokens` and `text_mask`.
3. Run `action_expert` four times on `state`, `noisy_actions`, the step's `step_modulation`, the first `llm` output, `text_mask` and the other seven. Add `velocity / 4` to `noisy_actions` after each run.

Pass the tensors in these orders. Each component can read the BF16 outputs of the one before it without a copy.

## Outputs

| Output | Size | Holds |
| --- | --- | --- |
| `image_tokens` | 1×81×2048 | One image |
| `text_keys_values_0` to `_24` | 1×128×112×48 | Four `llm` outputs: attention keys and values |
| `image_keys_values_2` to `_26` | 1×128×243×48 | The four others, after each text output |
| `velocity` | 1×50×128 | The change of the actions |

Postprocessing:

1. Keep the first 16 rows and 12 values of the final actions. Clip to -1..1 and scale to `action_low`..`action_high`.
2. Read each row as gripper motion (3), rotation (3), gripper closing (1), base motion (4) and control mode (1).

## Building applications

Run the package with the [Neat Model API](https://developer.sima.ai/software/develop-apps/development-workflow/model). For complete applications, start from the [Neat example apps](https://developer.sima.ai/examples).
