# GR00T N1.7 LIBERO Object

![GR00T N1.7 LIBERO Object model hero](hero.png)

## Overview

GR00T N1.7 LIBERO Object plans the next movements of a robot arm from two camera images, the arm's state and an instruction such as "pick up the milk and place it in the basket". Use it for tabletop picking, or fine-tune it for your own robot. Each request returns 16 actions to execute in order. It is trained on the ten LIBERO Object tasks with a simulated Franka Panda arm, so other robots, cameras or scenes need fine-tuning first. Built on NVIDIA Cosmos.

## Inputs

| Input | Size |
|---|---|
| Scene image, wrist image | 256×256×3 (height, width, channel) RGB, 0 to 255 |
| State | 8 values: gripper position (3), axis-angle orientation (3), finger positions (2) |
| Instruction | up to 71 tokens |
| Noise | 40 rows of 132 standard normal values |

Preprocessing:

1. Turn LIBERO's camera images by 180 degrees.
2. Crop the central 243×243, resize to 256×256 with area resampling, divide by 127.5, subtract 1.
3. Lowercase the instruction, remove punctuation, and tokenize `<|im_start|>user\n<|vision_start|><|vision_end|><|vision_start|><|vision_end|>{instruction}<|im_end|>\n` with `tokenizer.json`. Look up the tokens' rows in `token_embeddings.npy`, whose integers are the upper 16 bits of float32 values, and zero-pad to 80 rows.
4. Set the text mask to 0 for tokens and -10,000 for padding.
5. Scale the state to 2 × (value - low) / (high - low) - 1 with `normalization.npz` and clip to -1 to 1.

## Between the components

Pass a component its inputs in this order.

1. Run `vision` on each image. It returns image tokens and the features of three layers, each 64 rows of 2,048 values.
2. Run `llm` on both images' tokens, text, both images' features layer by layer, and mask. It returns eight tensors for `action_expert`.
3. Start with the noise as actions. Four times, run `action_expert` on state, actions, the next entry of `step_modulation.npy`, the first `llm` output, mask, then the other outputs, and add a quarter of its velocity to the actions.

## Outputs

40 rows of 132 scaled values, of which LIBERO uses 16 rows of 7.

Postprocessing:

1. Take the first 16 rows and 7 values, and clip them to -1 to 1.
2. Scale to (value + 1) / 2 × (high - low) + low with `normalization.npz`.
3. Values 1 to 6 move and turn the gripper. Value 7 above 0.5 opens it.
4. Execute 8 actions, then send a new request.

## Building applications

Run the package with the [Neat Model API](https://developer.sima.ai/software/develop-apps/development-workflow/model).
For complete applications, start from the [Neat example apps](https://developer.sima.ai/examples).
