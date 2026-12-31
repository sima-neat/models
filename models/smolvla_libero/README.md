# SmolVLA LIBERO

![SmolVLA LIBERO model hero](hero.png)

## Overview

SmolVLA LIBERO controls a robot arm. From two camera views, the arm's state and a task instruction such as "put the white mug on the left plate", it plans the arm's next 50 movements. It is trained on the LIBERO tabletop tasks with a simulated Franka Panda arm. Other robots, cameras or scenes need fine-tuning.

## Inputs

The package's `policy/` folder holds the tokenizer, token embeddings and statistics.

| Input | Values |
|---|---|
| Camera images | RGB, 0 to 255, scene camera first, then wrist camera. LIBERO's images are turned by 180 degrees. |
| State | end effector position (3) and orientation (3), then two gripper finger positions |
| Instruction | the task in plain English |

Preprocessing:

1. Pad each image with 0 on the left and top to a square. Resize it to 512×512×3 (height, width, channel), bilinear. Scale to [-1, 1].
2. Run `vision` on each image for 64 rows of 960 values.
3. Add a line break to the instruction, tokenize it, keep the last 48 tokens, and look each one up in `token_embeddings.npy`. Fill up to 48 rows with 0.
4. Subtract `state_mean`, divide by `state_std` + 1e-8, and pad with 0 to 32 values.
5. `prefix_mask` holds 192 values: 0 for the image tokens, the instruction's own tokens and the state token (the 177th value), -10,000 elsewhere.
6. Number the tokens that are not padding from 0. `prefix_rotary` holds the 32 cosines, then the 32 sines, of position × 10000^(−i/32).
7. Run `llm` for eight `prefix_key_values` of 20×177×64 (row, token, channel): two layers of 5 key rows, then 5 value rows.

## Between the components

1. Start from 50×32 random normal values. Repeat steps 2 to 4 for k = 0 to 9.
2. Set `time_embedding` to the 360 sines, then the 360 cosines, of 2π × (1 − k/10) / p, where p runs geometrically from 0.004 to 4.
3. Run `action_expert`. `action_rotary` continues the token numbers for the 50 actions.
4. Subtract `velocity` / 10 from the values.

## Outputs

50 actions of 7 values: the change of the end effector's position (3) and orientation (3), then the gripper, -1 to open and 1 to close.

Postprocessing:

1. Keep the first 7 of the 32 values. Multiply by `action_std` and add `action_mean`.
2. Execute the first 10 actions, one per step, then request again.

## Building applications

Run the package with the [Neat Model API](https://developer.sima.ai/software/develop-apps/development-workflow/model). For complete applications, start from the [Neat example apps](https://developer.sima.ai/examples).
