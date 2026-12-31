# π0.5 LIBERO

![π0.5 LIBERO model hero](hero.png)

## Overview

π0.5 LIBERO controls a robot arm. From two camera images, the arm's state, and a task such as "open the top drawer", it plans the next 50 movements. It is trained on simulated LIBERO tabletop tasks with a Franka Panda arm, so other robots or cameras need fine-tuning. Your application updates the actions on the CPU after each denoising run.

## Inputs

Upright RGB images from the scene and wrist cameras, an instruction, and 8 state values: the gripper's position (3), axis-angle orientation (3), and finger positions (2). The named files are in the package's `policy/` folder.

Preprocessing:

1. Fit each image into 224×224×3 (height, width, channel), center it on black, and map 0–255 to -1–1.
2. Normalize the state: (state − `state_mean`) / (`state_std` + 1e-8), from `normalization.npz`.
3. Replace each value by its bin, 0 to 255, of 256 equal bins from -1 to 1. Smaller values give -1, larger ones 255.
4. Trim the instruction and turn underscores and new lines into spaces. Write `Task: <instruction>, State: <8 numbers, separated by spaces>;`, a new line, and `Action: `. Tokenize with `tokenizer.json`, start with `<bos>`, and keep 200 tokens.
5. Read each token's BF16 row in `token_embeddings.npy`, multiply it by √2048, and pad to 208 rows with zeros.
6. Used tokens: 512 image tokens plus the prompt's. In `prefix_mask` (720 values), set those to 0, others to -10000.

## Between the components

1. Run `vision` on each image, then `llm` on both results, the prompt, and `prefix_mask`.
2. For position p = used tokens + 0 to 49, set `action_rotary` to the cosines, then the sines, of p × 10000^(−i/128), i = 0 to 127.
3. Start the actions as 50×32 random normal values.
4. For k = 0 to 9, run `action_expert` on the actions, row k of `time_modulation.npy`, `action_rotary`, `prefix_keys`, `prefix_mask`, and `prefix_values`. Subtract `velocity` / 10 from the actions.

## Outputs

| Output | Shape | Meaning |
|---|---|---|
| `velocity` | 50 rows of 32 values | direction from actions to noise |

Postprocessing:

1. After the tenth run, keep each row's first 7 values.
2. Multiply by `action_std` and add `action_mean`.
3. Values 1–3 move the gripper, 4–6 turn it, and 7 opens (-1) or closes (1) it.
4. Execute the first 10 actions, as LeRobot's LIBERO evaluation does, then send another request.

## Building applications

Run the package with the [Neat Model API](https://developer.sima.ai/software/develop-apps/development-workflow/model). For complete applications, start from the [Neat example apps](https://developer.sima.ai/examples).
