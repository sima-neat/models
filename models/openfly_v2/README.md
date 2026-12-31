# OpenFlyV2

![OpenFlyV2 model hero](hero.png)

## Overview

OpenFlyV2 flies a drone to a place described in words. From its camera, position and past flight, and an instruction such as "stop above the white tower", it plans the next 12 waypoints and says when to stop. Use it for inspection or search flights in simulation. Real cameras need fine-tuning.

## Inputs

An RGB frame from 16:10 to 16:9, an instruction, x, y, z, heading (radians) since takeoff, and the waypoints flown. Files are in `policy/`.

Preprocessing:

1. Resize to 192×320×3 (height, width, channel), antialiased bicubic, and map 0–255 to -1–1.
2. Scale state and waypoints to -1–1 with your environment's `state_range` and `action_range`, and clip. Zero-pad the state to 16.
3. Look up each token's row in `token_embeddings.npy`.

## Between the components

Keep this input order. Tensors are BF16.

1. Run `vision` and store its 60 rows by step number.
2. The first event is the first waypoint. End others after 40 steps, or 4 when a scaled waypoint changes by over 0.25. The next starts at that waypoint. Keep the last 12 within 240 steps.
3. Fill the 512 prefix rows: memory (76), `<|im_start|>system\nYou are an assistant proficient in drone visual language navigation.<|im_end|>\n<|im_start|>user\n<|vision_start|>`, image (60), `<|vision_end|>Instruction:{}; <|history_token|><|im_end|>\n`. Memory ends with `Recent flight memory:` and 6 rows per event, which `llm` fills. Other rows are zero, with -16384 instead of 0 in `prefix_mask`.
4. Run `llm` with prefix, each event's step weights (1 / steps) and waypoints, newest last, the 13 images nearest their starts and ends, mask, and state.
5. Take the likeliest template in `motion_prior.npz` by the first 4 `motion_logits`. Scale it by `length_scale` and the softplus of its first `motion_coefficients` value, and turn it to π times the second, both clipped. Scale it with `action_range` and add `noise_scale` × `noise_cholesky` × normal noise.
6. Run `action_expert` on state, waypoints, `action_rotary`, `keys_values_3`, mask, and `llm`'s later `keys_values`. `action_rotary` holds 32 cosines, then 32 sines, of the 13 positions after the instruction, base 10,000,000. An image takes 10.

## Outputs

| Output | Shape | Meaning |
|---|---|---|
| `velocity` | 12 × 8 | moves along x, y, z, stop, padding |

Postprocessing:

1. Subtract `velocity` from the starting waypoints, clip, and scale back.
2. Make each move in the drone's frame, then face along it.
3. Stop at the first waypoint whose stop value exceeds 0.7.

## Building applications

Run the package with the [Neat Model API](https://developer.sima.ai/software/develop-apps/development-workflow/model). For complete applications, start from the [Neat example apps](https://developer.sima.ai/examples).
