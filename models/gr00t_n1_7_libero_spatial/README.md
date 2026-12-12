# GR00T N1.7 LIBERO Spatial

![GR00T N1.7 LIBERO Spatial model hero](hero.png)

## Overview

GR00T N1.7 LIBERO Spatial controls a robot arm: from two camera views, the arm's state and a task instruction such as "pick up the black bowl next to the ramekin and place it on the plate", it plans the arm's next movements. Use it to run a tabletop pick-and-place policy that tells objects apart by where they stand, or as the starting point for a policy fine-tuned on your own robot. Each request returns a chunk of 16 actions for the arm to execute in order. NVIDIA fine-tuned it on the LIBERO Spatial tasks with a simulated Franka Panda arm and gripper, so other robots, cameras or scenes need fine-tuning first.

## Inputs

Two camera frames, the arm's state, and an instruction.

- Camera frames: two RGB images with values from 0 to 255, the scene camera first and the wrist camera second. The policy was fine-tuned on 256×256×3 (height, width, channel) frames, which are the LIBERO simulator's camera images turned by 180 degrees. The package crops, resizes and normalizes each frame as the checkpoint's processor does.
- State: 8 values: the end effector's position (3) and its orientation as an axis-angle vector (3), then the two gripper finger positions (2).
- Instruction: the task in plain English. The package tokenizes it and keeps at most 64 tokens.
- Noise, optional: 40×132 standard normal values where the action chunk's flow matching starts. The accuracy run draws them from each episode's seed and the request's index, so its result does not depend on how many simulator copies run.

## Outputs

A chunk of 16 actions, each 7 values, one action per control step of the LIBERO simulator, which runs 20 control steps per second.

- Values 1 to 6: the change of the end effector's position (3) and orientation (3) for the step.
- Value 7: the gripper command, near 1 to open and near 0 to close.

Postprocessing:

1. Execute the first 8 actions in order, one per control step, as NVIDIA's evaluation does.
2. Turn value 7 into the gripper's command: open above 0.5 and close below it.
3. Send a new request with fresh camera frames and state, and execute the first 8 actions of its chunk.

## Building applications

Run the package with the [Neat GenAI Model API](https://developer.sima.ai/software/develop-apps/development-workflow/genai-model).
For complete applications, start from the [Neat example apps](https://developer.sima.ai/examples).
