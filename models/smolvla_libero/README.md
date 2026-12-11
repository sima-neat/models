# SmolVLA LIBERO

![SmolVLA LIBERO model hero](hero.png)

## Overview

SmolVLA LIBERO controls a robot arm: from two camera views, the arm's state and a task instruction such as "put the white mug on the left plate", it plans the arm's next movements. Use it to run a tabletop pick-and-place policy, to compare a learned policy with a scripted one, or as the starting point for a policy fine-tuned on your own robot. Each request returns a chunk of 50 actions for the arm to execute in order. It is trained on the LIBERO tasks with a simulated Franka Panda arm and gripper, so other robots, cameras or scenes need fine-tuning first.

## Inputs

Two camera frames, the arm's state, and an instruction.

- Camera frames: two RGB images with values from 0 to 255, the scene camera first and the wrist camera second. The policy was trained on 256×256×3 (height, width, channel) frames. The package resizes, pads and normalizes each frame as in training, so pass frames as captured.
- State: 8 values in the training dataset's `observation.state` order: the end effector's position (3) and orientation (3), then the two gripper finger positions (2).
- Instruction: the task in plain English. The package tokenizes it and keeps at most 48 tokens.

## Outputs

A chunk of 50 actions, each 7 values in the training dataset's `action` order, at the 10 Hz control rate the policy was trained at.

- Values 1 to 6: the change of the end effector's position (3) and orientation (3) for the step.
- Value 7: the gripper command, -1 to open and 1 to close.

Postprocessing:

1. Execute the actions in order, one per control step, at 10 Hz.
2. Send a new request with fresh camera frames and state before the chunk runs out.

## Building applications

Run the package with the [Neat GenAI Model API](https://developer.sima.ai/software/develop-apps/development-workflow/genai-model).
For complete applications, start from the [Neat example apps](https://developer.sima.ai/examples).
