# ACT ALOHA Transfer Cube

![ACT ALOHA Transfer Cube model hero](hero.png)

## Overview

ACT ALOHA Transfer Cube controls two robot arms: from one overhead camera view and the joint positions of both arms, it plans their next movements to pick up a cube with one arm and hand it to the other. Use it to run a bimanual pick-and-hand-over policy, or as a starting point for an ACT policy trained on your own robot. Each request returns a chunk of 100 joint targets. It was trained in the gym-aloha simulator, so a real robot, camera or scene needs training first. Task success is not measured here yet; the authors report 83.0 % over 500 simulated episodes.

## Inputs

| Input | Size | Holds |
| --- | --- | --- |
| `image` | 1×480×640×3 | The overhead camera frame, RGB, channels last, pixel values from 0 to 255 as float32 |
| `state` | 1×1×1×14 | The joint positions of both arms in radians, with each gripper's opening, in the training dataset's `observation.state` order: the left arm's six joints and gripper, then the right arm's |

Preprocessing:

1. Convert the uint8 camera frame to float32 without scaling. The package normalizes the frame and the state with the training statistics.

## Outputs

| Output | Size | Holds |
| --- | --- | --- |
| `actions` | 1×1×100×14 | 100 joint targets, one per control step at 50 steps per second, each in the order of `state` |

Postprocessing:

1. Execute the 100 targets in order, one per control step, as the policy's configuration sets.
2. Send a new request with a fresh camera frame and state.

The authors' 83.0 % success rate comes from the [model card](https://huggingface.co/lerobot/act_aloha_sim_transfer_cube_human/blob/27aff44aa5fdde6442ecfbb38cfa41d6a8edbd4f/README.md): 500 episodes of gym-aloha's `AlohaTransferCube-v0`, evaluated with LeRobot.

## Building applications

Run the package with the [Neat Model API](https://developer.sima.ai/software/develop-apps/development-workflow/model).
For complete applications, start from the [Neat example apps](https://developer.sima.ai/examples).
