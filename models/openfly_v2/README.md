# OpenFlyV2

![OpenFlyV2 model hero](hero.png)

## Overview

OpenFlyV2 predicts 12 waypoints and a stop signal from a drone's camera, position, heading and navigation instruction. Each build targets one environment and camera size. The weights are for non-commercial use only (CC BY-NC 4.0). Compile locally from the authors' weights. No compiled package is offered for download.

**Navigation accuracy in simulation.** [Modalix lab results](../../docs/openfly-v2-accuracy.md): **59%** (59/100) on AirSim 18 with `w8a16`, versus **55%** for FP32 on the same flights. Scene-specific configurations scored **66%** (132/200) across two unseen scenes: AirSim 16 **63%** and UE Big City **69%**. [Published results](https://arxiv.org/html/2610.39287v3#S2.SS4): **63.25%** seen (506/800) and **51.33%** unseen (154/300). The paper covers more scenes, so the rates aren't directly comparable. No score for `w8a16_it64`.

## Inputs

One camera frame, the drone's state, an instruction, and the flight so far.

- Camera frame: one RGB image of 1080×1920×3 (height, width, channel) with values from 0 to 255, the size the package is compiled for. The package crops, resizes and normalizes it as the checkpoint's processor does, and refuses a frame of another size.
- State: 4 values relative to where the flight began, in the drone's frame: the change of x, y and z, and the change of heading in radians.
- Instruction: the task in plain English. The package holds instructions up to the length it is compiled for and refuses a longer one; it never cuts an instruction.
- History: the waypoints the drone executed since the previous request. The package turns the flight so far into memory events, so clear its memory before the first request of each flight.

## Outputs

A chunk of 12 waypoints, each 4 values, in the order the drone flies them.

- Values 1 to 3: the x, y and z of the waypoint in the drone's frame, in the units of the environment's training data.
- Value 4: the stop value. A waypoint whose stop value is above 0.7 comes back with x, y and z set to 0.

Postprocessing:

1. Fly the waypoints in order with the drone's path tracker.
2. End the flight at the first waypoint whose x, y and z are all 0.
3. Otherwise send a new request with a fresh camera frame, the new state and the executed waypoints as history.

## Building applications

Run the package with the [Neat GenAI Model API](https://developer.sima.ai/software/develop-apps/development-workflow/genai-model).
For complete applications, start from the [Neat example apps](https://developer.sima.ai/examples).
