# OpenFlyV2

![OpenFlyV2 model hero](hero.png)

## Overview

OpenFlyV2 flies a drone by instruction: from the drone's front camera, its position and heading, and an instruction such as "fly to the red building and land on its roof", it plans the drone's next waypoints. Use it to navigate a drone to a described place, or to study language-guided flight in a simulator. Each request returns 12 waypoints and a stop signal that ends the flight. It is trained in simulated cities, and a package serves one of those environments and one camera size.

The weights are licensed for non-commercial use only, under CC BY-NC 4.0, so SiMa.ai offers no package: compile one from the authors' weights with this folder's recipe.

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
