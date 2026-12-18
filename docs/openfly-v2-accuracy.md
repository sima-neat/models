# OpenFlyV2 navigation accuracy

The Modalix DevKit completed **59 of 100** simulated flights successfully in AirSim 18.
The FP32 source model completed **55 of 100** with the same RGB input format.
On the [unseen subset](#unseen-environments-on-modalix), Modalix succeeded on **132 of 200** flights.
These are closed-loop simulations, not real flights or CI speed tests.

## Comparison on the same 100 flights

Each policy received the same instructions, start positions and goals. Its actions
determined which camera frames it saw next. A flight succeeded if it ended less than
25 m from the goal without a collision.

| Policy and input | Success rate | SPL | Oracle success | Mean final error | Collisions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Modalix `w8a16`, RGB | 59% | 58.41% | 65% | 39.33 m | 2/100 |
| GPU FP32, RGB | 55% | 54.21% | 62% | 39.33 m | 2/100 |
| GPU FP32, original preprocessing | 53% | 52.46% | 59% | 39.01 m | 2/100 |

The two RGB runs both succeeded on 47 flights and both failed on 33.
Only Modalix succeeded on 12 flights. Only the GPU succeeded on 8.
An earlier Modalix run on the same 100 flights succeeded on 55.
With this variation between runs, the difference in success rates does not
establish that one model is more accurate.

The GPU rows come from earlier runs of the source checkpoint.
The original preprocessing passes the current frame in BGR order and memory images in RGB.
Use the all-RGB GPU run for the comparison with Modalix.

Success weighted by path length (SPL) gives a successful flight less credit for a detour.
Oracle success counts flights that came within 25 m of the goal at any point.
Mean final error is the average distance to the goal at the end of a flight.

## Published results

The [OpenFlyV2 paper, section 2.4](https://arxiv.org/html/2610.39287v3#S2.SS4)
reports the following scores across **11 environments**. AirSim 18 is one of the
eight seen environments. The paper does not report a separate AirSim 18 score.
Do not subtract either published rate from the single-environment result to estimate
the effect of quantization.

| Environments in the paper | Successful flights | Success rate | Mean final error |
| --- | ---: | ---: | ---: |
| Seen in training | 506/800 | 63.25% | 32.87 m |
| Unseen in training | 154/300 | 51.33% | 37.73 m |

## Unseen environments on Modalix

The DevKit completed **132 of 200** simulated flights successfully
on the subset tested. These 200 flights are part of the 300 unseen episodes in the paper.
The published 51.33% covers all three environments. It is not a baseline for this subset.

| Scene | Successes | Success rate | SPL | Oracle success | Mean final error | Collisions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AirSim 16 | 63/100 | 63.00% | 62.65% | 73.00% | 30.13 m | 10/100 |
| UE Big City | 69/100 | 69.00% | 68.70% | 76.00% | 29.24 m | 1/100 |
| Available subset | 132/200 | 66.00% | 65.67% | 74.50% | 29.68 m | 11/200 |

The [evaluation assets](https://huggingface.co/datasets/IPEC-COMMUNITY/OpenFly_DataGen)
do not include the GS NWPU 01 simulator, its landmark point clouds or its
calibration row. Its 100 episodes are unscored, not failures.

### What changes between scenes

The learned weights stay the same. The [source processor](https://github.com/SHAILAB-IPEC/OpenFlyV2/blob/bbccf75294422cb715ab38ebabbfffb381c4f5b3/inference/policy.py#L604-L626)
sets a pixel budget. Both AirSim scenes provide 1920×1080 frames, which become
320×192 images and 60 visual tokens per frame. The [UE Big City camera](https://github.com/SHAILAB-IPEC/OpenFlyV2/blob/bbccf75294422cb715ab38ebabbfffb381c4f5b3/evaluation/env_bridge.py#L752-L762)
provides 896×896 frames. These become 256×256 images and 64 visual tokens.
The DevKit uses fixed input shapes, so UE Big City required a separate build of
the same checkpoint.

The unseen tests used the authors' [calibration procedure](https://github.com/SHAILAB-IPEC/OpenFlyV2/blob/bbccf75294422cb715ab38ebabbfffb381c4f5b3/docs/navigation.md)
and the extra rows in `openflyv2_eval_assets/calibration_extra_rows.json`.
The authors derived these rows from training trajectories in the corresponding
environments. They set the motion prior's length scale and action bounds.
The policy also uses the source model's per-environment state normalization.
AirSim 16 reused the compiled AirSim 18 graphs with these scene-specific tables.
The UE Big City results come from a complete run with a virtual display.
We excluded an earlier incomplete run after the simulator crashed.

## Test protocol

SiMa.ai used the [authors' evaluator](https://github.com/SHAILAB-IPEC/OpenFlyV2/tree/bbccf75294422cb715ab38ebabbfffb381c4f5b3/evaluation)
and all 100 episodes per tested environment in `configs/eval/fixed_test_1100.json`.
The simulator ran on a GPU host. The DevKit ran the compiled policy on full
RGB frames. The evaluator used seed 42, one denoising step, chunks of
12 waypoints and a limit of 200 steps per episode. It reset policy memory between flights.

All DevKit runs used full instructions and the same `w8a16` precision.
In AirSim 18 the instructions took 77 to 344 tokens with the
prompt template. None fits the 64-token `w8a16_it64` profile. The test did not
shorten instructions or assign this profile a success rate.

The [AeroBrain weights](https://huggingface.co/IPEC-COMMUNITY/AeroBrain)
are for non-commercial use under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
