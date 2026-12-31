"""Measure how far OpenFlyV2's waypoints are from recorded flights on a DevKit.

See docs/getting-started.md for environment setup. Evaluation protocol:
- Data: OpenFlyV2-130K's flights in env_airsim_18, one flight per sample, drawn by subset.sample when --limit is set.
  Frames are cropped from 896 x 896 to 896 x 504, the 16:9 shape the package takes.
- Prediction: every 12 steps the policy reads the recorded frame, position and instruction, and the recorded waypoints
  flown since the last request, and predicts the next 12. The drone never flies the prediction, so an error does not
  change what the policy sees next.
- Metrics: the mean absolute and mean squared error over a flight's steps and 4 waypoint values, in meters and the stop
  value, averaged over the flights.
- Deviations: the authors train on whole square frames, and the crop drops 44% of their height. The memory takes the
  image nearest to an event's end, because the policy sees one frame per request. The noise that denoising starts from
  is seeded per flight, so every run repeats the same predictions.
- Limit: these flights are the training data, so the errors do not show how the policy flies elsewhere.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from inference import Flight, OpenflyV2
from model_inputs import subset
from model_inputs.package import model_package, runtime_directory
from model_report.accuracy import log_progress, parse_accuracy_args, parse_mpks, save_accuracy_report
from utils.accuracy_helpers import RecordedFlight, RecordedFlights

ENVIRONMENT, SPLIT = "env_airsim_18", "train"


def load_dataset(dataset: Path, limit: int | None) -> tuple[RecordedFlights, list[int], int]:
    recorded = RecordedFlights(dataset / ENVIRONMENT)
    flights = list(range(len(recorded)))
    return recorded, subset.sample(flights, limit), len(flights)


def predict(policy: OpenflyV2, recorded: RecordedFlight) -> np.ndarray:
    """The waypoints predicted for every step of a flight. Requests run one at a time, as on a drone."""
    rng = np.random.default_rng(0)
    horizon, steps = policy.ACTION_HORIZON, len(recorded.waypoints)
    flight, answers = Flight(), []
    for step, frame in recorded.frames(range(0, steps, horizon)).items():
        answers.append(
            policy.infer(
                frame,
                recorded.states[step],
                recorded.instruction,
                flight,
                flown_waypoints=recorded.waypoints[max(step - horizon, 0) : step],
                noise=rng.standard_normal((horizon, policy.ACTION_VALUES)),
            )
        )
    return np.concatenate(answers)[:steps]


def evaluate(policy: OpenflyV2, recorded: RecordedFlights, flights: list[int]) -> dict[str, float]:
    started = time.monotonic()
    absolute, squared = [], []
    for index in flights:
        flight = recorded[index]
        error = predict(policy, flight) - flight.waypoints
        absolute.append(np.abs(error).mean())
        squared.append(np.square(error).mean())
        log_progress(len(absolute), len(flights), started, every=10, unit="flights")
    return {"action_mae": float(np.mean(absolute)), "action_mse": float(np.mean(squared))}


def main(argv: list[str] | None = None) -> int:
    args = parse_accuracy_args(__doc__, argv)
    mpks = parse_mpks(args.mpk, OpenflyV2.COMPONENTS)
    policy_files = runtime_directory(
        mpks["vision"], args.resources, component="vision", folder="policy", marker="normalization.npz"
    )
    recorded, flights, available = load_dataset(args.dataset_dir, args.limit)

    with (
        model_package("openfly_v2", mpks, {"policy": policy_files}) as model_package_dir,
        OpenflyV2(model_package_dir, environment=ENVIRONMENT) as policy,
    ):
        metrics = evaluate(policy, recorded, flights)

    save_accuracy_report(
        args.output,
        args.dataset_id,
        metrics,
        split=SPLIT,
        evaluated_samples=len(flights),
        available_samples=available,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
