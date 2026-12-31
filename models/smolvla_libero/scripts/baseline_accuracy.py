"""Score LeRobot's FP32 SmolVLA policy on the LIBERO episodes that accuracy.py scores on a DevKit.

See docs/local-accuracy-development.md for setup. Run it beside the simulator host. The episodes, the noise and the
score come from accuracy.py. LeRobot's policy, with its own pre- and postprocessing, takes the place of the three
compiled components.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import accuracy
import numpy as np
from model_report import log
from utils.accuracy_helpers import records_of

if TYPE_CHECKING:
    from model_inputs import closed_loop

CHECKPOINT, REVISION = "lerobot/smolvla_libero", "1611e7bf8e0769ca05e39c7604fdee32a96dd82d"
# The checkpoint's own names for the two cameras, in accuracy.CAMERAS' order.
POLICY_CAMERAS = ("observation.images.camera1", "observation.images.camera2")
REFERENCE_FILE = "reference.json"


class Fp32Policy:
    """Answers with the interface of SmolvlaLibero."""

    def __init__(self) -> None:
        import torch
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.policy = SmolVLAPolicy.from_pretrained(CHECKPOINT, revision=REVISION).float().to(self.device).eval()
        self.preprocess, self.postprocess = make_pre_post_processors(
            self.policy.config,
            pretrained_path=CHECKPOINT,
            pretrained_revision=REVISION,
            preprocessor_overrides={"device_processor": {"device": self.device}},
        )

    def infer(self, images: list[np.ndarray], state: np.ndarray, instruction: str, *, noise: np.ndarray) -> np.ndarray:
        import torch

        frames = [torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)[None] / 255 for image in images]
        observation = dict(zip(POLICY_CAMERAS, frames, strict=True))
        observation["observation.state"] = torch.from_numpy(np.array(state, np.float32))[None]
        observation["task"] = [instruction]
        with torch.inference_mode():
            chunk = self.policy.predict_action_chunk(
                self.preprocess(observation), noise=torch.from_numpy(noise)[None].to(self.device)
            )
            return self.postprocess(chunk)[0].float().cpu().numpy()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help=f"{accuracy.DATASET}=<extracted dataset>")
    parser.add_argument("--output", type=Path, required=True, help=f"directory for {REFERENCE_FILE}")
    parser.add_argument("--limit", type=int, help="score the seeded sample of this many episodes")
    args = parser.parse_args(argv)
    name, _, directory = args.dataset.partition("=")
    if name != accuracy.DATASET or not directory:
        parser.error(f"--dataset must be {accuracy.DATASET}=<directory>")
    dataset_dir = Path(directory)

    episodes, available = accuracy.load_dataset(dataset_dir, args.limit)
    policy = Fp32Policy()
    log(f"scoring the FP32 policy on {len(episodes)} of {available} episodes on {policy.device}")

    def finish(run: closed_loop.Run) -> dict[str, bytes]:
        metrics = accuracy.evaluate(records_of(episodes, run.records))
        reference = {
            "metrics": metrics,
            "evaluated_samples": len(episodes),
            "available_samples": available,
            "conditions": f"FP32 {CHECKPOINT}@{REVISION} with LeRobot on {policy.device}",
        }
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / REFERENCE_FILE).write_text(json.dumps(reference, indent=2) + "\n", encoding="utf-8")
        json.dump(metrics, sys.stdout)
        return {REFERENCE_FILE: (args.output / REFERENCE_FILE).read_bytes()}

    accuracy.predict(policy, episodes, dataset_dir, finish)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
