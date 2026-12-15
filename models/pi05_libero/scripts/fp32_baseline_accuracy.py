"""Score the FP32 π0.5 LIBERO checkpoint on the same LIBERO episodes, as accuracy.py scores the compiled policy.

Usage, on the simulator host after setup.sh, with a PyTorch build that sees the GPU in the host's environment:
    POLICY_HOST=127.0.0.1 POLICY_PORT=<port> PYTHONPATH=tools \
    python fp32_baseline_accuracy.py --dataset libero-lerobot=<extracted dataset> --output <directory> \
    --tokenizer <folder> [--limit <episodes>] [--save-requests <folder>]

then tools/simulator_hosts/lerobot_libero/serve.py with the same POLICY_HOST and POLICY_PORT. It takes the DevKit's
place: it loads the pinned FP32 checkpoint, lerobot/pi05_libero_finetuned_v044 at 7152f13e, serves the simulator
host, sends the same hello, and answers each request with the checkpoint, run by LeRobot with its own pre- and
post-processors and the same per-request noise as accuracy.py. It writes fp32-baseline.json and episodes.jsonl, which
the host saves too.
The checkpoint's preprocessor names the PaliGemma tokenizer by its Hugging Face repository, which asks each user to
accept Google's terms before a download; `--tokenizer` gives the devkit folder of a compiled package instead. It holds
the tokenizer.json and tokenizer_config.json the compiler converts from the tokenizer.model that model.yaml pins,
Google's public release of the same tokenizer, and they tokenize as the package does.
Population, draw, records and score come from accuracy.py, so only the policy differs from the DevKit measurement.
`--save-requests` also saves each request with the FP32 actions, which accuracy.py --feeding-proof reads on the
DevKit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import accuracy
import numpy as np
from model_inputs import closed_loop, subset
from model_report import log

CHECKPOINT = "lerobot/pi05_libero_finetuned_v044"
REVISION = "7152f13e34c6c115d808aea0e5d08aca74eac14b"


class Fp32Policy:
    """The checkpoint in FP32 on the GPU when there is one, with LeRobot's pre- and post-processors."""

    def __init__(self, tokenizer: Path) -> None:
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        config = PreTrainedConfig.from_pretrained(CHECKPOINT, revision=REVISION)
        # The checkpoint's configuration runs the policy in BF16; the baseline computes in FP32.
        config.dtype = torch.float32
        # The checkpoint's configuration also compiles the model with max-autotune, which takes minutes on the first
        # request, longer than the simulator host waits for an answer; eager mode computes the same actions.
        config.compile_model = False
        self.policy = PI05Policy.from_pretrained(CHECKPOINT, config=config, revision=REVISION).to(self.device).eval()
        self.policy.config.device = self.device
        self.preprocess, self.postprocess = make_pre_post_processors(
            self.policy.config, pretrained_path=CHECKPOINT, pretrained_revision=REVISION,
            preprocessor_overrides={"device_processor": {"device": self.device},
                                    "tokenizer_processor": {"tokenizer_name": str(tokenizer)}},
        )

    def act(self, images: list[np.ndarray], state: np.ndarray, instruction: str, noise: np.ndarray) -> np.ndarray:
        torch = self.torch
        batch = {name: torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)[None].float() / 255.0
                 for name, image in zip(accuracy.CAMERAS, images, strict=True)}
        batch["observation.state"] = torch.from_numpy(np.array(state, dtype=np.float32))[None]
        batch["task"] = [instruction]
        self.policy.reset()  # each request is a fresh chunk, as on the DevKit
        with torch.no_grad():
            chunk = self.policy.predict_action_chunk(
                self.preprocess(batch), noise=torch.from_numpy(noise)[None].to(self.device))
            actions = self.postprocess(chunk)
        return actions[0].float().cpu().numpy()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help=f"{accuracy.DATASET}=<extracted dataset>")
    parser.add_argument("--output", type=Path, required=True, help="directory for the scores and episodes.jsonl")
    parser.add_argument("--tokenizer", type=Path, required=True,
                        help="a compiled package's devkit folder, which holds its PaliGemma tokenizer files")
    parser.add_argument("--limit", type=int, help="score the seeded sample of this many episodes")
    parser.add_argument("--save-requests", type=Path, metavar="FOLDER",
                        help="save each request with the FP32 actions for accuracy.py --feeding-proof")
    args = parser.parse_args(argv)
    dataset_id, separator, directory = args.dataset.partition("=")
    if dataset_id != accuracy.DATASET or not separator:
        parser.error(f"--dataset must be {accuracy.DATASET}=<directory>")
    manifest = (Path(directory) / accuracy.MANIFEST).read_bytes()
    address, token = closed_loop.address_from_environment()

    available = accuracy.episodes(json.loads(manifest))
    drawn = subset.sample(available, args.limit)
    policy = Fp32Policy(args.tokenizer.resolve(strict=True))
    if args.save_requests:
        args.save_requests.mkdir(parents=True, exist_ok=True)

    def answer(request: closed_loop.Request) -> dict[str, np.ndarray]:
        images = [request.arrays[name] for name in accuracy.CAMERAS]
        noise = accuracy.request_noise(request.episode["seed"], request.index)
        actions = policy.act(images, request.arrays[accuracy.STATE], request.text, noise)
        if args.save_requests:
            np.savez(args.save_requests / f"{request.id:06d}.npz", **dict(zip(accuracy.CAMERAS, images, strict=True)),
                     **{accuracy.STATE: request.arrays[accuracy.STATE]}, text=request.text, noise=noise,
                     actions=actions)
        return {"actions": actions}

    log(f"scoring the FP32 checkpoint on {len(drawn)} of {len(available)} episodes on {policy.device}")
    started = time.monotonic()

    def report(run: closed_loop.Run) -> dict[str, bytes]:
        records = accuracy.drawn_records(drawn, run.records)
        args.output.mkdir(parents=True, exist_ok=True)
        episodes_file, result_file = args.output / "episodes.jsonl", args.output / "fp32-baseline.json"
        episodes_file.write_text("".join(json.dumps(record) + "\n" for record in records))
        metrics = {name: round(value, 4) for name, value in accuracy.success_rates(records).items()}
        result = {"metrics": metrics, "evaluated_samples": len(records), "available_samples": len(available),
                  "seconds": round(time.monotonic() - started, 1), "checkpoint": f"{CHECKPOINT}@{REVISION}",
                  "manifest_sha256": hashlib.sha256(manifest).hexdigest(), "simulator_host": run.host.get("versions")}
        result_file.write_text(json.dumps(result, indent=1) + "\n")
        print(json.dumps(metrics))
        return {path.name: path.read_bytes() for path in (result_file, episodes_file)}

    closed_loop.answer_requests(address, token, accuracy.hello(drawn, manifest), answer, report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
