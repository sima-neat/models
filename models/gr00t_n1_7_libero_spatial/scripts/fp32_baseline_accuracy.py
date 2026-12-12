"""Score the FP32 GR00T N1.7 LIBERO Spatial checkpoint on the same LIBERO episodes, as accuracy.py scores the
compiled policy.

Usage, on the simulator host after `setup.sh <install-directory> --policy`, with the pinned files fetched by
`model-registry fetch models/gr00t_n1_7_libero_spatial` into <source folder>:
    SIMULATOR_HOST_ENDPOINT=127.0.0.1:<port> SIMULATOR_HOST_TOKEN=<token> PYTHONPATH=tools \
    <install-directory>/policy-venv/bin/python fp32_baseline_accuracy.py --source <source folder> \
    --dataset libero-gr00t=<extracted dataset> --output <directory> [--limit <episodes>] [--save-requests <folder>]

It takes the DevKit's place: it dials the simulator host started with tools/simulator_hosts/gr00t_libero/serve.py,
sends the same hello, and answers each request with NVIDIA's own policy, Isaac-GR00T's Gr00tPolicy behind the
Gr00tSimPolicyWrapper its LIBERO server uses, loaded from the pinned checkpoint, nvidia/GR00T-N1.7-LIBERO at 65854032,
on the GPU, in FP32. Population, draw, records and score come from accuracy.py, so only the policy differs from the
DevKit measurement. `--save-requests` also saves each request with the FP32 actions, which accuracy.py
--feeding-proof reads on the DevKit.

Three things differ from NVIDIA's server, each only inside this process and without a change to NVIDIA's files:

- The checkpoint names its backbone by the gated repository nvidia/Cosmos-Reason2-2B, whose weights it holds itself.
  While the policy loads, the backbone's processor is read from the pinned Qwen3-VL-2B-Instruct folder, whose files
  are the gated repository's byte for byte, and the backbone is built from that folder's configuration, with
  PyTorch's attention, before the checkpoint's weights are loaded into it.
- NVIDIA's server runs the policy in BF16: Gr00tPolicy moves the model to BF16 and casts each request to BF16. Here
  the model is moved back to FP32, and while a request runs, Gr00tPolicy's cast keeps FP32.
- NVIDIA's action head draws its flow-matching noise inside the model with torch.randn and takes no noise argument.
  While a request runs, and only then, the action head's module sees a torch whose randn returns the request's noise
  from accuracy.request_noise, as on the DevKit: it accepts one call, of shape (1, 40, 132), and fails on any other.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import accuracy
import numpy as np
from model_inputs import closed_loop, subset
from model_report import log

CHECKPOINT = "nvidia/GR00T-N1.7-LIBERO"
REVISION = "658540327860f93dd2cb9c1ed3e3b10fb792a0eb"
# The pinned folders of the model's source: the suite's checkpoint, and the backbone's configuration and tokenizer.
CHECKPOINT_FOLDER = accuracy.SUITE
BACKBONE_FOLDER = "Qwen3-VL-2B-Instruct"
GATED_BACKBONE = "nvidia/Cosmos-Reason2-2B"
EMBODIMENT = "libero_sim"
ACTIONS = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")
INSTRUCTION = "annotation.human.action.task_description"


class Fp32Policy:
    """NVIDIA's policy for this checkpoint in FP32, on the GPU when there is one."""

    def __init__(self, source: Path) -> None:
        import torch
        from gr00t.policy import gr00t_policy

        self.torch = torch
        self.gr00t_policy = gr00t_policy
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        with _backbone_from(source / BACKBONE_FOLDER):
            policy = gr00t_policy.Gr00tPolicy(embodiment_tag=EMBODIMENT, model_path=str(source / CHECKPOINT_FOLDER),
                                              device=self.device)
        policy.model.float()
        self.policy = gr00t_policy.Gr00tSimPolicyWrapper(policy, strict=True)

    def act(self, images: list[np.ndarray], state: np.ndarray, instruction: str, noise: np.ndarray) -> np.ndarray:
        """The 16 x 7 chunk in robot units for one request, as NVIDIA's server would answer it, in FP32."""
        observation = {name: image[None, None] for name, image in zip(accuracy.CAMERAS, images, strict=True)}
        for index, name in enumerate(accuracy.STATES[:-1]):
            observation[name] = state[None, None, index:index + 1]
        observation[accuracy.STATES[-1]] = state[None, None, 6:8]
        observation[INSTRUCTION] = (instruction,)
        with self.torch.no_grad(), _fp32_requests(self.gr00t_policy, self.torch), _noise(noise, self.torch) as drawn:
            action, _ = self.policy.get_action(observation)
        if drawn.calls != 1:
            raise RuntimeError(f"the action head drew noise {drawn.calls} times for one request: expected once")
        return np.concatenate([action[f"action.{name}"][0] for name in ACTIONS], axis=-1).astype(np.float32)


@contextlib.contextmanager
def _backbone_from(folder: Path) -> Iterator[None]:
    """While the policy loads, read the gated backbone's processor and configuration from the pinned folder."""
    from transformers import AutoConfig, Qwen3VLForConditionalGeneration, Qwen3VLProcessor

    read_processor = Qwen3VLProcessor.from_pretrained.__func__

    def processor(cls, name, *args, **kwargs):
        return read_processor(cls, str(folder) if str(name) == GATED_BACKBONE else name, *args, **kwargs)

    def backbone(cls, name, *args, **kwargs):
        if str(name) != GATED_BACKBONE:
            raise RuntimeError(f"the policy asked for backbone {name}: expected {GATED_BACKBONE}")
        # FP32 rules out flash attention; the checkpoint's own weights replace these after it loads.
        return cls._from_config(AutoConfig.from_pretrained(folder), attn_implementation="sdpa")

    with _replaced(Qwen3VLProcessor, "from_pretrained", classmethod(processor)), \
            _replaced(Qwen3VLForConditionalGeneration, "from_pretrained", classmethod(backbone)):
        yield


@contextlib.contextmanager
def _replaced(owner: Any, name: str, value: Any) -> Iterator[None]:
    """`owner.name` is `value` inside the block and what it was before, inherited or its own, after it."""
    own = owner.__dict__.get(name, _INHERITED)
    setattr(owner, name, value)
    try:
        yield
    finally:
        if own is _INHERITED:
            delattr(owner, name)
        else:
            setattr(owner, name, own)


_INHERITED = object()


@contextlib.contextmanager
def _fp32_requests(gr00t_policy: Any, torch: Any) -> Iterator[None]:
    """While a request runs, Gr00tPolicy's cast of the request to BF16 keeps FP32 instead."""
    cast = gr00t_policy._rec_to_dtype
    with _replaced(gr00t_policy, "_rec_to_dtype", lambda value, dtype: cast(value, torch.float32)):
        yield


class _NoiseTorch:
    """torch as the action head's module sees it during one request: randn returns the request's noise, once."""

    def __init__(self, torch: Any, noise: np.ndarray) -> None:
        self._torch, self._noise, self.calls = torch, noise, 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._torch, name)

    def randn(self, *size: Any, **options: Any) -> Any:
        shape = tuple(options.pop("size", size[0] if len(size) == 1 and not isinstance(size[0], int) else size))
        dtype, device = options.pop("dtype", None), options.pop("device", None)
        self.calls += 1
        if options or shape != (1, *self._noise.shape) or self.calls > 1:
            raise RuntimeError(f"torch.randn{shape} with {sorted(options)} (call {self.calls}): expected one call of "
                               f"shape {(1, *self._noise.shape)}")
        return self._torch.from_numpy(self._noise)[None].to(dtype=dtype, device=device)


@contextlib.contextmanager
def _noise(noise: np.ndarray, torch: Any) -> Iterator[_NoiseTorch]:
    import gr00t.model.gr00t_n1d7.gr00t_n1d7 as action_head

    drawing = _NoiseTorch(torch, noise)
    with _replaced(action_head, "torch", drawing):
        yield drawing


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True,
                        help=f"the pinned source folder, holding {CHECKPOINT_FOLDER}/ and {BACKBONE_FOLDER}/")
    parser.add_argument("--dataset", required=True, help=f"{accuracy.DATASET}=<extracted dataset>")
    parser.add_argument("--output", type=Path, required=True, help="directory for the scores and episodes.jsonl")
    parser.add_argument("--limit", type=int, help="score the seeded sample of this many episodes")
    parser.add_argument("--save-requests", type=Path, metavar="FOLDER",
                        help="save each request with the FP32 actions for accuracy.py --feeding-proof")
    args = parser.parse_args(argv)
    dataset_id, separator, directory = args.dataset.partition("=")
    if dataset_id != accuracy.DATASET or not separator:
        parser.error(f"--dataset must be {accuracy.DATASET}=<directory>")
    manifest = (Path(directory) / accuracy.MANIFEST).read_bytes()
    address, token = closed_loop.host_from_environment()

    available = accuracy.episodes(json.loads(manifest))
    drawn = subset.sample(available, args.limit)
    policy = Fp32Policy(args.source.resolve(strict=True))
    if args.save_requests:
        args.save_requests.mkdir(parents=True, exist_ok=True)

    def answer(request: closed_loop.Request) -> dict[str, np.ndarray]:
        images, state = accuracy.request_inputs(request.arrays)
        noise = accuracy.request_noise(request.episode["seed"], request.index)
        actions = policy.act(images, state, request.text, noise)
        if args.save_requests:
            np.savez(args.save_requests / f"{request.id:06d}.npz",
                     **{name: request.arrays[name] for name in (*accuracy.CAMERAS, *accuracy.STATES)},
                     text=request.text, noise=noise, actions=actions)
        return {"actions": actions}

    log(f"scoring the FP32 checkpoint on {len(drawn)} of {len(available)} episodes on {policy.device}")
    started = time.monotonic()
    run = closed_loop.answer_requests(address, token, accuracy.hello(drawn, manifest), answer)
    records = accuracy.drawn_records(drawn, run.records)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "episodes.jsonl").write_text("".join(json.dumps(record) + "\n" for record in records))
    metrics = {name: round(value, 4) for name, value in accuracy.success_rates(records).items()}
    result = {"metrics": metrics, "evaluated_samples": len(records), "available_samples": len(available),
              "seconds": round(time.monotonic() - started, 1), "checkpoint": f"{CHECKPOINT}@{REVISION}",
              "manifest_sha256": hashlib.sha256(manifest).hexdigest(), "simulator_host": run.host.get("versions")}
    (args.output / "fp32-baseline.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(metrics))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
