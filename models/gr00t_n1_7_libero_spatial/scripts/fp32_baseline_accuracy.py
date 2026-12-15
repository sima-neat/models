"""Score the FP32 GR00T N1.7 LIBERO Spatial checkpoint on the same LIBERO episodes, as accuracy.py scores the
compiled policy.

Usage, on the simulator host after `setup.sh <install-directory> --policy`, with the pinned files fetched by
`model-registry fetch models/gr00t_n1_7_libero_spatial` into <source folder>:
    POLICY_HOST=127.0.0.1 POLICY_PORT=<port> PYTHONPATH=tools \
    <install-directory>/policy-venv/bin/python fp32_baseline_accuracy.py --source <source folder> \
    --dataset libero-gr00t=<extracted dataset> --output <directory> [--limit <episodes>] [--save-requests <folder>]

then tools/simulator_hosts/gr00t_libero/serve.py with the same POLICY_HOST and POLICY_PORT. It takes the DevKit's place:
it loads the policy, serves the simulator host, sends the same hello, and answers each request with NVIDIA's own policy,
Isaac-GR00T's Gr00tPolicy behind the Gr00tSimPolicyWrapper its LIBERO server uses, loaded from the pinned checkpoint,
nvidia/GR00T-N1.7-LIBERO at 65854032, on the GPU, in FP32. Population, draw, records and score come from accuracy.py, so
only the policy differs from the DevKit measurement. It writes fp32-baseline.json and episodes.jsonl, which the host
saves too. `--save-requests` also saves each request with the FP32 actions, which accuracy.py --feeding-proof reads on
the DevKit.

Three things differ from NVIDIA's server, each only inside this process, each accepting only the call NVIDIA's code
makes today and failing on any other, and without a change to NVIDIA's files:

- The checkpoint names its backbone by the gated repository nvidia/Cosmos-Reason2-2B, whose weights it holds itself.
  While the policy loads, the backbone's processor is read from the pinned Qwen3-VL-2B-Instruct folder, whose files
  are the gated repository's byte for byte, and the backbone is built from that folder's configuration, with
  PyTorch's attention, before the checkpoint's weights are loaded into it.
- NVIDIA's server runs the policy in BF16: Gr00tPolicy moves the loaded model to BF16 and casts each request to BF16.
  Here the move keeps FP32, so no weight or buffer is rounded, and while a request runs, Gr00tPolicy's cast keeps
  FP32.
- NVIDIA's action head draws its flow-matching noise inside the model with torch.randn and takes no noise argument.
  While a request runs, and only then, the action head's module sees a torch whose randn returns the request's noise
  from accuracy.request_noise, as on the DevKit: it accepts one call, of shape (1, 40, 132), and fails on any other.

After loading, every weight of the model must equal the checkpoint's, in FP32, with none missing or left over, and
the checkpoint's modality keys and delta indices must equal those the simulator host's policy server answers with.
It needs a CUDA GPU: on the CPU a request takes longer than NVIDIA's client waits.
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
    """NVIDIA's policy for this checkpoint in FP32, on the GPU."""

    def __init__(self, source: Path) -> None:
        import torch
        from gr00t.policy import gr00t_policy

        if not torch.cuda.is_available():
            raise SystemExit("no CUDA GPU: on the CPU a request takes longer than the 15 s NVIDIA's client waits")
        self.torch = torch
        self.gr00t_policy = gr00t_policy
        self.device = "cuda"
        checkpoint = source / CHECKPOINT_FOLDER
        with _backbone_from(source / BACKBONE_FOLDER, torch), _fp32_load(gr00t_policy, torch):
            policy = gr00t_policy.Gr00tPolicy(embodiment_tag=EMBODIMENT, model_path=str(checkpoint),
                                              device=self.device)
        self.weights = check_weights(policy.model.state_dict(), dict(policy.model.named_buffers()), checkpoint,
                                     torch)
        check_modality_configs(policy.modality_configs, served_modality_configs())
        self.policy = gr00t_policy.Gr00tSimPolicyWrapper(policy, strict=True)

    def warm_up(self) -> float:
        """Answer one request of blank images before the run and return its seconds: the GPU's first request takes
        about as long as NVIDIA's client waits, so the first episode of every copy would otherwise time out."""
        started = time.monotonic()
        blank = np.zeros((*accuracy.IMAGE_SIZE, 3), np.uint8)
        self.act([blank, blank], np.zeros(8, np.float32), "warm up", np.zeros(accuracy.NOISE_SHAPE, np.float32))
        return time.monotonic() - started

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
def _backbone_from(folder: Path, torch: Any) -> Iterator[None]:
    """While the policy loads, read the gated backbone's processor and configuration from the pinned folder.

    Each loader accepts only the call Isaac-GR00T makes, the gated name with the keyword arguments below, and fails
    on any other, so a change upstream cannot pass unnoticed.
    """
    from transformers import AutoConfig, Qwen3VLForConditionalGeneration, Qwen3VLProcessor

    read_processor = Qwen3VLProcessor.from_pretrained.__func__

    def processor(cls, name, *args, **kwargs):
        if str(name) != GATED_BACKBONE:
            return read_processor(cls, name, *args, **kwargs)
        _expect_call("the backbone's processor", args, kwargs, PROCESSOR_ARGUMENTS)
        return read_processor(cls, str(folder), **kwargs)

    def backbone(cls, name, *args, **kwargs):
        if str(name) != GATED_BACKBONE:
            raise RuntimeError(f"the policy asked for backbone {name}: expected {GATED_BACKBONE}")
        _expect_call("the backbone", args, kwargs, BACKBONE_ARGUMENTS)
        if kwargs.get("attn_implementation") != "sdpa":
            raise RuntimeError(f"the backbone asked for attention {kwargs.get('attn_implementation')!r}: FP32 runs "
                               "PyTorch's sdpa")
        # As from_pretrained without a dtype, the backbone is built in FP32 (built from the configuration alone,
        # its language model would take the configuration's BF16); check_weights later finds every weight equal to
        # the checkpoint's, so nothing of this random initialisation is left.
        config = AutoConfig.from_pretrained(folder, trust_remote_code=kwargs.get("trust_remote_code", False))
        return cls._from_config(config, attn_implementation="sdpa", dtype=torch.float32).to(torch.float32)

    with _replaced(Qwen3VLProcessor, "from_pretrained", classmethod(processor)), \
            _replaced(Qwen3VLForConditionalGeneration, "from_pretrained", classmethod(backbone)):
        yield


# The keyword arguments Isaac-GR00T passes the gated backbone's loaders for this checkpoint (load_bf16 false; no
# flash-attn installed, so sdpa), with the values each may take.
PROCESSOR_ARGUMENTS = {"trust_remote_code": (True,)}
BACKBONE_ARGUMENTS = {"trust_remote_code": (True,), "attn_implementation": ("sdpa",)}


def _expect_call(what: str, args: tuple, kwargs: dict[str, Any], allowed: dict[str, tuple]) -> None:
    unknown = sorted(name for name in kwargs if name not in allowed or kwargs[name] not in allowed[name])
    if args or unknown:
        raise RuntimeError(f"Isaac-GR00T loads {what} with {len(args)} positional arguments and "
                           f"{ {name: kwargs[name] for name in unknown} }: expected only {allowed}")


@contextlib.contextmanager
def _fp32_load(gr00t_policy: Any, torch: Any) -> Iterator[None]:
    """While Gr00tPolicy loads, its move of the model to BF16 moves it to the device only, keeping FP32.

    Gr00tPolicy loads the model with AutoModel.from_pretrained(folder), in FP32, then calls
    model.to(device=..., dtype=torch.bfloat16) once; any other call fails.
    """
    loaded = []
    auto_model = gr00t_policy.AutoModel

    class Loader:
        @staticmethod
        def from_pretrained(*args: Any, **kwargs: Any) -> Any:
            if len(args) != 1 or kwargs:
                raise RuntimeError(f"Gr00tPolicy loads its model with {args[1:]} {kwargs}: expected only the folder")
            model = auto_model.from_pretrained(args[0])
            moves = []

            def to(*to_args: Any, **to_kwargs: Any) -> Any:
                if to_args or set(to_kwargs) != {"device", "dtype"} or to_kwargs["dtype"] is not torch.bfloat16:
                    raise RuntimeError(f"Gr00tPolicy moves its model with {to_args} {to_kwargs}: expected "
                                       "device and dtype=torch.bfloat16")
                moves.append(to_kwargs["device"])
                return torch.nn.Module.to(model, device=to_kwargs["device"])

            model.to = to
            loaded.append((model, moves))
            return model

    with _replaced(gr00t_policy, "AutoModel", Loader):
        yield
    for model, moves in loaded:
        del model.to
    if len(loaded) != 1 or len(loaded[0][1]) != 1:
        raise RuntimeError(f"Gr00tPolicy loaded {len(loaded)} models and moved them "
                           f"{[len(moves) for _, moves in loaded]} times: expected one model moved once")


def check_weights(state: dict[str, Any], buffers: dict[str, Any], checkpoint: Path, torch: Any) -> dict[str, Any]:
    """Every tensor of the loaded model equals the checkpoint's, in FP32, with none missing or left over.

    Returns:
        The checkpoint's tensor count by stored dtype.

    Raises:
        RuntimeError: a tensor missing on either side, a value that differs, or a floating tensor not in FP32.
    """
    from safetensors import safe_open

    files = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    missing, unexpected = sorted(set(state) - set(files)), sorted(set(files) - set(state))
    if missing or unexpected:
        raise RuntimeError(f"the model's weights differ from the checkpoint's: {len(missing)} missing from it "
                           f"({missing[:3]}), {len(unexpected)} not loaded ({unexpected[:3]})")
    stored: dict[str, int] = {}
    differ = []
    for file in sorted(set(files.values())):
        with safe_open(str(checkpoint / file), framework="pt", device=str(next(iter(state.values())).device)) as f:
            for name in f.keys():
                value = f.get_tensor(name)
                stored[str(value.dtype)] = stored.get(str(value.dtype), 0) + 1
                if state[name].dtype != torch.float32 or not torch.equal(state[name], value.to(torch.float32)):
                    differ.append(name)
    not_fp32 = [name for name, value in {**state, **buffers}.items()
                if value.is_floating_point() and value.dtype != torch.float32]
    if differ or not_fp32:
        raise RuntimeError(f"{len(differ)} weights differ from the checkpoint's ({differ[:3]}) and {len(not_fp32)} "
                           f"tensors are not FP32 ({not_fp32[:3]})")
    return {"tensors": len(files), "stored": stored}


def served_modality_configs() -> dict[str, Any]:
    """The modality configuration the simulator host's policy server answers with."""
    from simulator_hosts.gr00t_libero.shim import modality_configs

    return modality_configs()


def check_modality_configs(checkpoint: dict[str, Any], served: dict[str, Any]) -> None:
    """The checkpoint's modality configuration, which NVIDIA's server answers with, matches the one the host serves
    in what NVIDIA's evaluation client and LIBERO policy wrapper read: each modality's keys and delta indices, which
    set the observation's cameras, state and history and the action chunk's horizon. The rest, such as the action
    representation the checkpoint's own processor applies, stays inside the policy.

    Raises:
        RuntimeError: they differ, so the host's episodes would not run as NVIDIA's do with this checkpoint.
    """
    def read(configs: dict[str, Any]) -> dict[str, Any]:
        return {name: (list(config.modality_keys), list(config.delta_indices)) for name, config in configs.items()}

    if read(checkpoint) != read(served):
        differ = sorted(name for name in set(checkpoint) | set(served)
                        if read(checkpoint).get(name) != read(served).get(name))
        raise RuntimeError(f"the checkpoint's {EMBODIMENT} modality configuration differs from the simulator host's "
                           f"in the keys or delta indices of {differ}")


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
    address, token = closed_loop.address_from_environment()

    available = accuracy.episodes(json.loads(manifest))
    drawn = subset.sample(available, args.limit)
    policy = Fp32Policy(args.source.resolve(strict=True))
    log(f"first request answered in {policy.warm_up():.1f} s before the run")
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

    log(f"checkpoint loaded in FP32 and checked: {policy.weights}")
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
