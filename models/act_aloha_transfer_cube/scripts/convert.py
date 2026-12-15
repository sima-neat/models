"""Export LeRobot's ACT ALOHA transfer-cube policy, with its normalization, to ONNX at the shipped input shape.

The graph is the policy as LeRobot runs it at inference: the preprocessor's MEAN_STD normalization of the camera
image and the joint state, ACT's forward pass with the VAE latent at zero, and the postprocessor's unnormalization
of the action chunk. LeRobot's own pipeline on seeded inputs is the reference. surgery.py owns every rewrite for the
compiler.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from model_registry.dependencies import onnx_opset_version, require_onnx_opset_version
from model_registry.fetch import Fetcher
from model_registry.model import load_and_validate_model

MODEL_DIR = Path(__file__).resolve().parents[1]
CHECKPOINT_FILES = [
    "model.safetensors",
    "config.json",
    "policy_preprocessor.json",
    "policy_preprocessor_step_3_normalizer_processor.safetensors",
    "policy_postprocessor.json",
    "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
]
SOURCE = ("file_set", "model.safetensors", CHECKPOINT_FILES)
CAMERA = "observation.images.top"
STATE = "observation.state"
INTERFACE = {"image": [1, 3, 480, 640], "state": [1, 14], "actions": [1, 100, 14]}
SEEDS = range(123, 127)
# LeRobot's processors run in FP32 on the CPU; ONNX Runtime reorders some sums, so allow FP32 rounding only.
TOLERANCE = 1e-4


def validate_source(source):
    declared = (source.get("type"), source.get("entrypoint"), [item.get("path") for item in source.get("files", [])])
    if declared != SOURCE:
        raise ValueError(f"Expected the file set {SOURCE}, model.yaml declares {declared}")


def load_policy(checkpoint: Path):
    """The ACT policy and its pre- and postprocessor, as LeRobot loads them, without downloading anything."""
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    config = PreTrainedConfig.from_pretrained(str(checkpoint), local_files_only=True)
    # The backbone's ImageNet initialization would download torchvision weights that the checkpoint replaces.
    config.pretrained_backbone_weights = None
    config.device = "cpu"
    policy = ACTPolicy.from_pretrained(str(checkpoint), config=config, local_files_only=True, strict=True).eval()
    if list(config.image_features) != [CAMERA] or config.temporal_ensemble_coeff is not None:
        raise ValueError(f"Expected one {CAMERA} camera without temporal ensembling, found {config}")
    preprocessor, postprocessor = make_pre_post_processors(
        config, pretrained_path=str(checkpoint), preprocessor_overrides={"device_processor": {"device": "cpu"}}
    )
    return policy, preprocessor, postprocessor


def statistics(checkpoint: Path) -> dict[str, np.ndarray]:
    """The normalizer's mean and std of each feature; the pre- and postprocessor files hold the same statistics."""
    from safetensors.numpy import load_file

    pre = load_file(checkpoint / CHECKPOINT_FILES[3])
    post = load_file(checkpoint / CHECKPOINT_FILES[5])
    if pre.keys() != post.keys() or any(not np.array_equal(pre[key], post[key]) for key in pre):
        raise ValueError("Expected the same statistics in the preprocessor and the postprocessor")
    return pre


def upstream_module(policy, stats: dict[str, np.ndarray], eps: float):
    """LeRobot's inference pipeline as one module: normalize, ACT, unnormalize."""
    import torch

    class Upstream(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = policy.model
            for name, key in (("image", CAMERA), ("state", STATE), ("action", "action")):
                self.register_buffer(f"{name}_mean", torch.from_numpy(stats[f"{key}.mean"]))
                self.register_buffer(f"{name}_std", torch.from_numpy(stats[f"{key}.std"]))

        def forward(self, image, state):
            # LeRobot normalizes with std + eps and unnormalizes with std alone.
            batch = {
                STATE: (state - self.state_mean) / (self.state_std + eps),
                "observation.images": [(image - self.image_mean) / (self.image_std + eps)],
            }
            return self.model(batch)[0] * self.action_std + self.action_mean

    return Upstream().eval()


def sample_inputs(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """A seeded image in [0, 1] and a state drawn around the training data's joint positions."""
    rng = np.random.default_rng(seed)
    image = rng.random(INTERFACE["image"], dtype=np.float32)
    state = rng.normal(0.0, 0.5, INTERFACE["state"]).astype(np.float32)
    return image, state


def lerobot_actions(policy, preprocessor, postprocessor, image: np.ndarray, state: np.ndarray) -> np.ndarray:
    """The actions LeRobot's own processors and policy return for one observation."""
    import torch

    batch = {CAMERA: torch.from_numpy(image[0]), STATE: torch.from_numpy(state[0])}
    with torch.inference_mode():
        normalized = policy.predict_action_chunk(preprocessor(batch))
        return postprocessor(normalized).numpy()


def validate_export(path):
    model = onnx.load(path)
    onnx.checker.check_model(model, full_check=True)
    require_onnx_opset_version(model)
    values = [*model.graph.input, *model.graph.output]
    if [value.name for value in values] != list(INTERFACE):
        raise ValueError(f"expected {list(INTERFACE)}, found {[value.name for value in values]}")
    for value in values:
        tensor = value.type.tensor_type
        shape = [dimension.dim_value for dimension in tensor.shape.dim]
        if tensor.elem_type != onnx.TensorProto.FLOAT or shape != INTERFACE[value.name]:
            raise ValueError(f"unexpected {value.name}: expected float32 {INTERFACE[value.name]}, found {shape}")
    if any(tensor.data_location == onnx.TensorProto.EXTERNAL for tensor in model.graph.initializer):
        raise ValueError("expected every tensor inside the ONNX file")


def convert(source: Path, output_dir: Path) -> Path:
    import onnxruntime as ort
    import torch

    output_dir.mkdir(parents=True, exist_ok=False)
    output = output_dir / "model.onnx"
    torch.set_num_threads(4)
    checkpoint = source.parent
    policy, preprocessor, postprocessor = load_policy(checkpoint)
    eps = json.loads((checkpoint / CHECKPOINT_FILES[2]).read_text(encoding="utf-8"))["steps"][3]["config"]["eps"]
    upstream = upstream_module(policy, statistics(checkpoint), eps)
    samples = [sample_inputs(seed) for seed in SEEDS]
    with torch.inference_mode():
        torch.onnx.export(
            upstream,
            tuple(torch.from_numpy(value) for value in samples[0]),
            str(output),
            opset_version=onnx_opset_version(),
            input_names=["image", "state"],
            output_names=["actions"],
            do_constant_folding=True,
            dynamo=False,
        )
    validate_export(output)
    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    for image, state in samples:
        expected = lerobot_actions(policy, preprocessor, postprocessor, image, state)
        (actual,) = session.run(None, {"image": image, "state": state})
        np.testing.assert_allclose(actual, expected, rtol=TOLERANCE, atol=TOLERANCE)
    print(f"ONNX Runtime matches LeRobot's policy and processors on {len(samples)} seeded inputs: {output}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conversion", default="default")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    conversions = load_and_validate_model(MODEL_DIR).get("conversion", {})
    if args.conversion not in conversions:
        parser.error(f"unknown conversion {args.conversion!r}")
    source = conversions[args.conversion]["source"]
    validate_source(source)
    path, *_ = Fetcher().fetch_source(source)
    convert(path, args.output_dir.resolve())


if __name__ == "__main__":
    main()
