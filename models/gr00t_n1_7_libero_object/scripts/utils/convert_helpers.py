"""Run GR00T N1.7 for convert.py, once with NVIDIA's and Transformers' code and once with the ONNX graphs."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

import numpy as np
from model_utils.onnx_graph import open_session
from surgery import CAMERAS, MASK_VALUE, ROBOT, TEXT_MASK, VISION_OUTPUTS, component_parts, load_weights

if TYPE_CHECKING:
    from torch import Tensor
    from torch.nn import Module

# The backbone's configuration and tokenizer. The checkpoint holds its weights.
QWEN = "Qwen3-VL-2B-Instruct"
QWEN_FILES = tuple(
    f"{QWEN}/{name}" for name in ("config.json", "tokenizer.json", "chat_template.json", "preprocessor_config.json")
)
# The modules of NVIDIA's repository that define the action head.
ORIGINAL_CODE = ("Isaac-GR00T/dit.py", "Isaac-GR00T/embodiment_conditioned_mlp.py")


def reference_outputs(
    source: Path, images: np.ndarray, instruction: str, state: np.ndarray, noise: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The prompt's text token IDs and the denoised actions of the original FP32 policy."""
    import torch

    config = json.loads(source.read_text(encoding="utf-8"))
    tensors, source_dir = load_weights(source).tensors, source.parents[1]
    ids, pixels, grid = prompt_inputs(source_dir / QWEN, images, instruction)

    with torch.inference_mode():
        backbone = load_backbone(source_dir / QWEN, config, tensors)
        inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "pixel_values": pixels}
        hidden = backbone(**inputs, image_grid_thw=grid, output_hidden_states=True).hidden_states[-1]
        image_mask = ids == backbone.config.image_token_id
        # Its memory is free before the action head loads.
        del backbone

        head = load_action_head(source_dir, config, tensors)
        context = head["vl_self_attention"](head["vlln"](hidden))
        actions = denoise(head, config, context, image_mask, state, noise)

    return ids[~image_mask].numpy(), actions.numpy()


def run_graphs(
    directory: Path,
    images: np.ndarray,
    text: np.ndarray,
    text_tokens: int,
    state: np.ndarray,
    noise: np.ndarray,
    modulation: np.ndarray,
) -> np.ndarray:
    """The same with the exported graphs, connected by their tensor names as inference.py connects them."""
    graphs = {
        component: [open_session(directory / f"{part.name}.onnx") for part in parts]
        for component, parts in component_parts().items()
    }

    def run(component: str, tensors: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        for session in graphs[component]:
            outputs = session.run(None, {node.name: tensors[node.name] for node in session.get_inputs()})
            tensors = tensors | dict(zip([node.name for node in session.get_outputs()], outputs, strict=True))
        return tensors

    text_mask = np.full(TEXT_MASK["text_mask"], MASK_VALUE, np.float32)
    text_mask[..., :text_tokens] = 0
    tensors = {"text_embeddings": text, "text_mask": text_mask, "state": state}
    for camera, image in zip(CAMERAS, images, strict=True):
        features = run("vision", {"image": (image.transpose(2, 0, 1)[None] / 127.5 - 1).astype(np.float32)})
        tensors |= {f"{camera}_{name}": features[name] for name in VISION_OUTPUTS}
    tensors = run("llm", tensors)

    actions = noise
    for step in modulation:
        outputs = run("action_expert", tensors | {"noisy_actions": actions, "step_modulation": step[None]})
        actions = actions + outputs["velocity"] / len(modulation)

    return actions


def prompt_inputs(qwen_dir: Path, images: np.ndarray, instruction: str) -> tuple[Tensor, Tensor, Tensor]:
    """The inputs GR00T's processor makes from uint8 RGB images and an instruction."""
    import torch
    from transformers import AutoImageProcessor, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(qwen_dir, local_files_only=True)
    template = json.loads((qwen_dir / "chat_template.json").read_text(encoding="utf-8"))["chat_template"]
    content = [{"type": "image"}] * len(images) + [{"type": "text", "text": instruction}]
    text = tokenizer.apply_chat_template([{"role": "user", "content": content}], chat_template=template, tokenize=False)
    processor = AutoImageProcessor.from_pretrained(qwen_dir, local_files_only=True, use_fast=True)
    pictures = processor([torch.from_numpy(image).permute(2, 0, 1) for image in images], return_tensors="pt")
    # One placeholder per image token: 2 x 2 patches each.
    image_tokens = int(pictures["image_grid_thw"][0].prod()) // 4
    ids = tokenizer(text.replace("<|image_pad|>", "<|image_pad|>" * image_tokens), return_tensors="pt")["input_ids"]

    return ids, pictures["pixel_values"], pictures["image_grid_thw"]


def load_backbone(qwen_dir: Path, config: dict[str, Any], tensors: dict[str, Tensor]) -> Module:
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    backbone_config = Qwen3VLConfig.from_pretrained(qwen_dir, local_files_only=True)
    backbone_config.text_config.num_hidden_layers = config["select_layer"]
    backbone = Qwen3VLForConditionalGeneration(backbone_config).float().eval()
    load(backbone, tensors, "backbone.model.")

    return backbone


def load_action_head(source_dir: Path, config: dict[str, Any], tensors: dict[str, Tensor]) -> dict[str, Module]:
    """The modules GR00T's action head builds, each with its weights."""
    import torch

    dit, mlp = (load_module(source_dir / name) for name in ORIGINAL_CODE)
    robots, values, width = config["max_num_embodiments"], config["max_action_dim"], config["backbone_embedding_dim"]
    expert_config, hidden = config["diffusion_model_cfg"], config["hidden_size"]
    expert_width = expert_config["num_attention_heads"] * expert_config["attention_head_dim"]
    head = {
        "vlln": torch.nn.LayerNorm(width),
        "vl_self_attention": dit.SelfAttentionTransformer(**config["vl_self_attention_cfg"]),
        "state_encoder": mlp.CategorySpecificMLP(robots, values, hidden, expert_width),
        "action_encoder": mlp.MultiEmbodimentActionEncoder(values, expert_width, robots),
        "position_embedding": torch.nn.Embedding(config["max_seq_len"], expert_width),
        "model": dit.AlternateVLDiT(**expert_config, cross_attention_dim=width),
        "action_decoder": mlp.CategorySpecificMLP(robots, expert_config["output_dim"], hidden, values),
    }
    for name, module in head.items():
        load(module.float().eval(), tensors, f"action_head.{name}.")

    return head


def denoise(
    head: dict[str, Module],
    config: dict[str, Any],
    context: Tensor,
    image_mask: Tensor,
    state: np.ndarray,
    noise: np.ndarray,
) -> Tensor:
    """GR00T's get_action_with_features for one request."""
    import torch

    robot = torch.tensor([ROBOT])
    state_features = head["state_encoder"](torch.from_numpy(state), robot)
    actions = torch.from_numpy(noise)
    steps = config["num_inference_timesteps"]
    for step in range(steps):
        time = torch.tensor([int(step / steps * config["num_timestep_buckets"])])
        features = head["action_encoder"](actions, time, robot) + head["position_embedding"].weight[: actions.shape[1]]
        output = head["model"](
            hidden_states=torch.cat([state_features, features], dim=1),
            encoder_hidden_states=context,
            timestep=time,
            image_mask=image_mask,
            backbone_attention_mask=torch.ones_like(image_mask),
        )
        actions = actions + head["action_decoder"](output, robot)[:, -actions.shape[1] :] / steps

    return actions


def load(module: Module, tensors: dict[str, Tensor], prefix: str) -> None:
    matching = {name.removeprefix(prefix): value for name, value in tensors.items() if name.startswith(prefix)}
    module.load_state_dict(matching)


def load_module(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module
