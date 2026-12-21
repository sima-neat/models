"""Rename EdgeTAM's checkpoint tensors, and compare the converted graphs with transformers' EdgeTAM video model."""

import re

import numpy as np
import onnx
from model_registry.conversion import conversion_outputs
from model_registry.dependencies import require_onnx_opset_version
from surgery import (
    EMBEDDING,
    HIDDEN,
    IMAGE_SIZE,
    INTERFACES,
    MASK_BIAS,
    MASK_SCALE,
    MEMORY_DIM,
    MEMORY_SLOTS,
    MEMORY_TOKENS,
    POINT_TYPES,
    image_position_encoding,
    memory_position_encoding,
    sine_position_encoding,
)

# The key mapping of transformers' convert_edgetam_video_to_hf.py at commit f262c71703eb138381d65ced86b3aaa496be0196.
# Substrings are replaced in order, then the patterns below rename numbered layers.
RENAMES = {
    "iou_prediction_head.layers.0": "iou_prediction_head.proj_in",
    "iou_prediction_head.layers.1": "iou_prediction_head.layers.0",
    "iou_prediction_head.layers.2": "iou_prediction_head.proj_out",
    "mask_decoder.output_upscaling.0": "mask_decoder.upscale_conv1",
    "mask_decoder.output_upscaling.1": "mask_decoder.upscale_layer_norm",
    "mask_decoder.output_upscaling.3": "mask_decoder.upscale_conv2",
    "mask_downscaling.0": "mask_embed.conv1",
    "mask_downscaling.1": "mask_embed.layer_norm1",
    "mask_downscaling.3": "mask_embed.conv2",
    "mask_downscaling.4": "mask_embed.layer_norm2",
    "mask_downscaling.6": "mask_embed.conv3",
    "dwconv": "depthwise_conv",
    "pwconv": "pointwise_conv",
    "fuser": "memory_fuser",
    "point_embeddings": "point_embed",
    "pe_layer.positional_encoding_gaussian_matrix": "shared_embedding.positional_embedding",
    "obj_ptr_tpos_proj": "temporal_positional_encoding_projection_layer",
    "no_obj_embed_spatial": "occlusion_spatial_embedding_parameter",
    "sam_prompt_encoder": "prompt_encoder",
    "sam_mask_decoder": "mask_decoder",
    "maskmem_tpos_enc": "memory_temporal_positional_encoding",
    "gamma": "scale",
    "image_encoder.neck": "vision_encoder.neck",
    "image_encoder": "vision_encoder.backbone",
    "neck.0": "neck.conv1",
    "neck.1": "neck.layer_norm1",
    "neck.2": "neck.conv2",
    "neck.3": "neck.layer_norm2",
    "pix_feat_proj": "feature_projection",
    "patch_embed.proj": "patch_embed.projection",
    "no_mem_embed": "no_memory_embedding",
    "no_mem_pos_enc": "no_memory_positional_encoding",
    "obj_ptr": "object_pointer",
    ".norm": ".layer_norm",
    "trunk.": "",
    "out_proj": "o_proj",
    "body.": "timm_model.",
    "ff.0": "mlp.layer_norm",
    "ff.1": "mlp.up_proj",
    "ff.3": "mlp.down_proj",
}
PERCEIVER_RENAMES = {
    r"spatial_perceiver.latents": r"spatial_perceiver.latents_1d",
    r"spatial_perceiver.latents_1d_2d": r"spatial_perceiver.latents_2d",
    r"spatial_perceiver.layers.(\d+).attn.layer_norm_x": r"spatial_perceiver.layers.\1.layer_norm_input",
    r"spatial_perceiver.layers.(\d+).attn.layer_norm_latents": r"spatial_perceiver.layers.\1.layer_norm_latents",
    r"spatial_perceiver.layers.(\d+).self_attn.layer_norm": r"spatial_perceiver.layers.\1.layer_norm_self",
    r"spatial_perceiver.layers.(\d+).attn.to_q": r"spatial_perceiver.layers.\1.cross_attention.q_proj",
    r"spatial_perceiver.layers.(\d+).attn.to_kv": r"spatial_perceiver.layers.\1.cross_attention.kv_proj_combined",
    r"spatial_perceiver.layers.(\d+).attn.to_out": r"spatial_perceiver.layers.\1.cross_attention.o_proj",
    r"spatial_perceiver.layers.(\d+).self_attn.to_q": r"spatial_perceiver.layers.\1.self_attention.q_proj",
    r"spatial_perceiver.layers.(\d+).self_attn.to_kv": r"spatial_perceiver.layers.\1.self_attention.kv_proj_combined",
    r"spatial_perceiver.layers.(\d+).self_attn.to_out": r"spatial_perceiver.layers.\1.self_attention.o_proj",
    r"spatial_perceiver.layers.(\d+).attn": r"spatial_perceiver.layers.\1.cross_attention",
    r"spatial_perceiver.layers.(\d+).self_attn": r"spatial_perceiver.layers.\1.self_attention",
}
# Three-layer MLPs whose middle Linear transformers names layers.0, between proj_in and proj_out.
THREE_LAYER_MLPS = [
    r"mask_decoder.pred_obj_score_head.layers.(\d+).*",
    r".*.output_hypernetworks_mlps.(\d+).layers.(\d+).*",
    r"object_pointer_proj.layers.(\d+).*",
]
THREE_LAYER_NAMES = {0: "proj_in", 1: "layers.0", 2: "proj_out"}
# Two-layer MLPs that transformers names proj_in and proj_out.
TWO_LAYER_MLPS = {
    r"vision_encoder.backbone.blocks.(\d+).mlp.layers.(\d+).*": "layers.",
    r"mask_decoder.transformer.layers.(\d+).mlp.layers.(\d+).*": "mlp.layers.",
}
TWO_LAYER_NAMES = {0: "proj_in", 1: "proj_out"}
MASK_DOWNSAMPLER = r"memory_encoder.mask_downsampler.encoder.(\d+).*"


def load_state(checkpoint):
    """The pinned edgetam.pt's tensors under transformers' EdgeTAM video model names."""
    import torch

    return renamed_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"])


def renamed_state_dict(original):
    """The checkpoint's tensors under transformers' EdgeTAM video model names."""
    import torch

    state = {}
    for key, value in original.items():
        key = renamed_key(key)
        if "kv_proj_combined" in key:
            # The perceiver's fused key-value projection becomes separate key and value projections.
            keys, values = torch.chunk(value, 2, dim=0)
            state[key.replace("kv_proj_combined", "k_proj")] = keys
            state[key.replace("kv_proj_combined", "v_proj")] = values
            continue
        state[key] = value
    state["shared_image_embedding.positional_embedding"] = state["prompt_encoder.shared_embedding.positional_embedding"]
    state["prompt_encoder.point_embed.weight"] = torch.cat(
        [state.pop(f"prompt_encoder.point_embed.{index}.weight") for index in range(4)]
    )
    return state


def renamed_key(key):
    """The transformers name of one original checkpoint tensor."""
    for old, new in RENAMES.items():
        key = key.replace(old, new)
    for pattern, replacement in PERCEIVER_RENAMES.items():
        if re.match(pattern, key):
            key = re.sub(pattern, replacement, key)
    for pattern, prefix in TWO_LAYER_MLPS.items():
        match = re.match(pattern, key)
        if match:
            layer = int(match.group(2))
            key = key.replace(f"{prefix}{layer}", prefix.replace("layers.", "") + TWO_LAYER_NAMES[layer])
    if key.startswith("memory_attention."):
        key = key.replace("linear1", "mlp.up_proj").replace("linear2", "mlp.down_proj")
    for pattern in THREE_LAYER_MLPS:
        match = re.match(pattern, key)
        if match:
            layer = int(match.groups()[-1])
            key = key.replace(f"layers.{layer}", THREE_LAYER_NAMES[layer], 1)
    if re.match(r"vision_encoder.neck.convs.(\d+).conv", key):
        key = key.replace(".conv.", ".")
    if key.startswith("memory_encoder.o_proj."):
        key = key.replace(".o_proj.", ".projection.")
    match = re.match(MASK_DOWNSAMPLER, key)
    if match:
        layer = int(match.group(1))
        if layer == 12:
            key = key.replace(f"encoder.{layer}", "final_conv")
        elif layer % 3 == 0:
            key = key.replace(f"encoder.{layer}", f"layers.{layer // 3}.conv")
        elif layer % 3 == 1:
            key = key.replace(f"encoder.{layer}", f"layers.{layer // 3}.layer_norm")
    return key


def validate_export(path, component):
    """Require a valid graph at the pinned opset with the component's names, order and static shapes."""
    model = onnx.load(path)
    onnx.checker.check_model(model, full_check=True)
    require_onnx_opset_version(model)
    interface = INTERFACES[component]
    for values, expected in ((model.graph.input, interface["inputs"]), (model.graph.output, interface["outputs"])):
        shapes = {value.name: [dim.dim_value for dim in value.type.tensor_type.shape.dim] for value in values}
        if shapes != expected:
            raise ValueError(f"{component} has interface {shapes}, expected {expected}")


def largest_relative_error(path, component, reference, inputs_by_seed, max_relative_error):
    """Fail unless the graph's outputs equal the reference's on each seed's inputs, and return the largest difference.

    A difference is relative to its output's range. reference takes one seed's inputs and returns transformers' outputs
    in the graph's output order."""
    import onnxruntime as ort
    import torch

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    names = list(INTERFACES[component]["outputs"])
    largest = 0.0
    for seed, inputs in inputs_by_seed.items():
        with torch.no_grad():
            expected = [value.numpy() for value in reference(inputs)]
        actual = session.run(names, inputs)

        for name, wanted, value in zip(names, expected, actual, strict=True):
            error = float(np.abs(wanted - value).max() / max(np.abs(wanted).max(), 1e-6))
            if error > max_relative_error:
                raise ValueError(f"seed {seed}: ONNX {component} {name} differs from transformers' by {error:.2e}")
            largest = max(largest, error)
    return largest


def _memory_attention_reference(modules, tensors, inputs):
    """transformers' memory attention over the filled memory slots and object pointers only."""
    import torch

    tensor = {name: torch.from_numpy(value) for name, value in inputs.items()}
    no_memory = tensors["no_memory_embedding"].reshape(1, HIDDEN, 1, 1)
    features = (tensor["image_embeddings"] - no_memory).flatten(2).permute(2, 0, 1)
    encoding = sine_position_encoding(HIDDEN, 64, 64).flatten(2).permute(2, 0, 1)
    slots = [slot for slot in range(MEMORY_SLOTS) if inputs["memory_mask"][0, slot]]
    temporal = tensors["memory_temporal_positional_encoding"]
    slot_encoding = memory_position_encoding(modules["spatial_perceiver"])
    memories = [tensor["memories"][0, slot * MEMORY_TOKENS : (slot + 1) * MEMORY_TOKENS] for slot in slots]
    encodings = [slot_encoding + temporal[slot - 1].reshape(MEMORY_DIM) for slot in slots]
    pointers = tensor["object_pointers"][0][inputs["object_pointer_mask"][0] > 0].reshape(-1, MEMORY_DIM)
    output = modules["memory_attention"](
        current_vision_features=features,
        memory=torch.cat([*memories, pointers])[:, None],
        current_vision_position_embeddings=encoding,
        memory_posision_embeddings=torch.cat([*encodings, torch.zeros_like(pointers)])[:, None],
        num_object_pointer_tokens=pointers.shape[0],
        num_spatial_memory_tokens=len(slots),
    )
    # As transformers' tracker reshapes the conditioned features for the mask decoder.
    return [output.squeeze(1).transpose(1, 2).reshape(EMBEDDING)]


def _mask_decoder_reference(modules, tensors, inputs):
    """transformers' prompt encoder and mask decoder on the real prompt points only, with both mask outputs."""
    import torch

    tensor = {name: torch.from_numpy(value) for name, value in inputs.items()}
    prompt, decoder = modules["prompt_encoder"], modules["mask_decoder"]
    # Only the user's points, and a tracked frame's one padding point, since the prompt encoder appends another.
    types = inputs["point_types"][0, :, 0].argmax(0)
    points = [slot for slot, kind in enumerate(types) if kind != POINT_TYPES.index("padding")]
    # transformers' point labels count from background as 0, one below POINT_TYPES, with -1 as padding.
    labels = torch.tensor([[[int(types[slot]) - 1 for slot in points] or [-1]]])
    # The prompt encoder shifts pixel coordinates to the pixel centre and normalizes them by the image size.
    pixels = (tensor["point_coords"][0, :, 0].T + 1) / 2 * IMAGE_SIZE - 0.5
    pixels = pixels[points] if points else torch.zeros(1, 2)
    sparse = prompt._embed_points(pixels[None, None], labels, pad=True)
    dense = prompt.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(1, -1, 64, 64)
    outputs = {}
    for multimask in (False, True):
        decoder.dynamic_multimask_via_stability = False
        outputs[multimask] = decoder(
            image_embeddings=tensor["image_embeddings"],
            image_positional_embeddings=image_position_encoding(prompt),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=multimask,
            high_resolution_features=[tensor["high_res_features_0"], tensor["high_res_features_1"]],
        )
    masks = torch.cat([outputs[False][0], outputs[True][0]], dim=2)[:, 0]
    scores = torch.cat([outputs[False][1], outputs[True][1]], dim=2)[:, 0]
    tokens = torch.cat([outputs[False][2], outputs[True][2]], dim=2)[:, 0]
    object_score = outputs[False][3][:, 0]
    pointers = modules["object_pointer_proj"](tokens)
    visible = (object_score > 0).float()[:, None]
    pointers = visible * pointers + (1 - visible) * tensors["no_object_pointer"]
    return [masks, scores, object_score, pointers]


def _memory_encoder_reference(modules, tensors, inputs):
    """transformers' memory encoder and spatial perceiver."""
    import torch

    tensor = {name: torch.from_numpy(value) for name, value in inputs.items()}
    no_memory = tensors["no_memory_embedding"].reshape(1, HIDDEN, 1, 1)
    features, encoding = modules["memory_encoder"](
        tensor["image_embeddings"] - no_memory, tensor["mask"] * MASK_SCALE + MASK_BIAS
    )
    memory, _ = modules["spatial_perceiver"](features, encoding)
    return [memory]


def fold_constants(path):
    """Fold constant subgraphs with onnxsim and verify the resulting image encoder graph."""
    import onnxsim

    # Fold only: onnxsim's graph optimizations turn MatMul+Add into Reshape+Gemm+Reshape, which the compiler
    # mishandles before an attention's head split.
    simplified, valid = onnxsim.simplify(onnx.load(path), perform_optimization=False)
    if not valid:
        raise RuntimeError("onnxsim could not validate the simplified image encoder")
    onnx.save(simplified, path)
    onnx.checker.check_model(path, full_check=True)


def seeded_image(seed, image_size, mean, std):
    """A normalized RGB image of uniform pixels for conversion export and reference checks."""
    rng = np.random.default_rng(seed)
    pixels = rng.uniform(0, 1, (1, 3, image_size, image_size)).astype(np.float32)
    return (pixels - mean) / std


def publish_outputs(model_dir, graphs, output_dir):
    """Move the graphs, which must be exactly the declared conversion outputs, into a new output_dir."""
    names = conversion_outputs(model_dir)
    written = [path.name for path in graphs.values()]
    if written != names:
        raise ValueError(f"surgery.py wrote {written}, model.yaml declares the conversion outputs {names}")
    output_dir.mkdir()
    for path in graphs.values():
        path.rename(output_dir / path.name)


# transformers' own computation of what each component returns.
REFERENCES = {
    "memory_attention": _memory_attention_reference,
    "mask_decoder": _mask_decoder_reference,
    "memory_encoder": _memory_encoder_reference,
}
