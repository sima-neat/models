"""Provide convert.py with the upstream EfficientSAM3 model, its checkpoint keys and output comparison.

The sam3 package builds SAM 3's text encoder, neck, fusion encoder, decoder and heads, and timm builds RepViT-M1.1.
The student head around the trunk follows sam3/sam3/model_builder.py in SimonZeng7108/efficientsam3 at
bd0936c788fed8d51fa799437f05abd97b401b06, which publishes no package.
"""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

import numpy as np
from surgery import CONTEXT, FEATURES, IMAGE_SIZE

IMAGE_ENCODER = ("backbone.vision_backbone.trunk.", "backbone.vision_backbone.convs.")
TRUNK = "backbone.vision_backbone.trunk.model.backbone.model."
# The neck that only SAM 3's video tracker reads.
TRACKER_NECK = "backbone.vision_backbone.sam2_convs."
REPVIT_DEPTHS = (2, 2, 12, 2)
CONFIDENT = 0.05


def check_tokenizer(tokenizer_json: Path, work: Path) -> Path:
    """Write the tokenizer's merges as the file sam3 reads, and check that both give the same vocabulary."""
    from sam3.model.tokenizer_ve import SimpleTokenizer

    model = json.loads(tokenizer_json.read_text(encoding="utf-8"))["model"]
    merges = work / "bpe_simple_vocab_16e6.txt.gz"
    lines = ["#version: 0.2", *model["merges"], ""]
    merges.write_bytes(gzip.compress("\n".join(lines).encode(), mtime=0))

    # sam3 spells CLIP's two special tokens differently.
    names = {"<|startoftext|>": "<start_of_text>", "<|endoftext|>": "<end_of_text>"}
    vocabulary = {names.get(token, token): index for token, index in model["vocab"].items()}
    if SimpleTokenizer(bpe_path=str(merges)).encoder != vocabulary:
        raise ValueError(f"{tokenizer_json.name} does not hold SAM 3's vocabulary")

    return merges


def build_upstream(merges: Path, grid: int):
    """Return SAM 3's image model with EfficientSAM3's student image encoder, without weights."""
    import timm
    from sam3 import model_builder as builder
    from sam3.model.decoder import TransformerDecoder
    from sam3.model.model_misc import TransformerWrapper
    from torch import nn
    from torch.nn import functional as F

    class Trunk(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = nn.Module()
            self.model.stem, self.model.stages = model.stem, model.stages

        def forward(self, x):
            return self.model.stages(self.model.stem(x))

    class Student(nn.Module):
        def __init__(self, backbone):
            super().__init__()
            self.backbone = backbone
            self.head = nn.Sequential(
                nn.Conv2d(512, 1024, 1, bias=False),
                nn.BatchNorm2d(1024),
                nn.GELU(),
                nn.Conv2d(1024, 1024, 3, padding=1),
            )

        def forward(self, x):
            return F.interpolate(self.head(self.backbone(x)), size=(grid, grid), mode="bilinear", align_corners=False)

    class OneLevel(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model, self.channel_list = model, [1024]

        def forward(self, x):
            return [self.model(x)]

    trunk = OneLevel(Student(Trunk(timm.create_model("repvit_m1_1", pretrained=False))))
    neck = builder._create_vit_neck(builder._create_position_encoding(None), trunk, enable_inst_interactivity=False)
    backbone = builder._create_vl_backbone(neck, builder._create_text_encoder(str(merges)))

    # The stock builder precomputes decoder coordinates on CUDA. Build the same cache on the CPU.
    coordinates = TransformerDecoder._get_coords
    TransformerDecoder._get_coords = staticmethod(lambda height, width, device: coordinates(height, width, "cpu"))
    try:
        decoder = builder._create_transformer_decoder()
    finally:
        TransformerDecoder._get_coords = staticmethod(coordinates)

    return builder._create_sam3_model(
        backbone,
        TransformerWrapper(encoder=builder._create_transformer_encoder(), decoder=decoder, d_model=FEATURES),
        builder._create_geometry_encoder(),
        builder._create_segmentation_head(),
        builder._create_dot_product_scoring(),
        None,
        True,
    )


def detector_weights(stage1: dict, student: dict) -> dict:
    """Return the Stage 1 detector weights with the fine-tuned student's image encoder, under timm's trunk names."""
    import torch

    weights = {}
    for key, value in stage1.items():
        name = key.removeprefix("detector.")
        if name != key and not name.startswith(TRACKER_NECK):
            weights[name] = value

    for name, value in weights.items():
        if name.startswith(IMAGE_ENCODER):
            if student[name].shape != value.shape:
                raise ValueError(f"the student's {name} has shape {tuple(student[name].shape)}")
            weights[name] = student[name]
        elif not name.startswith("backbone.") and not torch.equal(student[name], value):
            raise ValueError(f"the checkpoints hold different weights for {name}, which both should share")

    return {trunk_key(name) if name.startswith(TRUNK) else name: value for name, value in weights.items()}


def trunk_key(key: str) -> str:
    """Map an upstream RepViT ``features`` key to timm's ``stem`` and ``stages`` names."""
    prefix, _, rest = key.partition("features.")
    index, rest = rest.split(".", 1)
    if index == "0":
        layer, rest = rest.split(".", 1)
        return prefix + {"0": "stem.conv1.", "2": "stem.conv2."}[layer] + rest

    blocks = []
    for stage, depth in enumerate(REPVIT_DEPTHS):
        if stage:
            blocks += [f"stages.{stage}.downsample.pre_block.", f"stages.{stage}.downsample."]
        blocks += [f"stages.{stage}.blocks.{block}." for block in range(depth)]
    block = blocks[int(index) - 1]

    names = {
        "token_mixer.0.": "token_mixer.",
        "token_mixer.1.": "se.",
        "channel_mixer.m.0.": "channel_mixer.conv1.",
        "channel_mixer.m.2.": "channel_mixer.conv2.",
    }
    if block.endswith(".downsample."):
        names = {
            "token_mixer.0.": "spatial_downsample.",
            "token_mixer.2.": "channel_downsample.",
            "channel_mixer.m.0.": "ffn.conv1.",
            "channel_mixer.m.2.": "ffn.conv2.",
        }
    for old, new in names.items():
        if rest.startswith(old):
            return prefix + block + new + rest.removeprefix(old)

    raise KeyError(f"unmapped RepViT checkpoint key: {key}")


def check_layout(upstream) -> None:
    """Fail when the upstream model has a setting the rewritten modules do not implement."""
    from image_model import GROUPS, HEADS, SCORE_LIMIT, SCORE_SCALE
    from layers import NORM_EPS
    from text_encoder import HEADS as TEXT_HEADS
    from torch import nn

    transformer, geometry = upstream.transformer, upstream.geometry_encoder
    encoder, decoder, scoring = transformer.encoder, transformer.decoder, upstream.dot_prod_scoring
    head, position = upstream.segmentation_head, upstream.backbone.vision_backbone.position_encoding
    text_blocks = upstream.backbone.language_backbone.encoder.transformer.resblocks

    def positions(layer):
        return layer.pos_enc_at_attn, layer.pos_enc_at_cross_attn_keys, layer.pos_enc_at_cross_attn_queries

    layers = [*encoder.layers, *geometry.encode]
    mlps = [decoder.bbox_embed, decoder.boxRPB_embed_x, decoder.boxRPB_embed_y, decoder.ref_point_head]
    mlps += [decoder.presence_token_head, head.mask_predictor.mask_embed]
    attentions = [(name, item) for name, item in upstream.named_modules() if isinstance(item, nn.MultiheadAttention)]
    norms = [item for item in upstream.modules() if isinstance(item, (nn.LayerNorm, nn.GroupNorm, nn.BatchNorm2d))]
    trunk = upstream.backbone.vision_backbone.modules()

    checks = {
        "position encoding": (position.num_pos_feats, position.temperature, position.normalize, position.scale)
        == (128, 10000, True, 2 * math.pi),
        "encoder layers": all(layer.pre_norm and layer.activation_str == "relu" for layer in layers),
        "fusion positions": all(positions(layer) == (True, False, False) for layer in encoder.layers),
        "geometry positions": all(positions(layer) == (False, True, False) for layer in geometry.encode),
        "encoder fusion": encoder.level_embed is None and not encoder.add_pooled_text_to_img_feat,
        "decoder": decoder.boxRPB == "log"
        and decoder.box_refine
        and decoder.presence_token is not None
        and decoder.use_normed_output_consistently,
        "MLPs": not any(mlp.residual or not isinstance(mlp.out_norm, nn.Identity) for mlp in mlps),
        "scoring": scoring.prompt_mlp.residual
        and scoring.clamp_logits
        and (float(scoring.scale), float(scoring.clamp_max_val)) == (SCORE_SCALE, SCORE_LIMIT),
        "mask head": head.pixel_decoder.interpolation_mode == "nearest"
        and not head.pixel_decoder.shared_conv
        and not head.no_dec,
        "text layer scale": all(isinstance(s, nn.Identity) for block in text_blocks for s in (block.ls_1, block.ls_2)),
        "attention": all(
            item._qkv_same_embed_dim and item.bias_k is None and not item.add_zero_attn for _, item in attentions
        ),
        "attention heads": all(
            item.num_heads == (TEXT_HEADS if name.startswith("backbone.") else HEADS) for name, item in attentions
        ),
        "normalization": {norm.eps for norm in norms} == {NORM_EPS},
        "group norms": {norm.num_groups for norm in head.pixel_decoder.norms} == {GROUPS},
        "GELU": {item.approximate for item in trunk if isinstance(item, nn.GELU)} == {"none"},
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"Unsupported EfficientSAM3 model: {', '.join(failed)}")


def upstream_outputs(upstream, pixels: np.ndarray, prompt: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the upstream text features, detections and mask logits in the exported graphs' layout."""
    import torch
    from sam3.model import box_ops
    from sam3.model.data_misc import FindStage

    backbone = upstream.backbone.forward_image(torch.from_numpy(pixels))
    backbone.update(upstream.backbone.forward_text([prompt], device="cpu"))
    boxes_and_points = ("input_boxes", "input_boxes_mask", "input_boxes_label", "input_points", "input_points_mask")
    find = FindStage(img_ids=torch.tensor([0]), text_ids=torch.tensor([0]), **dict.fromkeys(boxes_and_points))

    # The geometry encoder pins a host tensor for its CUDA copy, which a host without CUDA cannot do.
    pin_memory = torch.Tensor.pin_memory
    torch.Tensor.pin_memory = lambda tensor, *args, **kwargs: tensor
    try:
        out = upstream.forward_grounding(
            backbone_out=backbone, find_input=find, find_target=None, geometric_prompt=upstream._get_dummy_prompt()
        )
    finally:
        torch.Tensor.pin_memory = pin_memory

    scores = out["pred_logits"].sigmoid() * out["presence_logit_dec"].sigmoid().unsqueeze(1)
    boxes = box_ops.box_cxcywh_to_xyxy(out["pred_boxes"]) * IMAGE_SIZE
    detections = torch.cat([boxes, scores, torch.zeros_like(scores)], -1)
    features = backbone["language_features"][:CONTEXT].transpose(0, 1)

    return features.numpy(), detections.numpy(), out["pred_masks"].numpy()


def differences(expected, actual, tokens: int) -> dict[str, float]:
    """Return the largest differences between two (text features, detections, mask logits) results."""
    for reference, value in zip(expected, actual, strict=True):
        if reference.shape != value.shape or not (np.isfinite(reference).all() and np.isfinite(value).all()):
            raise ValueError(f"expected finite outputs of shape {reference.shape}, got {value.shape}")

    features, detections, masks = (
        np.abs(reference[0].astype(np.float64) - value[0]) for reference, value in zip(expected, actual, strict=True)
    )
    if np.any(actual[1][0, :, 5]):
        raise ValueError("the last detection column must be zero")

    # The image model ignores the text features of padding rows.
    boxes, masks = detections[:, :4].max(1), masks.reshape(len(masks), -1).max(1)
    confident = expected[1][0, :, 4] >= CONFIDENT

    return {
        "text_features": float(features[:tokens].max()),
        "scores": float(detections[:, 4].max()),
        "boxes_relative": float(boxes.max() / IMAGE_SIZE),
        "masks_relative": float(masks.max() / np.abs(expected[2]).max()),
        "boxes_px_confident": float(boxes[confident].max(initial=0.0)),
        "mask_logits_confident": float(masks[confident].max(initial=0.0)),
    }
