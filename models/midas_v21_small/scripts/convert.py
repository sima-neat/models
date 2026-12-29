"""Export the pinned MiDaS v2.1 Small checkpoint to a static 256x256 ONNX graph and apply surgery.py's rewrite.

See docs/getting-started.md for setup and commands.
"""

import shutil
import tempfile
from pathlib import Path, PurePosixPath

import numpy as np
from model_registry.dependencies import onnx_opset_version
from model_utils.convert import fetch_source, parse_arguments
from model_utils.onnx_graph import fold_constants, open_session, synthetic_input, validate_export
from surgery import INPUT, INPUT_SHAPE, OUTPUT, OUTPUT_SHAPE, prepare_model

MODEL_DIR = Path(__file__).resolve().parents[1]
CHECKPOINT = "midas_v21_small_256.pt"
SEEDS = range(123, 127)
# Each encoder stage's channels, and the decoder's width at that stage (MiDaS's features=64, expanded).
ENCODER_CHANNELS = (32, 48, 136, 384)
DECODER_CHANNELS = (64, 128, 256, 512)
# Operations that compute shapes at run time; the export must fold them all for the fixed input.
SHAPE_OPERATIONS = {"Shape", "ConstantOfShape", "Range", "ScatterND", "Where"}


def convert(source, output_dir):
    import torch

    output_dir.mkdir(parents=True, exist_ok=False)
    output_graph = output_dir / "model.onnx"
    torch.set_num_threads(4)

    with tempfile.TemporaryDirectory(prefix="midas_v21_small-") as temporary:
        work = Path(temporary)
        network = load_model(source)

        export = export_model(network, work / "export.onnx")
        fold_constants(export, {INPUT: INPUT_SHAPE})
        validate_export(export, {INPUT: INPUT_SHAPE}, {OUTPUT: OUTPUT_SHAPE}, forbidden_ops=SHAPE_OPERATIONS)

        # compile.py compiles the graph with the projections moved, so that graph is the one checked and published.
        prepared = prepare_model(export, work / "prepared")
        largest_difference = compare_with_pytorch(network, prepared)
        shutil.move(prepared, output_graph)

    print(
        f"Seeded PyTorch/ONNX depth check passed with seeds {SEEDS.start}-{SEEDS.stop - 1}, "
        f"largest difference {largest_difference:.2e}: {output_graph}"
    )

    return output_graph


def validate_source(source):
    declared = (source.get("type"), PurePosixPath(str(source.get("uri", ""))).name)
    if declared != ("file", CHECKPOINT):
        raise ValueError(f"Expected the checkpoint file {CHECKPOINT}, model.yaml declares {declared}")


def load_model(source):
    import torch

    network = build_network()
    # weights_only refuses anything but tensors; strict=True raises on any missing or unexpected weight.
    network.load_state_dict(torch.load(source, map_location="cpu", weights_only=True), strict=True)

    return network.cpu().float().eval()


def build_network():
    """MidasNet_small as MiDaS defines it for midas_v21_small_256, with the checkpoint's module names.

    The network is an EfficientNet-Lite3 encoder, here timm's tf_efficientnet_lite3, and a RefineNet-style decoder
    that fuses four encoder stages. Its modules keep the checkpoint's names, so the checkpoint loads strictly.
    """
    import timm
    import torch
    from torch import nn
    from torch.nn import functional

    class ResidualConvUnit(nn.Module):
        """MiDaS's ResidualConvUnit_custom without batch normalization."""

        def __init__(self, features, activation):
            super().__init__()
            self.conv1 = nn.Conv2d(features, features, kernel_size=3, padding=1)
            self.conv2 = nn.Conv2d(features, features, kernel_size=3, padding=1)
            self.activation = activation

        def forward(self, x):
            return self.conv2(self.activation(self.conv1(self.activation(x)))) + x

    class FeatureFusionBlock(nn.Module):
        """MiDaS's FeatureFusionBlock_custom: add the refined skip, refine, upsample 2x and project."""

        def __init__(self, features, activation, expand):
            super().__init__()
            self.out_conv = nn.Conv2d(features, features // 2 if expand else features, kernel_size=1)
            self.resConfUnit1 = ResidualConvUnit(features, activation)
            self.resConfUnit2 = ResidualConvUnit(features, activation)

        def forward(self, x, skip=None):
            if skip is not None:
                x = x + self.resConfUnit1(skip)
            x = functional.interpolate(self.resConfUnit2(x), scale_factor=2, mode="bilinear", align_corners=True)
            return self.out_conv(x)

    class Upsample(nn.Module):
        """MiDaS's Interpolate(scale_factor=2, mode="bilinear"), which keeps align_corners=False. The authors'
        TorchScript trace of their training code uses True here; both score the same on NYU Depth V2."""

        def forward(self, x):
            return functional.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)

    class MidasSmall(nn.Module):
        def __init__(self):
            super().__init__()
            # exportable=True is how MiDaS builds the encoder: TensorFlow "same" padding in an exportable form.
            encoder = timm.create_model("tf_efficientnet_lite3", pretrained=False, exportable=True)
            self.pretrained = nn.Module()
            # MiDaS's first stage is (conv_stem, bn1, act1, block 0, block 1). timm's bn1 applies the ReLU6 itself,
            # so the activation's slot holds an identity and the blocks keep their checkpoint indices.
            self.pretrained.layer1 = nn.Sequential(encoder.conv_stem, encoder.bn1, nn.Identity(), *encoder.blocks[0:2])
            self.pretrained.layer2 = nn.Sequential(*encoder.blocks[2:3])
            self.pretrained.layer3 = nn.Sequential(*encoder.blocks[3:5])
            self.pretrained.layer4 = nn.Sequential(*encoder.blocks[5:9])
            activation = nn.ReLU(False)
            self.scratch = nn.Module()
            for index, (channels, features) in enumerate(zip(ENCODER_CHANNELS, DECODER_CHANNELS), start=1):
                convolution = nn.Conv2d(channels, features, kernel_size=3, padding=1, bias=False)
                setattr(self.scratch, f"layer{index}_rn", convolution)
            self.scratch.refinenet4 = FeatureFusionBlock(DECODER_CHANNELS[3], activation, expand=True)
            self.scratch.refinenet3 = FeatureFusionBlock(DECODER_CHANNELS[2], activation, expand=True)
            self.scratch.refinenet2 = FeatureFusionBlock(DECODER_CHANNELS[1], activation, expand=True)
            self.scratch.refinenet1 = FeatureFusionBlock(DECODER_CHANNELS[0], activation, expand=False)
            features = DECODER_CHANNELS[0]
            self.scratch.output_conv = nn.Sequential(
                nn.Conv2d(features, features // 2, kernel_size=3, padding=1),
                Upsample(),
                nn.Conv2d(features // 2, 32, kernel_size=3, padding=1),
                activation,
                nn.Conv2d(32, 1, kernel_size=1),
                # non_negative=True: relative inverse depth is never negative.
                nn.ReLU(True),
                nn.Identity(),
            )

        def forward(self, pixel_values):
            layer1 = self.pretrained.layer1(pixel_values)
            layer2 = self.pretrained.layer2(layer1)
            layer3 = self.pretrained.layer3(layer2)
            layer4 = self.pretrained.layer4(layer3)
            path = self.scratch.refinenet4(self.scratch.layer4_rn(layer4))
            path = self.scratch.refinenet3(path, self.scratch.layer3_rn(layer3))
            path = self.scratch.refinenet2(path, self.scratch.layer2_rn(layer2))
            path = self.scratch.refinenet1(path, self.scratch.layer1_rn(layer1))
            return torch.squeeze(self.scratch.output_conv(path), dim=1)

    return MidasSmall()


def export_model(network, path):
    import torch

    with torch.inference_mode():
        torch.onnx.export(
            network,
            (torch.from_numpy(synthetic_input(SEEDS[0], INPUT_SHAPE)),),
            str(path),
            input_names=[INPUT],
            output_names=[OUTPUT],
            opset_version=onnx_opset_version(),
            dynamo=False,
        )

    return path


def compare_with_pytorch(network, graph):
    """Compare the rewritten graph's depth with the checkpoint's on each seed and return the largest difference."""
    import torch

    session = open_session(graph)
    largest_difference = 0.0
    for seed in SEEDS:
        sample = synthetic_input(seed, INPUT_SHAPE)
        with torch.inference_mode():
            expected = network(torch.from_numpy(sample)).numpy()
        (actual,) = session.run([OUTPUT], {INPUT: sample})
        compare_outputs(expected, actual)
        largest_difference = max(largest_difference, float(np.max(np.abs(actual - expected))))

    return largest_difference


def compare_outputs(expected, actual):
    if expected.shape != actual.shape or expected.shape != OUTPUT_SHAPE:
        raise ValueError("Unexpected shape for predicted_depth")
    if not np.isfinite(expected).all() or not np.isfinite(actual).all():
        raise ValueError("Non-finite predicted_depth")
    # Relative inverse depth has no fixed scale, so the tolerance follows the map's own range.
    scale = max(float(np.abs(expected).max()), 1.0)
    np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-4 * scale, err_msg="predicted_depth")


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()
