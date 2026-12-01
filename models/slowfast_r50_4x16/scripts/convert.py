"""Export SlowFast R50 4x16 from its PySlowFast Caffe2 checkpoint and check ONNX against PyTorch.

PySlowFast cannot be imported without Detectron2 and its training stack, so this script builds the same network
from PyTorch layers: every module carries PySlowFast's name, and PySlowFast's Caffe2 name conversion maps each
checkpoint blob onto exactly one parameter or BatchNorm statistic. The export is PySlowFast's eval forward pass at
one 224x224 view: the slow and fast pathway clips in, the 400 Kinetics-400 class probabilities out.
"""

import argparse
import pickle
import re
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import onnx
from model_registry.dependencies import onnx_opset_version, require_onnx_opset_version
from model_registry.fetch import Fetcher
from model_registry.model import load_and_validate_model

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = "SLOWFAST_4x16_R50.pkl"
EXPORTER = "2.8.0"
CLASSES = 400
CROP = 224
FAST_FRAMES = 32
# SLOWFAST.ALPHA: the slow pathway sees one frame for every eight of the fast pathway.
ALPHA = 8
INPUTS = {
    "slow": [1, 3, FAST_FRAMES // ALPHA, CROP, CROP],
    "fast": [1, 3, FAST_FRAMES, CROP, CROP],
}
OUTPUTS = {"probabilities": [1, CLASSES]}
INTERFACE = {**INPUTS, **OUTPUTS}
# PySlowFast's Caffe2 name conversion (slowfast/utils/c2_model_loading.py at the upstream revision), keeping the
# rules this checkpoint's blobs reach. They run in order, each on the previous rule's result.
CAFFE2_NAME_RULES = [
    (r"^t_pool1_subsample_bn_(.*)", r"s1_fuse.bn.\1"),
    (r"^t_pool1_subsample_(.*)", r"s1_fuse.conv_f2s.\1"),
    (r"^t_res([0-9]+)_([0-9]+)_branch2c_bn_subsample_bn_(.*)", r"s\1_fuse.bn.\3"),
    (r"^t_res([0-9]+)_([0-9]+)_branch2c_bn_subsample_(.*)", r"s\1_fuse.conv_f2s.\3"),
    (r"^res([0-9]+)_([0-9]+)_branch([0-9]+)([a-z])_(.*)", r"s\1.pathway0_res\2.branch\3.\4_\5"),
    (r"^res_conv1_bn_(.*)", r"s1.pathway0_stem.bn.\1"),
    (r"^conv1_(.*)", r"s1.pathway0_stem.conv.\1"),
    (r"^res([0-9]+)_([0-9]+)_branch([0-9]+)_(.*)", r"s\1.pathway0_res\2.branch\3_\4"),
    (r"^t_res([0-9]+)_([0-9]+)_branch([0-9]+)([a-z])_(.*)", r"s\1.pathway1_res\2.branch\3.\4_\5"),
    (r"^t_res_conv1_bn_(.*)", r"s1.pathway1_stem.bn.\1"),
    (r"^t_conv1_(.*)", r"s1.pathway1_stem.conv.\1"),
    (r"^t_res([0-9]+)_([0-9]+)_branch([0-9]+)_(.*)", r"s\1.pathway1_res\2.branch\3_\4"),
    (r"pred_(.*)", r"head.projection.\1"),
    (r"(.*)bn.b\Z", r"\1bn.bias"),
    (r"(.*)bn.s\Z", r"\1bn.weight"),
    (r"(.*)bn.rm\Z", r"\1bn.running_mean"),
    (r"(.*)bn.riv\Z", r"\1bn.running_var"),
    (r"(.*)[\._]b\Z", r"\1.bias"),
    (r"(.*)[\._]w\Z", r"\1.weight"),
]
SEEDS = range(7, 10)
# Largest difference allowed between PyTorch's and ONNX Runtime's class probabilities. PyTorch 2.8.0 and ONNX
# Runtime 1.21.1 differed by at most 3e-7 on these seeds, whose largest probability is 0.19; the margin covers other
# CPUs' kernels.
PROBABILITY_TOLERANCE = 1e-5


def validate_source(source: dict) -> None:
    declared = PurePosixPath(str(source.get("uri", ""))).name
    if declared != CHECKPOINT:
        raise ValueError(f"Expected the checkpoint file {CHECKPOINT}, model.yaml declares {declared!r}")


def validate_export(path: Path) -> None:
    model = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(model)
    require_onnx_opset_version(model)
    values = [*model.graph.input, *model.graph.output]
    if [value.name for value in values] != list(INTERFACE):
        raise ValueError(f"Expected inputs and outputs {list(INTERFACE)}")
    for value in values:
        tensor = value.type.tensor_type
        shape = [dimension.dim_value for dimension in tensor.shape.dim]
        if tensor.elem_type != onnx.TensorProto.FLOAT or shape != INTERFACE[value.name]:
            raise ValueError(f"Unexpected dtype or shape for {value.name}")
    if any(tensor.data_location == onnx.TensorProto.EXTERNAL for tensor in model.graph.initializer):
        raise ValueError("This conversion workflow requires one self-contained ONNX file")


def caffe2_name(blob: str) -> str:
    """The PyTorch parameter name PySlowFast gives a Caffe2 blob."""
    for pattern, replacement in CAFFE2_NAME_RULES:
        blob = re.sub(pattern, replacement, blob)
    return blob


def is_optimizer_state(blob: str) -> bool:
    """Momentum buffers, the learning rate and the iteration count, which inference never reads."""
    return blob.endswith("_momentum") or blob in {"lr", "model_iter"}


def checkpoint_state(blobs: dict, expected: dict) -> dict:
    """Each network tensor from its Caffe2 blob, requiring every blob to fill one tensor of the same shape."""
    import torch

    state = {}
    for blob, value in blobs.items():
        if is_optimizer_state(blob):
            continue
        name = caffe2_name(blob)
        if name not in expected:
            raise ValueError(f"Caffe2 blob {blob} maps to {name}, which the network does not have")
        array = np.asarray(value, dtype=np.float32)
        if array.shape != tuple(expected[name].shape):
            expected_shape = tuple(expected[name].shape)
            raise ValueError(f"Caffe2 blob {blob} has shape {array.shape}, {name} expects {expected_shape}")
        state[name] = torch.from_numpy(array.copy())
    missing = sorted(set(expected) - set(state))
    if missing:
        raise ValueError(f"The checkpoint fills no tensor for {len(missing)} names, such as {missing[0]}")
    return state


def build_network() -> Any:
    """PySlowFast's SlowFast R50 4x16 (configs/Kinetics/c2/SLOWFAST_4x16_R50.yaml) in eval mode.

    Each class below is the PySlowFast module of the same name, with its submodule names, kept to the branches this
    configuration takes. Dropout before the projection is left out, because eval mode skips it.
    """
    import torch
    from torch import nn

    class ResNetBasicStem(nn.Module):
        def __init__(self, channels_in, channels_out, temporal_kernel):
            super().__init__()
            self.conv = nn.Conv3d(
                channels_in, channels_out, (temporal_kernel, 7, 7), stride=(1, 2, 2),
                padding=(temporal_kernel // 2, 3, 3), bias=False,
            )
            self.bn = nn.BatchNorm3d(channels_out)
            self.relu = nn.ReLU()
            self.pool_layer = nn.MaxPool3d((1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))

        def forward(self, x):
            return self.pool_layer(self.relu(self.bn(self.conv(x))))

    class VideoModelStem(nn.Module):
        def __init__(self):
            super().__init__()
            self.pathway0_stem = ResNetBasicStem(3, 64, 1)
            self.pathway1_stem = ResNetBasicStem(3, 8, 5)

        def forward(self, x):
            return [self.pathway0_stem(x[0]), self.pathway1_stem(x[1])]

    class FuseFastToSlow(nn.Module):
        def __init__(self, channels_in):
            super().__init__()
            # FUSION_CONV_CHANNEL_RATIO 2 and FUSION_KERNEL_SZ 5, strided by ALPHA in time.
            self.conv_f2s = nn.Conv3d(
                channels_in, channels_in * 2, (5, 1, 1), stride=(ALPHA, 1, 1), padding=(2, 0, 0), bias=False
            )
            self.bn = nn.BatchNorm3d(channels_in * 2)
            self.relu = nn.ReLU()

        def forward(self, x):
            fused = self.relu(self.bn(self.conv_f2s(x[1])))
            return [torch.cat([x[0], fused], 1), x[1]]

    class BottleneckTransform(nn.Module):
        def __init__(self, channels_in, channels_out, temporal_kernel, stride, channels_inner):
            super().__init__()
            self.a = nn.Conv3d(
                channels_in, channels_inner, (temporal_kernel, 1, 1), padding=(temporal_kernel // 2, 0, 0), bias=False
            )
            self.a_bn = nn.BatchNorm3d(channels_inner)
            self.a_relu = nn.ReLU()
            self.b = nn.Conv3d(
                channels_inner, channels_inner, (1, 3, 3), stride=(1, stride, stride), padding=(0, 1, 1), bias=False
            )
            self.b_bn = nn.BatchNorm3d(channels_inner)
            self.b_relu = nn.ReLU()
            self.c = nn.Conv3d(channels_inner, channels_out, 1, bias=False)
            self.c_bn = nn.BatchNorm3d(channels_out)

        def forward(self, x):
            x = self.a_relu(self.a_bn(self.a(x)))
            x = self.b_relu(self.b_bn(self.b(x)))
            return self.c_bn(self.c(x))

    class ResBlock(nn.Module):
        def __init__(self, channels_in, channels_out, temporal_kernel, stride, channels_inner):
            super().__init__()
            if channels_in != channels_out or stride != 1:
                self.branch1 = nn.Conv3d(channels_in, channels_out, 1, stride=(1, stride, stride), bias=False)
                self.branch1_bn = nn.BatchNorm3d(channels_out)
            self.branch2 = BottleneckTransform(channels_in, channels_out, temporal_kernel, stride, channels_inner)
            self.relu = nn.ReLU()

        def forward(self, x):
            residual = self.branch2(x)
            shortcut = self.branch1_bn(self.branch1(x)) if hasattr(self, "branch1") else x
            return self.relu(shortcut + residual)

    class ResStage(nn.Module):
        def __init__(self, channels_in, channels_out, channels_inner, temporal_kernels, stride, blocks):
            super().__init__()
            self.blocks = blocks
            for pathway in range(2):
                for index in range(blocks):
                    block = ResBlock(
                        channels_in[pathway] if index == 0 else channels_out[pathway],
                        channels_out[pathway],
                        temporal_kernels[pathway],
                        stride if index == 0 else 1,
                        channels_inner[pathway],
                    )
                    self.add_module(f"pathway{pathway}_res{index}", block)

        def forward(self, x):
            outputs = []
            for pathway in range(2):
                value = x[pathway]
                for index in range(self.blocks):
                    value = getattr(self, f"pathway{pathway}_res{index}")(value)
                outputs.append(value)
            return outputs

    class ResNetBasicHead(nn.Module):
        def __init__(self):
            super().__init__()
            # The final feature maps are 4x7x7 (slow) and 32x7x7 (fast) at a 224x224 input.
            self.pathway0_avgpool = nn.AvgPool3d((FAST_FRAMES // ALPHA, CROP // 32, CROP // 32), stride=1)
            self.pathway1_avgpool = nn.AvgPool3d((FAST_FRAMES, CROP // 32, CROP // 32), stride=1)
            self.projection = nn.Linear(2048 + 256, CLASSES)
            self.act = nn.Softmax(dim=4)

        def forward(self, x):
            pooled = torch.cat([self.pathway0_avgpool(x[0]), self.pathway1_avgpool(x[1])], 1)
            # (N, C, T, H, W) -> (N, T, H, W, C), so the projection reads the channels.
            probabilities = self.act(self.projection(pooled.permute((0, 2, 3, 4, 1))))
            return probabilities.view(probabilities.shape[0], -1)

    class SlowFast(nn.Module):
        def __init__(self):
            super().__init__()
            self.s1 = VideoModelStem()
            self.s1_fuse = FuseFastToSlow(8)
            self.s2 = ResStage([80, 8], [256, 32], [64, 8], [1, 3], 1, 3)
            self.s2_fuse = FuseFastToSlow(32)
            # _POOL1 for slowfast is 1x1x1 with stride 1 on both pathways.
            self.pathway0_pool = nn.MaxPool3d(1, stride=1)
            self.pathway1_pool = nn.MaxPool3d(1, stride=1)
            self.s3 = ResStage([320, 32], [512, 64], [128, 16], [1, 3], 2, 4)
            self.s3_fuse = FuseFastToSlow(64)
            self.s4 = ResStage([640, 64], [1024, 128], [256, 32], [3, 3], 2, 6)
            self.s4_fuse = FuseFastToSlow(128)
            self.s5 = ResStage([1280, 128], [2048, 256], [512, 64], [3, 3], 2, 3)
            self.head = ResNetBasicHead()

        def forward(self, slow, fast):
            x = self.s2_fuse(self.s2(self.s1_fuse(self.s1([slow, fast]))))
            x = [self.pathway0_pool(x[0]), self.pathway1_pool(x[1])]
            x = self.s4_fuse(self.s4(self.s3_fuse(self.s3(x))))
            return self.head(self.s5(x))

    return SlowFast().eval()


def load_checkpoint(network: Any, checkpoint: Path) -> Any:
    with checkpoint.open("rb") as stream:
        blobs = pickle.load(stream, encoding="latin1")["blobs"]
    expected = {name: value for name, value in network.state_dict().items() if not name.endswith("num_batches_tracked")}
    network.load_state_dict(checkpoint_state(blobs, expected), strict=False)
    return network


def convert(source: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=False)
    output = output_dir / "model.onnx"
    import onnxruntime as ort
    import torch

    if torch.__version__.split("+")[0] != EXPORTER:
        raise RuntimeError(f"Expected PyTorch {EXPORTER}, found {torch.__version__}")
    torch.set_num_threads(4)
    network = load_checkpoint(build_network(), source)
    with torch.inference_mode():
        torch.onnx.export(
            network, tuple(torch.zeros(shape) for shape in INPUTS.values()), str(output),
            input_names=list(INPUTS), output_names=list(OUTPUTS), opset_version=onnx_opset_version(),
            do_constant_folding=True, dynamo=False,
        )
    validate_export(output)

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(output), sess_options=options, providers=["CPUExecutionProvider"])
    for seed in SEEDS:
        random = np.random.RandomState(seed)
        clips = {name: random.standard_normal(shape).astype(np.float32) for name, shape in INPUTS.items()}
        with torch.inference_mode():
            expected = network(*(torch.from_numpy(clip) for clip in clips.values())).numpy()
        (actual,) = session.run(None, clips)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=PROBABILITY_TOLERANCE)
    print(f"Synthetic-input PyTorch/ONNX probability check passed with seeds {SEEDS.start}-{SEEDS.stop - 1}: {output}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conversion", default="default", help="conversion entry in model.yaml")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    conversions = load_and_validate_model(MODEL_DIR).get("conversion", {})
    if args.conversion not in conversions:
        parser.error(f"unknown conversion {args.conversion!r}; model.yaml declares: {', '.join(sorted(conversions))}")
    source = conversions[args.conversion]["source"]
    validate_source(source)
    path, *_ = Fetcher().fetch_source(source)
    convert(path, args.output_dir.resolve())


if __name__ == "__main__":
    main()
