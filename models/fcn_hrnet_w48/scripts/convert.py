"""Export FCN-HRNet-W48 (ADE20K, 512x512) from its MMSegmentation checkpoint, cut it with surgery.py and check it.

See docs/getting-started.md for environment setup and conversion commands.
"""

import shutil
import tempfile
from pathlib import Path, PurePosixPath

import numpy as np
from model_registry.dependencies import onnx_opset_version
from model_utils.convert import fetch_source, parse_arguments
from model_utils.onnx_graph import fold_constants, open_session, validate_export
from surgery import CLASS_COUNT, EXPORT_OUTPUT_SHAPE, INPUT, INPUT_SHAPE, OUTPUT, OUTPUT_SHAPE, prepare_model

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = "fcn_hr48_512x512_160k_ade20k_20200614_214407-a52fc02c.pth"
# Each branch's channels. Branch i runs at 1/2**(i + 2) of the input resolution.
WIDTHS = (48, 96, 192, 384)
# Random inputs, how far each logit may be from PyTorch's, and the share of pixels that must keep their class.
SEEDS = range(123, 133)
RTOL, ATOL = 1e-3, 1e-3
MIN_CLASS_AGREEMENT = 0.999


def convert(source, output_dir):
    import torch

    output_dir.mkdir(parents=True, exist_ok=False)
    output_graph = output_dir / "model.onnx"
    torch.set_num_threads(4)
    network = load_model(source)

    with tempfile.TemporaryDirectory(prefix="fcn-hrnet-") as temporary:
        work = Path(temporary)
        export = export_model(network, work / "export.onnx")
        fold_constants(export, {INPUT: INPUT_SHAPE}, perform_optimization=True)
        validate_export(export, {INPUT: INPUT_SHAPE}, {OUTPUT: EXPORT_OUTPUT_SHAPE})

        # compile.py compiles the graph cut at the decode head's logits, so that graph is the one checked and published.
        cut_graph = prepare_model(export, work / "prepared")
        largest_difference = compare_outputs(network, cut_graph)
        shutil.move(cut_graph, output_graph)

    print(
        f"Synthetic-input PyTorch/ONNX decode-head logits check passed with seeds {SEEDS.start}-{SEEDS.stop - 1}, "
        f"largest difference {largest_difference:.2e}: {output_graph}"
    )

    return output_graph


def validate_source(source):
    declared = (source.get("type"), PurePosixPath(str(source.get("uri", ""))).name)
    if declared != ("file", CHECKPOINT):
        raise ValueError(f"Expected the checkpoint file {CHECKPOINT}, model.yaml declares {declared}")


def load_model(source):
    """The rebuilt network with every checkpoint tensor loaded strictly, through PyTorch's weights-only unpickler."""
    import torch

    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    classes = (checkpoint.get("meta") or {}).get("CLASSES")
    if classes is not None and len(classes) != CLASS_COUNT:
        raise ValueError(f"Expected {CLASS_COUNT} ADE20K classes, the checkpoint names {len(classes)}")

    network = build_network(WIDTHS, CLASS_COUNT)
    network.load_state_dict(checkpoint["state_dict"], strict=True)

    return network.eval()


def build_network(widths, class_count):
    """FCN with an HRNetV2 backbone in MMSegmentation's module layout, so the checkpoint's keys load unchanged.

    Ports MMSegmentation's hrnet.py, decode_head.py, fcn_head.py and wrappers.py (Apache-2.0) as they run at inference.
    """
    # Plain PyTorch, as MMSegmentation's own modules need mmcv, which has no wheel for the conversion environment.
    import torch
    from torch import nn
    from torch.nn import functional

    def norm(channels):
        # The checkpoint's SyncBN layers run as BatchNorm2d at inference.
        return nn.BatchNorm2d(channels, eps=1e-5)

    def resize(tensor, size):
        # MMSegmentation's resize as HRNet and its decode head call it: bilinear, align_corners=False.
        return functional.interpolate(tensor, size=size, mode="bilinear", align_corners=False)

    class Upsample(nn.Module):
        """MMSegmentation's parameter-free Upsample: a resize to the input size times scale_factor, rounded down."""

        def __init__(self, scale_factor):
            super().__init__()
            self.scale_factor = float(scale_factor)

        def forward(self, tensor):
            return resize(tensor, [int(size * self.scale_factor) for size in tensor.shape[-2:]])

    class BasicBlock(nn.Module):
        def __init__(self, channels):
            super().__init__()
            self.conv1 = nn.Conv2d(channels, channels, 3, 1, 1, bias=False)
            self.bn1 = norm(channels)
            self.conv2 = nn.Conv2d(channels, channels, 3, 1, 1, bias=False)
            self.bn2 = norm(channels)
            self.relu = nn.ReLU()

        def forward(self, tensor):
            out = self.relu(self.bn1(self.conv1(tensor)))
            return self.relu(self.bn2(self.conv2(out)) + tensor)

    class Bottleneck(nn.Module):
        def __init__(self, inplanes, planes, downsample=None):
            super().__init__()
            self.conv1 = nn.Conv2d(inplanes, planes, 1, bias=False)
            self.bn1 = norm(planes)
            self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
            self.bn2 = norm(planes)
            self.conv3 = nn.Conv2d(planes, planes * 4, 1, bias=False)
            self.bn3 = norm(planes * 4)
            self.relu = nn.ReLU()
            self.downsample = downsample

        def forward(self, tensor):
            identity = tensor if self.downsample is None else self.downsample(tensor)
            out = self.relu(self.bn1(self.conv1(tensor)))
            out = self.relu(self.bn2(self.conv2(out)))
            return self.relu(self.bn3(self.conv3(out)) + identity)

    class HRModule(nn.Module):
        """Parallel branches of four basic blocks, then every branch receives every other branch's features."""

        def __init__(self, channels):
            super().__init__()
            count = len(channels)
            self.branches = nn.ModuleList(nn.Sequential(*[BasicBlock(c) for _ in range(4)]) for c in channels)
            rows = []
            for i in range(count):
                row = []
                for j in range(count):
                    if j > i:
                        row.append(
                            nn.Sequential(
                                nn.Conv2d(channels[j], channels[i], 1, bias=False),
                                norm(channels[i]),
                                Upsample(2 ** (j - i)),
                            )
                        )
                    elif j == i:
                        row.append(None)
                    else:
                        steps = []
                        for k in range(i - j):
                            out = channels[i] if k == i - j - 1 else channels[j]
                            step = [nn.Conv2d(channels[j], out, 3, 2, 1, bias=False), norm(out)]
                            if k < i - j - 1:
                                step.append(nn.ReLU())
                            steps.append(nn.Sequential(*step))
                        row.append(nn.Sequential(*steps))
                rows.append(nn.ModuleList(row))
            self.fuse_layers = nn.ModuleList(rows) if count > 1 else None
            self.relu = nn.ReLU()

        def forward(self, tensors):
            tensors = [branch(tensor) for branch, tensor in zip(self.branches, tensors, strict=True)]
            if self.fuse_layers is None:
                return tensors
            fused = []
            for i, row in enumerate(self.fuse_layers):
                terms = []
                for j, layer in enumerate(row):
                    if j == i:
                        terms.append(tensors[j])
                    elif j > i:
                        # Upsampled by 2**(j - i) and then resized to branch i's size, as MMSegmentation does even
                        # where the sizes already match.
                        terms.append(resize(layer(tensors[j]), tensors[i].shape[2:]))
                    else:
                        terms.append(layer(tensors[j]))
                # Summed in branch order from the first term, as MMSegmentation sums them.
                total = terms[0]
                for term in terms[1:]:
                    total = total + term
                fused.append(self.relu(total))
            return fused

    def transition(previous, current):
        layers = []
        for i, channels in enumerate(current):
            if i < len(previous):
                same = channels == previous[i]
                layers.append(
                    None
                    if same
                    else nn.Sequential(nn.Conv2d(previous[i], channels, 3, 1, 1, bias=False), norm(channels), nn.ReLU())
                )
            else:
                steps = []
                for j in range(i + 1 - len(previous)):
                    out = channels if j == i - len(previous) else previous[-1]
                    steps.append(nn.Sequential(nn.Conv2d(previous[-1], out, 3, 2, 1, bias=False), norm(out), nn.ReLU()))
                layers.append(nn.Sequential(*steps))
        return nn.ModuleList(layers)

    class HRNet(nn.Module):
        """HRNetV2: a stride-4 stem and a bottleneck stage, then stages of one, four and three modules."""

        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 64, 3, 2, 1, bias=False)
            self.bn1 = norm(64)
            self.conv2 = nn.Conv2d(64, 64, 3, 2, 1, bias=False)
            self.bn2 = norm(64)
            self.relu = nn.ReLU()
            downsample = nn.Sequential(nn.Conv2d(64, 256, 1, bias=False), norm(256))
            self.layer1 = nn.Sequential(Bottleneck(64, 64, downsample), *[Bottleneck(256, 64) for _ in range(3)])
            self.transition1 = transition([256], widths[:2])
            self.stage2 = nn.Sequential(HRModule(widths[:2]))
            self.transition2 = transition(widths[:2], widths[:3])
            self.stage3 = nn.Sequential(*[HRModule(widths[:3]) for _ in range(4)])
            self.transition3 = transition(widths[:3], widths)
            self.stage4 = nn.Sequential(*[HRModule(widths) for _ in range(3)])

        @staticmethod
        def branch_inputs(layers, tensors):
            return [
                tensors[i] if layer is None else layer(tensors[i] if i < len(tensors) else tensors[-1])
                for i, layer in enumerate(layers)
            ]

        def forward(self, image):
            features = self.layer1(self.relu(self.bn2(self.conv2(self.relu(self.bn1(self.conv1(image)))))))
            tensors = [layer(features) for layer in self.transition1]
            stages = ((self.stage2, self.transition2), (self.stage3, self.transition3), (self.stage4, None))
            for stage, layers in stages:
                for module in stage:
                    tensors = module(tensors)
                if layers is not None:
                    tensors = self.branch_inputs(layers, tensors)
            return tensors

    class ConvModule(nn.Module):
        def __init__(self, channels):
            super().__init__()
            self.conv = nn.Conv2d(channels, channels, 1, bias=False)
            self.bn = norm(channels)
            self.activate = nn.ReLU()

        def forward(self, tensor):
            return self.activate(self.bn(self.conv(tensor)))

    class FCNHead(nn.Module):
        """MMSegmentation's FCNHead with resize_concat: all branches, branch 0 too, resized to branch 0's size."""

        def __init__(self):
            super().__init__()
            channels = sum(widths)
            self.convs = nn.Sequential(ConvModule(channels))
            self.conv_seg = nn.Conv2d(channels, class_count, 1)

        def forward(self, tensors):
            size = tensors[0].shape[2:]
            features = torch.cat([resize(tensor, size) for tensor in tensors], dim=1)
            return self.conv_seg(self.convs(features))

    class FCNHRNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = HRNet()
            self.decode_head = FCNHead()

        def forward(self, image):
            # MMSegmentation's predict_by_feat resizes the logits to the network input before post-processing.
            return resize(self.decode_head(self.backbone(image)), image.shape[2:])

    return FCNHRNet()


def export_model(network, path):
    import torch

    torch.onnx.export(
        network,
        (torch.zeros(INPUT_SHAPE),),
        str(path),
        input_names=[INPUT],
        output_names=[OUTPUT],
        opset_version=onnx_opset_version(),
        do_constant_folding=True,
        dynamo=False,
    )

    return path


def compare_outputs(network, graph):
    """Compare the cut graph with the PyTorch decode head's logits on each seed and return the largest difference."""
    import torch

    session = open_session(graph)
    largest_difference = 0.0
    for seed in SEEDS:
        # Normalized images lie in about [-2.1, 2.7]. The samples cover that range.
        sample = np.random.RandomState(seed).uniform(-2.1, 2.7, INPUT_SHAPE).astype(np.float32)
        with torch.inference_mode():
            # The decode head's logits, before the resize to the input that surgery.py cuts.
            expected = network.decode_head(network.backbone(torch.from_numpy(sample))).numpy()

        (actual,) = session.run([OUTPUT], {INPUT: sample})
        compare_logits(expected, actual)
        largest_difference = max(largest_difference, float(np.max(np.abs(actual - expected))))

    return largest_difference


def compare_logits(expected, actual):
    """The ONNX logits must match PyTorch's and pick the same class at nearly every pixel."""
    if actual.shape != expected.shape or list(actual.shape) != OUTPUT_SHAPE or not np.isfinite(actual).all():
        raise ValueError(f"Unexpected or non-finite logits: {actual.shape} vs {expected.shape}")

    np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL)
    agreement = float(np.mean(actual.argmax(1) == expected.argmax(1)))
    if agreement < MIN_CLASS_AGREEMENT:
        raise ValueError(f"ONNX and PyTorch agree on only {agreement:.4%} of pixel classes")


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()
