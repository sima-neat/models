"""Export RetinaFace MobileNet 0.25 from its official checkpoint and cut it at its nine raw heads.

See docs/getting-started.md for the conversion environment and command.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from model_registry.dependencies import onnx_opset_version
from model_utils.convert import fetch_source, parse_arguments
from model_utils.onnx_graph import open_session, validate_export
from surgery import INPUT, INPUT_SHAPE, OUTPUTS, SOURCE_OUTPUT_SHAPES, prepare_model
from utils.convert_helpers import compare_with_upstream, load_upstream

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = "mobilenet0.25_Final.pth"
UPSTREAM_CODE = ["models/net.py", "models/retinaface.py"]
SOURCE = ("file_set", CHECKPOINT, [CHECKPOINT, *UPSTREAM_CODE])
# The network settings of cfg_mnet in upstream's data/config.py, written out so a change upstream cannot move the
# reference. pretrain is off because the checkpoint already holds the trained backbone.
CONFIG = {
    "name": "mobilenet0.25",
    "pretrain": False,
    "return_layers": {"stage1": 1, "stage2": 2, "stage3": 3},
    "in_channel": 32,
    "out_channel": 64,
}
# The model takes BGR pixels in [0, 255] minus a mean near the middle of that range, so random inputs span about
# this much. The tolerances bound how far the predictions rebuilt from the raw heads may be from PyTorch's.
SAMPLE_RANGE = (-128.0, 128.0)
SEEDS = range(123, 133)
RTOL, ATOL = 1e-3, 1e-3


def convert(source: Path, output_dir: Path) -> Path:
    import torch

    output_dir.mkdir(parents=True, exist_ok=False)
    output_graph = output_dir / "model.onnx"
    torch.set_num_threads(4)

    detector = load_model(source)

    with tempfile.TemporaryDirectory(prefix="retinaface_mobilenet_0_25-") as temporary:
        work = Path(temporary)
        export = export_model(detector, work / "export.onnx")
        validate_export(export, {INPUT: INPUT_SHAPE}, SOURCE_OUTPUT_SHAPES)

        # compile.py compiles the graph cut at its raw heads, so that graph is the one checked and published.
        cut_graph = prepare_model(export, work / "graphs")
        largest_difference = compare_outputs(detector, cut_graph)
        shutil.move(cut_graph, output_graph)

    print(
        f"Seeded PyTorch/ONNX check of boxes, face probabilities and landmarks passed with seeds "
        f"{SEEDS.start}-{SEEDS.stop - 1}, largest difference {largest_difference:.2e}: {output_graph}"
    )

    return output_graph


def validate_source(source: dict[str, Any]) -> None:
    declared = (source.get("type"), source.get("entrypoint"), [item.get("path") for item in source.get("files", [])])
    if declared != SOURCE:
        raise ValueError(f"Expected the upstream file set {SOURCE}, model.yaml declares {declared}")


def load_model(checkpoint: Path) -> Any:
    """Return upstream's RetinaFace in its test phase, built from the code beside the checkpoint, with the weights."""
    import torch

    upstream = load_upstream(checkpoint.parent)
    detector = upstream.RetinaFace(cfg=CONFIG, phase="test")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    detector.load_state_dict(state, strict=True)
    detector.requires_grad_(False)

    return detector.eval()


def export_model(detector: Any, path: Path) -> Path:
    import torch

    # The test-phase forward joins the heads into one row per anchor and applies softmax to the class logits.
    sample = torch.zeros(INPUT_SHAPE, dtype=torch.float32)
    with torch.inference_mode():
        torch.onnx.export(
            detector,
            sample,
            str(path),
            input_names=[INPUT],
            output_names=list(SOURCE_OUTPUT_SHAPES),
            opset_version=onnx_opset_version(),
            dynamic_axes=None,
            do_constant_folding=True,
            dynamo=False,
        )

    return path


def compare_outputs(detector: Any, graph: Path) -> float:
    """Run the cut graph on each seeded image and require its heads to rebuild upstream's predictions."""
    import torch

    session = open_session(graph)
    differences = []

    for seed in SEEDS:
        sample = np.random.RandomState(seed).uniform(*SAMPLE_RANGE, INPUT_SHAPE).astype(np.float32)
        with torch.inference_mode():
            predictions = detector(torch.from_numpy(sample))
        expected = {name: value.numpy() for name, value in zip(SOURCE_OUTPUT_SHAPES, predictions, strict=True)}

        heads = dict(zip(OUTPUTS, session.run(OUTPUTS, {INPUT: sample}), strict=True))
        differences.append(compare_with_upstream(expected, heads, rtol=RTOL, atol=ATOL))

    return max(differences)


def main() -> None:
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()
