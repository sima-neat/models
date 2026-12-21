"""Export SuperPoint's raw heads to ONNX and verify decoded keypoints against transformers.

See docs/getting-started.md for setup and commands.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path, PurePosixPath

from keypoints import synthetic_image
from model_utils.convert import fetch_source, parse_arguments
from model_utils.onnx_graph import open_session, validate_export
from surgery import INPUT, INPUT_SHAPE, OUTPUT_SHAPES, OUTPUTS, load_superpoint, prepare_model
from utils.convert_helpers import compare_with_reference

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = "model.safetensors"
INTERFACE = {INPUT: INPUT_SHAPE, **OUTPUT_SHAPES}
# Random scenes, and how far each unit descriptor may be from transformers' on them.
SEEDS = range(11, 17)
SCORE_RTOL, SCORE_ATOL = 1e-4, 1e-6
DESCRIPTOR_TOLERANCE = 1e-4


def convert(source: Path, output_dir: Path) -> Path:
    import torch

    output_dir.mkdir(parents=True, exist_ok=False)
    output_graph = output_dir / "model.onnx"
    torch.set_num_threads(4)

    with tempfile.TemporaryDirectory(prefix="superpoint-") as temporary:
        heads = prepare_model(source, Path(temporary))
        validate_export(heads, {INPUT: INPUT_SHAPE}, OUTPUT_SHAPES)
        max_error = compare_outputs(load_superpoint(source), heads)
        shutil.move(heads, output_graph)

    print(
        f"Synthetic-input PyTorch/ONNX keypoint check passed with seeds {SEEDS.start}-{SEEDS.stop - 1}, "
        f"largest descriptor error {max_error:.1e}: {output_graph}"
    )

    return output_graph


def validate_source(source: dict) -> None:
    declared = PurePosixPath(str(source.get("uri", ""))).name
    if declared != CHECKPOINT:
        raise ValueError(f"Expected the checkpoint file {CHECKPOINT}, model.yaml declares {declared!r}")


def compare_outputs(model, graph: Path) -> float:
    """Run the graph on each seeded image, require its decoded keypoints to match transformers' and return the
    largest descriptor error."""
    session = open_session(graph)
    errors = []

    for seed in SEEDS:
        image = synthetic_image(seed)
        logits, descriptors = session.run(OUTPUTS, {INPUT: image[None, None]})
        count, error = compare_with_reference(
            model,
            image,
            logits,
            descriptors,
            score_rtol=SCORE_RTOL,
            score_atol=SCORE_ATOL,
            descriptor_tolerance=DESCRIPTOR_TOLERANCE,
        )
        errors.append(error)
        print(f"seed {seed}: {count} keypoints identical to transformers, descriptors within {error:.1e}")

    return max(errors)


def main() -> None:
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()
