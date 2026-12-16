"""Take the ArcFace W600K R50 ONNX out of InsightFace's buffalo_l pack and bring it to the registry's opset.

InsightFace ships the recognition model as an opset 11 ONNX export inside the pack. The conversion changes nothing
but the opset: it checks that the upgraded graph gives the pack's embeddings on seeded inputs.
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import onnx
from model_registry.conversion import conversion_outputs
from model_registry.dependencies import onnx_opset_version, require_onnx_opset_version
from model_registry.fetch import Fetcher
from model_registry.model import load_and_validate_model
from onnx import version_converter

MODEL_DIR = Path(__file__).resolve().parents[1]

PACK = "buffalo_l.zip"
MEMBER = "w600k_r50.onnx"
CROP = 112
EMBEDDING_SIZE = 512
# The pack's export names its tensors after PyTorch's trace. None is the batch axis, which the export leaves
# symbolic; surgery.py fixes it to 1.
INTERFACE = {"input.1": [None, 3, CROP, CROP], "683": [1, EMBEDDING_SIZE]}
SEEDS = range(123, 133)


def validate_source(source: dict[str, Any]) -> None:
    declared = (source.get("type"), PurePosixPath(str(source.get("uri", ""))).name)
    if declared != ("file", PACK):
        raise ValueError(f"Expected the model pack {PACK}, model.yaml declares {declared}")


def extract_member(pack: Path, destination: Path) -> Path:
    """Write the recognition model out of the pack, which also holds its detector and landmark models."""
    with zipfile.ZipFile(pack) as archive:
        if MEMBER not in archive.namelist():
            raise ValueError(f"{pack.name} holds no {MEMBER}; its members are {sorted(archive.namelist())}")
        with archive.open(MEMBER) as member, destination.open("wb") as output:
            shutil.copyfileobj(member, output)
    return destination


def _shape(value: onnx.ValueInfoProto) -> list[int | None]:
    """The tensor's dimensions, None for a symbolic one."""
    return [dimension.dim_value or None for dimension in value.type.tensor_type.shape.dim]


def validate_interface(model: onnx.ModelProto) -> None:
    """Require the pack's one image input and one embedding output, as float32, in one self-contained file."""
    values = [*model.graph.input, *model.graph.output]
    if [value.name for value in values] != list(INTERFACE):
        raise ValueError(f"Expected input input.1 and output 683, found {[value.name for value in values]}")
    for value in values:
        if value.type.tensor_type.elem_type != onnx.TensorProto.FLOAT or _shape(value) != INTERFACE[value.name]:
            raise ValueError(f"Unexpected dtype or shape for {value.name}: {_shape(value)}")
    if any(tensor.data_location == onnx.TensorProto.EXTERNAL for tensor in model.graph.initializer):
        raise ValueError("This conversion workflow requires one self-contained ONNX file")


def validate_export(path: Path) -> None:
    model = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(model)
    require_onnx_opset_version(model)
    validate_interface(model)


def compare_embeddings(expected: np.ndarray, actual: np.ndarray) -> None:
    """Require the upgraded graph's embedding to be the pack's, within float32 rounding."""
    if actual.shape != expected.shape or not np.isfinite(actual).all():
        raise ValueError(f"Unexpected or non-finite embedding: {actual.shape} vs {expected.shape}")
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4, err_msg="embedding")


def upgrade_opset(source: Path, output: Path) -> None:
    """Rewrite the pack's export at the registry's opset; the converter keeps every weight and node as it is."""
    model = onnx.load(source)
    onnx.checker.check_model(model)
    validate_interface(model)
    upgraded = version_converter.convert_version(model, onnx_opset_version())
    onnx.save(upgraded, output)


def check_against_pack(source: Path, output: Path) -> None:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    sessions = [
        ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        for path in (source, output)
    ]
    (input_name, output_name) = INTERFACE
    for seed in SEEDS:
        # The model takes pixels scaled to [-1, 1], so the smoke inputs cover that range.
        sample = np.random.RandomState(seed).uniform(-1, 1, [1, *INTERFACE[input_name][1:]]).astype(np.float32)
        expected, actual = (session.run([output_name], {input_name: sample})[0] for session in sessions)
        compare_embeddings(expected, actual)


def convert(pack: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=False)
    (onnx_name,) = conversion_outputs(MODEL_DIR)
    output = output_dir / onnx_name
    with tempfile.TemporaryDirectory(prefix="arcface_w600k_r50-") as temporary:
        source = extract_member(pack, Path(temporary) / MEMBER)
        upgrade_opset(source, output)
        validate_export(output)
        check_against_pack(source, output)
    print(f"Opset {onnx_opset_version()} export matches the pack on seeds {SEEDS.start}-{SEEDS.stop - 1}: {output}")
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
