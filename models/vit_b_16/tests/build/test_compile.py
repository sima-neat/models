from __future__ import annotations

import io
import json
import math
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import onnx
import pytest
from model_registry.model import load_model as load_metadata
from onnx import helper, numpy_helper
from PIL import Image

MODEL_DIR = Path(__file__).resolve().parents[2]
# The checkpoint's normalization, written out so a wrong constant in calibration.py fails.
MEAN = np.asarray([0.5, 0.5, 0.5], np.float32)
STD = np.asarray([0.5, 0.5, 0.5], np.float32)
CENTRE = 112
# A small stand-in for the export: the same node names and block structure at 8 channels in 2 heads.
CHANNELS, HEADS, TOKENS = 8, 2, 196


def _png(image: Image.Image) -> bytes:
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def _numbered_png(index: int) -> bytes:
    """A small image whose red level, 40 * index, survives preprocessing and identifies it."""
    return _png(Image.new("RGB", (260, 300), (40 * index, 0, 0)))


def _image_indices(samples: np.ndarray) -> list[int]:
    """The numbers of _numbered_png images, read back from their preprocessed centre pixels."""
    red = samples[:, CENTRE, CENTRE, 0] * STD[0] + MEAN[0]
    return [int(value) for value in np.rint(red * 255 / 40)]


def test_preprocessing_resizes_straight_to_the_model_input(load_script: Callable[[str], ModuleType]) -> None:
    calibration = load_script("calibration")
    # A 512x1024 portrait, red in its top 384 rows, squeezes to 224x224 without a crop, so red ends at row 84.
    # A resize of the shortest edge to 256 and a centre crop would end it at row 48.
    image = Image.new("RGB", (512, 1024), (0, 0, 255))
    image.paste((255, 0, 0), (0, 0, 512, 384))

    result = calibration.preprocess_image(_png(image))

    assert result.shape == (224, 224, 3)
    assert result.dtype == np.float32
    np.testing.assert_allclose(result[80, CENTRE], (np.asarray([1, 0, 0]) - MEAN) / STD, atol=1e-5)
    np.testing.assert_allclose(result[88, CENTRE], (np.asarray([0, 0, 1]) - MEAN) / STD, atol=1e-5)


def test_fidelity_samples_are_the_declared_seeded_selection(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    calibration = load_script("calibration")
    (tmp_path / "cal2012").mkdir()
    for index in range(6):
        (tmp_path / "cal2012" / f"n01440764_{index}.JPEG").write_bytes(_numbered_png(index))

    samples = calibration.fidelity_samples(tmp_path)

    # model.yaml declares the first 5 of a seed-42 shuffle of cal2012/.
    assert _image_indices(np.stack(samples)) == [3, 1, 2, 4, 0]
    (tmp_path / "cal2012" / "n01440764_5.JPEG").unlink()
    (tmp_path / "cal2012" / "n01440764_4.JPEG").unlink()
    with pytest.raises(ValueError, match="fidelity selection needs 5 images"):
        calibration.fidelity_samples(tmp_path)


def test_validation_labels_come_from_the_labels_file(tmp_path: Path, load_script: Callable[[str], ModuleType]) -> None:
    calibration = load_script("calibration")
    categories = [{"id": index, "wnid": f"n{index:08d}", "name": f"class {index}"} for index in range(1000)]
    labels = {
        "categories": categories,
        "images": [
            {"id": 7, "file_name": "ILSVRC2012_val_00000007.JPEG", "width": 500, "height": 375},
            {"id": 2, "file_name": "ILSVRC2012_val_00000002.JPEG", "width": 500, "height": 375},
        ],
        "annotations": [{"id": 7, "image_id": 7, "category_id": 999}, {"id": 2, "image_id": 2, "category_id": 0}],
    }
    path = tmp_path / "annotations" / "labels_val2012.json"
    path.parent.mkdir()
    path.write_text(json.dumps(labels), encoding="utf-8")

    assert calibration.validation_labels(tmp_path) == {
        "val2012/ILSVRC2012_val_00000002.JPEG": 0,
        "val2012/ILSVRC2012_val_00000007.JPEG": 999,
    }
    path.write_text(json.dumps({**labels, "categories": categories[1:]}), encoding="utf-8")
    with pytest.raises(ValueError, match="expected 1000 validation classes, found 999"):
        calibration.validation_labels(tmp_path)


def _export_graph(head_scale: float = 8**-0.5) -> onnx.ModelProto:
    """The export's structure at a small width: patch embedding, twelve attention blocks, and the class-token head.

    Each block projects query, key and value separately and scales the query and key heads by head_scale each.
    """
    rng = np.random.default_rng(0)
    head_size = CHANNELS // HEADS
    nodes, initializers = [], []

    def constant(name: str, array: np.ndarray) -> str:
        initializers.append(numpy_helper.from_array(np.asarray(array), name))
        return name

    def node(op_type: str, inputs: list[str], output: str, **attributes) -> str:
        nodes.append(helper.make_node(op_type, inputs, [output], name=output.removesuffix("_output_0"), **attributes))
        return output

    patch = constant("patch.weight", rng.normal(0, 0.05, (CHANNELS, 3, 16, 16)).astype(np.float32))
    nodes.append(
        helper.make_node("Constant", [], ["patch_shape"], value=numpy_helper.from_array(np.int64([1, CHANNELS, -1])))
    )
    patches = node("Conv", ["pixel_values", patch], "/vit/embeddings/Conv_output_0", strides=[16, 16])
    patches = node("Reshape", [patches, "patch_shape"], "/vit/embeddings/Reshape_output_0")
    tokens = node("Transpose", [patches], "/vit/embeddings/Transpose_output_0", perm=[0, 2, 1])
    heads_shape = constant("heads_shape", np.int64([1, TOKENS, HEADS, head_size]))
    tokens_shape = constant("tokens_shape", np.int64([1, TOKENS, CHANNELS]))
    scale = constant("head_scale", np.float32([head_scale]))
    for layer in range(12):
        prefix = f"/vit/encoder/layer.{layer}/attention/attention"
        projected = {}
        for projection in ("query", "key", "value"):
            weight = constant(
                f"{prefix}/{projection}.weight", rng.normal(0, 0.3, (CHANNELS, CHANNELS)).astype(np.float32)
            )
            bias = constant(f"{prefix}/{projection}.bias", rng.normal(0, 0.1, CHANNELS).astype(np.float32))
            output = node("MatMul", [tokens, weight], f"{prefix}/{projection}/MatMul_output_0")
            projected[projection] = node("Add", [bias, output], f"{prefix}/{projection}/Add_output_0")
        query = node("Reshape", [projected["query"], heads_shape], f"{prefix}/Reshape_2_output_0")
        query = node("Transpose", [query], f"{prefix}/Transpose_1_output_0", perm=[0, 2, 1, 3])
        key = node("Reshape", [projected["key"], heads_shape], f"{prefix}/Reshape_output_0")
        key = node("Transpose", [key], f"{prefix}/Transpose_2_output_0", perm=[0, 2, 3, 1])
        value = node("Reshape", [projected["value"], heads_shape], f"{prefix}/Reshape_1_output_0")
        value = node("Transpose", [value], f"{prefix}/Transpose_output_0", perm=[0, 2, 1, 3])
        query = node("Mul", [query, scale], f"{prefix}/Mul_output_0")
        key = node("Mul", [key, scale], f"{prefix}/Mul_1_output_0")
        scores = node(
            "Softmax", [node("MatMul", [query, key], f"{prefix}/MatMul_output_0")], f"{prefix}/Softmax_output_0"
        )
        context = node("MatMul", [scores, value], f"{prefix}/MatMul_1_output_0")
        context = node("Transpose", [context], f"{prefix}/Transpose_3_output_0", perm=[0, 2, 1, 3])
        context = node("Reshape", [context, tokens_shape], f"{prefix}/Reshape_3_output_0")
        tokens = node("Add", [context, tokens], f"/vit/encoder/layer.{layer}/Add_output_0")
    class_token = node("Gather", [tokens, constant("class_index", np.int64(0))], "/Gather_output_0", axis=1)
    classifier = constant("classifier.weight", rng.normal(0, 0.3, (CHANNELS, 1000)).astype(np.float32))
    node("MatMul", [class_token, classifier], "logits")
    graph = helper.make_graph(
        nodes,
        "vit_b_16_fixture",
        [helper.make_tensor_value_info("pixel_values", onnx.TensorProto.FLOAT, ["batch_size", 3, 224, 224])],
        [helper.make_tensor_value_info("logits", onnx.TensorProto.FLOAT, ["batch_size", 1000])],
        initializers,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)], ir_version=7)


def test_surgery_matches_the_export(tmp_path: Path, load_script: Callable[[str], ModuleType]) -> None:
    import onnxruntime

    surgery = load_script("surgery")
    source = tmp_path / "model.onnx"
    onnx.save(_export_graph(), source)

    fused = surgery.prepare_model(source, tmp_path / "out")

    pixels = np.random.default_rng(1).uniform(-1, 1, (1, 3, 224, 224)).astype(np.float32)

    def logits(path: Path) -> np.ndarray:
        session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        return session.run(None, {"pixel_values": pixels})[0]

    np.testing.assert_allclose(logits(fused), logits(source), rtol=1e-5, atol=1e-5)


def test_surgery_fuses_each_blocks_projections_and_scale(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    surgery = load_script("surgery")
    source = tmp_path / "model.onnx"
    export = _export_graph()
    onnx.save(export, source)

    fused = onnx.load(surgery.prepare_model(source, tmp_path / "out"))

    operations = [node.op_type for node in fused.graph.node]
    assert operations.count("Split") == 12
    assert "Mul" not in operations
    # Two attention MatMuls and one projection per block, then the classifier.
    assert operations.count("MatMul") == 12 * 3 + 1
    source_weights = {value.name: numpy_helper.to_array(value) for value in export.graph.initializer}
    weights = {value.name: numpy_helper.to_array(value) for value in fused.graph.initializer}
    prefix = "/vit/encoder/layer.3/attention/attention"
    expected = np.concatenate(
        [
            source_weights[f"{prefix}/query.weight"] / 8,
            source_weights[f"{prefix}/key.weight"],
            source_weights[f"{prefix}/value.weight"],
        ],
        axis=1,
    )
    np.testing.assert_array_equal(weights[f"{prefix}/qkv/weight"], expected)


def test_surgery_rejects_an_attention_scale_it_cannot_fold_exactly(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    surgery = load_script("surgery")
    source = tmp_path / "model.onnx"
    onnx.save(_export_graph(head_scale=0.5), source)

    with pytest.raises(ValueError, match="layer 0 scales attention by 0.25"):
        surgery.prepare_model(source, tmp_path / "out")


@pytest.mark.parametrize(
    ("profile_id", "expected"),
    [
        (
            "w16a16",
            {
                "calibration_method": "skip",
                "activation_quantization_scheme": "bfloat16",
                "weight_quantization_scheme": "bfloat16",
            },
        ),
        (
            "w8a16",
            {
                "calibration_method": "skip",
                "activation_quantization_scheme": "bfloat16",
                "weight_quantization_scheme": {"asymmetric": False, "per_channel": True, "bits": 8},
                "per_token_quant": True,
            },
        ),
    ],
)
def test_each_declared_profile_quantizes_with_its_scheme(
    monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType], profile_id: str, expected: dict
) -> None:
    recipe = load_script("compile")
    # The compiler's settings as plain data, so the configuration compares as a dictionary.
    defines = SimpleNamespace(
        QuantizationParams=dict,
        SkipCalibration=lambda: "skip",
        bfloat16_scheme=lambda: "bfloat16",
        quantization_scheme=lambda **scheme: scheme,
    )
    monkeypatch.setitem(sys.modules, "afe.apis.defines", defines)
    parameters = recipe.component_parameters(recipe.MODEL_DIR, profile_id, recipe.COMPONENT_ID)

    config = recipe.quantization_config(parameters)

    # Neither profile calibrates, so compile.py reads no calibration images.
    assert config == expected


def test_a_failed_audit_publishes_no_mpk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    monkeypatch.setattr(recipe, "audit_single_mla_mpk", MagicMock(side_effect=RuntimeError("invalid MPK")))
    compile = recipe.AfeModel.load.return_value.compile
    compile.side_effect = lambda output_path, log_level: (Path(output_path) / "vit_b_16_w16a16_mpk.tar.gz").touch()

    with pytest.raises(RuntimeError, match="invalid MPK"):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "model", "w16a16")

    assert not list((tmp_path / "model").glob("*_mpk.tar.gz"))
    assert not Path(compile.call_args.kwargs["output_path"]).exists()


def test_compiled_mpk_has_the_declared_interface_and_fidelity(
    compiled: Path, build_profile: str, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    parameters = recipe.component_parameters(recipe.MODEL_DIR, build_profile, recipe.COMPONENT_ID)
    declared = load_metadata(recipe.MODEL_DIR)["numerical_fidelity"]
    archive = recipe.find_one_mpk(compiled / recipe.COMPONENT_ID)

    fidelity = json.loads((compiled / "fidelity.json").read_text(encoding="utf-8"))

    # One MLA segment returns 1000 float32 logits: INT8 activations end in a dequantize, BF16 ones in a cast.
    recipe.audit_single_mla_mpk(
        archive,
        input_bytes={parameters["input_name"]: math.prod(parameters["input_shape"]) * 4},
        output_bytes=[1000 * 4],
        output_kernel="dequantization_transform" if parameters["precision"] == "w8a8" else "cast_transform",
    )
    assert fidelity["build_profile_id"] == build_profile
    assert (fidelity["status"], fidelity["selection"], fidelity["samples"]) == (
        declared["status"],
        declared["selection"],
        declared["selection"]["samples"],
    )
    assert [metric["name"] for metric in fidelity["metrics"]] == declared["outputs"]
