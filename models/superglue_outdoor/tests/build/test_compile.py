from __future__ import annotations

import io
import json
import sys
import tarfile
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import onnx
import pytest
from model_registry.dependencies import onnx_opset_version
from model_registry.model import load_model as load_metadata

OPSET = onnx_opset_version()
ROOT = Path(__file__).resolve().parents[4]
MODEL_DIR = ROOT / "models" / "superglue_outdoor"


def _mpk_manifest(surgery: ModuleType) -> dict:
    inputs = surgery.INPUTS
    outputs = surgery.OUTPUT

    return {
        "input_nodes": [{"name": name, "size": int(np.prod(shape)) * 4} for name, shape in inputs.items()],
        "plugins": [
            {"sequence": 0, "processor": "EV74", "config_params": {"kernel": "quantize"}},
            {"sequence": 1, "processor": "MLA", "config_params": {}},
            {
                "sequence": 2,
                "processor": "EV74",
                "config_params": {"kernel": "pass_through"},
                "output_nodes": [{"size": int(np.prod(shape)) * 4} for shape in outputs.values()],
            },
        ],
    }


def _write_mpk(path: Path, manifest: dict) -> None:
    with tarfile.open(path, "w:gz") as stream:
        for name, content in (("model.elf", b"elf"), ("model_mpk.json", json.dumps(manifest).encode())):
            info = tarfile.TarInfo(name)
            info.size = len(content)
            stream.addfile(info, io.BytesIO(content))


@pytest.mark.parametrize(
    "case", ["valid", "bf16_cast", "int8_dequantization", "inputs", "outputs", "decoder", "two_mla", "host"]
)
def test_mpk_audit_requires_one_mla_segment_and_the_declared_interface(
    tmp_path: Path,
    case: str,
    load_script: Callable[[str], ModuleType],
) -> None:
    compile_module = load_script("compile")
    manifest = _mpk_manifest(load_script("surgery"))
    plugins = manifest["plugins"]
    if case == "bf16_cast":
        plugins[-1]["config_params"]["kernel"] = "cast_transform"
    elif case == "int8_dequantization":
        plugins[-1]["config_params"]["kernel"] = "dequantization_transform"
    elif case == "inputs":
        manifest["input_nodes"] = manifest["input_nodes"][:-1]
    elif case == "decoder":
        plugins[-1]["config_params"]["kernel"] = "boxdecode"
    elif case == "outputs":
        plugins[-1]["output_nodes"][0]["size"] = 4
    elif case == "two_mla":
        plugins.insert(2, {"sequence": 1, "processor": "MLA", "config_params": {}})
    elif case == "host":
        plugins.insert(2, {"sequence": 1, "processor": "A65", "config_params": {}})
    archive = tmp_path / "model_mpk.tar.gz"
    _write_mpk(archive, manifest)

    if case in ("valid", "bf16_cast", "int8_dequantization"):
        compile_module.audit_mpk(archive)
    else:
        with pytest.raises(RuntimeError):
            compile_module.audit_mpk(archive)


class _Quantized:
    """Stands in for the quantized model: returns given channels-last couplings."""

    def __init__(self, couplings: np.ndarray) -> None:
        self.couplings = couplings

    def execute(self, inputs, fast_mode=False):
        return [self.couplings]


@pytest.mark.parametrize("case", ["exact", "nan", "shuffled"])
def test_quantized_matches_must_follow_fp32(
    tmp_path: Path, case: str, load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    compile_module = load_script("compile")
    size = compile_module.KEYPOINTS + 1
    pair = compile_module.synthetic_pair()
    shared, target = pair.shared, pair.target
    # FP32 couplings [1, j, 1, i] in which each re-observed image-0 keypoint scores highest with its partner.
    reference = np.zeros((size, size), np.float32)
    reference[target, shared] = 5.0
    channels_last = reference.T.copy()
    if case == "nan":
        channels_last[0, 0] = np.nan
    elif case == "shuffled":
        channels_last[shared] = channels_last[np.roll(shared, 1)]

    class Session:
        def __init__(self, *args, **kwargs):
            pass

        def run(self, outputs, feed):
            return [reference.reshape(1, size, 1, size)]

    monkeypatch.setitem(__import__("sys").modules, "onnxruntime", type("ort", (), {"InferenceSession": Session}))
    quantized = _Quantized(channels_last.reshape(1, 1, size, size))

    if case == "exact":
        assert compile_module.check_quantized_matches(tmp_path / "model.onnx", quantized) == 1.0
    else:
        with pytest.raises(RuntimeError):
            compile_module.check_quantized_matches(tmp_path / "model.onnx", quantized)


@pytest.mark.parametrize("profile_id", ["w16a16", "w8a16"])
def test_compile_reads_the_declared_build_parameters(load_script: Callable[[str], ModuleType], profile_id: str) -> None:
    recipe = load_script("compile")

    assert recipe.component_parameters(recipe.MODEL_DIR, profile_id, recipe.COMPONENT_ID) == {"precision": profile_id}


@pytest.mark.parametrize(("precision", "per_token"), [("w16a16", False), ("w8a16", True)])
def test_quantization_skips_calibration_for_bf16_activations(
    load_script: Callable[[str], ModuleType], precision: str, per_token: bool
) -> None:
    quantize, defines = load_script("quantize"), sys.modules["afe.apis.defines"]

    quantize.quantization_config({"precision": precision})

    arguments = defines.QuantizationParams.call_args.kwargs
    assert arguments["calibration_method"] is defines.SkipCalibration.return_value
    assert arguments["activation_quantization_scheme"] is defines.bfloat16_scheme.return_value
    assert arguments.get("per_token_quant", False) is per_token


def test_w8a8_calibrates_int8_activations_by_histogram_mse(load_script: Callable[[str], ModuleType]) -> None:
    quantize, defines = load_script("quantize"), sys.modules["afe.apis.defines"]

    quantize.quantization_config({"precision": "w8a8", "calibration_bins": 2048})

    arguments = defines.QuantizationParams.call_args.kwargs
    defines.HistogramMSEMethod.assert_called_once_with(2048)
    assert arguments["calibration_method"] is defines.HistogramMSEMethod.return_value
    assert defines.quantization_scheme.call_args_list[0].kwargs == {"asymmetric": True, "per_channel": False, "bits": 8}


def test_every_w8a8_profile_calibrates_and_names_its_bf16_regions(load_script: Callable[[str], ModuleType]) -> None:
    recipe, quantize = load_script("compile"), load_script("quantize")
    mixed = {}
    for profile in load_metadata(MODEL_DIR)["build_profiles"]:
        parameters = recipe.component_parameters(recipe.MODEL_DIR, profile["id"], recipe.COMPONENT_ID)
        regions = quantize.bf16_regions(profile["id"], parameters)
        if parameters["precision"] == "w8a8":
            assert parameters["calibration_samples"] == 20 and parameters["calibration_bins"] == 2048
        if regions:
            mixed[profile["id"]] = regions
    assert mixed == {"w8a8_mixed": list(quantize.BF16_REGIONS)}


@pytest.mark.parametrize(
    ("profile", "parameters", "message"),
    [
        ("w8a8", {"precision": "w8a8", "bf16_regions": ["attention"]}, "mixed token"),
        ("w8a8_mixed", {"precision": "w8a8"}, "mixed token"),
        ("w16a16_mixed", {"precision": "w16a16", "bf16_regions": ["attention"]}, "W8A8 build"),
        ("w8a8_mixed", {"precision": "w8a8", "bf16_regions": ["attention", "attention"]}, "distinct"),
        ("w8a8_mixed", {"precision": "w8a8", "bf16_regions": ["head"]}, "unknown BF16 regions"),
    ],
)
def test_bf16_regions_must_be_known_regions_of_a_mixed_w8a8_profile(
    load_script: Callable[[str], ModuleType], profile: str, parameters: dict, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        load_script("quantize").bf16_regions(profile, parameters)


@pytest.mark.parametrize(("softmaxes", "accepted"), [(36, True), (0, False), (35, False)])
def test_a_mixed_build_must_hold_the_bf16_softmaxes(
    load_script: Callable[[str], ModuleType],
    monkeypatch: pytest.MonkeyPatch,
    softmaxes: int,
    accepted: bool,
) -> None:
    quantize = load_script("quantize")
    monkeypatch.setitem(
        sys.modules, "afe.core.configs", SimpleNamespace(QuantizationPrecision=SimpleNamespace(BFLOAT_16="bfloat16"))
    )

    class SoftmaxOp:
        pass

    def node(precision: str) -> SimpleNamespace:
        config = SimpleNamespace(quantization_precision=SimpleNamespace(value=precision))
        return SimpleNamespace(ir=SimpleNamespace(operation=SoftmaxOp(), quant_config=config))

    nodes = [node("bfloat16")] * softmaxes + [node("int8")] * (36 - softmaxes)
    quantized = SimpleNamespace(_net=SimpleNamespace(iter_nodes_recursive=lambda: nodes))

    if accepted:
        quantize.require_mixed_precision(quantized, ["attention"])
    else:
        with pytest.raises(RuntimeError, match="36 softmaxes"):
            quantize.require_mixed_precision(quantized, ["attention"])


def test_the_int8_activation_build_needs_the_calibration_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    monkeypatch.setattr(recipe, "apply_mixed_precision", lambda model, profile_id: model)
    onnx.save(_attention_graph(), tmp_path / "model.onnx")

    with pytest.raises(ValueError, match="a w8a8 build calibrates; pass --dataset"):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "out", "w8a8_mixed", None)


def test_a_mixed_build_calibrates_and_compiles_a_marked_copy_checked_against_the_unmarked_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    source = tmp_path / "model.onnx"
    onnx.save(_attention_graph(), source)
    published = source.read_bytes()
    calls = []
    marked = onnx.ModelProto()
    marked.CopyFrom(_attention_graph())
    marked.graph.node.append(
        onnx.helper.make_node("AnnotatePrecision", ["y"], ["z"], domain="ai.sima", precision="int8")
    )
    monkeypatch.setattr(recipe, "apply_mixed_precision", lambda model, profile_id: marked)
    monkeypatch.setattr(recipe, "InputName", str)
    monkeypatch.setattr(
        recipe,
        "prepare_calibration_data",
        lambda dataset, count: calls.append(("calibration", count)) or {"scores0": "array"},
    )
    monkeypatch.setattr(
        recipe, "require_mixed_precision", lambda quantized, regions: calls.append(("regions", regions))
    )
    monkeypatch.setattr(
        recipe,
        "check_quantized_matches",
        lambda graph, quantized, minimum: calls.append(("matches", Path(graph), minimum)) or 1.0,
    )

    with pytest.raises(RuntimeError, match="expected one MPK"):
        recipe.compile_model(source, tmp_path / "out", "w8a8_mixed", tmp_path / "cal")

    (graph,), importer = recipe.onnx_source.call_args
    assert Path(graph).name == "annotated.onnx" and importer["layout"] == "NCHW" and importer["flexible_batch_size"]
    assert source.read_bytes() == published
    regions = ["attention", "residual", "encoder", "outputs"]
    assert calls == [("calibration", 20), ("regions", regions), ("matches", source, 0.85)]
    quantize = recipe.load_model.return_value.quantize.call_args.kwargs
    assert quantize["model_name"] == "superglue_outdoor_w8a8_mixed"
    # Each calibration array feeds the input it is named after, wrapped for the compiler.
    recipe.DataGenerator.assert_called_once_with({"scores0": "array"})
    wrapped = recipe.convert_data_generator_to_iterable
    wrapped.assert_called_once_with(recipe.DataGenerator.return_value)
    assert quantize["calibration_data"] is wrapped.return_value


def _write_cal_dataset(root: Path, counts: dict[str, int]) -> None:
    """A yfcc100m-keypoints cal directory with one pair per two consecutive images."""
    rng = np.random.default_rng(0)
    (root / "annotations").mkdir(parents=True)
    names = list(counts)
    for name, count in counts.items():
        directory = root / "cal" / Path(name).with_suffix("")
        directory.mkdir(parents=True)
        np.save(directory / "keypoints.npy", rng.uniform(0, 480, (count, 2)).astype(np.float32))
        np.save(directory / "scores.npy", rng.uniform(0, 1, count).astype(np.float32))
        np.save(directory / "descriptors.npy", rng.normal(0, 1, (count, 256)).astype(np.float32))
    images = [f"{name} 640 480 0 {count}" for name, count in counts.items()]
    (root / "annotations" / "images.txt").write_text("\n".join(images) + "\n", encoding="utf-8")
    pairs = [f"{first} {second} 0 0" for first, second in zip(names, names[1:])]
    (root / "annotations" / "pairs_cal.txt").write_text("\n".join(pairs) + "\n", encoding="utf-8")


def test_calibration_stacks_the_pairs_whose_images_have_512_keypoints(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    calibration = load_script("calibration")
    _write_cal_dataset(tmp_path, {"a/1.jpg": 512, "a/2.jpg": 512, "a/3.jpg": 512, "a/4.jpg": 300})

    samples = calibration.prepare_calibration_data(tmp_path, 2)

    assert {name: value.shape for name, value in samples.items()} == {
        name: (2, *shape[1:]) for name, shape in calibration.INPUT_SHAPES.items()
    }
    assert all(value.dtype == np.float32 for value in samples.values())
    first, _ = calibration.seeded_pairs(tmp_path)[0]
    keypoints = np.load(tmp_path / "cal" / Path(first).with_suffix("") / "keypoints.npy")
    np.testing.assert_allclose(samples["keypoints0"][0, 0], (keypoints - [320, 240]) / 448, rtol=1e-5)
    # The pair with the 300-keypoint image is left out, so a third pair does not exist.
    with pytest.raises(ValueError, match="requires 3 pairs"):
        calibration.prepare_calibration_data(tmp_path, 3)


def test_synthetic_pair_is_channels_last_per_input(load_script: Callable[[str], ModuleType]) -> None:
    compile_module = load_script("compile")

    samples = compile_module.synthetic_pair().inputs

    for name, shape in compile_module.INPUTS.items():
        batch, channels, height, width = shape
        assert samples[name].shape == (batch, height, width, channels)
        assert samples[name].dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(samples["descriptors1"][0, 0], axis=1), 1, rtol=1e-5)


def test_model_preserves_compilation_and_licence_settings() -> None:
    model = load_metadata(MODEL_DIR)
    assert model["components"][0]["interface"]["format"] == "onnx"
    assert "w16a16" in [profile["id"] for profile in model["build_profiles"]]
    assert model["license"]["redistribution"] == "restricted"
    assert model["license"]["spdx"] == "LicenseRef-MagicLeap-Noncommercial-Research"


def _attention_graph() -> onnx.ModelProto:
    """A query and key convolution, one attention, and the convolution with a Relu that reads it through a Split."""
    helper = onnx.helper
    weight = onnx.numpy_helper.from_array(np.ones((4, 4, 1, 1), np.float32), "w")
    sizes = onnx.numpy_helper.from_array(np.array([2, 2], np.int64), "sizes")
    attention = "/layers.0/attention"
    nodes = [
        helper.make_node("Conv", ["x", "w"], ["q"], name="/q/Conv"),
        helper.make_node("Conv", ["x", "w"], ["k"], name="/k/Conv"),
        helper.make_node("Einsum", ["q", "k"], ["scores"], name=f"{attention}/Einsum", equation="nchw,nchq->nqhw"),
        helper.make_node("Softmax", ["scores"], ["probabilities"], name=f"{attention}/Softmax", axis=1),
        helper.make_node(
            "Einsum", ["probabilities", "k"], ["context"], name=f"{attention}/Einsum_1", equation="nchw,nqhc->nqhw"
        ),
        helper.make_node("Split", ["context", "sizes"], ["half0", "half1"], name=f"{attention}/Split", axis=2),
        helper.make_node("Concat", ["half0", "half1"], ["merged"], name=f"{attention}/Concat", axis=1),
        helper.make_node("Conv", ["merged", "w"], ["projected"], name="/output/Conv"),
        helper.make_node("Relu", ["projected"], ["y"], name="/output/Relu"),
    ]
    values = [helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1, 4, 4, 4]) for name in ("x", "y")]
    graph = helper.make_graph(nodes, "fixture", values[:1], values[1:], [weight, sizes])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)])


def test_a_bf16_region_ends_at_the_first_operations_that_read_it(
    load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    quantize = load_script("quantize")
    monkeypatch.setitem(quantize.BF16_REGIONS, "attention", (quantize.BF16_REGIONS["attention"][0], 3))
    monkeypatch.setattr(
        quantize,
        "component_parameters",
        lambda model_dir, profile_id, component_id: {"precision": "w8a8", "bf16_regions": ["attention"]},
    )
    source = _attention_graph()
    published = source.SerializeToString()

    annotated = quantize.apply_mixed_precision(source, "w8a8_mixed")

    assert source.SerializeToString() == published
    nodes = annotated.graph.node
    marks = {node.input[0]: node.attribute[0].s.decode() for node in nodes if node.op_type == "AnnotatePrecision"}
    assert marks == {
        "scores/unannotated": "bfloat16",
        "probabilities/unannotated": "bfloat16",
        "context/unannotated": "bfloat16",
        # The compiler fuses the Relu into its convolution, so the mark follows the Relu.
        "y/unannotated": "int8",
    }
    assert [value.name for value in annotated.graph.output] == ["y"]


def test_a_profile_without_regions_compiles_the_converted_graph_itself(
    load_script: Callable[[str], ModuleType],
) -> None:
    source = _attention_graph()

    assert load_script("quantize").apply_mixed_precision(source, "w16a16") is source


def test_a_region_must_match_its_operation_count(load_script: Callable[[str], ModuleType]) -> None:
    with pytest.raises(ValueError, match="expected 108 attention operations"):
        load_script("quantize").precision_marks(_attention_graph(), ["attention"])


def test_compiled_build_holds_one_audited_mpk(
    compiled: Path, model_dir: Path, build_profile: str, load_script: Callable[[str], ModuleType]
) -> None:
    archives = sorted((compiled / "model").glob("*_mpk.tar.gz"))

    assert [archive.name for archive in archives] == [f"{model_dir.name}_{build_profile}_mpk.tar.gz"]
    load_script("compile").audit_mpk(archives[0])
