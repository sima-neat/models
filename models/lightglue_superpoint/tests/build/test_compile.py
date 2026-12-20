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

OPSET = onnx_opset_version()
PROFILES = ["w16a16", "w8a8", "w8a8_mixed"]
# Ground truth for a pairs line: two identity intrinsics and an identity pose.
IDENTITY = " ".join(["1 0 0 0 1 0 0 0 1"] * 2 + ["1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"])


def _write_dataset(root: Path, split: str, counts: dict[str, int]) -> Path:
    """A yfcc100m-keypoints variant: each image's keypoints, scores and descriptors, and pairs of consecutive images."""
    names = sorted(counts)
    for index, name in enumerate(names):
        directory = root / split / Path(name).with_suffix("")
        directory.mkdir(parents=True)
        keypoints = np.full((counts[name], 2), [320.0 + index, 240.0], np.float32)
        np.save(directory / "keypoints.npy", keypoints)
        np.save(directory / "scores.npy", np.full(counts[name], 0.5, np.float32))
        np.save(directory / "descriptors.npy", np.full((counts[name], 256), 1 / 16, np.float32))
    (root / "annotations").mkdir()
    rows = [f"{name} 1280 960 0 {counts[name]}" for name in names]
    (root / "annotations" / "images.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
    pairs = [f"{first} {second} 0 0 {IDENTITY}" for first, second in zip(names, names[1:])]
    (root / "annotations" / f"pairs_{split}.txt").write_text("\n".join(pairs) + "\n", encoding="utf-8")
    return root


def test_inputs_hold_each_images_512_real_keypoints(tmp_path: Path, load_script: Callable[[str], ModuleType]) -> None:
    calibration = load_script("calibration")
    counts = {"a/0.jpg": 512, "a/1.jpg": 512, "a/2.jpg": 511}
    root = _write_dataset(tmp_path / "yfcc100m-keypoints-cal", "cal", counts)

    pair, short_pair = calibration.read_pairs(root)
    inputs = calibration.pair_inputs(root, pair)

    assert {name: value.shape for name, value in inputs.items()} == calibration.INPUT_SHAPES
    # The first image's keypoints sit at the 640x480 input's centre, which LightGlue normalizes to the origin, where
    # every phase is 0: cosines 1 and sines 0. The second image's sit one pixel to the right.
    centre = np.concatenate([np.ones(64), np.zeros(64)])
    np.testing.assert_allclose(inputs["encoding0"][0, 0], [centre] * 512, atol=1e-7)
    np.testing.assert_allclose(inputs["encoding1"][0, 0], [calibration.encoding(np.asarray([1 / 320, 0]))] * 512)
    np.testing.assert_allclose(inputs["descriptors1"][0, 0], 1 / 16)
    # The matcher has no padding mask: an image with fewer keypoints is refused, and its pairs are left out.
    with pytest.raises(ValueError, match="511 keypoints"):
        calibration.pair_inputs(root, short_pair)
    assert [(item.name0, item.name1) for item in calibration.usable_pairs(root)] == [("a/0.jpg", "a/1.jpg")]


def test_the_encoding_is_lightglues_rotary_encoding_of_the_keypoint(load_script: Callable[[str], ModuleType]) -> None:
    calibration = load_script("calibration")
    keypoint = np.asarray([0.25, -0.5])

    encoded = calibration.encoding(keypoint)

    phases = calibration.KEYPOINT_PROJECTION.astype(np.float64) @ keypoint
    assert encoded.shape == (calibration.ENCODING_DIM,) == (128,)
    assert encoded.dtype == np.float32
    # Each of the 32 phases appears twice in a row, as repeat_interleave(2) gives the 64-wide attention heads.
    np.testing.assert_allclose(encoded[:64:2], np.cos(phases), atol=1e-6)
    np.testing.assert_allclose(encoded[1:64:2], np.cos(phases), atol=1e-6)
    np.testing.assert_allclose(encoded[64::2], np.sin(phases), atol=1e-6)
    np.testing.assert_allclose(encoded[65::2], np.sin(phases), atol=1e-6)


def test_matches_need_a_mutual_best_pair_above_the_threshold(load_script: Callable[[str], ModuleType]) -> None:
    calibration = load_script("calibration")
    assignment = np.full((512, 512), 1e-4, np.float32)
    assignment[0, 3], assignment[1, 2] = 0.8, 0.09  # a match, and a mutual best pair below the threshold
    assignment[2, 400], assignment[5, 400] = 0.95, 0.5  # keypoint 400's best partner is 2, not 5

    matched = calibration.matches(assignment.reshape(1, 1, 512, 512))

    assert matched.tolist() == [[0, 3], [2, 400]]


def test_calibration_reads_the_archive_and_fidelity_follows_it_in_one_seeded_order(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    calibration = load_script("calibration")
    counts = {f"s/{index}.jpg": 512 for index in range(12)}
    root = _write_dataset(tmp_path / "yfcc100m-keypoints-cal", "cal", counts)
    archive = tmp_path / "cal.tgz"
    with tarfile.open(archive, "w:gz") as stream:
        stream.add(root, arcname=root.name)

    samples = calibration.calibration_inputs(archive, 42, 4)
    later = calibration.fidelity_inputs(archive, 42, 4, 3)

    assert {name: value.shape[0] for name, value in samples.items()} == dict.fromkeys(calibration.INPUT_SHAPES, 4)
    order = calibration.seeded_pairs(root, 42)
    expected = [calibration.pair_inputs(root, pair)["encoding0"] for pair in order[4:7]]
    np.testing.assert_array_equal([inputs["encoding0"] for inputs in later], expected)
    with pytest.raises(ValueError, match="needs 12 pairs"):
        calibration.fidelity_inputs(archive, 42, 4, 8)


def test_only_the_int8_activation_build_calibrates_before_the_fidelity_pairs(
    load_script: Callable[[str], ModuleType],
) -> None:
    recipe, quantize = load_script("compile"), load_script("quantize")
    metadata = recipe._metadata()
    selection = metadata["numerical_fidelity"]["selection"]

    for profile in metadata["build_profiles"]:
        parameters = recipe.component_parameters(recipe.MODEL_DIR, profile["id"], recipe.COMPONENT_ID)
        (binding,) = profile["components"]
        assert profile["id"].split("_mixed")[0] == parameters["precision"]
        assert bool(quantize.bf16_regions(profile["id"], parameters)) == ("mixed" in profile["id"])
        if recipe._bf16_activations(parameters["precision"]):
            assert binding.get("calibration") is None
            assert "calibration_samples" not in parameters
        else:
            assert binding["calibration"] == "yfcc100m-keypoints-cal"
            assert parameters["calibration_samples"] <= selection["offset"]
    assert metadata["numerical_fidelity"]["outputs"] == [recipe.OUTPUT_NAME]
    precisions = {
        recipe.component_parameters(recipe.MODEL_DIR, profile["id"], recipe.COMPONENT_ID)["precision"]
        for profile in metadata["build_profiles"]
    }
    assert precisions <= set(recipe.MATCH_OVERLAP_FLOORS)


def test_bf16_activations_skip_calibration_and_int8_ones_calibrate_with_histogram_mse(
    monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    recipe, quantize = load_script("compile"), load_script("quantize")
    # Each AFE constructor returns its name and arguments, so the test reads the recipe without the Model Compiler.
    for name in ("QuantizationParams", "SkipCalibration", "HistogramMSEMethod", "bfloat16_scheme",
                 "quantization_scheme"):
        monkeypatch.setattr(
            sys.modules["afe.apis.defines"], name, lambda *args, _name=name, **kwargs: (_name, args, kwargs)
        )

    (_, _, int8), (_, _, bf16) = (
        quantize.quantization_config(recipe.component_parameters(recipe.MODEL_DIR, profile, recipe.COMPONENT_ID))
        for profile in ("w8a8", "w16a16")
    )
    # model.yaml comments out the w8a16 profile until the simulator check passes, so its parameters are given here.
    (_, _, int8_weights) = quantize.quantization_config({"precision": "w8a16"})

    assert int8 == {
        "calibration_method": ("HistogramMSEMethod", (2048,), {}),
        "activation_quantization_scheme": ("quantization_scheme", (), {"asymmetric": True, "per_channel": False,
                                                                       "bits": 8}),
        "weight_quantization_scheme": ("quantization_scheme", (), {"asymmetric": False, "per_channel": True,
                                                                   "bits": 8}),
    }
    assert bf16 == {
        "calibration_method": ("SkipCalibration", (), {}),
        "activation_quantization_scheme": ("bfloat16_scheme", (), {}),
        "weight_quantization_scheme": ("bfloat16_scheme", (), {}),
    }
    assert int8_weights == {
        "calibration_method": ("SkipCalibration", (), {}),
        "activation_quantization_scheme": ("bfloat16_scheme", (), {}),
        "weight_quantization_scheme": ("quantization_scheme", (), {"asymmetric": False, "per_channel": True,
                                                                   "bits": 8}),
        "per_token_quant": True,
    }


@pytest.mark.parametrize(
    ("profile", "parameters", "message"),
    [
        ("w8a8", {"precision": "w8a8", "bf16_regions": ["attention"]}, "mixed token"),
        ("w8a8_mixed", {"precision": "w8a8"}, "mixed token"),
        ("w16a16_mixed", {"precision": "w16a16", "bf16_regions": ["attention"]}, "W8A8 build"),
        ("w8a8_mixed", {"precision": "w8a8", "bf16_regions": ["residual", "residual"]}, "distinct"),
        ("w8a8_mixed", {"precision": "w8a8", "bf16_regions": ["encoder"]}, "unknown BF16 regions"),
    ],
)
def test_bf16_regions_must_be_known_regions_of_a_mixed_w8a8_profile(
    load_script: Callable[[str], ModuleType], profile: str, parameters: dict, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        load_script("quantize").bf16_regions(profile, parameters)


@pytest.mark.parametrize(
    ("regions", "softmaxes", "accepted"),
    [(["attention"], 36, True), (["attention", "residual"], 36, True), (["attention"], 0, False),
     (["residual"], 0, True), (["attention", "residual"], 38, False)],
)
def test_a_mixed_build_must_hold_its_regions_bf16_softmaxes(
    load_script: Callable[[str], ModuleType], regions: list[str], softmaxes: int, accepted: bool
) -> None:
    recipe = load_script("compile")
    recipe.QuantizationPrecision.BFLOAT_16 = "bfloat16"

    def node(operation: str, precision: str) -> SimpleNamespace:
        config = SimpleNamespace(quantization_precision=SimpleNamespace(value=precision))
        return SimpleNamespace(ir=SimpleNamespace(operation=type(operation, (), {})(), quant_config=config))

    nodes = [node("SoftmaxOp", "bfloat16")] * softmaxes + [node("AddOp", "bfloat16"), node("SoftmaxOp", "int8")]
    quantized = SimpleNamespace(_net=SimpleNamespace(iter_nodes_recursive=lambda: nodes))

    if accepted:
        recipe._require_bf16_regions(quantized, regions)
    else:
        with pytest.raises(RuntimeError, match="softmaxes"):
            recipe._require_bf16_regions(quantized, regions)


def _attention_graph() -> onnx.ModelProto:
    """A query and key convolution, one attention, and the convolution that reads it through a Split."""
    helper = onnx.helper
    weight = onnx.numpy_helper.from_array(np.ones((4, 4, 1, 1), np.float32), "w")
    sizes = onnx.numpy_helper.from_array(np.array([2, 2], np.int64), "sizes")
    attention = "/layers.0/cross_attention"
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
        helper.make_node("Conv", ["merged", "w"], ["y"], name=f"{attention}/output/Conv"),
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
    unmarked = source.SerializeToString()

    model = quantize.apply_mixed_precision(source, "w8a8_mixed")

    # The marks go on a copy: the converted graph stays unmarked for numerical fidelity.
    assert model is not source and source.SerializeToString() == unmarked
    marks = {
        node.input[0]: node.attribute[0].s.decode() for node in model.graph.node if node.op_type == "AnnotatePrecision"
    }
    assert marks == {
        "scores/unannotated": "bfloat16",
        "probabilities/unannotated": "bfloat16",
        "context/unannotated": "bfloat16",
        "y/unannotated": "int8",
    }
    assert [value.name for value in model.graph.output] == ["y"]
    with pytest.raises(ValueError, match="expected 36 residual operations"):
        quantize.precision_marks(_attention_graph(), ["residual"])


def test_a_profile_without_regions_compiles_the_converted_graph_itself(
    load_script: Callable[[str], ModuleType],
) -> None:
    quantize = load_script("quantize")
    source = _attention_graph()

    assert quantize.apply_mixed_precision(source, "w8a8") is source


def test_a_build_needs_its_matches_to_overlap_the_onnxs(load_script: Callable[[str], ModuleType]) -> None:
    recipe = load_script("compile")
    expected = np.full((512, 512), 1e-4, np.float32)
    actual = expected.copy()
    for row in range(4):  # FP32 matches keypoints 0-3; the quantized graph keeps 0-2 and finds 5
        expected[row, row + 10] = 0.9
    for row in (0, 1, 2, 5):
        actual[row, row + 10] = 0.8

    # 3 shared matches of 4 and 4: 3 / sqrt(4 * 4).
    assert recipe.match_overlap([(expected, actual)]) == pytest.approx(0.75)
    assert recipe.match_overlap([(expected, np.full((512, 512), 1e-4, np.float32))]) == 0.0
    recipe.require_match_overlap("w8a8", 0.75)
    with pytest.raises(RuntimeError, match="not above the 0.9 floor"):
        recipe.require_match_overlap("w16a16", 0.75)


def test_fidelity_compares_the_quantized_assignment_with_the_onnx_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    fidelity = recipe._metadata()["numerical_fidelity"]
    pair = {name: np.zeros(shape, np.float32) for name, shape in recipe.INPUT_SHAPES.items()}
    expected = np.eye(512, dtype=np.float32) * 0.9
    actual = expected.copy()
    actual[3, 3] = 0.0  # The quantized graph loses keypoint 3's match.
    onnx_inputs, compiler_inputs = [], []

    class Session:
        def __init__(self, path: str, providers: list[str]) -> None:
            pass

        def run(self, outputs: list[str], feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
            onnx_inputs.append({name: value.shape for name, value in feeds.items()})
            # The ONNX writes entry (i, j) at assignment[0, j, 0, i].
            return [expected.T[None, :, None]]

    def execute(inputs: dict[str, np.ndarray], use_jax: bool) -> list[np.ndarray]:
        compiler_inputs.append({name: value.shape for name, value in inputs.items()})
        return [actual[None, None]]

    monkeypatch.setattr(recipe, "fidelity_inputs", lambda dataset, seed, offset, samples: [pair, pair])
    monkeypatch.setattr(recipe, "ort", SimpleNamespace(InferenceSession=Session))
    monkeypatch.setattr(recipe, "InputName", str)

    report, overlap = recipe.measure_fidelity(
        tmp_path / "model.onnx", SimpleNamespace(execute=execute), tmp_path / "cal", fidelity, "w8a8"
    )

    assert onnx_inputs == [{name: tuple(shape) for name, shape in recipe.INPUTS.items()}] * 2
    assert compiler_inputs == [recipe.INPUT_SHAPES] * 2
    assert (report["model_id"], report["build_profile_id"], report["samples"]) == ("lightglue_superpoint", "w8a8", 2)
    (metric,) = report["metrics"]
    assert metric["name"] == "assignment"
    assert metric["max_absolute_error"] == pytest.approx(0.9)
    # 511 of the ONNX's 512 matches remain: 511 / sqrt(512 * 511).
    assert overlap == pytest.approx(np.sqrt(511 / 512))


def test_every_input_fills_whole_mla_words(load_script: Callable[[str], ModuleType]) -> None:
    """The MLA reads each input in 16-byte words, and Neat refuses an input that leaves a word partly filled."""
    calibration = load_script("calibration")

    for name, shape in calibration.INPUT_SHAPES.items():
        assert int(np.prod(shape)) % 16 == 0, name


def test_the_onnx_takes_the_inputs_channels_first_and_returns_the_assignment_transposed(
    load_script: Callable[[str], ModuleType],
) -> None:
    surgery, calibration = load_script("surgery"), load_script("calibration")
    pair = surgery.sample_pair(123)

    inputs = surgery.onnx_inputs(pair)

    assert {name: list(value.shape) for name, value in inputs.items()} == surgery.INPUTS
    # The compiler and the MPK take the same values channels-last.
    channels_last = calibration.matcher_inputs(*pair)
    for name, value in inputs.items():
        np.testing.assert_array_equal(value.transpose(0, 2, 3, 1), channels_last[name])
    assignment = np.arange(512 * 512, dtype=np.float32).reshape(512, 512)
    # The ONNX writes entry (i, j) at assignment[0, j, 0, i].
    np.testing.assert_array_equal(surgery.assignment_matrix(assignment.T[None, :, None]), assignment)


def test_the_rebuilt_matcher_equals_transformers_lightglue(load_script: Callable[[str], ModuleType]) -> None:
    """On transformers' LightGlue with its initial weights, as the checkpoint's weights are not in the repository."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    surgery = load_script("surgery")
    torch.manual_seed(0)
    config = transformers.LightGlueConfig(**surgery.CONFIG)
    config._attn_implementation = "eager"
    lightglue = transformers.LightGlueForKeypointMatching(config).eval()
    # The rebuilt matcher takes encodings made with the checkpoint's projection; the reference must use it too.
    lightglue.positional_encoder.projector.weight.data = torch.from_numpy(surgery.KEYPOINT_PROJECTION)
    captured = {}
    lightglue.match_assignment_layers[-1].register_forward_hook(
        lambda module, inputs, scores: captured.update(scores=scores))
    pair = surgery.sample_pair(123)
    (pixels0, descriptors0), (pixels1, descriptors1) = pair

    with torch.inference_mode():
        lightglue._match_image_pair(torch.from_numpy(np.stack([pixels0, pixels1]))[None],
                                    torch.from_numpy(np.stack([descriptors0, descriptors1]))[None],
                                    surgery.IMAGE_HEIGHT, surgery.IMAGE_WIDTH, mask=torch.ones((1, 2, 512)))
        inputs = [torch.from_numpy(value) for value in surgery.onnx_inputs(pair).values()]
        rebuilt = surgery.build_matcher(lightglue)(*inputs).numpy()

    expected = captured["scores"][0, :-1, :-1].exp().numpy()
    # Initial weights give an assignment of tiny values, so the tolerance scales with them.
    np.testing.assert_allclose(surgery.assignment_matrix(rebuilt), expected, rtol=0, atol=1e-5 * expected.max())


def _mpk(tmp_path: Path, manifest: dict, members: tuple[str, ...] = ("model_stage1_mla.elf",)) -> Path:
    archive = tmp_path / "model_mpk.tar.gz"
    with tarfile.open(archive, "w:gz") as stream:
        for name, content in [("model_mpk.json", json.dumps(manifest).encode()), *((name, b"") for name in members)]:
            member = tarfile.TarInfo(name)
            member.size = len(content)
            stream.addfile(member, io.BytesIO(content))
    return archive


def test_audit_requires_one_mla_plugin_no_cpu_plugin_and_the_inputs(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    inputs = [{"name": name, "size": int(np.prod(shape)) * 4} for name, shape in recipe.INPUT_SHAPES.items()]
    manifest = {
        "input_nodes": inputs,
        "plugins": [{"processor": "EV74"}, {"processor": "MLA"}, {"processor": "EV74"}],
    }

    assert recipe.audit_mpk(_mpk(tmp_path, manifest))["mla_plugins"] == 1
    with pytest.raises(RuntimeError, match="host=1"):
        recipe.audit_mpk(_mpk(tmp_path, {**manifest, "plugins": [*manifest["plugins"], {"processor": "CPU"}]}))
    with pytest.raises(RuntimeError, match="input interface mismatch"):
        recipe.audit_mpk(_mpk(tmp_path, {**manifest, "input_nodes": inputs[:2]}))


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--compile-invocation", "model"], "a build profile compiles in one invocation named after it"),
        (["--compile-invocation", "w16a16"], "pass --fidelity-dataset"),
        (
            ["--compile-invocation", "w16a16", "--model", "weights.pth"],
            "pass one --model per conversion output: model.onnx",
        ),
    ],
)
def test_compile_main_rejects_an_incomplete_invocation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    load_script: Callable[[str], ModuleType],
    arguments: list[str],
    message: str,
) -> None:
    recipe = load_script("compile")
    source = tmp_path / "model.onnx"
    source.touch()
    monkeypatch.setattr(
        sys,
        "argv",
        ["compile.py", "--model", str(source), "--output-dir", str(tmp_path / "out"), "--build-profile", "w16a16"]
        + arguments,
    )

    with pytest.raises(SystemExit) as stopped:
        recipe.main()

    assert stopped.value.code == 2
    assert message in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_the_int8_activation_build_needs_the_calibration_dataset(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    source = tmp_path / "model.onnx"
    onnx.save(_attention_graph(), source)

    with pytest.raises(ValueError, match="w8a8 calibrates; pass --dataset"):
        recipe.compile_model(source, tmp_path / "out", "w8a8", None, tmp_path / "cal")


@pytest.mark.parametrize("profile_id", PROFILES)
def test_calibration_and_the_fidelity_gate_come_before_the_mla_compile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType], profile_id: str
) -> None:
    recipe = load_script("compile")
    source = tmp_path / "model.onnx"
    onnx.save(_attention_graph(), source)
    parameters = recipe.component_parameters(recipe.MODEL_DIR, profile_id, recipe.COMPONENT_ID)
    marked = onnx.ModelProto()
    calls = []
    monkeypatch.setattr(
        recipe, "apply_mixed_precision", lambda model, profile: marked if "bf16_regions" in parameters else model
    )
    monkeypatch.setattr(recipe.onnx, "save", lambda model, path: calls.append(("marked", Path(path).name)))
    monkeypatch.setattr(recipe, "_annotated_precisions", lambda graph: {"bfloat16": 1, "int8": 1})
    monkeypatch.setattr(
        recipe,
        "prepare_calibration_data",
        lambda dataset, count, seed: calls.append(("calibration", count, seed)) or "data",
    )
    monkeypatch.setattr(recipe, "_require_bf16_regions", lambda quantized, regions: calls.append(("regions", regions)))
    report = {"metrics": [{"name": "assignment", "cosine_similarity": 1.0, "max_absolute_error": 0.0}]}
    monkeypatch.setattr(
        recipe, "measure_fidelity", lambda *args: calls.append(("fidelity", args[-1])) or (report, 1.0)
    )
    quantized = recipe.load_model.return_value.quantize.return_value
    quantized.compile.side_effect = lambda **kwargs: calls.append(("compile", kwargs))

    with pytest.raises(RuntimeError, match="expected one MPK"):
        recipe.compile_model(source, tmp_path / "out", profile_id, tmp_path / "cal.tgz", tmp_path / "cal.tgz")

    (graph,), importer = recipe.onnx_source.call_args
    assert importer == {
        "shape_dict": {name: tuple(shape) for name, shape in recipe.INPUTS.items()},
        "layout": "NCHW",
        "flexible_batch_size": True,
    }
    quantize = recipe.load_model.return_value.quantize.call_args.kwargs
    assert quantize["model_name"] == f"{recipe.MODEL_ID}_{profile_id}"
    expected = []
    if "bf16_regions" in parameters:
        assert Path(graph).name == "annotated.onnx"
        expected.append(("marked", "annotated.onnx"))
    else:
        assert graph == str(source)
    if "calibration_samples" in parameters:
        assert quantize["calibration_data"] == "data"
        expected.insert(0, ("calibration", parameters["calibration_samples"], 42))
    else:
        assert quantize["calibration_data"] is None
    if "bf16_regions" in parameters:
        expected.append(("regions", parameters["bf16_regions"]))
    compile_options = {
        "output_path": str(tmp_path / "out" / "model"),
        "log_level": recipe.compiler_log_level(),
        "layer_norm_use_fp32_intermediates": recipe._bf16_activations(parameters["precision"]),
    }
    assert calls == [*expected, ("fidelity", profile_id), ("compile", compile_options)]


def test_build_holds_the_matcher_and_follows_the_onnx(
    compiled: Path, build_profile: str, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    outputs = json.loads((compiled / "compile-outputs.json").read_text(encoding="utf-8"))
    (item,) = outputs["outputs"]
    recipe.audit_mpk(compiled / item["mpk_path"])
    fidelity = json.loads((compiled / "fidelity.json").read_text(encoding="utf-8"))
    metrics = {metric["name"]: metric for metric in fidelity["metrics"]}
    assert list(metrics) == ["assignment"]
    # compile.py stops a build whose matches overlap the ONNX's no more than MATCH_OVERLAP_FLOORS before the MLA
    # compile, so a build here kept enough of them; the accuracy stage checks its pose AUC against tests.yaml.
    assert all(np.isfinite(value) for name, value in metrics["assignment"].items() if name != "name"), metrics
    parameters = recipe.component_parameters(recipe.MODEL_DIR, build_profile, recipe.COMPONENT_ID)
    assert parameters["precision"] in recipe.MATCH_OVERLAP_FLOORS
