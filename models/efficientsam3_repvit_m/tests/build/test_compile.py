from __future__ import annotations

import io
import json
import os
import tarfile
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from model_registry.model import load_model as load_metadata
from model_registry.runtime_files import read_runtime_files

MODEL_ID = "efficientsam3_repvit_m"


@pytest.mark.parametrize("component", ["text_encoder", "image_model"])
def test_each_component_quantizes_to_bf16_without_calibration(
    component: str, load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    defines = pytest.importorskip("afe.apis.defines")
    monkeypatch.setattr(defines, "QuantizationParams", lambda **values: SimpleNamespace(**values))
    monkeypatch.setattr(defines, "SkipCalibration", lambda: "skip")
    monkeypatch.setattr(defines, "bfloat16_scheme", lambda: "bf16")
    recipe = load_script("compile")
    calls = {}

    def quantize(**options):
        calls["quantize"] = options
        return SimpleNamespace(compile=lambda **options: calls.update(compile=options))

    monkeypatch.setattr(recipe, "onnx_source", lambda *_, **options: options)
    monkeypatch.setattr(recipe, "load_model", lambda *_, **__: SimpleNamespace(quantize=quantize))
    monkeypatch.setattr(recipe, "find_one_mpk", lambda directory: directory)
    monkeypatch.setattr(recipe, "audit_float32_single_mla_mpk", lambda *_, **options: calls.update(audit=options))

    recipe.compile_component(component, tmp_path / "graph.onnx", "w16a16", tmp_path)

    config = calls["quantize"]["quantization_config"]
    assert calls["quantize"]["calibration_data"] is None and config.calibration_method == "skip"
    assert config.activation_quantization_scheme == config.weight_quantization_scheme == "bf16"
    assert calls["compile"]["layer_norm_use_fp32_intermediates"] is True
    assert (
        calls["audit"]["output_kernel"] == {"text_encoder": "cast_transform", "image_model": "pass_through"}[component]
    )


@pytest.mark.parametrize(("environment", "threads"), [(None, "1"), ("4", "4")])
def test_the_mla_simulator_runs_on_one_thread_unless_the_environment_sets_a_count(
    environment: str | None,
    threads: str,
    load_script: Callable[[str], ModuleType],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # One thread per CPU used up the memory of a 16-CPU, 32 GiB machine.
    recipe = load_script("compile")
    monkeypatch.setenv("SIMA_MLA_SIM_PARALLEL", environment or "")
    if environment is None:
        monkeypatch.delenv("SIMA_MLA_SIM_PARALLEL")
    seen = []

    quantized = SimpleNamespace(compile=lambda **_: seen.append(os.environ["SIMA_MLA_SIM_PARALLEL"]))
    monkeypatch.setattr(recipe, "onnx_source", lambda *_, **options: options)
    monkeypatch.setattr(recipe, "load_model", lambda *_, **__: SimpleNamespace(quantize=lambda **_: quantized))
    monkeypatch.setattr(recipe, "quantization_config", lambda _: None)
    monkeypatch.setattr(recipe, "find_one_mpk", lambda directory: directory)
    monkeypatch.setattr(recipe, "audit_float32_single_mla_mpk", lambda *_, **__: None)

    recipe.compile_component("image_model", tmp_path / "graph.onnx", "w16a16", tmp_path)

    assert seen == [threads]


def test_position_encoding_keeps_normalized_coordinates_at_the_reduced_grid(
    load_script: Callable[[str], ModuleType],
) -> None:
    pytest.importorskip("torch")
    surgery = load_script("surgery")

    small, original = (surgery.position_encoding(grid).numpy() for grid in (surgery.GRID, surgery.UPSTREAM_GRID))

    assert small.shape == (1, 256, 48, 48) and original.shape == (1, 256, 72, 72)
    # Every second position at grid 48 and third position at grid 72 share the same normalized coordinates.
    np.testing.assert_allclose(small[:, :, 1::2, 1::2], original[:, :, 2::3, 2::3], rtol=1e-6, atol=1e-6)


def test_function_replacements_stay_within_their_bounds_over_the_whole_domain(
    load_script: Callable[[str], ModuleType],
) -> None:
    torch = pytest.importorskip("torch")
    surgery = load_script("surgery")

    angle = torch.linspace(0, 2 * np.pi, 1_000_001)
    sine, cosine = surgery.sin_cos(angle)
    x = torch.linspace(*surgery.LOG_DOMAIN, 1_000_001)
    logarithm = surgery.log(x)
    low, high = surgery.RECIPROCAL_SQRT_DOMAIN
    variance = torch.logspace(np.log10(low), np.log10(high), 1_000_001)
    scale = surgery.reciprocal_sqrt(variance)

    assert (sine.double() - angle.double().sin()).abs().max() <= 2e-6
    assert (cosine.double() - angle.double().cos()).abs().max() <= 2e-6
    assert (logarithm.double() - x.double().log()).abs().max() <= 2e-6
    assert (scale.double() * variance.double().sqrt() - 1).abs().max() <= 5e-7


def test_function_replacements_stay_within_their_bounds_in_bf16(load_script: Callable[[str], ModuleType]) -> None:
    torch = pytest.importorskip("torch")
    from torch.overrides import TorchFunctionMode

    surgery = load_script("surgery")

    class RoundToBf16(TorchFunctionMode):
        def __torch_function__(self, function, types, args=(), kwargs=None):
            return function(*args, **(kwargs or {})).bfloat16().float()

    angle = torch.linspace(0, 2 * np.pi, 100_001).bfloat16().float()
    x = torch.linspace(*surgery.LOG_DOMAIN, 100_001).bfloat16().float()
    variance = torch.logspace(*np.log10(surgery.RECIPROCAL_SQRT_DOMAIN), 100_001).bfloat16().float()
    with RoundToBf16():
        sine, cosine = surgery.sin_cos(angle)
        logarithm, scale = surgery.log(x), surgery.reciprocal_sqrt(variance)

    # surgery.py states these bounds.
    assert (sine.double() - angle.double().sin()).abs().max() <= 0.03
    assert (cosine.double() - angle.double().cos()).abs().max() <= 0.03
    assert (logarithm.double() - x.double().log()).abs().max() <= 0.02
    assert (scale.double() * variance.double().sqrt() - 1).abs().max() <= 0.007


def test_refined_logits_match_upstreams_clamped_boxes(load_script: Callable[[str], ModuleType]) -> None:
    torch = pytest.importorskip("torch")
    image_model = load_script("image_model")
    logits = torch.linspace(-20, 20, 400_001, dtype=torch.float64)
    boxes = logits.sigmoid()
    # inverse_sigmoid(boxes, eps=1e-3) of upstream's decoder.
    expected = torch.log(boxes.clamp(min=1e-3) / (1 - boxes).clamp(min=1e-3))

    error = (image_model.refine(logits, torch.zeros(())) - expected).abs()

    inside = logits.abs() < image_model.LOGIT_LIMIT
    assert error[inside].max() < 1e-9 and error.max() <= 1.01e-3


@pytest.mark.parametrize("tokens", [3, 16])
def test_the_prompt_mean_ignores_padding(tokens: int, load_script: Callable[[str], ModuleType]) -> None:
    torch = pytest.importorskip("torch")
    image_model = load_script("image_model")
    rows = torch.randn(1, 1, 17, 8, generator=torch.Generator().manual_seed(232))
    # The geometry token sits last and is always valid.
    valid = torch.tensor([index < tokens or index == 16 for index in range(17)])
    rows[:, :, ~valid] = 1e6
    bias = torch.where(valid, 0.0, image_model.MASKED).reshape(1, 1, 1, 17)

    mean = image_model.mean_of_valid(rows, bias)

    np.testing.assert_allclose(mean[0, 0, 0].numpy(), rows[0, 0, valid].mean(0).numpy(), rtol=1e-5, atol=1e-6)
    assert not bias.bfloat16().softmax(-1)[0, 0, 0, ~valid].any()


@pytest.mark.parametrize("scale", [0.02, 1.0, 20.0])
def test_group_norm_matches_torch_without_a_square_root(scale: float, load_script: Callable[[str], ModuleType]) -> None:
    torch = pytest.importorskip("torch")
    image_model = load_script("image_model")
    generator = torch.Generator().manual_seed(232)
    x = torch.randn(1, 32, 12, 12, generator=generator) * scale + 3
    weight, bias = torch.randn(32, generator=generator), torch.randn(32, generator=generator)
    expected = torch.nn.functional.group_norm(x, image_model.GROUPS, weight, bias, image_model.NORM_EPS)

    actual = image_model.GroupNorm({"norm.weight": weight, "norm.bias": bias}, "norm")(x)

    np.testing.assert_allclose(actual.numpy(), expected.numpy(), rtol=1e-4, atol=2e-5 / min(scale, 1))


@pytest.mark.parametrize("case", ["self", "cross", "masked"])
def test_attention_layout_matches_torch(case: str, load_script: Callable[[str], ModuleType]) -> None:
    torch = pytest.importorskip("torch")
    layers = load_script("layers")
    torch.manual_seed(232)
    width, heads, queries, keys = 32, 4, 5, 9
    reference = torch.nn.MultiheadAttention(width, heads, batch_first=True).eval()
    state = {f"attention.{name}": value for name, value in reference.state_dict().items()}
    query, key, value = torch.randn(1, queries, width), torch.randn(1, keys, width), torch.randn(1, keys, width)
    bias = None
    with torch.no_grad():
        if case == "self":
            bias = torch.full((queries, queries), layers.MASKED).triu(1)
            expected, _ = reference(query, query, query, attn_mask=bias)
            actual = layers.SelfAttention(state, "attention", heads)(query[None], bias[None, None])
        else:
            if case == "masked":
                bias = torch.zeros(queries, keys)
                bias[:, -3:] = layers.MASKED
            expected, _ = reference(query, key, value, attn_mask=bias)
            bias = None if bias is None else bias[None, None]
            actual = layers.Attention(state, "attention", heads)(query[None], key[None], value[None], bias)

    np.testing.assert_allclose(actual[0].numpy(), expected.numpy(), rtol=2e-5, atol=3e-6)


def test_fidelity_reads_seeded_cal2017_images_as_the_board_prepares_them(
    tmp_path: Path, model_dir: Path, load_script: Callable[[str], ModuleType]
) -> None:
    cv2 = pytest.importorskip("cv2")
    calibration, model = load_script("calibration"), load_script("inference").Efficientsam3RepvitM
    frames = np.random.default_rng(0).integers(0, 256, (6, 48, 64, 3), dtype=np.uint8)
    dataset = tmp_path / "coco-2017-cal.tar"
    with tarfile.open(dataset, "w") as archive:
        for index, frame in enumerate(frames):
            content = cv2.imencode(".jpg", frame)[1].tobytes()
            member = tarfile.TarInfo(f"coco/cal2017/{index:012d}.jpg")
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
            frames[index] = cv2.cvtColor(cv2.imdecode(np.frombuffer(content, np.uint8), 1), cv2.COLOR_BGR2RGB)
    selection = load_metadata(model_dir)["numerical_fidelity"]["selection"]

    samples = calibration.fidelity_samples(dataset, selection)

    assert [prompt for _, prompt in samples] == ["person", "traffic light", "fire hydrant", "chair"]
    prepared = [model.prepare_image(frame) for frame in frames]
    chosen = [next(i for i, image in enumerate(prepared) if np.array_equal(image[None], x)) for x, _ in samples]
    assert len(set(chosen)) == 4 and chosen != sorted(chosen)
    with pytest.raises(ValueError, match="needs 7 cal2017 images"):
        calibration.fidelity_samples(dataset, {**selection, "samples": 7})


def test_the_build_packs_prompts_as_inference_does(load_script: Callable[[str], ModuleType]) -> None:
    inputs, model = load_script("prompt_inputs"), load_script("inference").Efficientsam3RepvitM
    tokens = [49406, 3399, 1395, 49407]
    features = np.arange(16 * 256, dtype=np.float32).reshape(1, 16, 256)

    encoded, text = inputs.one_hot(tokens), inputs.pack_text(features, tokens)

    assert encoded.shape == (1, 16, 49408) and encoded.sum() == 4
    assert encoded[0, :4].argmax(axis=1).tolist() == tokens
    np.testing.assert_array_equal(text[0, :16], features[0])
    assert text[0, 16].tolist() == [1.0] * 4 + [0.0] * 252
    np.testing.assert_array_equal(model.one_hot(tokens), encoded)
    np.testing.assert_array_equal(model.pack(features, tokens), text)


def test_channels_last_masks_reach_the_fidelity_report_in_the_onnx_layout(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    helpers = load_script("utils.compile_helpers")
    masks = np.random.default_rng(0).random((1, 200, 192, 192), np.float32)
    detections = np.zeros((1, 200, 6), np.float32)

    helpers.save_outputs(
        tmp_path, "image_model", [{"detections": detections, "mask_logits": masks.transpose(0, 2, 3, 1)}]
    )

    (loaded,) = helpers.load_outputs(tmp_path, "image_model")
    np.testing.assert_array_equal(loaded["mask_logits"], masks)
    with pytest.raises(RuntimeError, match="returned detections of shape"):
        helpers.save_outputs(tmp_path, "image_model", [{"detections": detections[:, :1], "mask_logits": masks}])


def test_the_build_ships_both_mpks_and_the_tokenizer(tmp_path: Path, load_script: Callable[[str], ModuleType]) -> None:
    helpers = load_script("utils.compile_helpers")
    work = tmp_path / "work"
    for component in ("text_encoder", "image_model"):
        name = f"{MODEL_ID}_w16a16_{component}"
        (work / name).mkdir(parents=True)
        (work / name / f"{name}_mpk.tar.gz").write_text(component)
    for path in (work / "fidelity.json", tmp_path / "tokenizer.json", tmp_path / "graph.onnx"):
        path.write_text("{}")
    graphs = dict.fromkeys(("text_encoder", "image_model"), tmp_path / "graph.onnx")

    output = tmp_path / "output"
    helpers.save_build(work, output, MODEL_ID, "w16a16", graphs, tmp_path / "tokenizer.json")

    manifest = json.loads((output / "compile-outputs.json").read_text(encoding="utf-8"))
    assert [(output / item["mpk_path"]).read_text() for item in manifest["outputs"]] == ["text_encoder", "image_model"]
    assert [item["path"] for item in read_runtime_files(output)] == ["tokenizer/tokenizer.json"]


def test_build_holds_both_components_and_the_pipeline_fidelity(compiled: Path, build_profile: str) -> None:
    manifest = json.loads((compiled / "compile-outputs.json").read_text(encoding="utf-8"))
    assert [item["component_id"] for item in manifest["outputs"]] == ["text_encoder", "image_model"]
    assert [item["path"] for item in read_runtime_files(compiled)] == ["tokenizer/tokenizer.json"]

    fidelity = json.loads((compiled / "fidelity.json").read_text(encoding="utf-8"))
    assert (fidelity["model_id"], fidelity["build_profile_id"]) == (MODEL_ID, build_profile)
    metrics = {metric["name"]: metric["cosine_similarity"] for metric in fidelity["metrics"]}
    assert list(metrics) == ["text_features", "detections", "mask_logits"]
    assert all(np.isfinite(value) for value in metrics.values()), metrics
