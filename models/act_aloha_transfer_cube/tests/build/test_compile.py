"""compile.py builds one BF16 MLA component from the graph surgery.py prepares."""

import sys

import numpy as np
import onnx
import pytest
from model_registry.dependencies import onnx_opset_version
from model_registry.errors import ValidationError
from model_registry.model import load_model
from onnx import helper, numpy_helper
from onnx.reference import ReferenceEvaluator


def test_model_uses_a_single_uncalibrated_w16a16_profile(model_dir):
    model = load_model(model_dir)

    assert [profile["id"] for profile in model["build_profiles"]] == ["w16a16"]
    assert not model["calibrations"]
    assert [component["id"] for component in model["components"]] == ["model"]


def test_compile_reads_the_declared_build_parameters(load_script):
    recipe = load_script("compile")

    parameters = recipe.component_parameters(recipe.MODEL_DIR, "w16a16", recipe.COMPONENT_ID)

    assert parameters == {"precision": "w16a16"}


def test_compile_rejects_an_undeclared_build_profile(load_script):
    recipe = load_script("compile")

    with pytest.raises(ValidationError, match="unknown build profile: w32a32"):
        recipe.component_parameters(recipe.MODEL_DIR, "w32a32", recipe.COMPONENT_ID)


def test_compile_rejects_a_precision_it_has_no_recipe_for(load_script):
    recipe = load_script("compile")

    with pytest.raises(ValueError, match="Unsupported precision 'w8a8'"):
        recipe.quantization({"precision": "w8a8"})


@pytest.mark.parametrize(
    ("source", "invocation", "message"),
    [
        ("model.onnx", "model", "a build profile compiles in one invocation named after it"),
        ("weights.pth", "w16a16", "--model must be the verified ONNX source"),
    ],
)
def test_compile_main_rejects_an_invocation_the_runner_would_not_make(
    load_script, tmp_path, monkeypatch, capsys, source, invocation, message
):
    recipe = load_script("compile")
    (tmp_path / source).touch()
    monkeypatch.setattr(
        sys,
        "argv",
        ["compile.py", "--model", str(tmp_path / source), "--output-dir", str(tmp_path / "out"),
         "--build-profile", "w16a16", "--compile-invocation", invocation],
    )

    with pytest.raises(SystemExit) as stopped:
        recipe.main()

    assert stopped.value.code == 2
    assert message in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(3, 1, 1)


def exported_graph(surgery) -> onnx.ModelProto:
    """A graph with convert.py's interface: the image normalization, then sums standing in for ACT."""
    inputs = [helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape)
              for name, shape in surgery.SOURCE_INPUTS.items()]
    (output,) = [helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape)
                 for name, shape in surgery.SOURCE_OUTPUTS.items()]
    nodes = [
        helper.make_node("Sub", ["image", "mean"], ["centered"]),
        helper.make_node("Div", ["centered", "std"], ["normalized"]),
        helper.make_node("ReduceMean", ["normalized"], ["pixels"], axes=[2, 3], keepdims=0),
        helper.make_node("MatMul", ["pixels", "spread"], ["features"]),
        helper.make_node("Add", ["features", "state"], ["joints"]),
        helper.make_node("Unsqueeze", ["joints", "axis"], ["step"]),
        helper.make_node("Expand", ["step", "chunk"], ["actions"]),
    ]
    constants = [
        numpy_helper.from_array(MEAN, "mean"),
        numpy_helper.from_array(STD, "std"),
        numpy_helper.from_array(np.linspace(-1, 1, 42, dtype=np.float32).reshape(3, 14), "spread"),
        numpy_helper.from_array(np.array([1], np.int64), "axis"),
        numpy_helper.from_array(np.array(surgery.SOURCE_OUTPUTS["actions"], np.int64), "chunk"),
    ]
    graph = helper.make_graph(nodes, "act", inputs, [output], constants)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", onnx_opset_version())])


def test_surgery_takes_channels_last_pixels_and_keeps_the_actions(load_script, tmp_path):
    surgery = load_script("surgery")
    source = tmp_path / "source.onnx"
    onnx.save(exported_graph(surgery), source)
    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 256, surgery.INPUTS["image"]).astype(np.float32)
    state = rng.normal(size=surgery.INPUTS["state"]).astype(np.float32)

    prepared = surgery.prepare_model(source, tmp_path / "prepared")

    (expected,) = ReferenceEvaluator(onnx.load(source)).run(
        None, {"image": pixels.transpose(0, 3, 1, 2) / 255, "state": state.reshape(1, 14)}
    )
    (actual,) = ReferenceEvaluator(onnx.load(prepared)).run(None, {"image": pixels, "state": state})
    assert actual.shape == tuple(surgery.OUTPUTS["actions"])
    np.testing.assert_allclose(actual.reshape(expected.shape), expected, rtol=1e-5, atol=1e-5)


def test_surgery_requires_the_image_normalization_first(load_script, tmp_path):
    surgery = load_script("surgery")
    model = exported_graph(surgery)
    model.graph.node[0].op_type = "Add"
    source = tmp_path / "source.onnx"
    onnx.save(model, source)

    with pytest.raises(ValueError, match="the image does not enter a Sub"):
        surgery.prepare_model(source, tmp_path / "prepared")


def manifest(surgery, processors, input_sizes=None, output_size=None):
    """An MPK manifest with these plugins and the interface's float32 sizes, unless given."""
    sizes = input_sizes or [int(np.prod(shape)) * 4 for shape in surgery.INPUTS.values()]
    plugins = [{"sequence": index, "processor": processor, "output_nodes": []}
               for index, processor in enumerate(processors)]
    plugins[-1]["output_nodes"] = [{"size": output_size or int(np.prod(surgery.OUTPUTS["actions"])) * 4}]
    return {"input_nodes": [{"name": name, "size": size} for name, size in zip(surgery.INPUTS, sizes, strict=True)],
            "plugins": plugins}


@pytest.mark.parametrize(
    ("processors", "inputs", "output", "message"),
    [
        (["EV74", "EV74", "MLA", "EV74"], None, None, None),
        (["EV74", "MLA", "MLA", "EV74"], None, None, "expected one MLA stage"),
        (["EV74", "MLA", "A65"], None, None, "expected one MLA stage"),
        (["EV74", "MLA", "EV74"], [4, 56], None, "expected inputs"),
        (["EV74", "MLA", "EV74"], None, 6400, "expected output bytes"),
    ],
    ids=["valid", "two-mla-stages", "host-stage", "input-size", "output-size"],
)
def test_audit_mpk_checks_stages_and_interface(load_script, write_mpk, tmp_path, processors, inputs, output, message):
    recipe = load_script("compile")
    surgery = load_script("surgery")
    archive = write_mpk(tmp_path / "model_mpk.tar.gz", manifest(surgery, processors, inputs, output))

    if message is None:
        recipe.audit_mpk(archive)
    else:
        with pytest.raises(RuntimeError, match=message):
            recipe.audit_mpk(archive)


def test_compiled_package_is_one_mla_stage(compiled, model_dir, build_profile, load_script):
    archive = compiled / "model" / f"{model_dir.name}_{build_profile}_mpk.tar.gz"

    load_script("compile").audit_mpk(archive)
