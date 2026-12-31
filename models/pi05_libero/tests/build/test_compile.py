"""Check π0.5's quantization, how compiled parts join into one MPK, and the three compiled packages."""

from __future__ import annotations

import io
import json
import math
import sys
import tarfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
import onnx
import pytest
from model_utils.compile import component_parameters


@pytest.mark.parametrize("component", ["vision", "llm", "action_expert"])
def test_w8a16_scales_each_token_and_needs_no_calibration(load_script, model_dir, component):
    quantize = load_script("quantize")
    defines = sys.modules["afe.apis.defines"]

    quantize.quantization_config(component_parameters(model_dir, "w8a16", component))

    options = defines.QuantizationParams.call_args.kwargs
    assert options["calibration_method"] is defines.SkipCalibration.return_value
    assert options["activation_quantization_scheme"] is defines.bfloat16_scheme.return_value
    assert defines.quantization_scheme.call_args.kwargs == {"asymmetric": False, "per_channel": True, "bits": 8}
    assert options["per_token_quant"] is True


def test_weights_stored_in_bf16_come_back_as_the_same_file(tmp_path, load_script):
    surgery, compile_helpers = load_script("surgery"), load_script("utils.compile_helpers")
    values = np.random.default_rng(0).standard_normal((2, 32, 64), np.float32)
    # The checkpoint's weights hold only BF16 values, those surgery.py computes do not.
    values[0] = (values[0].view(np.uint32) & 0xFFFF0000).view(np.float32)
    weights = [onnx.numpy_helper.from_array(value, name) for name, value in zip(("checkpoint", "computed"), values)]
    nodes = [
        onnx.helper.make_node("Add", ["hidden", "checkpoint"], ["shifted"]),
        onnx.helper.make_node("Mul", ["shifted", "computed"], ["scaled"]),
    ]
    ends = [onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [32, 64]) for name in ("hidden", "scaled")]
    graph = tmp_path / "graph.onnx"
    onnx.save(onnx.helper.make_model(onnx.helper.make_graph(nodes, "graph", ends[:1], ends[1:], weights)), graph)
    original = graph.read_bytes()

    surgery.store_bf16_weights(graph)
    restored = compile_helpers.restore_fp32_weights(graph, tmp_path / "restored.onnx")

    onnx.checker.check_model(onnx.load(graph))
    kinds = {tensor.name: tensor.data_type for tensor in onnx.load(graph).graph.initializer}
    assert kinds == {"checkpoint_bf16": onnx.TensorProto.BFLOAT16, "computed": onnx.TensorProto.FLOAT}
    assert restored.read_bytes() == original


def test_each_package_runs_on_the_mla_with_the_policys_tensors(compiled, load_script):
    surgery, compile_helpers = load_script("surgery"), load_script("utils.compile_helpers")
    audit_mpk = load_script("utils.mpk_utils").audit_mpk

    for component in surgery.COMPONENTS:
        (archive,) = (compiled / component).glob(f"*_{component}_mpk.tar.gz")
        interface = (compile_helpers.channels_last(shapes[component]) for shapes in (surgery.INPUTS, surgery.OUTPUTS))
        audit_mpk(archive, *interface, elf_count=len(surgery.parts(component)))
        # inference.py passes its tensors by position, in this order.
        assert [node["name"] for node in manifest_of(archive)["input_nodes"]] == list(surgery.INPUTS[component])


def test_package_lists_the_files_the_policy_reads(compiled):
    manifest = json.loads((compiled / "compile-outputs.json").read_text())

    paths = {item["path"] for item in manifest["runtime_files"]}

    names = ("tokenizer.json", "token_embeddings.npy", "normalization.npz", "time_modulation.npy", "NOTICE.txt")
    assert paths == {f"policy/{name}" for name in names}
    assert all((compiled / path).is_file() for path in paths)


# How mpk_utils.py joins parts, on MPKs laid out as the compiler writes them.


HIDDEN, LAYERS, ALL_LAYERS = (1, 177, 960), (1, 177, 320), (1, 177, 5120)
MASK, ROTARY = (1, 1, 192), (1, 177, 64)
INPUTS = {"embeddings": HIDDEN, "prefix_mask": MASK, "prefix_rotary": ROTARY}
OUTPUTS = {"prefix_keys": ALL_LAYERS, "prefix_values": ALL_LAYERS}
Edit = Callable[[list[dict]], None]


def step(name, processor, kernel, shapes, reads, writes, dtypes=("float32", "bfloat16")):
    sizes = {"float32": 4, "bfloat16": 2}
    config = {"desired_batch_size": 1, "actual_batch_size": 1}
    if processor == "MLA":
        config["number_of_quads_to_user"] = 4
    elif kernel == "pass_through":
        config |= {"kernel": kernel, "params": {}}
    else:
        shape = [list(shapes[0])]
        params = {"in_dtype": dtypes[0], "out_dtype": dtypes[1], "input_shapes": shape, "output_shapes": shape}
        config |= {"kernel": kernel, "params": params}
    ins, outs = (sizes[dtypes[0]], sizes[dtypes[1]]) if processor != "MLA" else (2, 2)
    count = len(reads)
    return {
        "name": name,
        "processor": processor,
        "config_params": config,
        "input_nodes": [{"name": n, "size": ins * math.prod(s)} for n, s in zip(reads, shapes)],
        "output_nodes": [
            {"name": n, "type": "buffer", "size": outs * math.prod(s)}
            for n, s in zip(writes, shapes[count:] if processor == "MLA" else shapes)
        ],
        "type": "sgpProcess",
        "resources": {"executable": "kernel_name_tbd"},
    }


def part_mpk(folder: Path, name: str, inputs: dict, outputs: dict, edit: Edit | None = None) -> Path:
    """An MPK laid out as the compiler writes it, with an output's graph name after the last slash only when there are
    several."""
    feeds = list(inputs.items())
    written = ["MLA_0"] if len(outputs) == 1 else [f"MLA_0_{index}" for index in range(len(outputs))]
    returned = ["cast_out"] if len(outputs) == 1 else [f"cast_{index}/{key}" for index, key in enumerate(outputs)]
    steps = [
        step(f"in_{index}", "EV74", "cast_transform", [shape], [key], [f"in_{index}"])
        for index, (key, shape) in enumerate(feeds)
    ]
    shapes = [shape for _, shape in feeds] + list(outputs.values())
    steps.append(step("MLA_0", "MLA", None, shapes, [f"in_{index}" for index in range(len(feeds))], written))
    for index, (source, target, shape) in enumerate(zip(written, returned, outputs.values())):
        steps.append(
            step(f"out_{index}", "EV74", "cast_transform", [shape], [source], [target], ("bfloat16", "float32"))
        )
    if len(outputs) > 1:
        targets = [f"pass_through_out_{index}" for index in range(len(outputs))]
        shapes = list(outputs.values())
        steps.append(step("PassThrough", "EV74", "pass_through", shapes, returned, targets, ("float32", "float32")))
    steps[len(feeds)]["resources"]["executable"] = f"{name}.elf"
    if edit:
        edit(steps)
    manifest = {
        "name": name,
        "model_path": "/build/graph.onnx",
        "sequence": 1,
        "model_sdk_version": "3.0.1",
        "input_nodes": [{"name": key, "type": "buffer", "size": 4 * math.prod(s)} for key, s in inputs.items()],
        "output_nodes": [node | {"scalar": "float32"} for node in steps[-1]["output_nodes"]],
        "plugins": [entry | {"sequence": number} for number, entry in enumerate(steps, start=1)],
    }
    archive = folder / f"{name}_mpk.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for file, content in ((f"{name}.elf", name), (f"{name}_mpk.json", json.dumps(manifest))):
            entry = tarfile.TarInfo(file)
            entry.size = len(content)
            tar.addfile(entry, io.BytesIO(content.encode()))
    return archive


def llm_parts(folder: Path, edits: dict[int, Edit] | None = None) -> dict:
    """Three parts. The first also returns the inputs the others need, and the last reads outputs of both others."""
    shared = {"mask": MASK, "rotary": ROTARY}
    graphs = [
        (INPUTS, {"hidden_0": HIDDEN, "keys_0": LAYERS, "values_0": LAYERS, **shared}),
        ({"hidden_0": HIDDEN, **shared}, {"hidden_1": HIDDEN, "keys_1": LAYERS, "values_1": LAYERS}),
        (
            {"hidden_1": HIDDEN, **{f"{kind}_{part}": LAYERS for part in range(2) for kind in ("keys", "values")}},
            OUTPUTS,
        ),
    ]
    return {
        part_mpk(folder, f"part_{index}", reads, writes, (edits or {}).get(index)): list(writes)
        for index, (reads, writes) in enumerate(graphs)
    }


def manifest_of(archive: Path) -> dict:
    with tarfile.open(archive) as tar:
        return json.load(tar.extractfile(archive.name.replace(".tar.gz", ".json")))


@pytest.fixture
def mpk_utils(load_script):
    return load_script("utils.mpk_utils")


def test_a_part_reads_the_outputs_of_any_earlier_part(tmp_path, mpk_utils):
    merged = tmp_path / "llm_mpk.tar.gz"
    mpk_utils.merge_mpks(llm_parts(tmp_path), merged, INPUTS, OUTPUTS)

    manifest = manifest_of(merged)
    programs = [entry for entry in manifest["plugins"] if entry["processor"] == "MLA"]
    assert [[node["name"] for node in program["input_nodes"]] for program in programs] == [
        ["input/embeddings", "input/prefix_mask", "input/prefix_rotary"],
        ["MLA_0/MLA_0_0", "MLA_0/MLA_0_3", "MLA_0/MLA_0_4"],
        ["MLA_1/MLA_0_0", "MLA_0/MLA_0_1", "MLA_0/MLA_0_2", "MLA_1/MLA_0_1", "MLA_1/MLA_0_2"],
    ]
    assert programs[0]["config_params"]["output_types"][1] == {"scalar": "bfloat16", "shape": list(LAYERS)}
    assert [node["size"] for node in manifest["output_nodes"]] == [4 * math.prod(ALL_LAYERS)] * 2
    # Three input casts, three ELFs, two output casts and the publication.
    assert [entry["sequence"] for entry in manifest["plugins"]] == list(range(1, 10))
    assert "/build" not in json.dumps(manifest)
    assert [node["name"] for node in manifest["input_nodes"]] == list(INPUTS)


def test_joins_parts_of_a_compiler_that_lists_no_package_outputs(tmp_path, mpk_utils, monkeypatch):
    read = mpk_utils.read_mpk_manifest

    def read_without_outputs(archive):
        files, manifest = read(archive)
        manifest.pop("output_nodes", None)
        return files, manifest

    monkeypatch.setattr(mpk_utils, "read_mpk_manifest", read_without_outputs)
    merged = tmp_path / "llm_mpk.tar.gz"
    mpk_utils.merge_mpks(llm_parts(tmp_path), merged, INPUTS, OUTPUTS)

    assert "output_nodes" not in manifest_of(merged)


def test_parts_with_one_output_connect_by_the_graphs_name(tmp_path, mpk_utils):
    parts = {
        part_mpk(tmp_path, "a", {"image": HIDDEN}, {"hidden": HIDDEN}): ["hidden"],
        part_mpk(tmp_path, "b", {"hidden": HIDDEN}, {"features": HIDDEN}): ["features"],
    }
    mpk_utils.merge_mpks(parts, tmp_path / "vision_mpk.tar.gz", {"image": HIDDEN}, {"features": HIDDEN})


@pytest.mark.parametrize(
    ("first_writes", "second_reads", "message"),
    [
        ({"hidden": HIDDEN}, {"hidden": HIDDEN, "mask": MASK}, "reads the package input mask"),
        ({"hidden": HIDDEN, "keys": LAYERS}, {"hidden": HIDDEN}, "no part reads .*keys"),
        ({"hidden": HIDDEN}, {"hidden": HIDDEN, "keys": LAYERS}, "reads keys, which no earlier part"),
    ],
    ids=["package-input", "unread-output", "unknown-input"],
)
def test_refuses_parts_neat_cannot_connect(tmp_path, mpk_utils, first_writes, second_reads, message):
    inputs = {"image": HIDDEN, "mask": MASK}
    parts = {
        part_mpk(tmp_path, "a", inputs, first_writes): list(first_writes),
        part_mpk(tmp_path, "b", second_reads, {"features": HIDDEN}): ["features"],
    }
    with pytest.raises(ValueError, match=message):
        mpk_utils.merge_mpks(parts, tmp_path / "vision_mpk.tar.gz", inputs, {"features": HIDDEN})


def replace(position: int, **parameters) -> Edit:
    return lambda steps: steps[position]["config_params"]["params"].update(parameters)


def set_kernel(position: int, kernel: str) -> Edit:
    return lambda steps: steps[position]["config_params"].update(kernel=kernel)


def drop_output_names(steps: list[dict]) -> None:
    for entry in steps[4:]:
        for node in [*entry["input_nodes"], *entry["output_nodes"]]:
            node["name"] = node["name"].partition("/")[0]


def copied_input(steps: list[dict]) -> None:
    # The compiler returns an unchanged input through the A65, around the ELF.
    copy = steps[-2] | {"name": "APU_1", "processor": "A65", "config_params": {}}
    steps[-2] = copy | {"input_nodes": [{"name": "prefix_rotary", "size": 45_312}]}


def on_a65(steps: list[dict]) -> None:
    steps[-1]["processor"] = "A65"


def swap_first_inputs(steps: list[dict]) -> None:
    nodes = steps[3]["input_nodes"]
    nodes[0], nodes[1] = nodes[1], nodes[0]


def lose_elf(steps: list[dict]) -> None:
    steps[3]["resources"]["executable"] = "missing.elf"


WIDER = [[1, 177, 976]]


@pytest.mark.parametrize(
    ("part", "edit", "message"),
    [
        (0, drop_output_names, "returns cast_0"),
        (0, replace(-2, in_dtype="int8"), "expected a cast from bfloat16"),
        (0, set_kernel(-2, "slice_transform"), "expected a cast from bfloat16"),
        (0, set_kernel(0, "pack_transform"), "expected a cast from float32"),
        (0, copied_input, "runs .'APU_1'. outside the MLA and the EV74"),
        (1, replace(2, input_shapes=WIDER, output_shapes=WIDER), "where written and"),
    ],
    ids=["output-name", "type", "slice-at-cut", "pack-at-input", "copied-input", "shape"],
)
def test_refuses_a_part_that_does_not_fit(tmp_path, mpk_utils, part, edit, message):
    with pytest.raises(ValueError, match=message):
        mpk_utils.merge_mpks(llm_parts(tmp_path, {part: edit}), tmp_path / "llm_mpk.tar.gz", INPUTS, OUTPUTS)


def test_refuses_a_part_that_lost_an_output(tmp_path, mpk_utils):
    parts = {
        part_mpk(tmp_path, "a", {"image": HIDDEN}, {"hidden": HIDDEN}): ["hidden", "keys"],
        part_mpk(tmp_path, "b", {"hidden": HIDDEN}, {"features": HIDDEN}): ["features"],
    }
    with pytest.raises(ValueError, match="returns 1 of"):
        mpk_utils.merge_mpks(parts, tmp_path / "vision_mpk.tar.gz", {"image": HIDDEN}, {"features": HIDDEN})


def test_refuses_a_cut_tensor_whose_last_axis_needs_padding(tmp_path, mpk_utils):
    cut = {"hidden": (1, 1, 177)}
    parts = {
        part_mpk(tmp_path, "a", {"image": HIDDEN}, cut): ["hidden"],
        part_mpk(tmp_path, "b", cut, {"features": HIDDEN}): ["features"],
    }
    with pytest.raises(ValueError, match="multiple of 16"):
        mpk_utils.merge_mpks(parts, tmp_path / "vision_mpk.tar.gz", {"image": HIDDEN}, {"features": HIDDEN})


def test_refuses_inputs_the_first_elf_reads_in_another_order(tmp_path, mpk_utils):
    parts = llm_parts(tmp_path, {0: swap_first_inputs})
    with pytest.raises(ValueError, match="first ELF reads .'prefix_mask', 'embeddings', 'prefix_rotary'."):
        mpk_utils.merge_mpks(parts, tmp_path / "llm_mpk.tar.gz", INPUTS, OUTPUTS)


@pytest.mark.parametrize(
    ("edit", "outputs", "message"),
    [
        (None, dict(reversed(OUTPUTS.items())), "expected .'prefix_values', 'prefix_keys'."),
        (on_a65, OUTPUTS, "steps eeeMee[?]"),
        (lose_elf, OUTPUTS, "runs .'missing.elf'. and holds .'part.elf'."),
    ],
    ids=["output-order", "a65-step", "missing-elf"],
)
def test_the_audit_refuses_a_package_inference_cannot_run(tmp_path, mpk_utils, edit, outputs, message):
    archive = part_mpk(tmp_path, "part", INPUTS, OUTPUTS, edit)
    with pytest.raises(ValueError, match=message):
        mpk_utils.audit_mpk(archive, INPUTS, outputs)
