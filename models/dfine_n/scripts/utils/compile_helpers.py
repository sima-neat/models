"""Manage D-FINE compilation workers, intermediate tensors, precision annotation and output files."""

import hashlib
import json
import math
import multiprocessing
import shutil

import numpy as np
import onnx
from model_registry.fetch import sha256_file
from model_utils.compile import find_one_mpk, read_mpk_manifest
from surgery import BACKBONE_OUTPUTS, DECODER_INPUTS, INPUT_SHAPE, MODEL_ID, OUTPUTS

COMPONENTS = ("backbone", "decoder")
SHAPES = {"backbone": {"input": INPUT_SHAPE}, "decoder": DECODER_INPUTS}
OUTPUT_SHAPES = {"backbone": tuple(BACKBONE_OUTPUTS.values()), "decoder": tuple(OUTPUTS.values())}


def run_in_subprocess(target, **arguments):
    """Release compiler and JAX memory when the child process exits."""
    process = multiprocessing.get_context("spawn").Process(
        name=target.__name__, target=run_worker, args=(target, arguments)
    )
    process.start()
    process.join()
    if process.exitcode != 0:
        raise RuntimeError(f"{target.__name__} failed with exit code {process.exitcode}; see its compiler log")


def run_worker(target, arguments):
    # AFE can use SystemExit(None) on failure, which must not produce a successful worker.
    try:
        target(**arguments)
    except BaseException as error:
        raise RuntimeError(f"{target.__name__} failed; see its compiler log") from error


def session(path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def save_samples(path, names, samples):
    """Keep a copy of each output before the next execution can reuse its buffer."""
    values = {name: [] for name in names}
    for outputs in samples:
        for name, value in zip(names, outputs, strict=True):
            values[name].append(value[0].copy())

    np.savez(path, **{name: np.stack(rows) for name, rows in values.items()})


def fidelity_samples(work):
    """Pair each quantized backbone result with the original pipeline's predictions for that image."""
    with (
        np.load(work / "backbone-evaluation.npz", allow_pickle=False) as upstream,
        np.load(work / "reference.npz", allow_pickle=False) as reference,
    ):
        features = [upstream[name] for name in BACKBONE_OUTPUTS]
        targets = [reference[name] for name in OUTPUTS]
        for i in range(len(features[0])):
            yield [value[i][None] for value in features], [value[i][None] for value in targets]


def read_single_mla_mpk(archive):
    """Reject host fallback and return the manifest and its final plugin."""
    names, manifest = read_mpk_manifest(archive)
    plugins = sorted(manifest["plugins"], key=lambda n: n["sequence"])
    mla = [n for n in plugins if n.get("processor") == "MLA"]
    if (
        len(mla) != 1
        or len([n for n in names if n.endswith(".elf")]) != 1
        or any(n.endswith(".so") or ".so." in n for n in names)
        or any(n.get("processor") not in ("MLA", "EV74") for n in plugins)
    ):
        raise ValueError("Expected one MLA partition and EV74 adapters, without host model fallback")

    return manifest, plugins[-1]


def save_outputs(work, output_dir, profile, graphs):
    """Copy the audited packages and record the precise graph and archive used for each component."""
    output_dir.mkdir(parents=True)
    outputs = []
    archives = {}
    derived_graphs = []
    for name, graph in zip(COMPONENTS, graphs, strict=True):
        archive = find_one_mpk(work / name)
        target = output_dir / name / archive.name
        target.parent.mkdir()
        shutil.copyfile(archive, target)
        archives[name] = target
        outputs.append(
            {
                "component_id": name,
                "mpk_path": str(target.relative_to(output_dir)),
                "mpk_sha256": sha256_file(target)[0],
            }
        )
        derived_graphs.append({"component_id": name, "sha256": sha256_file(graph)[0]})

    shutil.copyfile(work / "fidelity.json", output_dir / "fidelity.json")
    document = {
        "model_id": MODEL_ID,
        "build_profile_id": profile,
        "compile_invocation_id": profile,
        "outputs": outputs,
        "derived_graphs": derived_graphs,
    }
    (output_dir / "compile-outputs.json").write_text(json.dumps(document, indent=2) + "\n")

    return archives


def audit_mpk(archive, component):
    """Both components must run in one MLA partition and return float32 tensors through pass_through."""
    manifest, terminal = read_single_mla_mpk(archive)
    inputs = {n["name"]: n["size"] for n in manifest["input_nodes"]}
    expected = {name: math.prod(shape) * 4 for name, shape in SHAPES[component].items()}
    if (
        inputs != expected
        or terminal.get("config_params", {}).get("kernel") != "pass_through"
        or [n["size"] for n in terminal["output_nodes"]] != [math.prod(shape) * 4 for shape in OUTPUT_SHAPES[component]]
    ):
        raise ValueError(f"Unexpected {component} public input/output contract")
    return manifest


def graph_sha256(model):
    return hashlib.sha256(model.SerializeToString()).hexdigest()


def annotate_backbone(model, precision_map):
    """Apply a frozen INC map, in place, to exactly the graph it was selected for, using the bundled exporter."""
    if (
        not isinstance(precision_map, dict)
        or set(precision_map) != {"graph_sha256", "nodes"}
        or precision_map["graph_sha256"] != graph_sha256(model)
        or not isinstance(precision_map["nodes"], dict)
        or not precision_map["nodes"]
        or not all(isinstance(value, str) for value in precision_map["nodes"].values())
        or set(precision_map["nodes"].values()) != {"int8", "bfloat16"}
    ):
        raise ValueError("Expected a mixed INC precision map bound to this prepared backbone")
    names = [node.name for node in model.graph.node]
    if len(names) != len(set(names)) or not set(precision_map["nodes"]) <= set(names):
        raise ValueError("INC precision map has unknown or ambiguous operation names")
    from neural_compressor.annotate_precision import annotate_graph

    # The bundled exporter groups fused chains but rebuilds the graph without value_info.
    # Replace only nodes, retaining the original shapes, metadata and public contract.
    annotated = annotate_graph(model.graph, precision_map["nodes"])
    model.graph.ClearField("node")
    model.graph.node.extend(annotated.node)
    model.opset_import.append(onnx.helper.make_opsetid("ai.sima", 1))
    onnx.checker.check_model(model)
