"""The conversion publishes the split encoder graphs, upstream's tokenizer, the token embedding table and the
fidelity prompts, and only once every check passed."""

import hashlib
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import onnx
import pytest
from model_registry.conversion import conversion_outputs
from model_registry.dependencies import require_onnx_opset_version
from model_registry.model import load_model

MODEL_DIR = Path(__file__).resolve().parents[2]


def test_main_checks_and_converts_the_selected_source(monkeypatch, tmp_path, load_script):
    recipe = load_script("convert")
    shared = sys.modules["model_utils.convert"]
    source = load_model(MODEL_DIR)["conversion"]["default"]["source"]
    checkpoint = tmp_path / source["entrypoint"]
    monkeypatch.setattr(
        shared, "load_and_validate_model", lambda model_dir: {"conversion": {"alternate": {"source": source}}}
    )
    fetcher = MagicMock()
    fetcher.fetch_source.return_value = [checkpoint]
    monkeypatch.setattr(shared, "Fetcher", lambda: fetcher)
    convert = MagicMock()
    monkeypatch.setattr(recipe, "convert", convert)
    monkeypatch.setattr("sys.argv", ["convert.py", "--conversion", "alternate", "--output-dir", str(tmp_path / "out")])

    recipe.main()

    fetcher.fetch_source.assert_called_once_with(source)
    convert.assert_called_once_with(checkpoint, tmp_path / "out")


def test_source_must_be_the_pinned_checkpoint_set(load_script):
    recipe = load_script("convert")
    source = load_model(MODEL_DIR)["conversion"]["default"]["source"]
    recipe.validate_source(source)

    without_tokenizer = {**source, "files": [item for item in source["files"] if item["path"] != "tokenizer.json"]}
    other_entrypoint = {**source, "entrypoint": "config.json"}
    for changed in (without_tokenizer, other_entrypoint):
        with pytest.raises(ValueError, match="the source must be"):
            recipe.validate_source(changed)


def test_declared_outputs_are_the_file_names_surgery_defines(load_script):
    surgery = load_script("surgery")

    defined = [
        *surgery.GRAPH_FILES.values(),
        surgery.TOKENIZER_FILE,
        surgery.TOKEN_EMBEDDINGS_FILE,
        surgery.PROMPTS_FILE,
    ]

    assert conversion_outputs(MODEL_DIR) == defined


def _stub_steps(recipe, surgery, monkeypatch, failed_step):
    """Replace the steps that need the checkpoint with ones that write each file under its own name."""

    def write(path):
        path.write_text(path.name, encoding="utf-8")

    def prepare_model(source, converted_dir):
        graphs = {component: converted_dir / f"{component}.onnx" for component in ("image_encoder", "text_encoder")}
        for path in graphs.values():
            write(path)
        return graphs

    def compare_with_checkpoint(*_, **__):
        if failed_step == "comparison":
            raise AssertionError("the step failed")

    def write_application_files(checkpoint_dir, clip, converted_dir):
        write(converted_dir / surgery.TOKENIZER_FILE)
        write(converted_dir / surgery.TOKEN_EMBEDDINGS_FILE)
        # A work file that is not a declared output.
        write(converted_dir / "work.npy")

    monkeypatch.setattr(recipe, "load_clip", lambda source: (MagicMock(), MagicMock()))
    monkeypatch.setattr(recipe, "prepare_prompts", lambda clip, tokenizer: (MagicMock(), MagicMock()))
    monkeypatch.setattr(recipe, "seeded_pixel_values", lambda processor: MagicMock())
    monkeypatch.setattr(recipe, "prepare_model", prepare_model)
    monkeypatch.setattr(recipe, "compare_with_checkpoint", compare_with_checkpoint)
    monkeypatch.setattr(recipe, "write_application_files", write_application_files)
    monkeypatch.setattr(
        recipe, "write_fidelity_prompts", lambda ids, embeds, converted_dir: write(converted_dir / surgery.PROMPTS_FILE)
    )


def test_convert_publishes_exactly_the_declared_outputs(monkeypatch, tmp_path, load_script):
    recipe, surgery = load_script("convert"), load_script("surgery")
    _stub_steps(recipe, surgery, monkeypatch, failed_step=None)
    (tmp_path / "checkpoint").mkdir()

    recipe.convert(tmp_path / "checkpoint" / "pytorch_model.bin", tmp_path / "converted")

    assert sorted(path.name for path in tmp_path.iterdir()) == ["checkpoint", "converted"]
    assert sorted(path.name for path in (tmp_path / "converted").iterdir()) == sorted(conversion_outputs(MODEL_DIR))


def test_convert_publishes_nothing_when_the_comparison_fails(monkeypatch, tmp_path, load_script):
    recipe, surgery = load_script("convert"), load_script("surgery")
    _stub_steps(recipe, surgery, monkeypatch, failed_step="comparison")
    (tmp_path / "checkpoint").mkdir()

    with pytest.raises(AssertionError, match="the step failed"):
        recipe.convert(tmp_path / "checkpoint" / "pytorch_model.bin", tmp_path / "converted")

    # Neither the output directory nor the temporary directory beside it is left.
    assert [path.name for path in tmp_path.iterdir()] == ["checkpoint"]


def test_converted_files_are_the_graphs_and_files_the_package_ships(converted: Path, load_script):
    surgery = load_script("surgery")
    image_encoder_graph, *_ = conversion_outputs(MODEL_DIR)
    source = load_model(MODEL_DIR)["conversion"]["default"]["source"]
    pins = {item["path"]: item for item in source["files"]}

    assert converted.name == image_encoder_graph
    for component, filename in surgery.GRAPH_FILES.items():
        graph = onnx.load(converted.with_name(filename))
        onnx.checker.check_model(graph)
        require_onnx_opset_version(graph)
        interface = surgery.COMPONENT_GRAPHS[component]
        for values, expected in ((graph.graph.input, interface["inputs"]), (graph.graph.output, interface["outputs"])):
            shapes = {value.name: tuple(dim.dim_value for dim in value.type.tensor_type.shape.dim) for value in values}
            assert shapes == expected
            assert all(value.type.tensor_type.elem_type == onnx.TensorProto.FLOAT for value in values)
        assert not any(tensor.data_location == onnx.TensorProto.EXTERNAL for tensor in graph.graph.initializer)
    tokenizer = converted.with_name(surgery.TOKENIZER_FILE).read_bytes()
    assert (hashlib.sha256(tokenizer).hexdigest(), len(tokenizer)) == (
        pins[surgery.TOKENIZER_FILE]["sha256"],
        pins[surgery.TOKENIZER_FILE]["size_bytes"],
    )
    table = np.load(converted.with_name(surgery.TOKEN_EMBEDDINGS_FILE), mmap_mode="r", allow_pickle=False)
    assert table.shape == (49408, surgery.EMBED_DIM) and table.dtype == np.float32 and np.isfinite(table).all()
    with np.load(converted.with_name(surgery.PROMPTS_FILE)) as saved:
        prompts, ends = saved["prompts"], saved["ends"]
    assert prompts.shape == (surgery.FIDELITY_PROMPTS, surgery.TEXT_LENGTH, surgery.EMBED_DIM)
    assert prompts.dtype == np.float32 and ends.shape == (surgery.FIDELITY_PROMPTS,)
    # Each prompt starts with the start-of-text token's row, and each end lies inside the 77 tokens.
    np.testing.assert_array_equal(prompts[:, 0], np.broadcast_to(table[49406], prompts[:, 0].shape))
    assert ((ends > 0) & (ends < surgery.TEXT_LENGTH)).all()
