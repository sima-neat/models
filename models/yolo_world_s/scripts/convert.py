"""Export YOLO-World's text encoder and detector graphs from the original checkpoint with surgery.py, check them
against PyTorch, and publish them with the tokenizer and token embedding table the build reads.

surgery.py applies the fixed prompt mask, the inference adapters and the decoder cut in PyTorch, so it also exports the
graphs. The detector's precision marks depend on the build profile, so quantize.py adds them to a copy at compile
time.

From the repository root, scripts/run_model_conversion.sh builds the pinned conversion environment and runs this
script in it with --conversion default:

    scripts/run_model_conversion.sh models/yolo_world_s default build/yolo_world_s/onnx

It writes the five conversion outputs into build/yolo_world_s/onnx and prints the passed check with the path of
the first, build/yolo_world_s/onnx/text_encoder.onnx:

    Seeded-input PyTorch/ONNX Runtime check of the text encoder, detector and calibration graphs passed: <path>
"""

import shutil
import tempfile
from pathlib import Path

from model_registry.conversion import conversion_outputs
from model_utils.convert import fetch_source, parse_arguments
from surgery import TOKENIZER_FILE, example_inputs, graph_modules, load_checkpoint, prepare_model
from utils.convert_helpers import INTERFACES, compare_with_pytorch, validate_export

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = "yolo_world_v2_s_obj365v1_goldg_pretrain-55b943ea.pth"
# The pinned CLIP tokenizer, fetched beside the checkpoint.
TOKENIZER = "tokenizer/tokenizer.json"
# The random detector inputs, and how far each ONNX output may be from PyTorch on them. The raw box distribution
# logits span a wider range than the probabilities and unit vectors.
SEED = 20261110
RTOL, ATOL, BOX_ATOL = 1e-3, 2e-4, 1e-2


def convert(source, output_dir):
    import torch

    output_dir.mkdir(parents=True, exist_ok=False)
    output_files = [output_dir / name for name in conversion_outputs(MODEL_DIR)]
    torch.set_num_threads(4)

    with tempfile.TemporaryDirectory(prefix=f"{MODEL_DIR.name}-") as temporary:
        work = Path(temporary)
        # The text encoder, detector and text calibration graphs, and the token embedding table.
        converted = prepare_model(source, work, SEED)
        for name in INTERFACES:
            validate_export(converted[name])

        compare_outputs(source, converted)

        shutil.copyfile(source.parent / TOKENIZER, work / TOKENIZER_FILE)
        for output_file in output_files:
            shutil.move(work / output_file.name, output_file)

    print(
        f"Seeded-input PyTorch/ONNX Runtime check of the text encoder, detector and calibration graphs passed: "
        f"{output_files[0]}"
    )

    return output_files


def validate_source(source):
    files = {item["path"] for item in source.get("files", [])}
    if source.get("type") != "file_set" or source.get("entrypoint") != CHECKPOINT or TOKENIZER not in files:
        raise ValueError(f"the source must be the YOLO-World v2 S checkpoint {CHECKPOINT} with the CLIP {TOKENIZER}")


def compare_outputs(source, graphs):
    """Compare each exported graph with its PyTorch module, built again from the checkpoint, on the export's inputs.

    The modules are surgery.py's rewritten ones, so this checks the export and not the rewrites.
    """
    from clip import token_table

    state = load_checkpoint(source)
    modules = graph_modules(state)
    inputs_by_graph = example_inputs(token_table(state), SEED)
    compare_with_pytorch(modules, graphs, inputs_by_graph, rtol=RTOL, atol=ATOL, box_atol=BOX_ATOL)


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()
