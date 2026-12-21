"""Export Fluid Speech Pro in clean mode from the pinned NeMo checkpoint with surgery.py: its encoder for one audio
window, its predictor and its joiner, with the files the application reads beside them.

The NeMo checkpoint holds Parakeet TDT 0.6B v3, the frame cleaner block that upstream's fluid_speech.py runs
between the encoder's subsampling and its first Conformer block, and clean mode's low-rank adapter. Conversion:

1. Renames the Parakeet tensors as transformers' NeMo converter does into a directory ParakeetForTDT loads, with
   the frame cleaner's tensors and kernel size beside them, because transformers has no such block.
2. Folds clean mode into the weights as fluid_speech.py does when clean mode is on: scale * B @ A, with scale
   alpha / rank from the checkpoint's fluid_speech configuration, into each adapted weight of every Conformer block,
   weight_ih_l0 @ decoder_input into the predictor LSTM's first input bias, and joint_hidden into the bias of the
   projection after the predictor. The sums run in float64, where fluid_speech.py sums in float32, and are stored as
   float32: on the pinned checkpoint the folded weights differ from upstream's by at most 2.4e-7. Every other tensor
   value is unchanged.
3. surgery.py's prepare_model rewrites the model in PyTorch and exports the graphs, and compare_outputs checks
   them against the upstream model on seeded inputs.
4. Writes upstream's tokenizer and processor configuration unchanged, and the mel filters and analysis window the
   upstream feature extractor computes at load time, so the application needs no librosa. NeMo's own copies of the
   two arrays must equal them.
5. Moves the declared conversion outputs, with model.onnx.ext, which holds the encoder's weights, from a temporary
   directory into --output-dir only once every check passed.

From the repository root, scripts/run_model_conversion.sh builds the pinned conversion environment and runs this
script in it with --conversion default:

    scripts/run_model_conversion.sh models/fluid_speech_pro_clean default build/fluid_speech_pro_clean/onnx

It writes build/fluid_speech_pro_clean/onnx/model.onnx with the other declared outputs and prints

    Upstream log-mel check passed with seeds 440-442, and upstream PyTorch/ONNX check passed with largest encoder
    difference <difference>: .../build/fluid_speech_pro_clean/onnx/model.onnx
"""

import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
from model_registry.model import conversion_outputs
from model_utils.convert import fetch_source, parse_arguments
from surgery import (
    CHECKPOINT_FILE,
    FRAME_CLEANER_FILE,
    GRAPHS,
    PROCESSOR_FILE,
    WINDOW,
    load_checkpoint,
    prepare_model,
)
from utils.convert_helpers import (
    check_config,
    check_frame_cleaner,
    check_nemo_frontend,
    check_state_dict,
    compare_decoder,
    compare_encoder,
    fold_clean_mode,
    frontend_arrays,
    log_mel,
    publish_outputs,
    read_nemo,
    split_checkpoint,
    write_application_files,
)

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = "fluid-speech-pro.nemo"
# The processor and model files transformers reads beside the checkpoint, copied unchanged.
ASSETS = ("config.json", "generation_config.json", "processor_config.json", "tokenizer.json", "tokenizer_config.json")
# The largest difference check_nemo_frontend allows. The pinned checkpoint's filters equal frontend_arrays' exactly,
# and its window differs by at most 6e-8, a float32 rounding. A periodic window would differ by 6e-3.
NEMO_FRONTEND_ATOL = 1e-6
# Threads PyTorch and ONNX Runtime each use in compare_outputs.
CHECK_THREADS = 4
SEEDS = range(440, 443)
# The largest difference the encoder check allows. With ONNX Runtime on an arm64 macOS CPU, the exported encoder
# measured at most 6.3e-4 from upstream on the seeded windows in verbatim mode, and 2.5e-4 in clean mode.
ENCODER_ATOL, ENCODER_RTOL = 3e-3, 2e-4
# The largest difference the predictor and joiner check allows.
DECODER_ATOL, DECODER_RTOL = 1e-4, 1e-4
# Samples of each seeded check recording: 3 s at 16 kHz.
CHECK_SAMPLES = 48000
# The largest difference between the log-mel features of the frontend arrays and of the upstream feature extractor.
FRONTEND_ATOL, FRONTEND_RTOL = 1e-3, 1e-3


def convert(source, output_dir):
    from transformers import ParakeetFeatureExtractor

    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")

    # The fetched file set holds the NeMo checkpoint and the transformers files side by side.
    fetched_dir = source.parent
    extractor = ParakeetFeatureExtractor.from_pretrained(fetched_dir, local_files_only=True)
    frontend = frontend_arrays(extractor)
    compare_frontend(frontend, extractor)

    output_dir.parent.mkdir(parents=True, exist_ok=True)

    # On the output's filesystem, so moving the 2.4 GB of encoder weights into output_dir is a rename.
    with tempfile.TemporaryDirectory(prefix=f"{output_dir.name}-", dir=output_dir.parent) as temporary:
        checkpoint_dir, converted_dir = Path(temporary) / "checkpoint", Path(temporary) / "converted"
        write_checkpoint(source, frontend, checkpoint_dir)
        graphs = prepare_model(checkpoint_dir, converted_dir)
        encoder_difference = compare_outputs(checkpoint_dir, graphs)

        write_application_files(fetched_dir, frontend, converted_dir)
        publish_outputs(converted_dir, output_dir, conversion_outputs(MODEL_DIR))

    encoder_graph = output_dir / GRAPHS["model"]
    print(
        f"Upstream log-mel check passed with seeds {SEEDS.start}-{SEEDS.stop - 1}, and upstream PyTorch/ONNX check "
        f"passed with largest encoder difference {encoder_difference:.2e}: {encoder_graph}"
    )


def validate_source(source):
    declared = (source.get("entrypoint"), sorted(item["path"] for item in source.get("files", [])))
    expected = (CHECKPOINT, sorted((CHECKPOINT, *ASSETS)))
    if declared != expected:
        raise ValueError(f"Expected the checkpoint and files {expected}, model.yaml declares {declared}")


def compare_frontend(frontend, extractor):
    """Check that the frontend arrays reproduce the upstream feature extractor on seeded recordings."""
    for seed in SEEDS:
        audio = np.random.default_rng(seed).uniform(-0.5, 0.5, CHECK_SAMPLES).astype(np.float32)
        expected = extractor(audio, sampling_rate=extractor.sampling_rate, return_tensors="np")["input_features"][0]
        actual = log_mel(audio, frontend, extractor)
        # The extractor returns one more frame, which its attention mask marks as padding.
        np.testing.assert_allclose(actual, expected[: len(actual)], rtol=FRONTEND_RTOL, atol=FRONTEND_ATOL)


def write_checkpoint(source, frontend, checkpoint_dir):
    """Write the NeMo checkpoint as the directory transformers loads, with clean mode folded into the weights and
    the frame cleaner beside them, after checking it against the pinned configuration and the frontend arrays."""
    import torch
    from safetensors.torch import save_file
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(source.parent, local_files_only=True)
    extractor = json.loads((source.parent / PROCESSOR_FILE).read_text(encoding="utf-8"))["feature_extractor"]

    checkpoint_dir.mkdir()
    with tempfile.TemporaryDirectory(dir=checkpoint_dir.parent, prefix="nemo-") as directory:
        nemo_config, tensors = read_nemo(source, Path(directory))
        check_config(nemo_config, config, extractor)

        spec = nemo_config["fluid_speech"]
        state_dict, frame_cleaner, adapter = split_checkpoint(tensors)
        check_nemo_frontend(tensors, frontend, NEMO_FRONTEND_ATOL)
        check_state_dict(state_dict, config)
        state_dict = fold_clean_mode(state_dict, adapter, spec["clean_mode"], config.encoder_config.num_hidden_layers)
        check_frame_cleaner(frame_cleaner, spec, config.encoder_config.hidden_size)

        save_file(state_dict, checkpoint_dir / CHECKPOINT_FILE, metadata={"format": "pt"})
        cleaner = {"state_dict": frame_cleaner, "kernel_size": spec["insert_kernel"]}
        torch.save(cleaner, checkpoint_dir / FRAME_CLEANER_FILE)

    for name in ASSETS:
        shutil.copyfile(source.parent / name, checkpoint_dir / name)


def compare_outputs(checkpoint_dir, graphs):
    """Compare the exported graphs with the upstream model of checkpoint_dir on the same seeded inputs.

    Raises when they differ by more than the tolerances, and returns the encoder's largest difference.
    """
    import torch

    torch.set_num_threads(CHECK_THREADS)
    model, cleaner = load_checkpoint(checkpoint_dir)

    encoder_difference = compare_encoder(
        graphs["model"], model, cleaner, WINDOW, SEEDS, atol=ENCODER_ATOL, rtol=ENCODER_RTOL, threads=CHECK_THREADS
    )
    compare_decoder(graphs, model, SEEDS.start, atol=DECODER_ATOL, rtol=DECODER_RTOL, threads=CHECK_THREADS)

    return encoder_difference


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()
