"""Export π0.5 LIBERO from its pinned LeRobot checkpoint and compare the graphs with LeRobot's own policy.

See docs/getting-started.md for setup and commands.
"""

import tempfile
from pathlib import Path

import numpy as np
from model_registry.model import conversion_outputs
from model_utils.convert import fetch_source, parse_arguments
from surgery import prepare_model
from utils.convert_helpers import TOKENIZER, run_graphs, run_policy, synthetic_request, write_policy_files

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = "model.safetensors"
NORMALIZER = "policy_preprocessor_step_2_normalizer_processor.safetensors"
SEEDS = range(440, 442)
# Largest difference from LeRobot, relative to the largest value of each output. Float32 rounding separates them.
RELATIVE_TOLERANCE = 1e-3


def convert(checkpoint, output_dir):
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    names = conversion_outputs(MODEL_DIR)
    with tempfile.TemporaryDirectory(prefix=f"{output_dir.name}-", dir=output_dir.parent) as temporary:
        directory = Path(temporary)
        prepare_model(checkpoint, directory)
        write_policy_files(checkpoint, checkpoint.parent / NORMALIZER, checkpoint.parent / TOKENIZER, directory)
        difference = compare_outputs(checkpoint, directory)

        output_dir.mkdir()
        for name in names:
            (directory / name).rename(output_dir / name)
    print(
        f"LeRobot check passed with seeds {SEEDS.start}-{SEEDS.stop - 1}, largest relative difference "
        f"{difference:.1e}: {output_dir / names[0]}"
    )


def validate_source(source):
    declared = (source.get("entrypoint"), {item["path"] for item in source.get("files", [])})
    expected = (CHECKPOINT, {CHECKPOINT, "config.json", NORMALIZER, TOKENIZER})
    if declared != expected:
        raise ValueError(f"Expected the checkpoint and files {expected}, model.yaml declares {declared}")


def compare_outputs(checkpoint, directory):
    """Compare every tensor that passes between the components, on requests with a short and a long prompt."""
    requests = [synthetic_request(seed) for seed in SEEDS]
    # LeRobot's 14 GB policy is gone before the graphs load.
    references = run_policy(checkpoint, requests)
    largest = 0.0
    for request, reference in zip(requests, references, strict=True):
        outputs = run_graphs(directory, request)
        for name, expected in reference.items():
            difference = float(np.abs(outputs[name] - expected).max() / np.abs(expected).max())
            if not difference <= RELATIVE_TOLERANCE:
                raise ValueError(f"{name} differs from LeRobot by {difference:.1e} of its largest value")
            largest = max(largest, difference)
    return largest


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()
