"""Export OpenFlyV2 from its pinned checkpoint and compare the graphs with the original policy code.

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
# The seed, events and instruction tokens of each request: a flight's first request, a full prefix, and one between.
REQUESTS = ((440, 0, 40), (441, 12, 356), (442, 5, 60))
# Largest difference from the original code, relative to the largest value of each output. Float32 rounding separates
# them.
RELATIVE_TOLERANCE = 1e-3


def convert(checkpoint, output_dir):
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    names = conversion_outputs(MODEL_DIR)
    with tempfile.TemporaryDirectory(prefix=f"{output_dir.name}-", dir=output_dir.parent) as temporary:
        directory = Path(temporary)
        prepare_model(checkpoint, directory)
        write_policy_files(checkpoint, checkpoint.parent / TOKENIZER, directory)
        difference = compare_outputs(checkpoint, directory)

        output_dir.mkdir()
        for name in names:
            (directory / name).rename(output_dir / name)
    print(
        f"Check against the original code passed on {len(REQUESTS)} requests, largest relative difference "
        f"{difference:.1e}: {output_dir / names[0]}"
    )


def validate_source(source):
    paths = {item["path"] for item in source.get("files", [])}
    expected = {CHECKPOINT, "config.json", TOKENIZER, "inference/preprocessing.py", "model/aerobrain.py"}
    if source.get("entrypoint") != CHECKPOINT or not expected <= paths:
        raise ValueError(f"Expected {CHECKPOINT} with {sorted(expected)}, model.yaml declares {sorted(paths)}")


def compare_outputs(checkpoint, directory):
    """Compare every tensor that passes between the components."""
    requests = [synthetic_request(*request) for request in REQUESTS]
    # The original policy is gone before the graphs load.
    references = run_policy(checkpoint, requests)
    largest = 0.0
    for request, reference in zip(requests, references, strict=True):
        outputs = run_graphs(directory, request, reference["noisy_actions"])
        for name, result in outputs.items():
            expected = reference[name]
            difference = float(np.abs(result - expected).max() / np.abs(expected).max())
            if not difference <= RELATIVE_TOLERANCE:
                raise ValueError(f"{name} differs from the original code by {difference:.1e} of its largest value")
            largest = max(largest, difference)
    return largest


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()
