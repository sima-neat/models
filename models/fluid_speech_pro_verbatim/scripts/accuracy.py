r"""Score the Fluid Speech Pro Verbatim package's transcripts of FLEURS English test and LibriSpeech test-other.

Run from /media/nvme/neat-tests/fluid_speech_pro_verbatim on a DevKit set up as in step 8 of docs/getting-started.md.

    ~/pyneat/bin/python models/fluid_speech_pro_verbatim/scripts/accuracy.py \
        --mpk model=build/fluid_speech_pro_verbatim/w8a16/model/fluid_speech_pro_verbatim_w8a16_mpk.tar.gz \
        --dataset fleurs-en-us-test=/media/nvme/datasets/fleurs-en-us-test \
        --dataset librispeech-val=/media/nvme/datasets/librispeech-val \
        --limit 2000 \
        --output results/accuracy

It writes results/accuracy/model-report.json. --limit 2000 is LibriSpeech's samples in model.yaml, which CI passes.

Each recording of a split is transcribed on its own, in filename order, and scored against the dataset's own
transcriptions with model_report.speech_error_rates: word and character error rates after the shared English
normalization, and the word error rate as written. --limit caps each dataset at a seeded sample, and a dataset with
fewer recordings is scored whole.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import model_report
from inference import FluidSpeechProVerbatim
from model_inputs import fleurs, librispeech, subset
from model_inputs.package import model_package, runtime_directory
from model_report import speech_accuracy, speech_error_rates, speech_timing

# The reader of each dataset model.yaml declares, by the dataset's name.
DATASETS: dict[str, ModuleType] = {"fleurs-en-us-test": fleurs, "librispeech-val": librispeech}
# The language of the references, which the shared normalization needs. The model itself takes none.
TRANSCRIPT_LANGUAGE = "en"

# A recording of either dataset. Both readers give its filename, reference transcription and sample count.
Recording = fleurs.Recording | librispeech.Recording


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="model=<path>")
    parser.add_argument("--resources", type=Path, help="the build's output folder; defaults to the MPK's folder")
    parser.add_argument(
        "--dataset",
        action="append",
        required=True,
        metavar="NAME=DIRECTORY",
        help=f"one per dataset to score, among {', '.join(DATASETS)}",
    )
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many recordings of each dataset")
    args = parser.parse_args(argv)

    args.datasets = parse_datasets(args.dataset, parser)
    if args.limit is not None and args.limit < 1:
        parser.error(f"--limit must be at least 1, not {args.limit}")

    return args


def parse_datasets(values: list[str], parser: argparse.ArgumentParser) -> dict[str, Path]:
    """Each --dataset as <name>=<directory>, for the names model.yaml declares, each at most once."""
    datasets: dict[str, Path] = {}
    for value in values:
        name, separator, directory = value.partition("=")
        if name not in DATASETS or not separator:
            parser.error(f"--dataset must be <name>=<directory> with a name among {', '.join(DATASETS)}, not {value!r}")
        if name in datasets:
            parser.error(f"--dataset names {name} twice")
        datasets[name] = Path(directory)

    return datasets


def parse_mpks(values: list[str]) -> Path:
    if len(values) != 1 or not values[0].startswith("model=") or values[0] == "model=":
        raise SystemExit("--mpk must name exactly model=<path>")

    return Path(values[0].removeprefix("model="))


def load_dataset(name: str, dataset_dir: Path, limit: int | None) -> tuple[list[Recording], int]:
    """The seeded sample of the dataset's recordings to score, and how many its split holds."""
    available = DATASETS[name].recordings(dataset_dir)
    # --limit caps each dataset, and one with fewer recordings is scored whole, so FLEURS stays whole beside a
    # capped LibriSpeech.
    recordings = subset.sample(available, None if limit is None else min(limit, len(available)))

    return recordings, len(available)


def predict(
    transcriber: FluidSpeechProVerbatim, name: str, dataset_dir: Path, recordings: list[Recording]
) -> tuple[list[str], float]:
    """Transcribe the recordings one at a time, in order, each with a fresh decoder."""
    audio = (DATASETS[name].read_audio(dataset_dir, recording) for recording in recordings)

    return speech_accuracy.transcribe_recordings(
        speech_timing.timed_transcribe(transcriber.transcribe), audio, total=len(recordings)
    )


def evaluate(
    name: str, recordings: list[Recording], available: int, transcripts: list[str], inference_seconds: float
) -> dict[str, Any]:
    """The dataset's report entry: word and character error rates against its own transcriptions, with the shared
    English normalization, and the counts and time behind them."""
    references = [recording.transcription for recording in recordings]

    return {
        "metrics": speech_error_rates.error_rates(references, transcripts, TRANSCRIPT_LANGUAGE),
        "split": DATASETS[name].SPLIT,
        "evaluated_samples": len(recordings),
        "available_samples": available,
        "details": {"inference_seconds": round(inference_seconds, 1)},
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    mpk = parse_mpks(args.mpk).resolve(strict=True)
    runtime_dir = runtime_directory(
        mpk, args.resources, component="model", folder="model", marker="runtime_config.json"
    )

    samples = {name: load_dataset(name, dataset_dir, args.limit) for name, dataset_dir in args.datasets.items()}

    results = {}
    with (
        model_package("fluid_speech_pro_verbatim", {"model": mpk}, {"model": runtime_dir}) as model_package_dir,
        FluidSpeechProVerbatim(model_package_dir) as transcriber,
    ):
        for name, (recordings, available) in samples.items():
            transcripts, inference_seconds = predict(transcriber, name, args.datasets[name], recordings)
            results[name] = evaluate(name, recordings, available, transcripts, inference_seconds)

    report = model_report.from_accuracy(results)
    report.save(args.output)

    measured = {
        name: {metric: round(value, 4) for metric, value in result["metrics"].items()}
        for name, result in report.document["datasets"].items()
    }
    print(json.dumps(measured))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
