"""Benchmark one compiled MNIST CNN MPK on an MNIST test digit and save its report.

See docs/getting-started.md for DevKit setup and commands.

The input is the digit itself: an application crops one digit from its image and sends the crop. A whole 720p frame
shrunk to 28x28 would show no digit.
"""

from __future__ import annotations

import random

import model_report
import pyneat
from calibration import SPLITS, read_split
from inference import MnistCnn
from model_inputs.package import model_package
from model_report.performance import parse_performance_args

SPLIT = "test"


def benchmark(model: pyneat.Model, inputs: list[pyneat.Tensor], digit_name: str) -> model_report.Report:
    options = pyneat.BenchmarkOptions()
    options.num_samples = 1_000
    options.min_duration_ms = 60_000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    options.inputs = inputs

    return model_report.from_performance(
        model.benchmark(options),
        {"model": model},
        workload=(
            f"{digit_name}, a {MnistCnn.IMAGE_SIZE}x{MnistCnn.IMAGE_SIZE} grayscale crop of one digit, scaled to 0-1 "
            f"in Neat, {MnistCnn.NUM_CLASSES} logits. Not timed: reading the image, cropping the digit, converting it "
            "to grayscale, white on black, at 28x28 on the CPU, copying the logits to NumPy, validating them and "
            "softmax."
        ),
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_performance_args(__doc__, argv)
    digits, _ = read_split(args.dataset_dir, SPLIT)
    index = random.Random(0).randrange(len(digits))
    digit = digits[index]

    with model_package("mnist_cnn", {"model": args.mpk}) as model_package_dir:
        with MnistCnn(model_package_dir) as classifier:
            classifier.infer(digit)

        # The runner is closed. Core can benchmark the model while its package stays in place.
        digit_name = f"{args.dataset_id} {SPLITS[SPLIT][0]} digit {index}"
        report = benchmark(classifier.model, classifier.image_inputs(digit), digit_name)

    report.save(args.output)


if __name__ == "__main__":
    main()
