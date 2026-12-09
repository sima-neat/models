"""Score a deployed LLM or VLM on its accuracy dataset with MoLE on a Modalix DevKit.

A language model answers GSM8K word problems zero-shot in its own chat template, reasoning step by step, and
lm-eval scores the last number of each answer. A vision-language model answers RealWorldQA questions, and lmms-eval's
realworldqa task scores them. With --limit, every model scores the same seeded random subset of the dataset.

Runs in MoLE's Python on the DevKit, from a model's accuracy.py:
``PYTHONPATH=tools <mole-venv>/bin/python models/<model>/scripts/accuracy.py --deployment <dir>
--dataset gsm8k-val=<dir> --limit 80 --output out``.
"""

from __future__ import annotations

import argparse
import json
import random
import signal
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from typing import Any

from . import from_accuracy, log

# --limit scores random.Random(SAMPLE_SEED).sample(rows, limit), as every model's accuracy.py does, so models that
# declare the same accuracy.samples score the same questions.
SAMPLE_SEED = 0
# Exact match on the last number of the answer, as the flexible-extract filter of lm-eval's GSM8K tasks scores it.
GSM8K_FILTER = "flexible-extract"
# Zero-shot GSM8K in the model's chat template, with the step-by-step prompt Qwen and DeepSeek publish math scores
# with, scored as lm-eval's GSM8K tasks score it.
GSM8K_TASK = {
    "task": "gsm8k_zeroshot_chat",
    "output_type": "generate_until",
    "test_split": "test",
    "doc_to_text": "{{question}}\nPlease reason step by step, and put your final answer within \\boxed{}.",
    "doc_to_target": "{{answer.split('####')[-1].strip()}}",
    "num_fewshot": 0,
    # MoLE stops at any token of a stop string, so only the model's end of turn ends an answer. Step-by-step
    # answers run past lm-eval's default budget of 256 tokens.
    "generation_kwargs": {"until": [], "do_sample": False, "max_gen_toks": 512},
    "filter_list": [{"name": GSM8K_FILTER, "filter": [
        # lm-eval's pattern also matches "$$", which closes the LaTeX block around a boxed answer, so this one
        # requires a digit.
        {"function": "regex", "group_select": -1, "regex_pattern": "(-?[$0-9.,]*[0-9][0-9.,]*)"},
        {"function": "take_first"},
    ]}],
    "metric_list": [{"metric": "exact_match", "aggregation": "mean", "higher_is_better": True, "ignore_case": True,
                     "ignore_punctuation": False, "regexes_to_ignore": [",", "\\$", "(?s).*#### ", "\\.$"]}],
}
REALWORLDQA_TASK = "realworldqa"


def _sample(available: int, limit: int | None) -> list[int]:
    """Every row in its upstream order, or the same seeded random rows for every model."""
    if limit is None or limit >= available:
        return list(range(available))
    return random.Random(SAMPLE_SEED).sample(range(available), limit)


def _context(deployment: Path) -> int:
    """The context the deployment was compiled for, which bounds each prompt and its answer."""
    config = json.loads((deployment / "devkit" / "vlm_config.json").read_text())
    return int(config["pipeline_cfg"]["max_num_tokens"])


@contextmanager
def _server(deployment: Path, output: Path):
    from sima_lmm.mole.modalixboard import ModalixBoard

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    board = ModalixBoard(address=None, port=port, model=str(deployment))
    try:
        board.start_server(output / "mole-server.log")
        yield board
    finally:
        board.stop_server()


def _gsm8k_task(questions: Path):
    """The GSM8K task, reading the selected questions from a local Parquet file."""
    from lm_eval.api.task import ConfigurableTask

    return ConfigurableTask(config={
        **GSM8K_TASK, "dataset_path": "parquet", "dataset_kwargs": {"data_files": {"test": str(questions)}}})


def _score_gsm8k(deployment: Path, dataset: Path, limit: int | None, output: Path, work: Path) -> dict[str, Any]:
    import lm_eval.evaluator
    import pyarrow.parquet as parquet
    from sima_lmm.mole.modalixlm import ModalixLM

    source = json.loads((dataset / "source.json").read_text())
    questions = parquet.read_table(dataset / source["files"][0]["file"])
    chosen = _sample(questions.num_rows, limit)
    subset = work / "gsm8k-test.parquet"
    parquet.write_table(questions.take(chosen), subset)
    task = _gsm8k_task(subset)
    started = time.monotonic()
    with _server(deployment, output) as board:
        lm = ModalixLM(board=board, pretrained=str(deployment / "devkit"), device="cpu",
                       max_length=_context(deployment), enable_thinking=False)
        try:
            results = lm_eval.evaluator.simple_evaluate(
                model=lm, tasks=[task], apply_chat_template=True, batch_size=1, log_samples=True,
                random_seed=SAMPLE_SEED, numpy_random_seed=SAMPLE_SEED, torch_random_seed=SAMPLE_SEED,
                fewshot_random_seed=SAMPLE_SEED,
            )
        finally:
            lm.zmq_socket.close(linger=0)
            lm.zmq_context.term()
    seconds = time.monotonic() - started
    name = task.config.task
    # lm-eval logs each question once per filter.
    samples = [sample for sample in results["samples"][name] if sample["filter"] == GSM8K_FILTER]
    if len(samples) != len(chosen):
        raise RuntimeError(f"lm-eval scored {len(samples)} of the {len(chosen)} selected GSM8K questions")
    with (output / "gsm8k-answers.jsonl").open("w") as answers:
        for sample in samples:
            answers.write(json.dumps({"doc_id": sample["doc_id"], "prompt": sample["arguments"][0][0],
                                      "target": sample["target"], "response": sample["resps"][0][0],
                                      "filtered": sample["filtered_resps"]}, default=str) + "\n")
    scores = results["results"][name]
    return {
        "metrics": {"gsm8k_exact_match": scores[f"exact_match,{GSM8K_FILTER}"]},
        "split": "test",
        "evaluated_samples": len(chosen),
        "available_samples": questions.num_rows,
        "details": {
            "inference_seconds": seconds, "seed": SAMPLE_SEED, "task": name, "filter": GSM8K_FILTER,
            "num_fewshot": 0, "chat_template": True, "enable_thinking": False,
            "max_gen_toks": GSM8K_TASK["generation_kwargs"]["max_gen_toks"], "lm_eval": version("lm-eval"),
            "revision": source["revision"],
        },
    }


def _score_realworldqa(deployment: Path, dataset: Path, limit: int | None, output: Path,
                       work: Path) -> dict[str, Any]:
    from sima_lmm.mole.mole import prepare_mole
    from sima_lmm.mole.vlm_accuracy import AccuracyOptions, run_vlm_accuracy

    from datasets import DatasetDict, load_from_disk

    source = json.loads((dataset / "source.json").read_text())
    split = source["split"]
    questions = load_from_disk(str(dataset / source["prepared"]))[split]
    chosen = _sample(len(questions), limit)
    prepared = work / "realworldqa"
    DatasetDict({split: questions.select(chosen)}).save_to_disk(str(prepared))
    manifest = work / "realworldqa.json"
    manifest.write_text(json.dumps({"schema_version": 1, "tasks": {
        REALWORLDQA_TASK: {"revision": source["revision"], "local_path": str(prepared)}}}))
    started = time.monotonic()
    with _server(deployment, output) as board:
        config = prepare_mole(deployment.name, "modalix", tasks=[REALWORLDQA_TASK], output_path=output, board=board,
                              max_num_tokens=_context(deployment), accuracy=AccuracyOptions(manifest=manifest))
        if config is None:
            raise RuntimeError("MoLE rejected the RealWorldQA accuracy settings; see the log above")
        report = run_vlm_accuracy(config)
    seconds = time.monotonic() - started
    counts = report["counts"][REALWORLDQA_TASK]
    if counts["scored"] != len(chosen):
        raise RuntimeError(f"lmms-eval scored {counts['scored']} of the {len(chosen)} selected RealWorldQA questions")
    scores = report["results"]["results"][REALWORLDQA_TASK]
    return {
        "metrics": {"realworldqa_accuracy": scores["exact_match,none"]},
        "split": split,
        "evaluated_samples": len(chosen),
        "available_samples": len(questions),
        "details": {
            "inference_seconds": seconds, "seed": SAMPLE_SEED, "task": REALWORLDQA_TASK, "counts": counts,
            "lmms_eval": version("lmms-eval"), "revision": source["revision"],
        },
    }


SCORERS = {"gsm8k-val": _score_gsm8k, "realworldqa-val": _score_realworldqa}


def main() -> None:
    """Score the model whose accuracy.py calls this on each --dataset, and write its accuracy report."""
    parser = argparse.ArgumentParser(description="Score a compiled LLM/VLM on its accuracy dataset with MoLE.")
    parser.add_argument("--deployment", required=True, type=Path)
    parser.add_argument("--dataset", required=True, action="append", metavar="NAME=DIR")
    parser.add_argument("--limit", type=int, help="score this many seeded random questions of each dataset")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    datasets = dict(item.split("=", 1) for item in args.dataset)
    unknown = sorted(set(datasets) - set(SCORERS))
    if unknown:
        parser.error(f"no GenAI accuracy scorer for {', '.join(unknown)}; expected one of {', '.join(SCORERS)}")
    # A cancelled job terminates the run. Exit through the finally blocks, which stop the MoLE server.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(128 + signal.SIGTERM))
    args.output.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, directory in datasets.items():
        log(f"Scoring {name}")
        with tempfile.TemporaryDirectory(prefix="genai-accuracy-") as work:
            results[name] = SCORERS[name](args.deployment, Path(directory), args.limit, args.output, Path(work))
    installed = subprocess.check_output(["dpkg-query", "-W", "-f=${Version}", "sima-lmm-core"], text=True).strip()
    from_accuracy(results, runtime={"llima": installed, "mole": version("sima-lmm"), "build": {}}).save(args.output)
    print(json.dumps({name: result["metrics"] for name, result in results.items()}))
