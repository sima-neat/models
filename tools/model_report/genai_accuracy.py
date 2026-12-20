"""Accuracy of a deployed LLM or VLM, scored with MoLE on a Modalix DevKit.

Every LLM's and VLM's accuracy.py calls evaluate with the datasets model.yaml declares, and SCORERS names the
datasets it scores. Text datasets run through lm-eval in the model's chat template with thinking off: on GSM8K the
model reasons step by step and lm-eval scores the last number of each answer, and on IFEval lm-eval checks each
instruction of a prompt. Image datasets run lmms-eval's task of the same name through MoLE's image accuracy. With a
limit, a model scores a seeded random subset of a dataset, the same for every model with that limit.

Runs in MoLE's Python on the DevKit.
"""

from __future__ import annotations

import argparse
import json
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from functools import partial
from importlib.metadata import version
from pathlib import Path
from typing import Any

from model_inputs import subset

from . import Report, from_accuracy, log

# A limit scores the rows subset.sample draws, so models that declare the same samples for a dataset score the same
# questions, and tests/test_genai_accuracy.py checks that a smaller limit's questions fall inside a larger one's.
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
    # MoLE stops at any token of a stop string, so use only the tokenizer and model end tokens. Step-by-step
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
# lm-eval's IFEval task: the model answers each prompt in its chat template, and the task checks every instruction.
IFEVAL_TASK = "ifeval"
OCRBENCH_TASK = "ocrbench"
OCRBENCH_QUESTIONS = 1000
MMSTAR_TASK = "mmstar"
# MMStar keeps the <image N> tags of the MMMU questions it took, though it joins their images into one. MoLE reads each
# tag as a slot for a separate image and stops the whole run on a question with several tags (sima-neat/llima#422).
IMAGE_TAG = re.compile(r"<image(?:\s+\d+)?>")


def sample(available: int, limit: int | None) -> list[int]:
    """Every row, or the seeded draw of rows every model shares, in upstream order."""
    return subset.sample(range(available), limit)


def image_tags_as_text(row: dict[str, Any]) -> dict[str, str]:
    """The question with its <image N> tags written as plain text when it names several images, so MoLE puts the one
    image first, as lmms-eval's other backends do."""
    question = row["question"]
    if len(IMAGE_TAG.findall(question)) > 1:
        question = IMAGE_TAG.sub(lambda tag: tag.group()[1:-1], question)
    return {"question": question}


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
    # A cancelled job terminates the run. Exit through the finally block, which stops the server.
    terminate = signal.signal(signal.SIGTERM, lambda *_: sys.exit(128 + signal.SIGTERM))
    try:
        board.start_server(output / "mole-server.log")
        yield board
    finally:
        board.stop_server()
        signal.signal(signal.SIGTERM, terminate)


def _gsm8k_task(questions: Path):
    """The GSM8K task, reading the selected questions from a local Parquet file."""
    from lm_eval.api.task import ConfigurableTask

    return ConfigurableTask(config={
        **GSM8K_TASK, "dataset_path": "parquet", "dataset_kwargs": {"data_files": {"test": str(questions)}}})


def evaluate(deployment: Path, datasets: dict[str, Path], limits: dict[str, int], output: Path) -> Report:
    """Score the deployment on each dataset, all of its questions or the seeded number ``limits`` gives, and save
    the report to ``output``.

    ``datasets`` maps each dataset name model.yaml declares, such as gsm8k-val, to its extracted directory. Each
    dataset's answers and MoLE's server log go to ``output``/<name>.
    """
    unknown = sorted(set(datasets) - set(SCORERS))
    if unknown:
        raise ValueError(f"no scorer for {', '.join(unknown)}; genai_accuracy scores {', '.join(SCORERS)}")
    missing = sorted(limits.keys() - datasets.keys())
    if missing:
        raise ValueError(f"No dataset for limits {missing}")
    for name, count in limits.items():
        if type(count) is not int or count < 1:
            raise ValueError(f"the samples of {name} must be a positive whole number, not {count!r}")
    results = {}
    for name, directory in datasets.items():
        log(f"Scoring {name}")
        scored = output / name
        scored.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="genai-accuracy-") as work:
            results[name] = SCORERS[name](deployment, directory, limits.get(name), scored, Path(work))
        log(f"{name}: {json.dumps(results[name]['metrics'])}")
    report = from_accuracy(results, runtime=_runtime())
    report.save(output)
    return report


def dataset_path(argument: str) -> tuple[str, Path]:
    """An accuracy.py --dataset argument, <dataset name>=<extracted directory>, as argparse's type."""
    name, directory = _named(argument)
    return name, Path(directory)


def dataset_limit(argument: str) -> tuple[str, int]:
    """An accuracy.py --limit argument, <dataset name>=<seeded samples to score>, as argparse's type."""
    name, count = _named(argument)
    if not count.isdigit() or int(count) < 1:
        raise argparse.ArgumentTypeError(f"the samples of {name} must be a positive whole number, not {count!r}")
    return name, int(count)


def _named(argument: str) -> tuple[str, str]:
    name, separator, value = argument.partition("=")
    if not separator or not name or not value:
        raise argparse.ArgumentTypeError(f"expected <dataset name>=<value>, not {argument!r}")
    return name, value


def _runtime() -> dict[str, Any]:
    """The LLiMa and MoLE versions on the DevKit, which the report names in place of PyNeat's."""
    llima = subprocess.check_output(["dpkg-query", "-W", "-f=${Version}", "sima-lmm-core"], text=True).strip()
    return {"llima": llima, "mole": version("sima-lmm"), "build": {}}


@contextmanager
def _native_stops(lm, deployment: Path):
    # MoLE 0.6.2 replaces the model's end tokens with the task's stops. Remove this workaround in #1682.
    config = json.loads((deployment / "devkit" / "generation_config.json").read_text())
    eos = config["eos_token_id"]
    native = {eos} if isinstance(eos, int) else set(eos)
    infer = lm._zmq_infer

    def infer_with_stops(tensor, request_type, **kwargs):
        if request_type == "generate":
            kwargs["stop_token_ids"] = sorted(native.union(kwargs["stop_token_ids"]))
        return infer(tensor, request_type, **kwargs)

    lm._zmq_infer = infer_with_stops
    try:
        yield
    finally:
        lm._zmq_infer = infer


def _lm_eval(deployment: Path, task, output: Path) -> tuple[dict[str, Any], float]:
    """Run one lm-eval task on the deployment, in its chat template with thinking off. Returns lm-eval's results,
    with every logged question, and the seconds it took."""
    import lm_eval.evaluator
    from sima_lmm.mole.modalixlm import ModalixLM

    started = time.monotonic()
    with _server(deployment, output) as board:
        lm = ModalixLM(board=board, pretrained=str(deployment / "devkit"), device="cpu",
                       max_length=_context(deployment), enable_thinking=False)
        try:
            with _native_stops(lm, deployment):
                results = lm_eval.evaluator.simple_evaluate(
                    model=lm, tasks=[task], apply_chat_template=True, batch_size=1, log_samples=True,
                    random_seed=SAMPLE_SEED, numpy_random_seed=SAMPLE_SEED, torch_random_seed=SAMPLE_SEED,
                    fewshot_random_seed=SAMPLE_SEED,
                )
        finally:
            lm.zmq_socket.close(linger=0)
            lm.zmq_context.term()
    return results, time.monotonic() - started


def _save_answers(path: Path, logged: list[dict]) -> None:
    """Each question's prompt, target, answer and what the filters kept of it, as lm-eval logged them."""
    with path.open("w") as answers:
        for entry in logged:
            answers.write(json.dumps({"doc_id": entry["doc_id"], "prompt": entry["arguments"][0][0],
                                      "target": entry["target"], "response": entry["resps"][0][0],
                                      "filtered": entry["filtered_resps"]}, default=str) + "\n")


def _score_gsm8k(deployment: Path, dataset: Path, limit: int | None, output: Path, work: Path) -> dict[str, Any]:
    import pyarrow.parquet as parquet

    source = json.loads((dataset / "source.json").read_text())
    questions = parquet.read_table(dataset / source["files"][0]["file"])
    chosen = sample(questions.num_rows, limit)
    subset = work / "gsm8k-test.parquet"
    parquet.write_table(questions.take(chosen), subset)
    task = _gsm8k_task(subset)
    results, seconds = _lm_eval(deployment, task, output)
    name = task.config.task
    # lm-eval logs each question once per filter.
    logged = [entry for entry in results["samples"][name] if entry["filter"] == GSM8K_FILTER]
    if len(logged) != len(chosen):
        raise RuntimeError(f"lm-eval scored {len(logged)} of the {len(chosen)} selected GSM8K questions")
    _save_answers(output / "gsm8k-answers.jsonl", logged)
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


def _score_ifeval(deployment: Path, dataset: Path, limit: int | None, output: Path, work: Path) -> dict[str, Any]:
    import lm_eval.tasks
    from lm_eval.tasks import TaskManager
    from lm_eval.tasks._yaml_loader import load_yaml

    source = json.loads((dataset / "source.json").read_text())
    prompts = (dataset / source["files"][0]["file"]).read_text().splitlines()
    prompts = [line for line in prompts if line.strip()]
    chosen = sample(len(prompts), limit)
    subset = work / "ifeval.jsonl"
    subset.write_text("".join(prompts[index] + "\n" for index in chosen))
    # lm-eval's own IFEval task and checks, reading the selected prompts from the archive. A task name with
    # overrides would replace the task's config, so its YAML is read and changed here.
    config = load_yaml(Path(lm_eval.tasks.__file__).parent / IFEVAL_TASK / f"{IFEVAL_TASK}.yaml")
    config.update(dataset_path="json", dataset_name=None, dataset_kwargs={"data_files": {source["split"]: str(subset)}})
    task = TaskManager().load(config)["tasks"][IFEVAL_TASK]
    results, seconds = _lm_eval(deployment, task, output)
    logged = results["samples"][IFEVAL_TASK]
    if len(logged) != len(chosen):
        raise RuntimeError(f"lm-eval scored {len(logged)} of the {len(chosen)} selected IFEval prompts")
    _save_answers(output / "ifeval-answers.jsonl", logged)
    scores = results["results"][IFEVAL_TASK]
    return {
        "metrics": {"ifeval_prompt_strict_accuracy": scores["prompt_level_strict_acc,none"]},
        "split": source["split"],
        "evaluated_samples": len(chosen),
        "available_samples": len(prompts),
        "details": {
            "inference_seconds": seconds, "seed": SAMPLE_SEED, "task": IFEVAL_TASK, "chat_template": True,
            "enable_thinking": False, "max_gen_toks": config["generation_kwargs"]["max_gen_toks"],
            "instruction_strict_accuracy": scores["inst_level_strict_acc,none"],
            "lm_eval": version("lm-eval"), "revision": source["revision"],
        },
    }


def _score_image_task(task: str, metric: str, score: str, deployment: Path, dataset: Path, limit: int | None,
                      output: Path, work: Path) -> dict[str, Any]:
    """Score lmms-eval's ``task`` through MoLE's image accuracy, reporting lmms-eval's ``score`` as ``metric``."""
    from sima_lmm.mole.mole import prepare_mole
    from sima_lmm.mole.vlm_accuracy import AccuracyOptions, run_vlm_accuracy

    from datasets import DatasetDict, load_from_disk

    source = json.loads((dataset / "source.json").read_text())
    split = source["split"]
    questions = load_from_disk(str(dataset / source["prepared"]))[split]
    chosen = sample(len(questions), limit)
    subset = questions.select(chosen)
    if task == MMSTAR_TASK:
        subset = subset.map(image_tags_as_text, keep_in_memory=True)
    prepared = work / task
    DatasetDict({split: subset}).save_to_disk(str(prepared))
    manifest = work / f"{task}.json"
    manifest.write_text(json.dumps({"schema_version": 1, "tasks": {
        task: {"revision": source["revision"], "local_path": str(prepared)}}}))
    started = time.monotonic()
    with _server(deployment, output) as board:
        config = prepare_mole(deployment.name, "modalix", tasks=[task], output_path=output, board=board,
                              max_num_tokens=_context(deployment), accuracy=AccuracyOptions(manifest=manifest))
        if config is None:
            raise RuntimeError(f"MoLE rejected the {task} accuracy settings; see the log above")
        report = run_vlm_accuracy(config)
    seconds = time.monotonic() - started
    counts = report["counts"][task]
    if counts["scored"] != len(chosen):
        raise RuntimeError(f"lmms-eval scored {counts['scored']} of the {len(chosen)} selected {task} questions")
    value = report["results"]["results"][task][score]
    if task == OCRBENCH_TASK:
        # lmms-eval divides OCRBench's points by the 1,000 questions of the whole benchmark, so a subset's score is
        # its points over the questions it answered.
        value = value * OCRBENCH_QUESTIONS / len(chosen)
    return {
        "metrics": {metric: value},
        "split": split,
        "evaluated_samples": len(chosen),
        "available_samples": len(questions),
        "details": {
            "inference_seconds": seconds, "seed": SAMPLE_SEED, "task": task, "counts": counts,
            "lmms_eval": version("lmms-eval"), "revision": source["revision"],
        },
    }


# The datasets model.yaml can declare for an LLM or VLM, by name, and the function that scores each.
SCORERS = {
    "gsm8k-val": _score_gsm8k,
    "ifeval-val": _score_ifeval,
    "realworldqa-val": partial(_score_image_task, "realworldqa", "realworldqa_accuracy", "exact_match,none"),
    "ocrbench-val": partial(_score_image_task, OCRBENCH_TASK, "ocrbench_accuracy", "ocrbench_accuracy,none"),
    # The mean of MMStar's six categories' accuracies.
    "mmstar-val": partial(_score_image_task, MMSTAR_TASK, "mmstar_accuracy", "average,none"),
}
