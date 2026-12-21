"""Score original language and vision-language checkpoints on the same questions as genai_accuracy.

Runs on one BF16 GPU with the packages in requirements-genai-baseline.txt. All checkpoints and datasets
are local. The caller publishes only the returned aggregate metrics, never the saved prompts and answers.
"""

from __future__ import annotations

import json
import tempfile
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

from . import genai_accuracy as protocol
from . import log

# The upstream result keys are independent of the metric names used in the registry.
TEXT_METRICS = {
    "gsm8k-val": ("gsm8k_exact_match", f"exact_match,{protocol.GSM8K_FILTER}"),
    "ifeval-val": ("ifeval_prompt_strict_accuracy", "prompt_level_strict_acc,none"),
}
IMAGE_METRICS = {
    "realworldqa-val": ("realworldqa_accuracy", "exact_match"),
    "ocrbench-val": ("ocrbench_accuracy", "ocrbench_accuracy"),
    "mmstar-val": ("mmstar_accuracy", "average"),
}


def evaluate(
    checkpoint: Path,
    datasets: dict[str, Path],
    limits: dict[str, int],
    output: Path,
    *,
    image_size: tuple[int, int] | None,
    max_num_tokens: int = 4096,
    validate_only: bool = False,
) -> dict[str, dict[str, Any]]:
    """Load one checkpoint and score its local datasets. A validation run prepares one request per task."""
    unknown = set(datasets) - TEXT_METRICS.keys() - IMAGE_METRICS.keys()
    if unknown or not datasets:
        raise ValueError(f"Expected supported reference datasets, got {sorted(datasets)}")
    if set(limits) - datasets.keys():
        raise ValueError(f"No dataset for limits {sorted(set(limits) - datasets.keys())}")
    if image_size is None and IMAGE_METRICS.keys() & datasets.keys():
        raise ValueError("Image evaluation requires the deployed image width and height")

    model = _load_model(checkpoint, image_size is not None)
    results = {}
    for name, directory in datasets.items():
        log(f"Preparing {name}")
        source = json.loads((directory / "source.json").read_text())
        scored = output / name
        scored.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="genai-baseline-") as work:
            if name in TEXT_METRICS:
                task, available = _text_task(name, directory, source, limits.get(name), Path(work))
                result = _text_score(model, task, max_num_tokens, name, scored, validate_only)
            else:
                from .genai_baseline_images import image_score, image_task

                task, available = image_task(name, directory, source, limits.get(name), Path(work))
                result = image_score(
                    model, task, image_size, max_num_tokens, IMAGE_METRICS[name], scored, validate_only
                )
        if validate_only:
            continue
        result["available_samples"] = available
        result["details"].update(
            inference_seconds=time.monotonic() - started,
            seed=protocol.SAMPLE_SEED,
            revision=source["revision"],
            transformers=version("transformers"),
            torch=version("torch"),
            enable_thinking=False,
        )
        results[name] = result
        log(f"{name}: {json.dumps(result['metrics'])}")
    return results


def _load_model(checkpoint: Path, vision: bool):
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("The reference checkpoint needs a GPU with native BF16 support")
    loader = AutoModelForImageTextToText if vision else AutoModelForCausalLM
    model = loader.from_pretrained(checkpoint, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
    if getattr(model.config, "quantization_config", None) or model.dtype != torch.bfloat16:
        raise ValueError(f"Expected an unquantized BF16 checkpoint at {checkpoint}")
    return model.eval()


def _text_task(name: str, directory: Path, source: dict, limit: int | None, work: Path):
    """Point lm-eval at the same seeded rows the DevKit scores."""
    path = directory / source["files"][0]["file"]
    if name == "gsm8k-val":
        import pyarrow.parquet as parquet

        questions = parquet.read_table(path)
        chosen = protocol.sample(questions.num_rows, limit)
        selected = work / "gsm8k-test.parquet"
        parquet.write_table(questions.take(chosen), selected)
        return protocol._gsm8k_task(selected), questions.num_rows

    import lm_eval.tasks
    from lm_eval.tasks import TaskManager
    from lm_eval.tasks._yaml_loader import load_yaml

    prompts = [line for line in path.read_text().splitlines() if line.strip()]
    selected = work / "ifeval.jsonl"
    selected.write_text("".join(prompts[index] + "\n" for index in protocol.sample(len(prompts), limit)))
    task = protocol.IFEVAL_TASK
    config = load_yaml(Path(lm_eval.tasks.__file__).parent / task / f"{task}.yaml")
    config.update(
        dataset_path="json", dataset_name=None, dataset_kwargs={"data_files": {source["split"]: str(selected)}}
    )
    return TaskManager().load(config)["tasks"][task], len(prompts)


def _text_score(model, task, max_num_tokens: int, name: str, output: Path, validate_only: bool) -> dict:
    from lm_eval.evaluator import simple_evaluate
    from lm_eval.models.huggingface import HFLM

    lm = HFLM(pretrained=model, backend="causal", max_length=max_num_tokens, enable_thinking=False, batch_size=1)
    if validate_only:
        prompt = task.doc_to_text(task.test_docs()[0])
        lm.tok_encode(lm.apply_chat_template([{"role": "user", "content": prompt}]))
        return {}

    seed = protocol.SAMPLE_SEED
    scores = simple_evaluate(
        model=lm,
        tasks=[task],
        apply_chat_template=True,
        batch_size=1,
        log_samples=True,
        bootstrap_iters=0,
        random_seed=seed,
        numpy_random_seed=seed,
        torch_random_seed=seed,
        fewshot_random_seed=seed,
    )
    metric, key = TEXT_METRICS[name]
    task_name = task.config.task
    logged = [entry for entry in scores["samples"][task_name] if entry["filter"] == key.split(",")[1]]
    count = len(task.test_docs())
    if not count or len(logged) != count:
        raise RuntimeError(f"{name}: lm-eval scored {len(logged)} of {count} questions")
    protocol._save_answers(output / f"{task_name}-answers.jsonl", logged)
    return {
        "metrics": {metric: float(scores["results"][task_name][key])},
        "split": task.config.test_split,
        "evaluated_samples": count,
        "details": {
            "task": task_name,
            "lm_eval": version("lm-eval"),
            "num_fewshot": 0,
            "chat_template": True,
            "max_gen_toks": task.config.generation_kwargs["max_gen_toks"],
        },
    }
