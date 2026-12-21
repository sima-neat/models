"""Apply lmms-eval's single-image prompts and scoring to a BF16 Transformers model."""

from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

from . import genai_accuracy as protocol


def image_task(name: str, directory: Path, source: dict, limit: int | None, work: Path):
    """Use MoLE's task configuration and the selected local images, including MMStar's placeholder repair."""
    from lmms_eval.api.task import ConfigurableTask
    from lmms_eval.tasks import TaskManager

    from datasets import DatasetDict, load_from_disk

    task_name = name.removesuffix("-val")
    config = TaskManager(model_name="modalix")._get_config(task_name)
    split = source["split"]
    if split != config["test_split"]:
        raise ValueError(f"{name}: expected split {config['test_split']}, got {split}")
    questions = load_from_disk(str(directory / source["prepared"]))[split]
    chosen = questions.select(protocol.sample(len(questions), limit))
    if task_name == protocol.MMSTAR_TASK:
        chosen = chosen.map(protocol.image_tags_as_text, keep_in_memory=True)
    prepared = work / task_name
    DatasetDict({split: chosen}).save_to_disk(str(prepared))
    config.update(dataset_path=str(prepared), dataset_kwargs={"load_from_disk": True})
    return ConfigurableTask(config=config, model_name="modalix"), len(questions)


def _content(prompt: str) -> list[dict[str, str]]:
    """Place the single image at the task's placeholder, or before the text when there is none."""
    tags = list(protocol.IMAGE_TAG.finditer(prompt))
    image = {"type": "image"}
    if not tags:
        return [image, {"type": "text", "text": prompt}]
    if len(tags) > 1 or tags[0].group() not in ("<image>", "<image 1>"):
        raise ValueError("Expected a single image placeholder for a one-image question")
    before, after = prompt[: tags[0].start()], prompt[tags[0].end() :]
    parts = [{"type": "text", "text": before}] if before else []
    parts.append(image)
    if after:
        parts.append({"type": "text", "text": after})
    return parts


def _resize(image, size: tuple[int, int], family: str, processor):
    """Resize once at the deployment resolution. Qwen and LFM use mean-color square padding."""
    import cv2
    import numpy as np
    from PIL import Image

    if family in {"qwen3_vl", "qwen3_5", "lfm2_vl"}:
        side = max(image.size)
        background = tuple(int(value * 255) for value in processor.image_mean)
        padded = Image.new("RGB", (side, side), background)
        padded.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
        image = padded
    elif family != "gemma4":
        raise ValueError(f"No reference image preprocessing for {family}")
    interpolation = cv2.INTER_LINEAR if family == "lfm2_vl" else cv2.INTER_CUBIC
    return Image.fromarray(cv2.resize(np.asarray(image), size, interpolation=interpolation))


def _inputs(processor, prompt: str, image, model, image_size: tuple[int, int]):
    family = model.config.model_type
    image = _resize(image, image_size, family, processor.image_processor)
    messages = [{"role": "user", "content": _content(prompt)}]
    rendered = processor.apply_chat_template(
        messages, add_generation_prompt=True, enable_thinking=False, tokenize=False
    )
    options = {"do_image_splitting": False} if family == "lfm2_vl" else {"do_resize": False}
    inputs = processor(text=rendered, images=[image], return_tensors="pt", add_special_tokens=False, **options)
    return inputs.to(model.device, model.dtype)


def _answer(model, processor, inputs, budget: int, stops: list[str]) -> tuple[str, int]:
    import torch

    with torch.inference_mode():
        output = model.generate(
            **inputs, max_new_tokens=budget, do_sample=False, num_beams=1, return_dict_in_generate=False
        )
    tokens = output[0, inputs["input_ids"].shape[1] :]
    text = processor.tokenizer.decode(tokens, skip_special_tokens=True)
    for stop in stops:
        text = text.partition(stop)[0]
    return text, len(tokens)


def image_score(model, task, image_size, max_num_tokens, metrics, output: Path, validate_only: bool) -> dict:
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(model.name_or_path, local_files_only=True)
    options = task.config.generation_kwargs
    if options.get("do_sample") or options.get("num_beams", 1) != 1 or options.get("temperature", 0):
        raise ValueError(f"{task.config.task} requires non-greedy image generation")
    budget = options.get("max_new_tokens", 256)
    stops = options.get("until") or []
    if isinstance(stops, str):
        stops = [stops]

    metric, key = metrics
    scores = []
    with (output / "answers.jsonl").open("w") as answers:
        for index, row in enumerate(task.dataset[task.config.test_split]):
            prompt = task.doc_to_text(row)
            (image,) = task.doc_to_visual(row)
            inputs = _inputs(processor, prompt, image, model, image_size)
            if inputs["input_ids"].shape[1] + budget > max_num_tokens:
                raise ValueError(f"{task.config.task} question {index} exceeds the {max_num_tokens}-token context")
            if validate_only:
                return {}

            answer, length = _answer(model, processor, inputs, budget, stops)
            scores.append(task.process_results(row, [answer])[key])
            answers.write(
                json.dumps(
                    {
                        "doc_id": index,
                        "prompt": prompt,
                        "target": task.doc_to_target(row),
                        "response": answer,
                        "generated_tokens": length,
                    }
                )
                + "\n"
            )

    if not scores:
        raise ValueError(f"No questions in {task.config.task}")
    aggregate = task.aggregation()[key]
    if task.config.task == protocol.OCRBENCH_TASK:
        # The OCRBench aggregator divides by the full benchmark even for a subset.
        value = aggregate(scores, SimpleNamespace(output_path=str(output))) * protocol.OCRBENCH_QUESTIONS / len(scores)
    else:
        value = aggregate(scores)
    return {
        "metrics": {metric: float(value)},
        "split": task.config.test_split,
        "evaluated_samples": len(scores),
        "details": {
            "task": task.config.task,
            "lmms_eval": version("lmms-eval"),
            "image_size": image_size,
            "max_new_tokens": budget,
        },
    }
