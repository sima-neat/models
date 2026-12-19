"""Usage: stop_probe.py gpu <baseline arguments> or stop_probe.py board <deployment>.

Run just the flagged text task. Log counts and one digest over all prompt token sequences.
"""

import hashlib
import json
import os
import runpy
import sys
import tempfile
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

from model_report import genai_accuracy, genai_reference

TARGETS = {
    "gemma_4_e2b_it_textonly": "gsm8k-val",
    "gemma_4_e4b_it_textonly": "gsm8k-val",
    "gemma_4_e4b_it": "ifeval-val",
    "qwen3_0_6b": "gsm8k-val",
    "qwen3_5_4b": "ifeval-val",
}


def ids(value):
    return {value} if isinstance(value, int) else set(value)


def digest(prompts):
    return hashlib.sha256(json.dumps(sorted(prompts)).encode()).hexdigest()


def report(**info):
    line = json.dumps(info, sort_keys=True)
    print("STOP_PROBE", line, flush=True)
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as summary:
        print("`" + line + "`\n", file=summary)


def gpu(model_id, name):
    import yaml
    from lm_eval.models.huggingface import HFLM

    prompts = []
    endings = Counter()
    generate = HFLM._model_generate
    run = genai_reference.run

    def trace(self, context, *args, **kwargs):
        prompts.append(context[0].tolist())
        result = generate(self, context, *args, **kwargs)
        native = ids(self.model.generation_config.eos_token_id)
        stops = native | {self.eot_token_id}
        if len(prompts) == 1:
            report(model=model_id, native=sorted(native), tokenizer=self.eot_token_id, stops=sorted(stops))
        last = int(result[0, -1])
        endings[str(last) if last in stops else "other"] += 1
        return result

    def selected(script, *, datasets, output, **kwargs):
        # Give the standard launcher one pin, preserving the deployed context and checkpoint.
        spec = yaml.safe_load((script.parents[1] / "model.yaml").read_text())
        pins = spec["accuracy"]["datasets"]
        spec["accuracy"]["datasets"] = [p for p in pins if f"{p['id']}-{p['variant']}" == name]
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            (root / "model.yaml").write_text(yaml.safe_dump(spec))
            run(root / "scripts" / script.name, datasets={name: datasets[name]}, output=output, **kwargs)
        report(model=model_id, task=name, n=len(prompts), prompts=digest(prompts), endings=dict(endings))

    del sys.argv[1]
    with patch.object(genai_reference, "run", selected), patch.object(HFLM, "_model_generate", trace):
        runpy.run_path(f"models/{model_id}/scripts/baseline_accuracy.py", run_name="__main__")


def board(model_id, name, deployment):
    from sima_lmm.mole.modalixlm import ModalixLM

    pins = Path(os.environ["WORK_DIR"], "pins.jsonl").read_text().splitlines()
    pin, = [item for item in map(json.loads, pins) if item["name"] == name]
    count = pin["samples"]
    config = json.loads((deployment / "devkit/generation_config.json").read_text())
    native = ids(config["eos_token_id"])
    infer = ModalixLM._zmq_infer
    cache = {}
    prompts = []
    hits = Counter()
    changes = Counter()
    phase = "original"

    def trace(self, tensor, request_type, **kwargs):
        key = (tuple(tensor[0].tolist()), kwargs["max_num_tokens"])
        original = set(kwargs["stop_token_ids"])
        aligned = sorted(native | original)
        if phase == "original":
            if not prompts:
                report(model=model_id, task=name, n=count, original=sorted(original), aligned=aligned,
                       native=sorted(native), lm_eval=version("lm-eval"), mole=version("sima-lmm"))
            prompts.append(key[0])
            tokens = infer(self, tensor, request_type, **kwargs)
            sequence = tokens[0].tolist()
            index = next((i for i, t in enumerate(sequence) if t in native - original), None)
            if index is not None:
                hits[sequence[index]] += 1
                changes["tokens_after_stop"] += len(sequence) - index - 1
            cache[key] = (tokens, index)
            if len(prompts) % 20 == 0:
                print("Scored", len(prompts), "additional stop hits", dict(hits), flush=True)
            return tokens

        tokens, index = cache[key]
        # With greedy decoding, adding an absent token to the stop list cannot change this response.
        # Rerun every hit on hardware plus one control, and check the prefix against the original.
        if index is None and changes["controls"]:
            return tokens
        kwargs["stop_token_ids"] = aligned
        result = infer(self, tensor, request_type, **kwargs)
        changes["controls" if index is None else "rerun_hits"] += 1
        expected = tokens[0, :index].tolist()
        actual = result[0].tolist()
        if actual != expected and not (actual and actual[-1] in aligned and actual[:-1] == expected):
            changes["prefix_mismatch"] += 1
        return result

    def measure():
        with tempfile.TemporaryDirectory() as work:
            output = Path(work) / "output"
            output.mkdir()
            result = genai_accuracy.SCORERS[name](deployment, Path(pin["directory"]), count, output, Path(work))
            answers, = output.glob("*-answers.jsonl")
            rows = {r["doc_id"]: r["response"] for r in map(json.loads, answers.read_text().splitlines())}
            if len(rows) != count:
                raise ValueError("Incomplete answer set")
            return result["metrics"], rows

    with patch.object(ModalixLM, "_zmq_infer", trace):
        before, previous = measure()
        report(model=model_id, original_score=before, n=len(prompts), prompts=digest(prompts),
               extra_stop_hits=dict(hits), tokens_after_stop=changes["tokens_after_stop"])
        if len(prompts) != count:
            raise ValueError("Unexpected prompt count")
        phase = "aligned"
        after, current = measure()
        report(model=model_id, task=name, n=count, original_score=before, aligned_score=after,
               answers_changed=sum(current[i] != previous[i] for i in previous),
               extra_stop_hits=dict(hits), checks=dict(changes), prompts=digest(prompts))


if __name__ == "__main__":
    model = os.environ["MODEL_ID"]
    if sys.argv[1] == "gpu":
        gpu(model, TARGETS[model])
    elif sys.argv[1] == "board":
        board(model, TARGETS[model], Path(sys.argv[2]).resolve(strict=True))
    else:
        raise SystemExit("Expected gpu or board")
