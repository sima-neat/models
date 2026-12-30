"""How to run each model on a DevKit, for the model browser.

The scripts are read as source and never imported, because their packages exist only on a DevKit.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

from .errors import ValidationError
from .fingerprints import INFERENCE_SCRIPT

# The arguments an inference.py may have, each with its example in the command. The command leaves out
# an argument without an example.
EXAMPLES = {
    "--model-package-dir": "{model_id}",
    "--input": "frame.jpg",
    "--audio": "speech.wav",
    "--text": '"Hello"',
    "--prompts": """'["person", "dog"]'""",
    "--output": None,  # Each model that requires it has its example in OUTPUT_EXAMPLES.
    "--click": "350 250",
    "--box": None,  # EdgeTAM needs either --click or --box.
    "--language": None,
    "--voice": None,
}
# An --input that takes several files, by its nargs.
INPUT_EXAMPLES = {2: "left.png right.png", "+": "video.mp4"}
OUTPUT_EXAMPLES = {
    "depth_anything_3_small_1view_280x504": "depth.npz",
    "depth_anything_3_small_1view_378x504": "depth.npz",
    "depth_anything_v2_small": "inverse_depth.npy",
    "depth_anything_v2_small_392x518": "inverse_depth.npy",
    "lightstereo_l": "disparity.npy",
    "lightstereo_m": "disparity.npy",
    "lightstereo_s": "disparity.npy",
    "raft_stereo_realtime": "disparity.npy",
    "segformer_b0_ade_512": "masks",
    "supertonic_3": "output.wav",
}
# These match the keypoints of a second model, so one script and one package cannot run them.
MATCHERS = {"lightglue_sima", "lightglue_superpoint", "superglue_outdoor"}


def inference_commands(repository: str | Path, models: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """What the model page's Run the model dialog shows, keyed by model ID. A model without an entry has no dialog."""
    entries = {}
    for model_id, model in sorted(models.items()):
        script = Path(repository) / "models" / model_id / INFERENCE_SCRIPT
        if model["components"][0]["interface"]["format"] == "huggingface":
            # A deployment folder, which sima-cli downloads to models/<display_name>. Whisper has no command.
            if model["model_type"] in ("llm", "vlm"):
                entries[model_id] = {"kind": "llima", "command": f'llima run "models/{model["display_name"]}"'}
        elif model_id in MATCHERS:
            entries[model_id] = {"kind": "matcher"}
        elif script.is_file():
            entries[model_id] = {"kind": "script", **inference_command(model_id, script)}
    return entries


def inference_command(model_id: str, script: Path) -> dict[str, Any]:
    """The command that runs a script on one input, and what each argument of the command takes."""
    command = "~/pyneat/bin/python inference.py"
    names, arguments = set(), []
    tree = ast.parse(script.read_text(encoding="utf-8"))
    for call in ast.walk(tree):
        if not isinstance(call, ast.Call) or getattr(call.func, "attr", None) != "add_argument":
            continue
        name = call.args[0].value
        if name not in EXAMPLES:
            raise ValidationError(f"{script}: {name} is not in EXAMPLES of tools/model_registry/inference_commands.py")
        names.add(name)
        options = {keyword.arg: getattr(keyword.value, "value", None) for keyword in call.keywords}
        # argparse marks the group of --click and --box as required, not the arguments.
        if not options.get("required") and name != "--click":
            continue

        example = EXAMPLES[name]
        if name == "--input" and "nargs" in options:
            example = INPUT_EXAMPLES.get(options["nargs"])
        elif name == "--output":
            example = OUTPUT_EXAMPLES.get(model_id)
        if not example or not options.get("help"):
            raise ValidationError(
                f"{script}: {name} needs a help text, and an example in tools/model_registry/inference_commands.py"
            )
        example = example.format(model_id=model_id)
        command += f" {name} {example}"
        if name != "--model-package-dir":
            arguments.append({"name": name, "example": example, "help": options["help"]})

    if "--model-package-dir" not in names or not names & {"--input", "--audio", "--text"}:
        raise ValidationError(f"{script}: needs --model-package-dir and one of --input, --audio, or --text")
    return {
        "command": command,
        "arguments": arguments,
        # Whether the script imports packages that PyNeat's environment lacks.
        "requirements": (script.parent / "requirements-performance.txt").is_file(),
        # Whether the script imports OpenCV, which PyNeat's environment can lack and no requirements file lists.
        "opencv": any(
            alias.name == "cv2" for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names
        ),
    }
