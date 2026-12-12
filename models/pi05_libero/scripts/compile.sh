#!/usr/bin/env bash
# Usage: compile.sh <checkpoint_directory> <output_directory> [llima-compile options...]
# The PaliGemma tokenizer files are pinned beside the checkpoint, in its paligemma-3b-pt-224 folder.
llima-compile "$1" -o "$2" -c "$(dirname "$0")/config.py" --tokenizer "$1/paligemma-3b-pt-224" --jobs 20 "${@:3}"
