#!/usr/bin/env bash
# Usage: compile.sh <checkpoint_directory> <output_directory> [llima-compile options...]
# model.yaml pins the backbone's configuration and tokenizer files in a folder of the checkpoint directory, so the
# compiler reads them from there and never from a Hugging Face cache.
llima-compile "$1" -o "$2" -c "$(dirname "$0")/config.py" --tokenizer "$1/SmolVLM2-500M-Video-Instruct" \
  --jobs 20 "${@:3}"
