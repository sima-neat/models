#!/usr/bin/env bash
# Usage: install_reference_dependencies.sh onnx|huggingface
# Install the host scoring environment before the runner receives any checkpoint token.
set -euo pipefail

case "$1" in
  onnx)
    requirements="models/$MODEL_ID/scripts/requirements-accuracy.txt"
    extra=()
    if [[ -f "$requirements" ]]; then
      # Speech uses CPU ONNX Runtime on the board. The GPU wheel owns the same Python module.
      sed '/^onnxruntime==/d' "$requirements" > "$RUNNER_TEMP/accuracy.txt"
      extra=(-r "$RUNNER_TEMP/accuracy.txt")
    fi
    python -m pip install . -r tools/model_report/requirements-onnx-baseline.txt ${extra[@]+"${extra[@]}"}
    python - <<'PYTHON'
import onnxruntime as ort
if "CUDAExecutionProvider" not in ort.get_available_providers():
    raise SystemExit("Expected ONNX Runtime with CUDA support")
PYTHON
    ;;
  huggingface)
    python -m pip install . -r tools/model_report/requirements-genai-baseline.txt
    python -m pip install --no-deps lmms-eval==0.7.3
    python -m nltk.downloader -q punkt_tab
    ;;
  *) exit 2 ;;
esac
