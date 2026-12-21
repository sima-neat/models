#!/usr/bin/env bash
# Usage: install_reference_dependencies.sh (from the reference accuracy workflow)
set -euo pipefail

python -m pip install -r tools/model_report/requirements-genai-baseline.txt
python -m pip install --no-deps lmms-eval==0.7.3
python -m nltk.downloader -q punkt_tab
