#!/usr/bin/env bash
# Fail when the board-stage tooling this workflow runs differs from the measured source revision's.
#
# Usage: require_source_board_tooling.sh <source_checkout> <core|llima>
#
# A manual dispatch runs the benchmarking workflow from the branch tip, while publication computes the benchmark
# fingerprints from the source revision. If the branch has since changed tooling those fingerprints hash, the
# run would publish under a fingerprint that does not describe it; the newer push benchmarks the build with its
# own fingerprints.
# Run from the trusted checkout with model-registry installed.

set -euo pipefail

if [[ $# -ne 2 || ( "$2" != core && "$2" != llima ) ]]; then
  echo "usage: $0 <source_checkout> <core|llima>" >&2
  exit 2
fi

python - "$1" "$2" <<'PY'
import sys
from pathlib import Path

from model_registry.fingerprints import (
    ACCURACY_HELPER_TOOLING,
    ACCURACY_TOOLING,
    DATASET_READER_TOOLING,
    FRAME_TOOLING,
    GENAI_TRANSCRIPTION_TOOLING,
    LLIMA_ACCURACY_TOOLING,
    LLIMA_PERFORMANCE_TOOLING,
    PACKAGE_INPUT_TOOLING,
    PERFORMANCE_HELPER_TOOLING,
    PERFORMANCE_TOOLING,
    SPEECH_ACCURACY_TOOLING,
    SPEECH_PERFORMANCE_TOOLING,
    SPEECH_TIMING_TOOLING,
)

source = Path(sys.argv[1])
# The speech timing helper is compared for every model: the guard does not know which model it measures.
tooling = {*PERFORMANCE_TOOLING, *ACCURACY_TOOLING, *SPEECH_ACCURACY_TOOLING, *SPEECH_PERFORMANCE_TOOLING,
           *DATASET_READER_TOOLING.values(), GENAI_TRANSCRIPTION_TOOLING, SPEECH_TIMING_TOOLING,
           "tools/model_registry/benchmark_declarations.py",
           "tools/model_registry/model.py"}
if sys.argv[2] == "llima":
    tooling.update(LLIMA_PERFORMANCE_TOOLING, LLIMA_ACCURACY_TOOLING)
else:
    tooling.add(FRAME_TOOLING)
    tooling.add(PACKAGE_INPUT_TOOLING)
    tooling.add(ACCURACY_HELPER_TOOLING)
    tooling.add(PERFORMANCE_HELPER_TOOLING)


def content(path: Path) -> bytes | None:
    return path.read_bytes() if path.is_file() else None


changed = sorted(
    relative
    for relative in tooling
    if content(Path(relative)) != content(source / relative)
)
if changed:
    sys.exit(
        "The branch changed board-stage tooling after the measured revision: "
        + ", ".join(changed)
        + ". The newer push benchmarks this build with its own fingerprints."
    )
PY
