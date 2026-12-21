#!/usr/bin/env bash
# Build only the ARM64 application, using installed/extracted public SDK packages.
# Usage: KERNELS_PREFIX=/path/to/grid-sample-sdk bash scripts/build_runtime.sh BUILD_DIRECTORY
set -euo pipefail
detr3d_scripts="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
detr3d_build="${1:?Pass an application build directory}"
detr3d_sysroot="${SYSROOT:-/opt/toolchain/aarch64/modalix}"
detr3d_core="${NEAT_PREFIX:-${detr3d_sysroot}}"
detr3d_kernels="${KERNELS_PREFIX:?Set KERNELS_PREFIX to a public Kernels SDK containing grid_sample_2d}"
if [[ ! -f "${detr3d_kernels}/usr/include/simaai/kernels/ops/grid_sample_2d.h" ]]; then
  echo 'The selected Kernels SDK does not contain the GridSample2D public API.' >&2
  exit 1
fi
cmake -S "${detr3d_scripts}/native" -B "${detr3d_build}" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
  -DCMAKE_CXX_COMPILER=aarch64-linux-gnu-g++ -DCMAKE_SYSROOT="${detr3d_sysroot}" \
  -DCMAKE_FIND_ROOT_PATH="${detr3d_core};${detr3d_sysroot}" \
  -DCMAKE_FIND_ROOT_PATH_MODE_PROGRAM=NEVER -DCMAKE_FIND_ROOT_PATH_MODE_LIBRARY=ONLY \
  -DCMAKE_FIND_ROOT_PATH_MODE_INCLUDE=ONLY -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=ONLY \
  -DCMAKE_PREFIX_PATH=/usr -DSimaNeat_DIR="${detr3d_core}/usr/lib/cmake/SimaNeat" \
  -DSimaKernels_DIR="${detr3d_kernels}/usr/lib/cmake/SimaKernels"
cmake --build "${detr3d_build}" --parallel 2
