#!/usr/bin/env bash
# Install the Isaac-GR00T LIBERO simulator host: NVIDIA's evaluation client, LIBERO, robosuite and MuJoCo, rendering
# on the GPU, at the commits and package versions serve.py checks.
#
# Usage: setup.sh <directory> [--policy]
#
# Needs an NVIDIA GPU with its driver loaded, Ubuntu 24.04, the system packages below, and internet access to
# github.com, PyPI and PyTorch's package index. It installs into <directory>: a clone of Isaac-GR00T at the pinned
# commit with its LIBERO submodule, the simulator's virtual environment with exactly the packages of installed.txt,
# LIBERO's configuration, and env.sh, which a shell sources before serve.py. --policy also installs Isaac-GR00T's own
# environment from its lock file into <directory>/policy-venv, where a model's fp32_baseline_accuracy.py runs NVIDIA's
# policy on the GPU. Run it again at any time: each step skips what is already in place. It needs no root: when a
# system package is missing, it names it for an administrator and stops.

set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 || ( $# -eq 2 && "$2" != --policy ) ]]; then
  echo "usage: $0 <directory> [--policy]" >&2
  exit 2
fi
mkdir -p "$1"
ROOT="$(cd "$1" && pwd)"
POLICY="${2:-}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# The commits serve.py checks: Isaac-GR00T, whose README names nvidia/GR00T-N1.7-LIBERO, and its LIBERO submodule.
ISAAC_GR00T_COMMIT=83485ee431d67abd90f3d7032e917df368bef05f
LIBERO_COMMIT=8f1084e3132a39270c3a13ebe37270a43ece2a01
# uv installs Isaac-GR00T's own environment for --policy. NVIDIA's README asks for it without a version; this release
# built the verified environment.
UV_VERSION=0.13.14
# Its PyPI wheels for Linux on x86_64 and aarch64; pip refuses any other file.
UV_HASHES=(85c4e2d5f0523ada5960ac12795462083e0b5a28a32498637563704d7bff4632
  98ca7cfb83b47c85dd565ff4f208d35abdfaca98c62ed71a49262108ee51b63d
  d20f7c69d247b180edd988d8b2cab0c209f059b6225572a3b417c0567d3f1ac6)
CLONE="$ROOT/Isaac-GR00T"
LIBERO="$CLONE/external_dependencies/LIBERO"
VENV="$ROOT/venv"

if [[ ! -r /sys/module/nvidia/version ]]; then
  echo "no NVIDIA driver is loaded: the simulator renders through the GPU's EGL" >&2
  exit 2
fi
DRIVER="$(cat /sys/module/nvidia/version)"
BRANCH="${DRIVER%%.*}"
# The driver's packages end in -server on some images; the GL library must come from the same flavour.
# No nvidia-utils package at all leaves the flavour empty: the check below then names libnvidia-gl-<branch>.
FLAVOUR="$( (dpkg-query -W -f '${Package}\n' 'nvidia-utils-*' 2>/dev/null || true) \
  | sed -n "s/^nvidia-utils-$BRANCH//p" | head -n 1)"
# libnvidia-gl: the driver's own EGL and GL at the loaded driver's version; libegl1, libopengl0, libgl1: the dispatch
# libraries MuJoCo loads; libglu1-mesa: asked for by NVIDIA's README; libglib2.0-0t64, libgomp1: loaded by the
# simulator's packages and absent from a minimal Ubuntu; libegl-dev, cmake, g++, make: egl-probe has no binary package
# and builds from source, which needs the EGL headers (NVIDIA's README asks for libegl1-mesa-dev, which only depends on
# libegl-dev) and a C++ toolchain; git: the clone, which serve.py checks with it; python3.12-venv: the simulator's
# environment.
PACKAGES=("libnvidia-gl-$BRANCH$FLAVOUR" libegl1 libopengl0 libgl1 libglu1-mesa libglib2.0-0t64 libgomp1 libegl-dev
  cmake g++ make git python3.12-venv)
missing=()
for package in "${PACKAGES[@]}"; do
  dpkg-query -W -f '${Status}' "$package" 2>/dev/null | grep -q 'install ok installed' || missing+=("$package")
done
if [[ ${#missing[@]} -gt 0 ]]; then
  echo "missing system packages, which need root: ${missing[*]}" >&2
  echo "ask an administrator to install them with apt-get, libnvidia-gl at the driver's version $DRIVER," >&2
  echo "then run this script again; it needs no root for the rest" >&2
  exit 2
fi

mkdir -p "$ROOT/cache" "$ROOT/tmp" "$ROOT/libero"
export XDG_CACHE_HOME="$ROOT/cache" PIP_CACHE_DIR="$ROOT/cache/pip" TMPDIR="$ROOT/tmp" PIP_DISABLE_PIP_VERSION_CHECK=1 \
  LIBERO_CONFIG_PATH="$ROOT/libero" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl HF_HUB_DISABLE_TELEMETRY=1

# The demonstration data and videos of the repository are in Git LFS; the evaluation needs none of them.
if [[ "$(git -C "$CLONE" rev-parse HEAD 2>/dev/null)" != "$ISAAC_GR00T_COMMIT" ]]; then
  rm -rf "$CLONE"
  GIT_LFS_SKIP_SMUDGE=1 git clone --quiet --filter=blob:none https://github.com/NVIDIA/Isaac-GR00T.git "$CLONE"
  GIT_LFS_SKIP_SMUDGE=1 git -C "$CLONE" -c advice.detachedHead=false checkout --quiet "$ISAAC_GR00T_COMMIT"
fi
GIT_LFS_SKIP_SMUDGE=1 git -C "$CLONE" submodule update --quiet --init external_dependencies/LIBERO
if [[ "$(git -C "$LIBERO" rev-parse HEAD)" != "$LIBERO_COMMIT" ]]; then
  echo "the LIBERO submodule is not at $LIBERO_COMMIT" >&2
  exit 2
fi

# The pins of installed.txt and the installed packages, each as name==version with the name normalized as pip
# compares names, in the same order.
pinned() { grep -v '^#' "$HERE/installed.txt"; }
installed() {
  "$VENV/bin/python" -m pip freeze --exclude-editable \
    | awk -F'==' '{name = tolower($1); gsub(/[-_.]+/, "-", name); print name "==" $2}' | LC_ALL=C sort
}
# The environment holds exactly the packages of installed.txt, so one that differs is built again from the start
# instead of changed in place. The packages are installed as listed, without resolving dependencies: several disagree
# about each other's versions, as upstream's own setup leaves them. PyTorch's CPU build comes from PyTorch's index,
# everything else from PyPI, where the PyTorch lines are then met already.
if [[ ! -x "$VENV/bin/python" ]] || ! cmp -s <(pinned) <(installed 2>/dev/null); then
  rm -rf "$VENV"
  python3.12 -m venv "$VENV"
  "$VENV/bin/python" -m pip install --quiet pip==25.3
  mapfile -t TORCH < <(pinned | grep -E '^torch(vision)?==')
  "$VENV/bin/python" -m pip install --quiet --no-deps --index-url https://download.pytorch.org/whl/cpu "${TORCH[@]}"
  "$VENV/bin/python" -m pip install --quiet --no-deps --requirement "$HERE/installed.txt"
fi
if ! diff <(pinned) <(installed); then
  echo "the simulator's packages differ from installed.txt (lines above: < pinned, > installed)" >&2
  exit 2
fi

# gr00t and libero import from the two checkouts, which serve.py checks at their commits.
PURELIB="$("$VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
printf '%s\n' "$CLONE" "$LIBERO" > "$PURELIB/isaac_gr00t_libero.pth"
# LIBERO asks for its folders interactively on its first import unless its configuration names them.
"$VENV/bin/python" - "$LIBERO/libero/libero" "$ROOT/libero/config.yaml" <<'PYTHON'
import sys
from pathlib import Path

import yaml

libero, config = Path(sys.argv[1]), Path(sys.argv[2])
folders = {"benchmark_root": libero, "bddl_files": libero / "bddl_files", "init_states": libero / "init_files",
           "datasets": libero.parent / "datasets", "assets": libero / "assets"}
config.write_text(yaml.safe_dump({key: str(folder) for key, folder in folders.items()}))
PYTHON
# NVIDIA's client records every episode's video with the ffmpeg command: the one inside imageio-ffmpeg, on PATH in the
# environment.
ln -sf "$("$VENV/bin/python" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')" "$VENV/bin/ffmpeg"

if [[ "$POLICY" == --policy ]]; then
  mkdir -p "$ROOT/bin"
  export PATH="$ROOT/bin:$PATH" UV_CACHE_DIR="$ROOT/cache/uv" UV_PYTHON_INSTALL_DIR="$ROOT/uv-python" UV_NO_PROGRESS=1
  if [[ "$("$ROOT/bin/uv" --version 2>/dev/null)" != "uv $UV_VERSION"* ]]; then
    [[ -x "$ROOT/uv-venv/bin/python" ]] || python3.12 -m venv "$ROOT/uv-venv"
    printf 'uv==%s%s\n' "$UV_VERSION" "$(printf ' --hash=sha256:%s' "${UV_HASHES[@]}")" > "$ROOT/tmp/uv-requirements.txt"
    "$ROOT/uv-venv/bin/python" -m pip install --quiet --only-binary :all: --require-hashes \
      --requirement "$ROOT/tmp/uv-requirements.txt"
    ln -sf "$ROOT/uv-venv/bin/uv" "$ROOT/bin/uv"
  fi
  # Isaac-GR00T's locked environment without what the FP32 baseline does not run: flash-attn (the baseline builds
  # the backbone with PyTorch's attention), DeepSpeed for training, and TensorRT for NVIDIA's engine deployment.
  (cd "$CLONE" && UV_PROJECT_ENVIRONMENT="$ROOT/policy-venv" uv sync --frozen --no-install-package flash-attn \
    --no-install-package deepspeed --no-install-package tensorrt-cu12 --no-install-package tensorrt-cu12-libs)
fi

cat > "$ROOT/env.sh" <<EOF
# Source before serve.py: the simulator's environment, MuJoCo rendering through the GPU's EGL, one thread per copy.
export XDG_CACHE_HOME=$ROOT/cache TMPDIR=$ROOT/tmp LIBERO_CONFIG_PATH=$ROOT/libero
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
. $VENV/bin/activate
EOF
echo "installed; before serve.py run: . $ROOT/env.sh"
