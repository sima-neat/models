#!/usr/bin/env bash
# Install the Isaac-GR00T LIBERO simulator host: NVIDIA's evaluation client, LIBERO, robosuite and MuJoCo, rendering
# on the GPU, at the commits serve.py checks.
#
# Usage: setup.sh <directory> [--policy]
#
# Needs an NVIDIA GPU with its driver loaded, Ubuntu 24.04, the system packages below, and internet access to
# github.com and PyPI. It installs into <directory>: uv at a pinned release from PyPI, a clone of
# Isaac-GR00T at the pinned commit with its LIBERO submodule, the simulator's virtual environment that NVIDIA's own
# gr00t/eval/sim/LIBERO/setup_libero.sh builds inside the clone, and env.sh, which a shell sources before serve.py.
# --policy also installs Isaac-GR00T's own environment from its lock file into <directory>/policy-venv, where a
# model's fp32_baseline_accuracy.py runs NVIDIA's policy on the GPU. Run it again at any time: each step skips what is
# already in place. It needs no root: when a system package is missing, it names it for an administrator and stops.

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
# NVIDIA's README asks for uv without a version; this release built the verified environment.
UV_VERSION=0.13.14
# Its PyPI wheels for Linux on x86_64 and aarch64; pip refuses any other file.
UV_HASHES=(85c4e2d5f0523ada5960ac12795462083e0b5a28a32498637563704d7bff4632
  98ca7cfb83b47c85dd565ff4f208d35abdfaca98c62ed71a49262108ee51b63d
  d20f7c69d247b180edd988d8b2cab0c209f059b6225572a3b417c0567d3f1ac6)
CLONE="$ROOT/Isaac-GR00T"
VENV="$CLONE/gr00t/eval/sim/LIBERO/libero_uv/.venv"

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
# libraries MuJoCo loads; libglu1-mesa: asked for by NVIDIA's README; libegl-dev, cmake, g++, make: LIBERO's
# requirements build egl-probe from source, which needs the EGL headers (NVIDIA's README asks for libegl1-mesa-dev,
# which only depends on libegl-dev) and a C++ toolchain; ffmpeg: NVIDIA's client records every episode's video with
# it; git: the clone; python3.12-venv: the environment uv is installed into.
PACKAGES=("libnvidia-gl-$BRANCH$FLAVOUR" libegl1 libopengl0 libgl1 libglu1-mesa libegl-dev cmake g++ make ffmpeg git
  python3.12-venv)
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

mkdir -p "$ROOT/bin" "$ROOT/home" "$ROOT/cache" "$ROOT/tmp" "$ROOT/libero"
# NVIDIA's setup script deletes $HOME/.libero, so every home, cache and temporary folder stays inside <directory>.
export PATH="$ROOT/bin:$PATH" HOME="$ROOT/home" XDG_CACHE_HOME="$ROOT/cache" UV_CACHE_DIR="$ROOT/cache/uv" \
  UV_PYTHON_INSTALL_DIR="$ROOT/uv-python" TMPDIR="$ROOT/tmp" UV_NO_PROGRESS=1 LIBERO_CONFIG_PATH="$ROOT/libero" \
  MUJOCO_GL=egl PYOPENGL_PLATFORM=egl HF_HUB_DISABLE_TELEMETRY=1
if [[ "$("$ROOT/bin/uv" --version 2>/dev/null)" != "uv $UV_VERSION"* ]]; then
  [[ -x "$ROOT/uv-venv/bin/python" ]] || python3.12 -m venv "$ROOT/uv-venv"
  printf 'uv==%s%s\n' "$UV_VERSION" "$(printf ' --hash=sha256:%s' "${UV_HASHES[@]}")" > "$ROOT/tmp/uv-requirements.txt"
  "$ROOT/uv-venv/bin/python" -m pip install --quiet --disable-pip-version-check --only-binary :all: \
    --require-hashes --requirement "$ROOT/tmp/uv-requirements.txt"
  ln -sf "$ROOT/uv-venv/bin/uv" "$ROOT/bin/uv"
fi

# The demonstration data and videos of the repository are in Git LFS; the evaluation needs none of them.
if [[ "$(git -C "$CLONE" rev-parse HEAD 2>/dev/null)" != "$ISAAC_GR00T_COMMIT" ]]; then
  rm -rf "$CLONE"
  GIT_LFS_SKIP_SMUDGE=1 git clone --quiet --filter=blob:none https://github.com/NVIDIA/Isaac-GR00T.git "$CLONE"
  GIT_LFS_SKIP_SMUDGE=1 git -C "$CLONE" -c advice.detachedHead=false checkout --quiet "$ISAAC_GR00T_COMMIT"
fi
GIT_LFS_SKIP_SMUDGE=1 git -C "$CLONE" submodule update --quiet --init external_dependencies/LIBERO
if [[ "$(git -C "$CLONE/external_dependencies/LIBERO" rev-parse HEAD)" != "$LIBERO_COMMIT" ]]; then
  echo "the LIBERO submodule is not at $LIBERO_COMMIT" >&2
  exit 2
fi

# NVIDIA's script, unchanged. It recreates its environment on every run, so it runs only when that is not in place.
# constraints.txt reaches each of its installs through UV_CONSTRAINT.
if [[ ! -f "$ROOT/.simulator-installed" ]] || ! "$VENV/bin/python" -c 'import gr00t, libero, robosuite, zmq' 2>/dev/null
then
  rm -f "$ROOT/.simulator-installed"
  (cd "$CLONE" && UV_CONSTRAINT="$HERE/constraints.txt" bash gr00t/eval/sim/LIBERO/setup_libero.sh)
  touch "$ROOT/.simulator-installed"
fi
if ! diff <(grep -v '^#' "$HERE/installed.txt") \
    <(VIRTUAL_ENV="$VENV" "$ROOT/bin/uv" pip freeze 2>/dev/null | grep -v '^-e '); then
  echo "the simulator's packages differ from installed.txt (lines above: < pinned, > installed)" >&2
  rm -f "$ROOT/.simulator-installed"  # a run after a fix of constraints.txt installs the environment again
  exit 2
fi

if [[ "$POLICY" == --policy ]]; then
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
