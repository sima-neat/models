#!/usr/bin/env bash
# Install the LIBERO simulator host: LeRobot's evaluation loop, LIBERO, robosuite and MuJoCo, rendering on the GPU.
#
# Usage: setup.sh <directory>
#
# Needs an NVIDIA GPU with its driver loaded, Ubuntu with Python 3.12, and internet access to the Ubuntu archive,
# PyPI, download.pytorch.org and huggingface.co. It installs into <directory>: a virtual environment, the LIBERO
# scene assets at a pinned revision, LIBERO's configuration, and env.sh, which a shell sources before serve.py.
# Run it again at any time: each step skips what is already in place. Without sudo, it prints the system packages it
# needs and stops when one is missing.

set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 <directory>" >&2
  exit 2
fi
mkdir -p "$1"
ROOT="$(cd "$1" && pwd)"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$ROOT/venv"
# The LIBERO scenes and meshes, pinned by the dataset repository's commit.
ASSETS_REPOSITORY=lerobot/libero-assets
ASSETS_REVISION=0b3ea86be5fe169d0fd036ae63d1070ec09e90f6
# LIBERO's asset folder holds this many files when complete.
ASSET_FILES=580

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
# libnvidia-gl: the driver's own EGL and GL, at the loaded driver's version; libegl1, libopengl0, libgl1: the
# dispatch libraries MuJoCo loads; python3.12-venv: the virtual environment.
PACKAGES=("libnvidia-gl-$BRANCH$FLAVOUR" libegl1 libopengl0 libgl1 python3.12-venv)
missing=()
for package in "${PACKAGES[@]}"; do
  dpkg-query -W -f '${Status}' "$package" 2>/dev/null | grep -q 'install ok installed' || missing+=("$package")
done
if [[ ${#missing[@]} -gt 0 ]]; then
  if ! sudo -n true 2>/dev/null; then
    echo "missing system packages, which need root: ${missing[*]}" >&2
    echo "ask an administrator to install them with apt-get, libnvidia-gl at the driver's version $DRIVER," >&2
    echo "then run this script again; it needs no root for the rest" >&2
    exit 2
  fi
  sudo apt-get update -qq
  # A GL library of another version would not match the loaded kernel module.
  # An archive without the package leaves the version empty, which the check below names.
  gl_version="$( (apt-cache madison "libnvidia-gl-$BRANCH$FLAVOUR" 2>/dev/null || true) \
    | awk -v d="$DRIVER" '$3 ~ "^"d {print $3; exit}')"
  if [[ -z "$gl_version" ]]; then
    echo "no libnvidia-gl-$BRANCH$FLAVOUR package for driver $DRIVER" >&2
    exit 2
  fi
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
    "libnvidia-gl-$BRANCH$FLAVOUR=$gl_version" libegl1 libopengl0 libgl1 python3.12-venv
fi

export PIP_CACHE_DIR="$ROOT/cache/pip" HF_HOME="$ROOT/cache/huggingface" HF_HUB_DISABLE_TELEMETRY=1
[[ -x "$VENV/bin/python" ]] || python3.12 -m venv "$VENV"
"$VENV/bin/python" -m pip install --quiet --disable-pip-version-check pip==25.3
# The policy runs on the DevKit, so PyTorch's CPU build is enough; the simulator renders through EGL. PyTorch's index
# has the CPU build but not every pinned dependency, so PyPI serves the rest; the CPU build's local label ranks it
# above PyPI's build of the same version.
"$VENV/bin/python" -m pip install --quiet --disable-pip-version-check -c "$HERE/constraints.txt" \
  --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple torch torchvision
"$VENV/bin/python" -m pip install --quiet --disable-pip-version-check -c "$HERE/constraints.txt" \
  "lerobot[smolvla,libero]"
# LeRobot's opencv-python-headless and robosuite's opencv-python install the same cv2 folder, so the one pip installed
# last owns it, and a changed pin of either can leave the other's cv2, which serve refuses and pip, seeing both pins
# met, never replaces. Installing opencv-python again then gives the cv2 serve checks.
OPENCV="$(sed -n 's/^opencv-python==//p' "$HERE/constraints.txt")"
if [[ "$("$VENV/bin/python" -c 'import cv2; print(cv2.__version__)' 2>/dev/null || true)" != "${OPENCV%.*}" ]]; then
  "$VENV/bin/python" -m pip install --quiet --disable-pip-version-check --force-reinstall --no-deps \
    "opencv-python==$OPENCV"
fi

ASSETS="$("$VENV/bin/python" -c 'import importlib.util, os; print(os.path.join(os.path.dirname(
  importlib.util.find_spec("libero").origin), "libero", "assets"))')"
# The revision downloaded last, kept outside the asset folder that the manifest digests: a changed revision downloads
# again, which the count of files alone would skip.
ASSETS_DOWNLOADED="$ROOT/libero-assets.revision"
if [[ "$(find "$ASSETS" -type f 2>/dev/null | wc -l)" -lt "$ASSET_FILES" \
    || "$(cat "$ASSETS_DOWNLOADED" 2>/dev/null || true)" != "$ASSETS_REVISION" ]]; then
  "$VENV/bin/python" - "$ASSETS" "$ASSETS_REPOSITORY" "$ASSETS_REVISION" <<'PY'
import sys
from huggingface_hub import snapshot_download

snapshot_download(repo_id=sys.argv[2], repo_type="dataset", revision=sys.argv[3], local_dir=sys.argv[1])
PY
  rm -rf "$ASSETS/.cache"
  echo "$ASSETS_REVISION" > "$ASSETS_DOWNLOADED"
fi

cat > "$ROOT/env.sh" <<EOF
# Source before serve.py: the host's environment, MuJoCo rendering through the GPU's EGL, one thread per copy.
export HF_HOME=$ROOT/cache/huggingface HF_HUB_DISABLE_TELEMETRY=1 LIBERO_CONFIG_PATH=$ROOT/libero
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
. $VENV/bin/activate
EOF
# LIBERO asks for its paths on its first import unless its configuration exists.
mkdir -p "$ROOT/libero"
LIBERO_CONFIG_PATH="$ROOT/libero" "$VENV/bin/python" - <<'PY'
import importlib.util
import os

import yaml

root = os.path.join(os.path.dirname(importlib.util.find_spec("libero").origin), "libero")
path = os.path.join(os.environ["LIBERO_CONFIG_PATH"], "config.yaml")
if not os.path.exists(path):
    paths = {"benchmark_root": root, "bddl_files": f"{root}/bddl_files", "init_states": f"{root}/init_files",
             "datasets": f"{root}/../datasets", "assets": f"{root}/assets"}
    with open(path, "w") as file:
        yaml.safe_dump(paths, file)
PY
echo "installed; before serve.py run: . $ROOT/env.sh"
