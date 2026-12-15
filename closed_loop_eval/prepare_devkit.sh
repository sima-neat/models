#!/usr/bin/env bash
# Prepare a shared CI DevKit for one closed-loop accuracy run of a compiled policy, as the GPU-to-DevKit link's
# devkit_setup. Part of a throwaway branch that is never merged.
#
# Usage: closed_loop_eval/prepare_devkit.sh <model_id> <build_profile> <catalog_branch> <catalog_revision> \
#          <deployment_manifest_sha256> [<limit>]
#
# Runs in the link's checkout of this repository, which devkit_command later runs in too. Each step prints its time
# and stops the setup with a message that names it, so a failure keeps the GPU machine from starting:
#   1. checks the checkout, the NVMe, the platform version and the Core pin, and removes what an earlier run of this
#      script left on the DevKit;
#   2. installs the registry's tooling into a scratch folder on the NVMe;
#   3. checks the episode manifest committed under closed_loop_eval/dataset against its SHA-256;
#   4. stages the build from the staging registry's catalog of <catalog_branch> at <catalog_revision> with the
#      registry's own stage-registry-build, checks it is the candidate whose deployment manifest has the given
#      SHA-256, and downloads every file with download-build, which checks each file's SHA-256 and size;
#   5. installs Neat Core with the registry's ensure-neat-core, from the branch package deps/manifest.json pins;
#   6. checks what is installed: Core and PyNeat of the pinned tag, LLiMa of the same branch, the EV74 firmware of the
#      installed Kernels package selected and running, and the Preproc ABI the policies need;
#   7. loads the policy and answers one blank request, so a policy the runtime refuses fails here;
#   8. writes _closed_loop/serve.env for devkit_command and _closed_loop/results/devkit-setup.json.
#
# What stays on the DevKit: Neat Core, as the registry's own DevKit job leaves it; the next registry job installs its
# own pinned Core again. The package and the tooling stay in WORK_DIR until devkit_command ends, which removes it; a
# failed setup removes it at once, and step 1 of the next run removes what a killed run left. _closed_loop holds only
# the evidence the link uploads, and the next job's checkout removes it.
# The setup reads only public endpoints and passes no credential on: it unsets the job token and the OIDC variables.

set -euo pipefail

if [[ $# -lt 5 || $# -gt 6 ]]; then
  echo "usage: $0 <model_id> <build_profile> <catalog_branch> <catalog_revision> <deployment_manifest_sha256> [<limit>]" >&2
  exit 2
fi
MODEL_ID="$1"
BUILD_PROFILE_ID="$2"
CATALOG_BRANCH="$3"
CATALOG_REVISION="$4"
DEPLOYMENT_MANIFEST_SHA256="$5"
LIMIT="${6:-}"

# Nothing here needs the job token or OIDC, and no program this script starts may see them.
unset GH_TOKEN GITHUB_TOKEN ACTIONS_ID_TOKEN_REQUEST_URL ACTIONS_ID_TOKEN_REQUEST_TOKEN

REPOSITORY="$PWD"
NVME_MOUNT=/media/nvme
WORK_PREFIX="$NVME_MOUNT/neat-tests/closed-loop-eval-"
WORK_DIR="${WORK_PREFIX}${GITHUB_RUN_ID:-local}-${GITHUB_RUN_ATTEMPT:-1}-$MODEL_ID"
STATE_DIR="$REPOSITORY/_closed_loop"
RESULTS_DIR="$STATE_DIR/results"
PYNEAT_PYTHON="${PYNEAT_PYTHON:-$HOME/pyneat/bin/python}"
# The staging registry's public read API: the try branches' catalogs and their candidates live in staging.
REGISTRY_READ_URL=https://models-registry.stg.neat.sima.ai
# The Preproc descriptor ABI whose exact resize the policies' cameras need; an older runtime refuses them at load.
PREPROC_ABI=9
# The EV74 image Core's installer selects from the installed Kernels firmware package.
FIRMWARE_SELECTOR=sima-neat-native-cvu-fw

STEP="start"
STEP_STARTED=$SECONDS
SETUP_STARTED=$SECONDS
STEP_TIMES=()

fail() {
  echo "::error::prepare_devkit ($MODEL_ID): $*" >&2
  exit 1
}

begin() {
  STEP="$1"
  STEP_STARTED=$SECONDS
  echo "::group::$STEP"
}

end() {
  local seconds=$((SECONDS - STEP_STARTED))
  echo "::endgroup::"
  echo "prepare_devkit: $STEP took $seconds s"
  STEP_TIMES+=("$STEP=$seconds")
}

on_exit() {
  local status=$?
  if (( status != 0 )); then
    echo "::endgroup::"
    echo "::error::prepare_devkit ($MODEL_ID): step '$STEP' failed (exit $status) after $((SECONDS - SETUP_STARTED)) s;" \
      "the GPU machine is not started"
    rm -rf -- "$WORK_DIR" "$STATE_DIR/serve.env"
  fi
}
trap on_exit EXIT

registry() {
  "$REGISTRY_PYTHON" -m model_registry "$@"
}

# ---------------------------------------------------------------------------------------------------------------
begin "1. Check the DevKit and remove an earlier run's files"
[[ -f "$REPOSITORY/deps/manifest.json" && -f "$REPOSITORY/models/$MODEL_ID/scripts/accuracy.py" ]] ||
  fail "run this from the repository's root; models/$MODEL_ID/scripts/accuracy.py is missing"
[[ "$DEPLOYMENT_MANIFEST_SHA256" =~ ^[0-9a-f]{64}$ ]] || fail "the deployment manifest SHA-256 must be 64 hex digits"
[[ -z "$LIMIT" || "$LIMIT" =~ ^[1-9][0-9]*$ ]] || fail "the episode limit must be empty or a positive whole number"
mountpoint -q "$NVME_MOUNT" || fail "$NVME_MOUNT is not mounted; this script keeps the package off the root filesystem"
read -r platform core_target < <(python3 - "$REPOSITORY/deps/manifest.json" <<'PY'
import json, sys
manifest = json.load(open(sys.argv[1], encoding="utf-8"))
print(manifest["platform-version"], manifest["neat-core"]["install_target"])
PY
)
actual_platform="$(awk -F= '/^[[:space:]]*DISTRO_VERSION[[:space:]]*=/ {gsub(/[[:space:]]/, "", $2); print $2; exit}' \
  /etc/buildinfo 2>/dev/null || true)"
[[ "$actual_platform" == "$platform" ]] ||
  fail "this DevKit runs platform '${actual_platform:-unknown}', deps/manifest.json pins $platform"
if [[ ! "$core_target" =~ ^core@([A-Za-z0-9._/-]+):([0-9a-f]{12})$ ]]; then
  fail "deps/manifest.json neat-core.install_target is '$core_target': fill in the 12-digit Core tag of the branch" \
    "package, core@<branch>:<first 12 digits of the Core commit>"
fi
CORE_BRANCH="${BASH_REMATCH[1]}"
CORE_TAG="${BASH_REMATCH[2]}"
echo "Core pin: $CORE_BRANCH at $CORE_TAG; platform $actual_platform; runner ${RUNNER_NAME:-unknown}"
# Only this script's own folders: the prefix is fixed, and the DevKit runs one job at a time.
rm -rf -- "$WORK_PREFIX"* "$STATE_DIR"
mkdir -p "$WORK_DIR" "$RESULTS_DIR"
python3 -c 'import ensurepip' 2>/dev/null || sudo -n apt-get install -y python3-venv
end

# ---------------------------------------------------------------------------------------------------------------
begin "2. Install the registry tooling"
python3 -m venv "$WORK_DIR/registry-venv"
REGISTRY_PYTHON="$WORK_DIR/registry-venv/bin/python"
# pip builds the package in the checkout; remove what the build leaves there so the checkout stays clean.
"$REGISTRY_PYTHON" -m pip install --quiet --disable-pip-version-check "$REPOSITORY"
rm -rf -- "$REPOSITORY/build" "$REPOSITORY"/tools/*.egg-info
end

# ---------------------------------------------------------------------------------------------------------------
begin "3. Check the episode manifest"
pin="$(registry devkit-accuracy-datasets "$REPOSITORY/models/$MODEL_ID" --build-profile "$BUILD_PROFILE_ID")"
[[ -n "$pin" && "$pin" != *$'\n'* ]] || fail "$MODEL_ID/$BUILD_PROFILE_ID must declare exactly one accuracy dataset"
read -r DATASET_NAME SAMPLES < <("$REGISTRY_PYTHON" -c '
import json, sys
pin = json.loads(sys.argv[1])
print(pin["name"], pin.get("samples", ""))' "$pin")
DATASET_DIR="$REPOSITORY/closed_loop_eval/dataset/$DATASET_NAME"
"$REGISTRY_PYTHON" - "$REPOSITORY/closed_loop_eval/models.json" "$DATASET_NAME" "$DATASET_DIR" <<'PY'
import hashlib, json, sys
from pathlib import Path
table, name, folder = json.load(open(sys.argv[1], encoding="utf-8")), sys.argv[2], Path(sys.argv[3])
expected = {"manifest.json": next(host["manifest_sha256"] for host in table["hosts"].values() if host["dataset"] == name),
            "LICENSE": table["license_sha256"]}
for file, sha256 in expected.items():
    actual = hashlib.sha256((folder / file).read_bytes()).hexdigest()
    if actual != sha256:
        raise SystemExit(f"{folder / file}: SHA-256 {actual}, expected {sha256}")
    print(f"{name}/{file}: SHA-256 {actual} as pinned")
PY
end

# ---------------------------------------------------------------------------------------------------------------
begin "4. Fetch the package from the staging candidate"
COMPILED_DIR="$WORK_DIR/compiled"
registry stage-registry-build --repository "$REPOSITORY" --output-dir "$COMPILED_DIR" --api-url "$REGISTRY_READ_URL" \
  --branch "$CATALOG_BRANCH" --catalog-revision "$CATALOG_REVISION" --model-id "$MODEL_ID" \
  --build-profile-id "$BUILD_PROFILE_ID" --compile-invocation-id "$BUILD_PROFILE_ID"
"$REGISTRY_PYTHON" - "$COMPILED_DIR/$MODEL_ID/$BUILD_PROFILE_ID" "$DEPLOYMENT_MANIFEST_SHA256" <<'PY'
import json, sys
from pathlib import Path
profile, expected = Path(sys.argv[1]), sys.argv[2]
outputs = json.loads((profile / "compile-outputs.json").read_text())["outputs"]
found = [output["artifact_sha256"] for output in outputs]
if found != [expected]:
    raise SystemExit(f"the catalog selects deployment manifest {found}, not the candidate's {expected}")
files = json.loads((profile / "build-files.json").read_text())["files"]
print(f"Candidate deployment manifest {expected}: {len(files)} files, {sum(f['size_bytes'] for f in files)} bytes")
PY
registry download-build "$COMPILED_DIR" --model "$MODEL_ID" --build-profile "$BUILD_PROFILE_ID"
# The same lookups run_model_accuracy.sh makes: the deployment folder, and the runtime files when the model has any.
listed="$(registry model-component-artifacts "$COMPILED_DIR" --repository "$REPOSITORY" --model "$MODEL_ID" \
  --build-profile "$BUILD_PROFILE_ID")"
first="${listed%%$'\n'*}"
DEPLOYMENT="$(dirname "${first#*=}")/deployment"
[[ -d "$DEPLOYMENT" ]] || fail "the package has no deployment folder at $DEPLOYMENT"
runtime_dir="$(registry model-runtime-directory "$COMPILED_DIR" --model "$MODEL_ID" --build-profile "$BUILD_PROFILE_ID")"
end

# ---------------------------------------------------------------------------------------------------------------
begin "5. Install Neat Core"
# sima-cli downloads the Core bundle into the working folder: a scratch folder, not the checkout.
mkdir -p "$WORK_DIR/core-bundle"
(cd "$WORK_DIR/core-bundle" &&
  SIMA_CLI_CHECK_FOR_UPDATE=0 "$REGISTRY_PYTHON" -m model_registry ensure-neat-core --repository "$REPOSITORY" \
    --environment production)
rm -rf -- "$WORK_DIR/core-bundle"
end

# ---------------------------------------------------------------------------------------------------------------
begin "6. Verify Core, LLiMa, the EV74 firmware and the Preproc ABI"
"$REGISTRY_PYTHON" - "$CORE_BRANCH" "$CORE_TAG" "$PYNEAT_PYTHON" "$FIRMWARE_SELECTOR" "$PREPROC_ABI" \
  "$RESULTS_DIR/devkit-setup.json" "$MODEL_ID" "$BUILD_PROFILE_ID" "$DEPLOYMENT_MANIFEST_SHA256" <<'PY'
import hashlib, json, os, re, subprocess, sys
from pathlib import Path

branch, tag, pyneat_python, selector, abi, output, model, profile, manifest = sys.argv[1:]
slug = re.sub(r"[^A-Za-z0-9]+", "-", branch)
problems = []


def run(*command):
    return subprocess.run(command, check=True, capture_output=True, text=True, timeout=60).stdout.strip()


def normal(value):
    return re.sub(r"[^A-Za-z0-9]+", "-", value)


packages = {}
for line in run("dpkg-query", "-W", "-f", "${Package}\t${Version}\t${db:Status-Abbrev}\n").splitlines():
    name, version, status = (line.split("\t") + ["", ""])[:3]
    if status.startswith("ii"):
        packages[name] = version

pyneat = run(pyneat_python, "-c", "import pyneat; print(pyneat.__version__)")
core = packages.get("sima-neat", "")
for label, version in (("PyNeat", pyneat), ("sima-neat", core)):
    if not normal(version).endswith(f"{slug}-{tag}"):
        problems.append(f"{label} is {version or 'missing'}, expected Core {branch} at {tag}")

llima = packages.get("sima-lmm-core", "")
match = re.search(re.escape(slug) + r"\.([0-9a-f]{7,40})", llima)
if not match:
    problems.append(f"sima-lmm-core is {llima or 'missing'}, expected LLiMa of branch {branch}")

firmware = {"package": packages.get("simaai-kernels-firmware", "")}
try:
    remoteprocs = [path for path in Path("/sys/class/remoteproc").glob("remoteproc*")
                   if (path / "name").read_text().strip() == "ev74"]
    if len(remoteprocs) != 1:
        raise OSError(f"found {len(remoteprocs)} EV74 remoteprocs, expected one")
    firmware["selected"] = (remoteprocs[0] / "firmware").read_text().strip()
    firmware["state"] = (remoteprocs[0] / "state").read_text().strip()
    if firmware["selected"] != selector or firmware["state"] != "running":
        problems.append(f"EV74 runs {firmware['selected']} ({firmware['state']}), expected {selector} running")
    # The selected image must be the installed package's file, unchanged: dpkg records its MD5.
    image = Path("/lib/firmware", selector).resolve(strict=True)
    content = image.read_bytes()
    firmware["image_sha256"] = hashlib.sha256(content).hexdigest()
    names = {str(image).lstrip("/"), str(image).removeprefix("/usr").lstrip("/")}
    sums = [path for path in Path("/var/lib/dpkg/info").glob("simaai-kernels-firmware*.md5sums")]
    recorded = {line.split(None, 1)[1].strip(): line.split(None, 1)[0]
                for path in sums for line in path.read_text().splitlines() if line.strip()}
    recorded = {name.removeprefix("usr/"): md5 for name, md5 in recorded.items()}
    md5 = next((recorded[name.removeprefix("usr/")] for name in names if name.removeprefix("usr/") in recorded), None)
    if md5 is None:
        problems.append(f"the EV74 image {image} is not a file of simaai-kernels-firmware")
    elif md5 != hashlib.md5(content).hexdigest():
        problems.append(f"the EV74 image {image} differs from the installed simaai-kernels-firmware package")
except OSError as error:
    problems.append(f"cannot check the EV74 firmware: {error}")

header = Path("/usr/include/simaai/kernels/ev74/preproc.h")
found = re.search(r"abi_version\s*=\s*(\d+)", header.read_text()) if header.is_file() else None
preproc_abi = int(found.group(1)) if found else None
if preproc_abi != int(abi):
    problems.append(f"the installed Kernels speak Preproc ABI {preproc_abi}, the policies need {abi}")

record = {
    "model": model, "build_profile": profile, "deployment_manifest_sha256": manifest,
    "runner": os.environ.get("RUNNER_NAME", ""),
    "core": {"branch": branch, "tag": tag, "pyneat": pyneat, "sima-neat": core},
    "llima": {"sima-lmm-core": llima, "commit": match.group(1) if match else None},
    "kernels": {"simaai-kernels-dev": packages.get("simaai-kernels-dev", ""), "preproc_abi": preproc_abi},
    "runner_package": packages.get("simaai-runner", ""), "scheduler": packages.get("simaai-scheduler", ""),
    "firmware": firmware,
}
Path(output).write_text(json.dumps(record, indent=1) + "\n")
print(json.dumps(record, indent=1))
if problems:
    raise SystemExit("; ".join(problems))
PY
end

# ---------------------------------------------------------------------------------------------------------------
begin "7. Load the policy and answer one blank request"
PYTHONPATH="$REPOSITORY/tools" PYTHONDONTWRITEBYTECODE=1 "$PYNEAT_PYTHON" - \
  "$REPOSITORY/models/$MODEL_ID/scripts/accuracy.py" "$DEPLOYMENT" "$DATASET_DIR/manifest.json" <<'PY'
import importlib.util, json, sys, time
from pathlib import Path

import numpy as np

script, deployment, manifest = sys.argv[1:]
spec = importlib.util.spec_from_file_location("accuracy", script)
accuracy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(accuracy)
started = time.monotonic()
model = accuracy.load_model(Path(deployment))
loaded = time.monotonic()
instruction = json.loads(Path(manifest).read_text())["tasks"][0]["instruction"]
images = [np.zeros((*accuracy.IMAGE_SIZE, 3), dtype=np.uint8) for _ in accuracy.CAMERAS]
actions = accuracy.act(model, images, np.zeros(8, dtype=np.float32), instruction, accuracy.request_noise(0, 0))
print(json.dumps({"load_s": round(loaded - started, 1), "first_request_ms": round((time.monotonic() - loaded) * 1e3),
                  "actions": list(actions.shape)}))
PY
end

# ---------------------------------------------------------------------------------------------------------------
begin "8. Write the DevKit command's settings"
# Exactly the arguments run_model_accuracy.sh gives accuracy.py, with --limit when this run sets one.
ACCURACY_ARGS=(--deployment "$DEPLOYMENT" --dataset "$DATASET_NAME=$DATASET_DIR")
if [[ -n "$runtime_dir" ]]; then ACCURACY_ARGS+=(--resources "$runtime_dir"); fi
if [[ -n "$LIMIT" ]]; then
  ACCURACY_ARGS+=(--limit "$LIMIT")
elif [[ -n "$SAMPLES" ]]; then
  ACCURACY_ARGS+=(--limit "$SAMPLES")
fi
{
  declare -p WORK_DIR PYNEAT_PYTHON MODEL_ID
  declare -p ACCURACY_ARGS
} > "$STATE_DIR/serve.env"
echo "DevKit command: $PYNEAT_PYTHON models/$MODEL_ID/scripts/accuracy.py ${ACCURACY_ARGS[*]} --output _closed_loop/results"
end

"$REGISTRY_PYTHON" - "$RESULTS_DIR/devkit-setup.json" "${STEP_TIMES[@]}" <<'PY'
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
record = json.loads(path.read_text())
record["setup_seconds"] = {name: int(seconds) for name, seconds in (item.rsplit("=", 1) for item in sys.argv[2:])}
path.write_text(json.dumps(record, indent=1) + "\n")
PY
echo "prepare_devkit: ready after $((SECONDS - SETUP_STARTED)) s"
