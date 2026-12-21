# DETR3D VoVNet-99: local native-resolution recipe

This recipe starts from the **original complete ONNX**, `model/model.onnx`, with
six 928×1600 images, camera matrices and image dimensions. It derives every
component and the learned initial decoder state from that file. No previously
partitioned ONNX, compiled package or checkpoint is an input to surgery.

Catalog onboarding is pending approved model/dataset pins and nuScenes metric
registration. This directory deliberately lives outside `models/`; it changes
no catalog entry, shared lifecycle code or repository dependency pin. Catalog CI
does not select this local recipe; compile and run it with the commands below.

## Compile on the other machine

The ZIP contains the original ONNX, scripts, tests, helper packages, the separate
GridSample Kernels SDK and a prebuilt ARM64 application. Use the activated
Modalix Model Compiler 3.0.1.0 environment, matching `develop`'s compiler pin.
Python 3.11 or newer is required.
Nothing in this recipe installs or replaces Neat.

```bash
unzip detr3d-native-models-local-20261201.zip
cd detr3d-native-models-local
activate-model-compiler
export PYTHONPATH="$PWD/tools${PYTHONPATH:+:$PYTHONPATH}"
python -m pip install --no-deps -r scripts/requirements-compile.txt

# Inspect the derived graphs; no compiler is called.
python scripts/surgery.py --model model/model.onnx --output-dir parts

# Compile all 13 components from the original ONNX in one profile invocation.
python scripts/compile.py --model model/model.onnx \
  --build-profile w8a16_w16a16 --output-dir compiled
```

Use `--build-profile w16a16` for BF16 throughout. W8A16 uses INT8 weights and
BF16 activations in the backbone, with BF16 decoders. These profiles skip
activation calibration; they do not enable INT8 activations. Each component
compiles in a fresh process, and its archive must contain one MLA segment plus
EV74 boundary adapters, with no A65/ARM fallback. Failure leaves `INCOMPLETE`
and produces no successful compile manifest.

For detailed compiler logs, set `GITHUB_ACTIONS=true`. Keep the log from the
compile machine. Compilation and placement of these newly extracted graphs
are **not yet verified**: no MLA compilation was performed while preparing
this bundle. Earlier packages are not substituted for the new build.

`compiled/compile-outputs.json` lists all 13 packages and their SHA-256 values.
Keep `initial_query.bin`, `initial_references.bin` and `partitions.json` with
them; these are the runtime resources, not interchangeable checkpoint files.

## How Neat runs the graph

```mermaid
flowchart TD
  I[Six normalized native images and calibration] --> B[Neat camera_backbone runner: six batch-one calls]
  B --> F[Four retained FP32 feature levels]
  Q[Learned initial query from original ONNX] --> P[Neat pre_i runner]
  T[Learned initial references from original ONNX] --> G[A65 camera projection and reference logits]
  F --> S[A65 GridSample: four feature levels]
  G -->|grid| S
  G -->|mask| R[A65 masked weighted reduction]
  P -->|weights| R
  P -->|state| D[Neat post_i runner]
  S --> R
  R --> D
  G -->|reference logits| D
  D --> U[A65 reference refinement]
  D -->|Next layer query| P
  U -->|Next layer references, six total| G
  D --> O[Final logits and regression]
  U --> O
  O --> X[A65 top-300 box decode]
```

`scripts/native/detr3d_pipeline.cpp` owns one persistent `Model::Runner` for
each of the 13 components. This is explicit application orchestration through
Neat `Model::build`/`Runner::run`, with host work between runners; it is not a
single automatically compiled ONNX graph. MLA runs the neural components,
EV74 runs their packaged adapters, and A65 runs geometry, 24 GridSample calls,
ordered reduction, refinement and box decoding. The Python entrypoints run
on the DevKit and control the native worker and reporting.

The four input feature planes are 232×400, 116×200, 58×100 and 29×50 cells,
with 256 channels per camera. Each is sampled in every decoder layer.
Features are copied once per camera into reusable CPU buffers so the
backbone's depth-one output pool can progress; this preserves the existing
optimized application's memory policy. It does not eliminate that copy.

Core is the Models repository's pinned `core@v0.6.2`, not the former Core
GridSample branch. GridSample uses the separately supplied public Kernels
API, pinned in `recipe.json`. The installed SDK's ordinary Kernels package
does not contain that operator, so retain `deps/grid-sample-kernels` when
rebuilding the application:

```bash
KERNELS_PREFIX="$PWD/deps/grid-sample-kernels" \
  bash scripts/build_runtime.sh build
# Use build/detr3d_replay instead of bin/detr3d_replay below after rebuilding.
```

## Performance and accuracy on the DevKit

Copy the extracted bundle and `compiled/` to the DevKit. Use the installed
PyNeat environment and a user-provided original nuScenes mini dataset with
`v1.0-mini/*.json` and `samples/CAM_*/*.jpg`.

```bash
# Both commands read nuScenes scene metadata, so prepare dependencies first.
# On the Python 3.13 DevKit, prefer the ZIP's optional offline dependencies.
if [[ -d "$PWD/deps/accuracy-python313-aarch64/nuscenes" ]]; then
  DETR3D_SCORER_DEPS="$PWD/deps/accuracy-python313-aarch64"
else
  DETR3D_SCORER_DEPS="$PWD/accuracy-deps"
  ~/pyneat/bin/python -m pip install --no-deps --only-binary=:all: \
    --target "$DETR3D_SCORER_DEPS" -r scripts/requirements-accuracy.txt
fi
export PYTHONPATH="$DETR3D_SCORER_DEPS:$PWD/tools${PYTHONPATH:+:$PYTHONPATH}"
~/pyneat/bin/python scripts/run.py performance --compiled compiled \
  --runner bin/detr3d_replay --dataset /path/to/nuscenes-mini \
  --output results/performance

~/pyneat/bin/python scripts/run.py accuracy --compiled compiled \
  --runner bin/detr3d_replay --dataset /path/to/nuscenes-mini \
  --output results/accuracy --limit 81
```

`run.py` expands `compile-outputs.json` into the repeated `--mpk component=path`
arguments accepted directly by `performance.py` and `accuracy.py`. It checks
package hashes before execution. Both use a persistent native Neat pipeline;
accuracy streams one fixture at a time instead of retaining dataset tensors.

Performance measures **resident normalized tensors to decoded boxes**. It
includes application input/output copies, finite validation, MLA/EV74 calls
and A65 sampling/geometry/reduction. It excludes JPEG decoding, normalization,
fixture file I/O, overlays and network transport. Thus its FPS is serial
inference throughput, not the live visualization application's full latency.
The default is 1,000 scenes and at least 60 seconds after two warmup scenes;
`--frames 3 --min-duration-ms 0` is a short local trial. Output includes
`model-report.json`, Core's `benchmark-report.json`, per-component execution
plans/MLA statistics, raw `pipeline-timings.json` and `stage-means.json`.

Accuracy writes official nuScenes predictions, `metrics_summary.json`, raw
native results and `accuracy.json` containing mAP, NDS and the evaluated tokens.
`--limit` selects a deterministic random subset, without changing the scorer's
metric calculations. The source checkpoint trained on trainval, including
mini; these are **deployment-regression scores, not held-out accuracy**.
Canonical catalog accuracy reporting remains pending nuScenes registration.

Keep `--no-deps` in the fallback installation above: it preserves PyNeat's
NumPy/OpenCV instead of trying to install NumPy 1.x on Python 3.13. The official scorer's synthetic
full/subset tests passed on the DevKit with its installed NumPy 2.2.4.

## Validation and packaging

The original-versus-partitioned FP32 replay passed on one real native scene
at `rtol=atol=1e-3`: maximum errors 0.0003214 for logits and 0.0004483 for box
predictions. See `validation/equivalence.json` in the ZIP. Application code
cross-built against the SDK Core 0.6.2 package; native finite/copy and ordered
reduction contracts passed on the DevKit. New MPK accuracy/performance remain
unverified until external compilation and board execution.

The new worker also reproduced all 300 detections of an earlier native
W8A16/BF16 scene exactly, using the existing packages. Its performance wrapper
saved the canonical model/Core reports, telemetry and MLA statistics for all
13 components. This validates the wrapper; it does not qualify the new graphs.

To repeat the graph check with a local camera/calibration manifest:

```bash
python scripts/validate.py --model model/model.onnx --parts parts \
  --inputs /path/to/inputs.json --output validation/equivalence.json
python -m pytest tests -q
```

From the Models checkout, recreate the ZIP with:

```bash
python local_recipes/detr3d_vovnet_99/scripts/pack.py \
  --model /path/to/original.onnx --kernel-sdk /path/to/kernels-prefix \
  --runner /path/to/detr3d_replay --equivalence-report /path/to/equivalence.json \
  --accuracy-deps /path/to/optional-python313-arm64-scorer-deps \
  --output /path/to/detr3d-native-models-local-20261201.zip
```

The ZIP has a per-file SHA-256 manifest and a checksum sidecar. Dataset images,
compiled models, private SDK libraries and credentials are not included.
