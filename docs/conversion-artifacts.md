# Converted ONNX artifacts

This page describes how a model's official checkpoint becomes the ONNX files that
`compile.py` and the host [baseline](local-accuracy-development.md#baseline) read. Look here
when you write a conversion or change one. To run an existing conversion, follow [Getting
started](getting-started.md#4-convert-the-checkpoint-to-onnx).

Models with an upstream checkpoint can use this declaration:

```yaml
conversion:
  source:
    uri: hf://models/owner/repository@0123456789012345678901234567890123456789/model.pt
    sha256: <upstream checksum>
    size_bytes: <upstream size>
compilation:
  format: onnx
  source: conversion
```

The checkpoint is a pinned Hugging Face file or, as a fallback, a file on
another approved host, such as a release file of a public GitHub repository.
[Pin every input](adding-a-model.md#3-pin-every-input) lists the approved forms.

`scripts/convert.py` is the one script that makes the official model ready for the
compiler. It exports the model, rewrites it with `scripts/surgery.py` when the compiler
needs a rewrite, checks the graphs, and writes the files `compile.py` and the
application read. `compile.py` compiles the graphs as they are.

## What `convert.py` exports

`convert.py` exports the official model as it is: its forward pass at the input shape
the package ships, from the model's input to the final outputs the package keeps. It may
simplify the ONNX with `onnxsim.simplify`, including constant folding, when that keeps
the same inputs, outputs, and computation.

Every model exports at one ONNX opset, which
[`deps/manifest.json`](../deps/manifest.json) sets as `onnx.opset`. The export passes
`onnx_opset_version()` from `model_registry.dependencies`, and `validate_export` checks
the written file with `require_onnx_opset_version(model)`. A `surgery.py` that exports
a graph does the same.

Every other change made for the compiler belongs in `surgery.py`, even one that leaves
the results exactly the same. That includes a cut: an export that ends at an inner
tensor, such as the raw heads before the official decode step, or one that starts after
an official step. This split keeps the export comparable with the official model.

Run conversion through `convert.py`. It imports `prepare_model` from `surgery.py`.
CLIP ViT-B/16 and SigLIP 2 also let maintainers run `surgery.py` separately to
regenerate test inputs. Conversion needs no separate surgery command.

`convert.py` calls `prepare_model` in one of two orders:

- When surgery edits an ONNX graph, `convert.py` exports to a temporary directory,
  checks the export's interface, and passes the export to `prepare_model`.
  [`yolo26n`](../models/yolo26n/scripts/convert.py) cuts its graph at the raw heads, and
  [`rf_detr_nano`](../models/rf_detr_nano/scripts/convert.py) splits its graph into a
  backbone and a decoder.
- When surgery rewrites the model in PyTorch, `convert.py` passes the checkpoint to
  `prepare_model`, which rewrites the model and exports the graphs, as in
  [`nemotron_3_5_asr_streaming_0_6b_80ms`](../models/nemotron_3_5_asr_streaming_0_6b_80ms/scripts/convert.py).

When the official model is already an ONNX graph that needs a rewrite,
`conversion.source` pins that graph and `surgery.py` rewrites it. Nothing is
exported, so the published graph keeps the official opset.
[`vit_b_16`](../models/vit_b_16/scripts/convert.py) fuses its attention projections
this way. An official ONNX that compiles as it is needs no conversion: pin it under
`compilation.source`, as [`resnet_50`](../models/resnet_50/model.yaml) does.

Use the files in `--output-dir` only if the conversion command succeeded. Some
converters, including [ResNet-18](../models/resnet_18/scripts/convert.py), write
the graph there before checking it. If the command fails, discard its outputs
and retry in a new directory. CI publishes nothing when conversion fails.

## What a conversion check proves

A numerical check compares a converted graph with a reference on the same seeded inputs.
It establishes agreement only for the outputs and inputs it tests. To check a rewrite,
the reference must compute the expected outputs independently of that rewrite.

- [YOLO-World](../models/yolo_world_s/scripts/surgery.py) compares its ONNX graphs with
  the rewritten PyTorch modules it exported. This checks the export. A mistake in the
  rewrite can affect both sides and pass the check.
- [Nemotron](../models/nemotron_3_5_asr_streaming_0_6b_80ms/scripts/convert.py) compares
  the converted encoder with the official streaming encoder over consecutive chunks.
  Its [build tests](../models/nemotron_3_5_asr_streaming_0_6b_80ms/tests/build/test_compile.py)
  compare the predictor and joiner on a small, randomly initialized model. The conversion
  does not run that comparison on the pinned checkpoint.

Read the converter's last line for the check it ran and the first output path.
When writing a converter, name the reference and the outputs you compared.

## What to keep in Git

Keep upstream pins and exporter dependencies in Git. Do not copy the output URL,
checksum, size, or run ID into `model.yaml`. The folder identifies the model and
the conversion produces `model.onnx`, unless `conversion.outputs` names other
files. Direct file and file-set sources continue to work.

## Publish other files

To publish several graphs, or files that only the official model can produce and that
the compile or the application reads, list the files under `conversion.outputs`.
[`supertonic_3`](../models/supertonic_3/model.yaml) publishes the graph of each model
component and the runtime data its rewrite moved to the host:

```yaml
conversion:
  source:
    repository: Supertone/supertonic-3
    revision: <commit>
    main_file: onnx/vector_estimator.onnx
    files:
      onnx/vector_estimator.onnx: {sha256: <upstream checksum>, size_bytes: <upstream size>}
      onnx/vocoder.onnx: {sha256: <upstream checksum>, size_bytes: <upstream size>}
  outputs: [vector_estimator.onnx, vocoder.onnx, supertonic_runtime_data.npz]
compilation:
  format: onnx
  source: conversion
  components: [vector_estimator, vocoder]
```

Each name is a file name you choose, without a folder. The first name ends in `.onnx`.
The others end in `.onnx`, `.json`, `.npy`, or `.npz`, and none is `manifest.json`,
which names the published bundle's own manifest. A file the package ships that only
the official model can produce, such as a tokenizer or a token table, is a conversion
output under the name the package ships it with. The default is `[model.onnx]`, so a
model with one graph leaves the field out.

Use `conversion_outputs()` in `convert.py` and build tests to read the declared
names in order. Pass one `--model` per output to `compile.py` in any order.
`parse_arguments` checks the file names and returns the paths in `conversion.outputs`
order. For example, Supertonic uses each path by position.

```python
from model_utils.compile import parse_arguments
from model_registry.conversion import conversion_outputs

# convert.py
output_files = [output_dir / name for name in conversion_outputs(MODEL_DIR)]
for derived_file, output_file in zip(derived_files, output_files, strict=True):
    shutil.move(derived_file, output_file)

# compile.py
arguments = parse_arguments(__doc__, MODEL_DIR)
estimator_graph, vocoder_graph, runtime_data = arguments.models
```

When renaming an output, update `conversion.outputs` and every script or test
that uses the old name. For example, [CLIP's converter](../models/clip_vit_b_16/scripts/convert.py)
copies `tokenizer.json` from the checkpoint. Its `compile.py` packages the file
under that name, and `inference.py` opens it by name. Keep the upstream file name
when changing only the output name. Run the conversion again after a rename.

A published graph does not depend on a build profile. When a build profile needs a
structurally different graph, the conversion publishes both, and `compile.py` picks
one from the profile's parameters.
[`depth_anything_v2_small`](../models/depth_anything_v2_small/model.yaml) publishes
`model.onnx` and `model_batched.onnx` this way.

A model whose graph surgery runs in PyTorch publishes the graphs `surgery.py` exports
with the files its application reads.
[`nemotron_3_5_asr_streaming_0_6b_80ms`](../models/nemotron_3_5_asr_streaming_0_6b_80ms/model.yaml)
publishes:

```yaml
outputs: [model.onnx, predictor.onnx, joiner.onnx, tokenizer.json, processor_config.json, frontend.npz, runtime_config.json]
```

Its encoder keeps its weights in `model.onnx.ext`. The conversion publishes that file
with `model.onnx`, because ONNX loads external data from beside the graph. Besides the
declared outputs, only such an external-data file reaches `--output-dir`.

Convert fails when a listed file is missing, and runs the ONNX checker on every
`.onnx` file. Nothing shared checks a `.json`, `.npy`, or `.npz` file, so the model's
conversion tests must do that. Their `converted` fixture is the first file, and the
others sit beside it.

## Publish a conversion

Running this workflow needs write access to the repository. From a fork, ask a maintainer
to run it.

Push your changes first so **Vulcan Model Convert** can check out the commit.
In **Actions**, run that workflow on your branch for each registry environment
that builds the model. Give it the model's ID and the environment, `staging` or
`production`.

The workflow installs the model's exporter requirements and runs `convert.py` and the
model's conversion tests. It then publishes the declared outputs, with any external
tensor files the ONNX files reference. A failed or skipped conversion test publishes
nothing.

A conversion belongs to the environment it ran in. To move a pinned model to
`compilation.source: conversion`, run Convert in each environment that builds the
model, then change the source.

CI resolves `compilation.source: conversion` to the latest published conversion that
matches the model's current conversion inputs. When none matches, CI stops with
`<model-id>: no matching validated conversion; run Vulcan Model Convert first`. Rerun
the failed workflow after Convert publishes the matching conversion.

The compile fingerprint uses the content of the converted files, so editing `convert.py`
or `requirements-convert.txt` recompiles nothing when the published bytes stay
identical. Some exporters include a timestamp, so two equivalent graphs can still have
different file hashes. Changes to `surgery.py` or `utils/surgery_helpers.py` also affect
compilation directly.

### When to run Convert again

Run **Vulcan Model Convert** again after changing anything that can change the
converted files:

- the checkpoint pin under `conversion.source`, or `conversion.outputs`
- `scripts/convert.py`, or a module that `convert.py` imports from `scripts/`,
  such as `surgery.py`, `utils/surgery_helpers.py` or `utils/convert_helpers.py`, directly or through
  another such module
- `scripts/requirements-convert.txt` or `scripts/requirements-convert-nodeps.txt`
- `tools/model_utils/convert.py` for recipes that import it
- a data file that an older model still keeps under `scripts/`. New models
  [add none](adding-a-model.md#2-create-the-directory). Other stages’ helpers and
  the empty `utils/__init__.py` stay outside conversion.
- the ONNX opset, `onnx.opset` in `deps/manifest.json`, which changes every
  conversion-backed model at once
- the model ID, which is its folder name: a renamed or copied model folder has
  no conversion until Convert runs for it, and the orchestrator cannot plan the
  branch before that

Three files never count, wherever they sit: `requirements-compile.txt`,
`requirements-accuracy.txt`, and `requirements-performance.txt`.

Everything else leaves the conversion valid, including tests,
compile and benchmark code, and the taxonomy. A changed conversion test runs the
next time Convert runs.

The checkpoint must match its pinned SHA-256 wherever you fetch it.
When other shared tooling changes the output, such as a new Python version in
`scripts/run_model_conversion.sh` or a new bundle layout, raise
`FINGERPRINT_VERSION` in `tools/model_registry/conversion.py` in the same change.
Every conversion-backed model then needs Convert again.

Leave a successful conversion alone. A repeated Convert whose output bytes differ
recompiles that model on every branch.

Import helpers with an `import` statement, such as `import surgery`,
`from surgery import prepare_model` or `from utils import convert_helpers`. The check
reads those statements, relative ones included, but does not detect a module that
`convert.py` loads dynamically, such as through `importlib`, so a change to that module
does not ask for a new conversion. Pin exporter requirements too. The check does not
track the packages they pull in indirectly.
