# Download a model with sima-cli

At the end of this page you have a model package on your machine, and you have read
its measured results in the terminal. Use it when you want a model from the
[Model Browser](https://developer.sima.ai/models/) without opening the browser.

The examples use RF-DETR Nano (`rf_detr_nano`) and its `w8a16_w16a16` variant. A
variant is one build profile of a model.

## Before you start

- `sima-cli` is installed and has the `models` commands of this page. The help of
  `models list` names `--select-branch`:

  ```bash
  sima-cli models list --help
  ```

- You need no account and no credentials. The commands read the public Model Registry.
- Choose a download folder outside any clone of this repository. This page uses
  `~/neat-models`. Without `--output`, both commands write to `models/<model id>/`
  under the current folder, which inside a clone is the model's source folder.

## Steps

1. Find the model. The command reads the Main catalog and opens a list of the models
   that match your words. The list does not ask where to save a download, so name
   the folder on this command.

   ```bash
   sima-cli models list -q rf_detr_nano --output ~/neat-models
   ```

   You see RF-DETR Nano (`rf_detr_nano`) with the number of its variants. Press Enter
   to select it, then select the variant.

2. Read the model card. It shows the model's details, the files of its package with
   their sizes and SHA-256 values, and its validation, accuracy, and benchmark results.
   For RF-DETR Nano, **Accuracy** lists the COCO scores and **Benchmark** lists
   throughput, latency, power, and memory on a Modalix DevKit. For an LLM or VLM,
   **Benchmark** lists time to first token, prefill speed, and decode speed for each
   prompt length.

3. Answer `y` at `Download this model artifact?` to download the package into
   `~/neat-models`. Answer `n` to leave.

4. To download without the list, name the model and the variant. Write the variant ID
   in lowercase.

   ```bash
   sima-cli models download --id rf_detr_nano --variant w8a16_w16a16 --output ~/neat-models
   ```

   The command creates `<model id>/<variant>/` under the `--output` folder and prints
   the path of the package, which ends in:

   ```text
   neat-models/rf_detr_nano/w8a16_w16a16/rf_detr_nano_w8a16_w16a16_default.zip
   ```

   The ZIP holds one MPK per model component, the model's license file, and any notice or
   credits file. A model packaged as a deployment folder, such as an LLM or a VLM,
   downloads as a folder of files instead of a ZIP.

## Use another branch

Both commands read the Main catalog. To read another branch, such as Develop, name it
with `--branch`:

```bash
sima-cli models list --branch develop
```

To choose the branch from a list, use `--select-branch`:

```bash
sima-cli models list --select-branch
```

To print the branches that have models:

```bash
sima-cli models branches
```

## If something fails

| Message | Cause | Fix |
|---|---|---|
| `Model 'lightstereo_s' is not downloadable: The LicenseRef-OpenStereo-Academic license does not permit redistribution.` | The model's license forbids redistribution. | Rebuild the model from its scripts. See [Getting started](getting-started.md). |
| `No completed model build found for model 'rf_detr_nano', variant 'W8A16_W16A16'.` | The model ID or the variant ID does not match a build on that branch. | Copy both IDs from `sima-cli models list`. Write the variant ID in lowercase. |
| `No published model catalog for branch 'my-branch'` | The branch has no catalog. | Run `sima-cli models branches` and choose a listed branch. |
| `Destination already exists: ... Use --force to replace it.` | You downloaded this package before. | Add `--force` to replace it, or use another `--output` folder. |
| `was blocked by the registry CDN (HTTP 403)` | The registry may be limiting your requests. | Wait a few minutes, then run the command again. |
| `Model selection requires an interactive terminal. Use --json to list models.` | `models list` ran without a terminal, for example in a script. | Add `--json` to print the list, then use `models download`. |

## Next

A model that downloads as a folder, such as an LLM or a VLM, runs from that folder. Copy
it to the DevKit's NVMe drive, for example under `/media/nvme/llima/models/`, and load it with the
[GenAI Model API](https://developer.sima.ai/software/develop-apps/development-workflow/genai-model).

To try RF-DETR Nano on a DevKit, collect what the script needs in one folder
outside the repository:

1. Unzip the package into its own folder. Keep both MPKs compressed and leave
   their filenames unchanged.

   ```bash
   mkdir -p ~/neat-models/try-rf-detr-nano && cd ~/neat-models/try-rf-detr-nano
   unzip ~/neat-models/rf_detr_nano/w8a16_w16a16/rf_detr_nano_w8a16_w16a16_default.zip -d rf_detr_nano
   ```

2. Download the matching `inference.py` into this folder. Open RF-DETR Nano in the
   [Model Browser](https://developer.sima.ai/models/) and follow the GitHub link in the
   page header. Copy the 40-character commit after `/tree/` in its address, and put it in
   place of `<commit>`. If you downloaded from another branch, take the script from that
   branch instead.

   ```bash
   commit="<commit>"
   curl -fL -o inference.py \
     "https://raw.githubusercontent.com/sima-neat/models/$commit/models/rf_detr_nano/scripts/inference.py"
   ```

   If `curl` reports error 404, that revision has no `inference.py` for the model.
   RF-DETR Nano needs no extra packages. For a model whose `scripts/` folder also holds
   `requirements-performance.txt`, download that file the same way. The
   [DevKit inference examples](getting-started.md#try-another-model) install it.
3. Copy the folder and an image to the DevKit. From that folder on the DevKit, run the
   script with PyNeat. It prints each detection with its COCO category ID, score and box
   in image pixels.

   ```bash
   ~/pyneat/bin/python inference.py --model-package-dir rf_detr_nano --input frame.jpg
   ```

For YOLO-World S, keep the `prompt_assets/` folder with the two archives.
It holds the tokenizer and the token embedding table used to prepare object names.

To rebuild a model from its scripts and measure it yourself, read
[Getting started](getting-started.md).
