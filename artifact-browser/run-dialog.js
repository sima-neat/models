// The Run the model dialog: the steps from the package to a first result on a DevKit.
import { packageFormat } from "./downloads.js";
import { icons, escapeHtml } from "./ui.js";

const GUIDES = "https://github.com/sima-neat/models/blob/develop/docs";
const GENAI_GUIDE = "https://developer.sima.ai/software/develop-apps/development-workflow/genai-model";

// docs/getting-started.md installs the packages of YOLO-World S the same way. A second install keeps the
// folder of the first on PYTHONPATH.
function installCommand(packages) {
  return `site=$(mktemp -d)
~/pyneat/bin/python -m pip install --no-deps --only-binary=:all: \\
  --target "$site" ${packages}
export PYTHONPATH="$site\${PYTHONPATH:+:$PYTHONPATH}"`;
}

function link(href, text) {
  return `<a class="external-link" href="${escapeHtml(href)}" target="_blank" rel="noreferrer">${text} ↗</a>`;
}

function commandBlock(command, name) {
  return `<div class="run-command"><pre><code>${escapeHtml(command)}</code></pre><button class="action-button" type="button" data-copy="${escapeHtml(command)}" aria-label="Copy the ${name} command">${icons.copy}<span>Copy</span></button></div>`;
}

// A language or vision-language model runs with LLiMa from the folder sima-cli downloads.
function llimaSteps(command, downloadCommand) {
  return [
    ["Get the package", `<p>Run this command on a Modalix DevKit.</p>${commandBlock(downloadCommand, "download")}`],
    ["Run it on the DevKit", `<p>Run this command in the same folder.</p>${commandBlock(command, "run")}`],
    ["Go further", `<p class="run-links">${link(GENAI_GUIDE, "GenAI Model guide")}</p>`],
  ];
}

// How the downloaded package becomes the folder inference.py reads: the file to copy and the step that fills
// the folder. The file names are the ones Download and sima-cli save.
function packageFile({ modelId, profile }, artifact) {
  const folder = `<code>${escapeHtml(modelId)}</code>`;
  // The package's record did not load, so its format is unknown.
  if (!artifact) {
    return { copied: "the package", step: `<p>Unzip a ZIP package into a folder named ${folder}. Move a <code>.tar.gz</code> package into that folder without extracting it.</p>` };
  }
  // The script looks for one *_mpk.tar.gz in the folder, and this package is that file.
  if (packageFormat(artifact) === "MPK") {
    return { copied: "the <code>.tar.gz</code> package", step: `<p>Move the package into its own folder. Do not extract it.</p>${commandBlock(`mkdir ${modelId} && mv ${modelId}_${profile}_mpk.tar.gz ${modelId}/`, "folder")}` };
  }
  const packageId = artifact.metadata?.package_id;
  const zip = packageId ? `${modelId}_${profile}_${packageId}.zip` : "<package>.zip";
  return { copied: "the ZIP", step: `<p>Unzip the package. Leave the <code>.tar.gz</code> files inside it compressed.${packageId ? "" : ` Replace <code>${escapeHtml(zip)}</code> with the name of the downloaded file.`}</p>${commandBlock(`unzip ${zip} -d ${modelId}`, "unzip")}` };
}

function packageStep(variant, { hasDownload, fullPackage }) {
  const folder = `<code>${escapeHtml(variant.modelId)}</code>`;
  if (!hasDownload) {
    return `<p>This model has no package to download. Compile it, then put the compiled files in a folder named ${folder}.</p>
      <p class="run-links">${link(`${GUIDES}/getting-started.md#5-compile-the-model`, "Compile the model")}${link(`${GUIDES}/local-development.md#prepare-a-local-build-for-inference`, "Prepare the folder")}</p>`;
  }
  const runId = escapeHtml(fullPackage?.run_id || variant.anchor.id);
  const download = fullPackage ? `data-download="package"` : `data-download-variant="${runId}"`;
  return `${fullPackage ? "" : `<p>Put the downloaded files, still compressed, in a folder named ${folder}.</p>`}
      <button class="action-button" type="button" ${download} data-run-id="${runId}">${icons.download}<span>Download</span></button>`;
}

function argumentRow({ name, example, help }) {
  const text = name === "--click" ? "a point (x y) on your object in the first frame, in pixels" : help;
  return `<li><code>${escapeHtml(`${name} ${example}`)}</code>: ${escapeHtml(text)}</li>`;
}

function scriptSteps({ command, arguments: values, requirements, opencv }, modelId, sourceUrl, pack) {
  const files = ["inference.py", ...(requirements ? ["requirements-performance.txt"] : [])];
  const copied = [pack ? pack.copied : `the <code>${escapeHtml(modelId)}</code> folder`, ...files.map((file) => `<code>${file}</code>`), "your input"];
  return [
    ["Get the script", `<p>Open ${requirements ? "each file" : "the file"} on GitHub and select <strong>Download raw file</strong>.</p>
      <p class="run-links">${files.map((file) => link(`${sourceUrl.replace("/tree/", "/blob/")}/scripts/${file}`, file)).join("")}</p>`],
    ["Run it on the DevKit", `<p>Copy ${new Intl.ListFormat("en").format(copied)} to one folder on a Modalix DevKit with PyNeat. Run the commands in that folder.</p>
      ${pack ? pack.step : ""}
      ${requirements ? `<p>Install the script's packages in a temporary folder. Keep the terminal open, because the next command uses the path this one sets.</p>${commandBlock(installCommand("-r requirements-performance.txt"), "install")}` : ""}
      <p>Replace the example values with your own:</p>
      <ul>${values.map(argumentRow).join("")}</ul>${commandBlock(command, "run")}
      ${opencv ? `<p>If the command stops with <code>No module named 'cv2'</code>, install OpenCV in a temporary folder. Then run the command again in the same terminal.</p>${commandBlock(installCommand("opencv-python-headless"), "OpenCV install")}` : ""}`],
    ["Go further", `<p>The guide explains the DevKit setup and the expected output.</p>
      <p class="run-links">${link(`${GUIDES}/getting-started.md#run-inference-on-one-image`, "Run inference on one image")}</p>`],
  ];
}

// `inference` is the model's entry in inference-commands.json. `hasDownload` says whether the page offers
// this variant's files.
export function runDialog(variant, { displayName, sourceUrl, downloadCommand, hasDownload, fullPackage, packageArtifact }) {
  const { modelId, inference } = variant;
  if (!inference) return "";
  let steps;
  if (inference.kind === "llima") {
    if (!hasDownload || !downloadCommand) return "";
    steps = llimaSteps(inference.command, downloadCommand);
  } else {
    if (inference.kind === "script" && !sourceUrl) return "";
    steps = [
      ["Get the package", packageStep(variant, { hasDownload, fullPackage })],
      ...(inference.kind === "matcher"
        ? [["Run it on the DevKit", `<p>This model matches the keypoints of a second model, so it needs both packages and both scripts.</p>
          <p class="run-links">${link(`${GUIDES}/getting-started.md#match-two-images`, "Match two images")}</p>`]]
        : scriptSteps(inference, modelId, sourceUrl,
          hasDownload && fullPackage ? packageFile(variant, packageArtifact) : null)),
    ];
  }
  return `<dialog id="run-dialog" class="download-dialog run-dialog" aria-labelledby="run-title">
    <form class="run-dialog-header" method="dialog"><h2 id="run-title">Run ${escapeHtml(displayName)}</h2><button class="download-cancel-button" autofocus>Close</button></form>
    <ol class="run-steps">${steps.map(([title, body], index) => `<li><span class="component-number" aria-hidden="true">${index + 1}</span><div><h3>${title}</h3>${body}</div></li>`).join("")}</ol>
  </dialog>`;
}
