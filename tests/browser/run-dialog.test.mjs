import assert from 'node:assert/strict';
import {test} from 'node:test';

// Enough of a page for the browser modules to load a model and render its page.
function fakeElement() {
  return {
    dataset: {}, hidden: false, innerHTML: '', textContent: '', value: '', checked: false,
    setAttribute() {}, removeAttribute() {}, querySelector: () => null, querySelectorAll: () => [],
    addEventListener() {}, focus() {},
  };
}
const pageElements = new Map();
globalThis.window = {};
globalThis.location = {search: ''};
globalThis.CSS = {escape: (value) => value};
globalThis.document = {
  documentElement: {dataset: {}},
  getElementById: (id) => pageElements.get(id) ?? pageElements.set(id, fakeElement()).get(id),
  querySelectorAll: () => [],
};

const COMMIT = '0123456789abcdef0123456789abcdef01234567';
const SCRIPTS = `https://github.com/sima-neat/models/blob/${COMMIT}/models`;
const GUIDES = 'https://github.com/sima-neat/models/blob/develop/docs';
const RUN = '~/pyneat/bin/python inference.py --model-package-dir';

function script(command, values, {requirements = false, opencv = false} = {}) {
  return {kind: 'script', command: `${RUN} ${command}`, arguments: values, requirements, opencv};
}
const image = {name: '--input', example: 'frame.jpg', help: 'one image file'};
const portalFiles = {
  'licenses.json': {open: {downloadable: true}, closed: {downloadable: false}},
  'inference-commands.json': {
    yolo26n: script('yolo26n --input frame.jpg', [image]),
    resnet_50: script('resnet_50 --input frame.jpg', [image], {requirements: true}),
    yolo_world_s: script('yolo_world_s --input frame.jpg', [image], {requirements: true, opencv: true}),
    superpoint: script('superpoint --input frame.jpg', [image]),
    lightglue_sima: {kind: 'matcher'},
    qwen3_vl_4b_instruct: {kind: 'llima', command: 'llima run "models/Qwen3-VL-4B Instruct"'},
  },
};

function buildRun(modelId) {
  return {id: `${modelId}-build`, status: 'completed', run_type: 'model_compile', commit_sha: COMMIT,
    git_ref: 'refs/heads/main', repository: 'sima-neat/models', metadata: {
      model_id: modelId, build_profile_id: 'w8a8', component_id: 'model', compile_timing: {},
    }};
}

const ZIP = {media_type: 'application/zip', metadata: {package_id: 'default'}};

// What the registry records about the package, or null when its run does not load.
let packageRecord;

function responseBody(path) {
  const file = portalFiles[path.split('/').at(-1)];
  if (file) return file;
  if (path.endsWith('-package')) {
    return packageRecord && {artifacts: [{artifact_type: 'model-package', name: 'package', ...packageRecord}]};
  }
  const [, modelId, resource] = path.match(/\/v1\/runs\/(\w+)-build(?:\/([^/]+))?$/) || [];
  if (!modelId) return null;
  if (!resource) return {run: buildRun(modelId), artifacts: [{artifact_type: 'model-pack', name: 'mpk'}], inputs: []};
  return resource === 'provenance' ? {inputs: [], artifacts: []} : {test_results: []};
}

globalThis.fetch = async (url) => {
  const body = responseBody(String(url));
  return {status: body ? 200 : 404, ok: Boolean(body), json: async () => body ?? {}, text: async () => ''};
};

const {state, elements} = await import(new URL('../../artifact-browser/state.js', import.meta.url));
const {loadVariant} = await import(new URL('../../artifact-browser/api.js', import.meta.url));
const {renderDetail} = await import(new URL('../../artifact-browser/model-view.js', import.meta.url));
const {showToast} = await import(new URL('../../artifact-browser/ui.js', import.meta.url));

// The model page is already the shown view, so rendering moves no focus or scroll position.
elements.workspace.dataset.view = 'model';
state.repository = {organization: 'sima-neat', name: 'models'};
state.catalogMode = 'models';

async function openModel(modelId, {license = 'open', packaged = true, record = ZIP} = {}) {
  const run = buildRun(modelId);
  packageRecord = record;
  state.variantCache.clear();
  state.models = [{
    model_id: modelId, display_name: `${modelId} name`, license: {spdx: license}, benchmark_fingerprints: {}, categories: {},
    builds: [{run_id: run.id, build_profile_id: 'w8a8', component_id: 'model', run}],
    // The developer view lists packages from their runs, without a package ID.
    packages: packaged ? [{run_id: `${modelId}-package`, build_profile_id: 'w8a8',
      component_run_ids: {model: run.id}}] : [],
  }];
  renderDetail(await loadVariant(run));
  const page = elements['detail-pane'].innerHTML;
  const dialog = page.match(/<dialog id="run-dialog".*?<\/dialog>/s)?.[0] ?? '';
  const unescape = (text) => text.replaceAll('&quot;', '"').replaceAll('&#39;', "'").replaceAll('&lt;', '<')
    .replaceAll('&gt;', '>').replaceAll('&amp;', '&');
  return {
    page,
    dialog,
    steps: [...dialog.matchAll(/<h3>(.*?)<\/h3>/g)].map((match) => match[1]),
    links: [...dialog.matchAll(/<a [^>]*href="([^"]*)"[^>]*>([^<]*)<\/a>/g)].map(([, href, text]) => [text, href]),
    copied: [...dialog.matchAll(/data-copy="([^"]*)"/g)].map((match) => unescape(match[1])),
    shown: [...dialog.matchAll(/<pre><code>(.*?)<\/code><\/pre>/gs)].map((match) => unescape(match[1])),
  };
}

test('a model with a script and a ZIP package shows four steps in a dialog', async () => {
  const {page, dialog, steps, links, copied, shown} = await openModel('yolo26n');

  assert.deepEqual(steps, ['Get the package', 'Get the script', 'Run it on the DevKit', 'Go further']);
  assert.deepEqual(links, [
    ['inference.py ↗', `${SCRIPTS}/yolo26n/scripts/inference.py`],
    ['Run inference on one image ↗', `${GUIDES}/getting-started.md#run-inference-on-one-image`],
  ]);
  assert.deepEqual(copied, ['unzip yolo26n_w8a8_default.zip -d yolo26n', `${RUN} yolo26n --input frame.jpg`]);
  assert.deepEqual(shown, copied);
  assert.ok(dialog.includes('data-download="package" data-run-id="yolo26n-package"'));
  assert.ok(dialog.includes('<code>--input frame.jpg</code>: one image file'));
  assert.match(dialog, /<h2 [^>]*>[^<]*yolo26n name<\/h2>/);
  // One button opens the dialog, and the section navigation has no entry for it.
  assert.equal(page.match(/data-open-run-dialog/g).length, 1);
  assert.ok(!page.includes('data-scroll-to="run'));
});

test('a script with its own packages installs them before it runs', async () => {
  const {links, copied} = await openModel('resnet_50');

  assert.deepEqual(links[1],
    ['requirements-performance.txt ↗', `${SCRIPTS}/resnet_50/scripts/requirements-performance.txt`]);
  assert.equal(copied.length, 3);
  assert.ok(copied[1].includes('-r requirements-performance.txt\nexport PYTHONPATH="$site${PYTHONPATH:+:$PYTHONPATH}"'));
  assert.equal(copied[2], `${RUN} resnet_50 --input frame.jpg`);
});

test('a script that imports OpenCV offers its install after the run command', async () => {
  const {copied} = await openModel('yolo_world_s');

  const run = copied.indexOf(`${RUN} yolo_world_s --input frame.jpg`);
  assert.equal(copied.length, run + 2);
  assert.ok(copied[run + 1].includes('opencv-python-headless'));
  // The packages installed before the run command stay on the path.
  assert.ok(copied[run + 1].includes('$PYTHONPATH'));
});

test('a license without downloads leads to the compile steps', async () => {
  const {dialog, links, copied} = await openModel('superpoint', {license: 'closed'});

  assert.deepEqual(links[0], ['Compile the model ↗', `${GUIDES}/getting-started.md#5-compile-the-model`]);
  assert.ok(!dialog.includes('data-download'));
  assert.deepEqual(copied, [`${RUN} superpoint --input frame.jpg`]);
});

test('a build without a package downloads its components and has no ZIP to unzip', async () => {
  const {dialog, copied} = await openModel('yolo26n', {packaged: false});

  assert.ok(dialog.includes('data-download-variant="yolo26n-build"'));
  assert.deepEqual(copied, [`${RUN} yolo26n --input frame.jpg`]);
});

test('an MPK package goes into the folder as it is', async () => {
  const {dialog, copied} = await openModel('yolo26n',
    {record: {media_type: 'application/gzip', metadata: {package_id: 'default'}}});

  assert.deepEqual(copied,
    ['mkdir yolo26n && mv yolo26n_w8a8_mpk.tar.gz yolo26n/', `${RUN} yolo26n --input frame.jpg`]);
  assert.ok(!/zip/i.test(dialog));
});

test('a ZIP without a recorded package ID gets a placeholder name in its command', async () => {
  const {page, copied} = await openModel('yolo26n', {record: {media_type: 'application/zip'}});

  assert.equal(copied[0], 'unzip <package>.zip -d yolo26n');
  assert.ok(!page.includes('undefined'));
});

test('a package whose record did not load gets no guessed command', async () => {
  const {page, copied} = await openModel('yolo26n', {record: null});

  assert.deepEqual(copied, [`${RUN} yolo26n --input frame.jpg`]);
  assert.ok(!page.includes('undefined'));
});

test('a matcher links the guide in place of a script and a command', async () => {
  const {steps, links, copied} = await openModel('lightglue_sima');

  assert.deepEqual(steps, ['Get the package', 'Run it on the DevKit']);
  assert.deepEqual(links, [['Match two images ↗', `${GUIDES}/getting-started.md#match-two-images`]]);
  assert.deepEqual(copied, []);
});

test('a language model downloads with sima-cli and runs with LLiMa', async () => {
  const {steps, links, copied} = await openModel('qwen3_vl_4b_instruct');

  assert.deepEqual(steps, ['Get the package', 'Run it on the DevKit', 'Go further']);
  assert.match(copied[0], /^sima-cli models download --id qwen3_vl_4b_instruct --variant w8a8/);
  assert.equal(copied[1], 'llima run "models/Qwen3-VL-4B Instruct"');
  assert.deepEqual(links,
    [['GenAI Model guide ↗', 'https://developer.sima.ai/software/develop-apps/development-workflow/genai-model']]);
});

test('a model without an entry has no dialog or button', async () => {
  const {page} = await openModel('whisper_small');

  assert.ok(page.includes('id="components-section"'));
  assert.ok(!page.includes('run-dialog'));
  assert.ok(!page.includes('Run the model'));
});

test('a message appears inside the topmost open dialog, or on the page when none is open', (t) => {
  t.mock.timers.enable({apis: ['setTimeout']});
  const container = () => ({append(child) { child.parentElement = this; }});
  const [body, runDialog, downloadDialog] = [container(), container(), container()];
  const region = Object.assign(elements['toast-region'], container());
  let open = [];
  t.mock.method(document, 'querySelectorAll', () => open);
  document.body = body;
  document.createElement = fakeElement;

  for (const [dialogs, host] of [[[runDialog], runDialog], [[runDialog, downloadDialog], downloadDialog], [[], body]]) {
    open = dialogs;
    showToast('Copied');
    assert.equal(region.parentElement, host);
  }
});
