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
const PAPER = 'https://arxiv.org/abs/1512.03385';
const APPLICATION = 'https://developer.sima.ai/examples/classifier';
const HUGGING_FACE = 'https://huggingface.co/onnx-community/resnet-50-ONNX';
const RELEASE = 'https://github.com/owner/repo/releases/tag/v1.0.0';
const VERIFIED = 'integrity verified: file structure, checksum, and build provenance match.';

// Each model's original page and the validation result of each of its components.
const models = {
  resnet_50: {card: HUGGING_FACE, components: {model: {name: 'mpk-validation', status: 'passed'}}},
  yolo11n: {card: RELEASE, components: {model: {name: 'deployment-validation', status: 'passed'}}},
  // The browser links no source for a repository other than its own.
  plain_model: {repository: 'another/repository', components: {model: null}},
  both_passed: {components: {
    encoder: {name: 'mpk-validation', status: 'passed'}, decoder: {name: 'mpk-validation', status: 'passed'},
  }},
  one_failed: {components: {
    encoder: {name: 'mpk-validation', status: 'passed'}, decoder: {name: 'mpk-validation', status: 'failed'},
  }},
};
// resnet_50 and yolo11n both have an example application, so a page that mixes up the two files
// shows the wrong link.
const portalFiles = {
  'paper-links.json': {resnet_50: PAPER},
  'example-apps.json': {resnet_50: APPLICATION, yolo11n: APPLICATION},
};

function buildRun(modelId, componentId) {
  return {id: `${modelId}-${componentId}-build`, status: 'completed', run_type: 'model_compile', commit_sha: COMMIT,
    repository: models[modelId].repository ?? 'sima-neat/models', metadata: {
      model_id: modelId, build_profile_id: 'w8a8', component_id: componentId, compile_timing: {},
    }};
}

function responseBody(path) {
  const file = portalFiles[path.split('/').at(-1)];
  if (file) return file;
  const [, modelId, componentId, resource] = path.match(/\/v1\/runs\/(\w+)-(\w+)-build(?:\/([^/]+))?$/) || [];
  if (!modelId) return null;
  const {card, components} = models[modelId];
  if (!resource) return {run: buildRun(modelId, componentId), artifacts: [], inputs: []};
  if (resource === 'provenance') {
    return {inputs: card ? [{name: 'model.onnx', sha256: 'a'.repeat(64), metadata: {model_card: card}}] : [], artifacts: []};
  }
  if (resource === 'test-results') return {test_results: [components[componentId]].filter(Boolean)};
  return null;
}

globalThis.fetch = async (url) => {
  const body = responseBody(String(url));
  return {status: body ? 200 : 404, ok: Boolean(body), json: async () => body ?? {}, text: async () => ''};
};

const {state, elements} = await import(new URL('../../artifact-browser/state.js', import.meta.url));
const {loadVariant} = await import(new URL('../../artifact-browser/api.js', import.meta.url));
const {renderDetail} = await import(new URL('../../artifact-browser/model-view.js', import.meta.url));

// The model page is already the shown view, so rendering moves no focus or scroll position.
elements.workspace.dataset.view = 'model';
state.repository = {organization: 'sima-neat', name: 'models'};

async function openModel(modelId) {
  const builds = Object.keys(models[modelId].components).map((componentId) => {
    const run = buildRun(modelId, componentId);
    return {run_id: run.id, build_profile_id: 'w8a8', component_id: componentId, run};
  });
  state.catalogMode = 'models';
  state.models = [{model_id: modelId, display_name: modelId, benchmark_fingerprints: {}, categories: {}, builds}];
  const variant = await loadVariant(builds[0].run);
  renderDetail(variant);
  const page = elements['detail-pane'].innerHTML;
  const row = page.match(/<div class="detail-links">(.*?)<\/div>/)?.[1] ?? '';
  return {
    variant,
    page,
    row,
    links: [...row.matchAll(/<a [^>]*href="([^"]*)"[^>]*>([^<]*)<\/a>/g)].map(([, href, text]) => [text, href]),
    status: page.match(/<span class="mpk-validation-mark"[^>]*><span>✓<\/span>[^<]*<\/span>/)?.[0],
  };
}

test('a model with a paper links it from its page', async () => {
  const {variant, page} = await openModel('resnet_50');
  const link = page.match(/<a class="external-link"[^>]*>Paper ↗<\/a>/)?.[0];

  assert.equal(variant.paperUrl, PAPER);
  assert.ok(link.includes(`href="${PAPER}"`));
  assert.ok(link.includes('target="_blank"'));
  assert.ok(link.includes('data-tooltip="Open research paper or technical report"'));
});

test('a model without a paper shows no paper link', async () => {
  const {variant, page} = await openModel('yolo11n');

  assert.equal(variant.paperUrl, null);
  assert.ok(page.includes(APPLICATION));
  assert.ok(!page.includes('Paper ↗'));
});

test('every link names what it opens, in a fixed order and without an icon', async () => {
  const {row, links} = await openModel('resnet_50');

  assert.deepEqual(links, [
    ['Hugging Face ↗', HUGGING_FACE],
    ['Paper ↗', PAPER],
    ['GitHub ↗', `https://github.com/sima-neat/models/tree/${COMMIT}/models/resnet_50`],
    ['Example app ↗', APPLICATION],
  ]);
  assert.ok(!row.includes('<svg'));
  assert.equal(row.match(/class="external-link"/g).length, 4);
  assert.equal(row.match(/target="_blank" rel="noreferrer"/g).length, 4);
});

test('an original model outside Hugging Face reads Original model and names its site', async () => {
  const {row, links} = await openModel('yolo11n');

  assert.deepEqual(links[0], ['Original model ↗', RELEASE]);
  assert.ok(row.includes('aria-label="Open the original model on github.com"'));
});

test('a verified package says so in text and keeps the full explanation', async () => {
  const {row, status} = await openModel('resnet_50');

  assert.ok(status.endsWith('<span>✓</span>Package verified</span>'));
  assert.ok(status.includes(`aria-label="Package verified. MPK package ${VERIFIED}"`));
  assert.ok(status.includes(`data-tooltip="MPK package ${VERIFIED}"`));
  assert.ok(!row.includes('verified'));
});

test('a verified model folder says Deployment verified', async () => {
  const {status} = await openModel('yolo11n');

  assert.ok(status.endsWith('<span>✓</span>Deployment verified</span>'));
  assert.ok(status.includes(`aria-label="Deployment verified. Model deployment ${VERIFIED}"`));
});

test('a model without links or validation shows neither', async () => {
  const {page, status} = await openModel('plain_model');

  assert.equal(status, undefined);
  assert.ok(!page.includes('detail-links'));
});

test('a package is verified only when every component passed validation', async () => {
  const bothPassed = await openModel('both_passed');
  const oneFailed = await openModel('one_failed');

  assert.equal(bothPassed.variant.details.length, 2);
  assert.ok(bothPassed.status.endsWith('Package verified</span>'));
  assert.equal(oneFailed.variant.details.length, 2);
  assert.ok(!oneFailed.page.includes('Package verified'));
});
