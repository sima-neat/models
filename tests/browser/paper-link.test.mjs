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

const PAPER = 'https://arxiv.org/abs/1512.03385';
const APPLICATION = 'https://developer.sima.ai/examples/classifier';
// Both models have an example application, so a page that mixes up the two files shows the wrong link.
const portalFiles = {
  'paper-links.json': {resnet_50: PAPER},
  'example-apps.json': {resnet_50: APPLICATION, yolo11n: APPLICATION},
};

function buildRun(modelId) {
  return {id: `${modelId}-build`, status: 'completed', run_type: 'model_compile', metadata: {
    model_id: modelId, build_profile_id: 'w8a8', component_id: 'model', compile_timing: {},
  }};
}

globalThis.fetch = async (url) => {
  const path = String(url);
  const file = path.split('/').at(-1);
  const run = path.match(/\/v1\/runs\/([^/]+)-build$/);
  const body = portalFiles[file] ?? (run ? {run: buildRun(run[1]), artifacts: [], inputs: []}
    : path.endsWith('/provenance') ? {inputs: [], artifacts: []}
      : path.endsWith('/test-results') ? {test_results: []} : null);
  return {status: body ? 200 : 404, ok: Boolean(body), json: async () => body ?? {}, text: async () => ''};
};

const {state, elements} = await import(new URL('../../artifact-browser/state.js', import.meta.url));
const {loadVariant} = await import(new URL('../../artifact-browser/api.js', import.meta.url));
const {renderDetail} = await import(new URL('../../artifact-browser/model-view.js', import.meta.url));

// The model page is already the shown view, so rendering moves no focus or scroll position.
elements.workspace.dataset.view = 'model';

async function openModel(modelId) {
  const run = buildRun(modelId);
  state.catalogMode = 'models';
  state.models = [{model_id: modelId, display_name: modelId, benchmark_fingerprints: {}, categories: {},
    builds: [{run_id: run.id, build_profile_id: 'w8a8', component_id: 'model', run}]}];
  const variant = await loadVariant(run);
  renderDetail(variant);
  return {variant, page: elements['detail-pane'].innerHTML};
}

test('a model with a paper links it from its page', async () => {
  const {variant, page} = await openModel('resnet_50');
  const link = page.match(/<a class="paper-link"[^>]*>.*?<\/a>/)?.[0];

  assert.equal(variant.paperUrl, PAPER);
  assert.ok(link.includes(`href="${PAPER}"`));
  assert.ok(link.includes('target="_blank"'));
  assert.ok(link.includes('data-tooltip="Open research paper or technical report"'));
  assert.match(link, /<svg .*<\/svg>/);
});

test('a model without a paper shows no paper link', async () => {
  const {variant, page} = await openModel('yolo11n');

  assert.equal(variant.paperUrl, null);
  assert.ok(page.includes(APPLICATION));
  assert.ok(!page.includes('paper-link'));
});
