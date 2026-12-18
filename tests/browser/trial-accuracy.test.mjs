import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {test} from 'node:test';

const trials = JSON.parse(readFileSync(new URL('../../artifact-browser/trial-accuracy.json', import.meta.url)));
const trial = trials.find((entry) => entry.model_id === 'openfly_v2');
const config = {environment: 'Staging', trialAccuracy: trials, repository: {organization: 'sima-neat', name: 'models'}};
globalThis.window = {MODEL_REGISTRY_CONFIG: config};
globalThis.document = {documentElement: {dataset: {}}, getElementById: () => null};
globalThis.location = {search: ''};
globalThis.fetch = async () => ({status: 404, ok: false, json: async () => ({})});

const {state} = await import('../../artifact-browser/state.js');
const {loadBenchmarkResults, variantCacheKey} = await import('../../artifact-browser/api.js');
const {accuracyPanel, accuracyHeadline} = await import('../../artifact-browser/accuracy-section.js');

const model = {
  model_id: trial.model_id,
  branch_deployments: Object.fromEntries(Object.entries(trial.profiles).map(([id, {manifest_digest}]) => [id, {manifest_digest}])),
  builds: [{build_profile_id: 'w8a16', run_id: 'current'}],
};
const anchor = {id: 'current', metadata: {model_id: model.model_id, build_profile_id: 'w8a16'}};
Object.assign(state, {catalogMode: 'models', models: [model], preferredBranch: trial.branch});

test('the full profile shows lab accuracy and separate published scores without a difference or a CI run', async () => {
  const result = await loadBenchmarkResults(model, 'w8a16');
  assert.equal(result.accuracy, null);
  const html = accuracyPanel({...result, profile: 'w8a16'}, model.model_id);
  assert.match(html, /id="accuracy-section"/);
  assert.match(html, /data-accuracy-dataset="openfly-v2-airsim18"/);
  assert.match(html, /59\.00%/);
  assert.match(html, /63\.25%/);
  assert.match(html, /51\.33%/);
  assert.match(html, /132\/200/);
  assert.match(html, /href="https:\/\/arxiv.org\/html\/2610.39287v3#S2.SS4"/);
  assert.doesNotMatch(html, /accuracy-difference|No accuracy result/);
  const headline = accuracyHeadline(result);
  assert.match(headline.label, /lab/i);
  assert.equal(headline.value, '59.00%');
  assert.ok(!headline.comparisonKey && !headline.reference);
});

test('the short profile has the paper, but no measured accuracy', async () => {
  const result = await loadBenchmarkResults(model, 'w8a16_it64');
  const html = accuracyPanel({...result, profile: 'w8a16_it64'}, model.model_id);
  assert.match(html, /No accuracy result/);
  assert.match(html, /51\.33%/);
  assert.doesNotMatch(html, /59\.00%|132\/200/);
  assert.equal(accuracyHeadline(result), null);
});

test('a new deployment, a selection, history, another branch and production never reuse a trial', async () => {
  const key = variantCacheKey(anchor);
  const check = async (candidate = model) => {
    const result = await loadBenchmarkResults(candidate, 'w8a16');
    assert.equal(accuracyPanel(result, candidate.model_id), '');
    assert.equal(accuracyHeadline(result), null);
  };
  await check({...model, branch_deployments: {w8a16: {manifest_digest: 'changed'}}});
  await check({...model, model_id: 'another'});
  for (const [field, value] of [['selection', {selection_id: 'release'}], ['catalogMode', 'runs'], ['preferredBranch', 'main']]) {
    const before = state[field];
    state[field] = value;
    await check();
    assert.notEqual(variantCacheKey(anchor), key);
    state[field] = before;
  }
  config.environment = 'Production';
  await check();
  config.environment = 'Staging';
});

test('a declared accuracy stage does not fall back to a lab score, even if no run resolved', async () => {
  const candidate = {...model, benchmark_fingerprints: {w8a16: {accuracy: 'pending'}}};
  const result = await loadBenchmarkResults(candidate, 'w8a16');
  assert.equal(accuracyHeadline(result), null);
  assert.doesNotMatch(accuracyPanel(result, model.model_id), /59\.00%/);
});
