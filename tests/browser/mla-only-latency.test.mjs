import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {test} from 'node:test';

globalThis.window = {MODEL_REGISTRY_CONFIG: {repository: {organization: 'sima-neat', name: 'models'}}};
globalThis.location = {search: ''};
globalThis.document = {documentElement: {dataset: {}}, getElementById: () => null};

const {readPerformance} = await import(new URL('../../artifact-browser/model-report.js', import.meta.url));
const {performanceSummary} = await import(new URL('../../artifact-browser/performance-section.js', import.meta.url));

const fixture = readFileSync(new URL('../../artifact-browser/fixtures/model-report-performance.json', import.meta.url), 'utf8');
const run = {id: 'run-1', metadata: {model_id: 'yolo26n', build_profile_id: 'w8a8', stage: 'performance'}};
const stage = (stage_index, latency_us) => ({stage_index, latency_us});

function report(stagesByComponent, {batch = 1, status = 'ok'} = {}) {
  const template = JSON.parse(fixture);
  const {model} = template.components;
  return {...template, components: Object.fromEntries(Object.entries(stagesByComponent).map(([id, stages]) => [id, {
    ...model,
    execution_plan: {...model.execution_plan, model: {...model.execution_plan.model, batch}},
    mla_stage_stats: {status, stages},
  }]))};
}

const read = (value) => readPerformance({run, parameters: {}, report: value}).value;
const page = (value) => performanceSummary(read(value), run, 'yolo26n');
const tiles = (html) => [...html.matchAll(/<div class="kpi"><span>([^<]+)/g)].map(([, label]) => label);
const card = (html) => html.slice(html.indexOf('<h4>'), html.indexOf('</table>'));
const rowLabels = (html) => [...card(html).matchAll(/<th scope="row">([^<]+)/g)].map(([, label]) => label);
const row = (label, cell) => `${label}<span class="qualifier">\\(mean\\)</span><span class="info-mark"[^>]*>i</span></th>${cell}`;

test('the MLA-only latency sums the MLA stages and the throughput divides the batch by it', () => {
  const [component] = read(report({model: [stage(0, 300), stage(2, 482)]}, {batch: 4})).components;

  assert.deepEqual(component.mlaOnlyLatency, {ms: 0.782, inferencesPerSecond: 4000 / 0.782});
});

test('a component without a positive latency_us for every MLA stage shows SoC power and no MLA-only rows', () => {
  for (const [name, value] of [
    ['status not ok', report({model: [stage(0, 782)]}, {status: 'not requested'})],
    ['no stages', report({model: []})],
    ['a zero latency_us', report({model: [stage(0, 782), stage(2, 0)]})],
    ['a missing latency_us', report({model: [stage(0, 782), {stage_index: 2}]})],
  ]) {
    const html = page(value);

    assert.equal(read(value).components[0].mlaOnlyLatency, null, name);
    assert.deepEqual(tiles(html), ['Throughput', 'Average latency', 'SoC power', 'Inferences/Watt'], name);
    assert.doesNotMatch(html, /MLA-only/, name);
  }
});

test('a component without a batch shows the MLA-only latency and no MLA-only throughput', () => {
  const missing = report({model: [stage(0, 782)]});
  delete missing.components.model.execution_plan.model.batch;

  for (const value of [missing, report({model: [stage(0, 782)]}, {batch: 0})]) {
    const html = card(page(value));

    assert.match(html, new RegExp(row('MLA-only latency', '<td>0\\.78<small>ms</small></td>')));
    assert.doesNotMatch(html, /MLA-only throughput/);
  }
});

test('one component shows the MLA-only latency tile in place of SoC power and both MLA-only rows', () => {
  const html = page(report({model: [stage(0, 300), stage(2, 482)]}, {batch: 4}));

  assert.deepEqual(tiles(html), ['Throughput', 'Average latency', 'MLA-only latency', 'Inferences/Watt']);
  assert.deepEqual(rowLabels(html), ['Throughput', 'Latency', 'MLA-only latency', 'MLA-only throughput']);
  assert.match(html, /MLA-only latency<span class="info-mark"[^>]*>i<\/span><\/span><strong>0\.78<small>ms<\/small>/);
  assert.match(card(html), new RegExp(row('MLA-only latency', '<td>0\\.78<small>ms</small></td></tr><tr><th scope="row">')
    + row('MLA-only throughput', '<td>5115\\.1<small>inferences/s</small></td>')));
});

test('a model measured as a whole across several components keeps SoC power and lists each component', () => {
  const html = page(report({backbone: [stage(0, 782)], decoder: [stage(0, 0)]}));
  const component = (name, cell) => `<tr class="depth-1"><th scope="row">${name}</th><td>${cell}</td></tr>`;

  assert.deepEqual(tiles(html), ['Throughput', 'Average latency', 'SoC power', 'Inferences/Watt']);
  assert.match(card(html), new RegExp(`${row('MLA-only latency', '<td></td></tr>')}`
    + component('Backbone', '0\\.78<small>ms</small>') + component('Decoder', '—')
    + `<tr><th scope="row">${row('MLA-only throughput', '<td></td></tr>')}`
    + component('Backbone', '1278\\.8<small>inferences/s</small>') + component('Decoder', '—')));
});
