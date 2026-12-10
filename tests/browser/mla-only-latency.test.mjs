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

test('the accelerator-only latency sums the MLA stages and the throughput divides the batch by it', () => {
  const [component] = read(report({model: [stage(0, 300), stage(2, 482)]}, {batch: 4})).components;

  assert.deepEqual(component.mlaOnlyLatency, {ms: 0.782, inferencesPerSecond: 4000 / 0.782});
});

test('a component without a positive latency_us for every MLA stage shows SoC power and no accelerator-only rows', () => {
  for (const [name, value] of [
    ['status not ok', report({model: [stage(0, 782)]}, {status: 'not requested'})],
    ['no stages', report({model: []})],
    ['a zero latency_us', report({model: [stage(0, 782), stage(2, 0)]})],
    ['a missing latency_us', report({model: [stage(0, 782), {stage_index: 2}]})],
  ]) {
    const html = page(value);

    assert.equal(read(value).components[0].mlaOnlyLatency, null, name);
    assert.deepEqual(tiles(html), ['Pipeline throughput', 'Pipeline latency', 'SoC power', 'Inferences/Watt'], name);
    assert.doesNotMatch(html, /Accelerator-only/, name);
  }
});

test('a component without a batch shows the accelerator-only latency and no accelerator-only throughput', () => {
  const missing = report({model: [stage(0, 782)]});
  delete missing.components.model.execution_plan.model.batch;

  for (const value of [missing, report({model: [stage(0, 782)]}, {batch: 0})]) {
    const html = card(page(value));

    assert.equal(tiles(page(value))[2], 'Accelerator-only latency');
    assert.match(html, new RegExp(row('Accelerator-only latency', '<td>0\\.78<small>ms</small></td>')));
    assert.doesNotMatch(html, /Accelerator-only throughput/);
  }
});

test('the pipeline and the accelerator each have a throughput and a latency tile, and the card lists all four', () => {
  const html = page(report({model: [stage(0, 300), stage(2, 482)]}, {batch: 4}));
  const reading = (label) => html.match(new RegExp(`<div class="kpi"><span>${label}<span[^]*?<strong>([^<]+)<small>([^<]+)`)).slice(1).join(' ');

  assert.deepEqual(tiles(html), ['Pipeline throughput', 'Pipeline latency',
    'Accelerator-only throughput', 'Accelerator-only latency', 'SoC power', 'Inferences/Watt']);
  assert.equal(reading('Pipeline throughput'), '886.9 inferences/s');
  assert.equal(reading('Pipeline latency'), '2.41 ms');
  assert.equal(reading('Accelerator-only throughput'), '5115.1 inferences/s');
  assert.equal(reading('Accelerator-only latency'), '0.78 ms');
  assert.deepEqual(rowLabels(html),
    ['Pipeline throughput', 'Pipeline latency', 'Accelerator-only throughput', 'Accelerator-only latency']);
  assert.match(card(html), new RegExp(row('Accelerator-only throughput', '<td>5115\\.1<small>inferences/s</small></td></tr><tr><th scope="row">')
    + row('Accelerator-only latency', '<td>0\\.78<small>ms</small></td>')));
});

test('the CSV lists the pipeline and accelerator readings under the names the page uses', () => {
  const html = page(report({model: [stage(0, 300), stage(2, 482)]}, {batch: 4}));
  const csv = decodeURIComponent(html.match(/href="data:text\/csv;charset=utf-8,([^"]*)"/)[1]);

  for (const line of ['Performance,Pipeline throughput,886.9,inferences/s', 'Performance,Pipeline latency,2.41,ms',
    'Performance,Accelerator-only throughput,5115.1,inferences/s', 'Performance,Accelerator-only latency,0.78,ms']) {
    assert.ok(csv.includes(`\n${line},`), line);
  }
});

test('a model measured as a whole across several components keeps SoC power and lists each component', () => {
  const html = page(report({backbone: [stage(0, 782)], decoder: [stage(0, 0)]}));
  const component = (name, cell) => `<tr class="depth-1"><th scope="row">${name}</th><td>${cell}</td></tr>`;

  assert.deepEqual(tiles(html), ['Pipeline throughput', 'Pipeline latency', 'SoC power', 'Inferences/Watt']);
  assert.match(card(html), new RegExp(`${row('Accelerator-only throughput', '<td></td></tr>')}`
    + component('Backbone', '1278\\.8<small>inferences/s</small>') + component('Decoder', '—')
    + `<tr><th scope="row">${row('Accelerator-only latency', '<td></td></tr>')}`
    + component('Backbone', '0\\.78<small>ms</small>') + component('Decoder', '—')));
});
