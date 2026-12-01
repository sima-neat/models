import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {test} from 'node:test';

// Enough of a page for the model page's modules to load, in the default developer view.
globalThis.window = {MODEL_REGISTRY_CONFIG: {repository: {organization: 'sima-neat', name: 'models'}}};
globalThis.location = {search: ''};
globalThis.document = {documentElement: {dataset: {}}, getElementById: () => null};

const {customerPerformanceReport, readPerformance} = await import(
  new URL('../../artifact-browser/model-report.js', import.meta.url));
const {performanceSummary} = await import(new URL('../../artifact-browser/performance-section.js', import.meta.url));
const {matchMlaStages} = await import(new URL('../../artifact-browser/mla-utilization.js', import.meta.url));
const {componentPanels, humanize} = await import(new URL('../../artifact-browser/page-parts.js', import.meta.url));

// The model page's Performance section, as model-view.js builds it, with the sections after the summary left out.
const modelView = readFileSync(new URL('../../artifact-browser/model-view.js', import.meta.url), 'utf8');
const sectionStart = modelView.indexOf('function modelPerformance(');
const modelPerformance = new Function('readPerformance', 'pipelineOrder', 'humanize', 'componentPanels',
  'performanceSummary', 'layerAnalysisSection', 'renderMlaUtilization', 'mlaStageSimulation', 'componentPrecisions',
  'executionGraphSection',
  `return (${modelView.slice(sectionStart, modelView.indexOf('\nfunction componentPrecisions(', sectionStart))}\n);`)(
  readPerformance, () => null, humanize, componentPanels, performanceSummary, () => '', () => '', () => null,
  () => ({}), () => '');

// The ResNet-50 report the preview starts from, with yolo26n w8a8's DevKit readings at 1 GHz: one MLA stage whose
// tile.lat mean is 782 µs and api.lat mean 836 µs, and its end-to-end latency and throughput.
const fixture = () => JSON.parse(readFileSync(
  new URL('../../artifact-browser/fixtures/model-report-performance.json', import.meta.url), 'utf8'));
const run = {id: 'run-1', metadata: {model_id: 'yolo26n', build_profile_id: 'w8a8', stage: 'performance'}};
const stage = (index, latency, mlaOnly) => ({stage_index: index, latency_us: latency,
  ...(mlaOnly === undefined ? {} : {mla_only_latency_us: mlaOnly})});

function report(stagesByComponent, {batch = 1, scope = 'model'} = {}) {
  const template = fixture();
  const metrics = {...template.metrics, latency_avg_ms: 3.94, latency_p50_ms: 3.93, latency_p95_ms: 4.1,
    latency_p99_ms: 4.2, throughput_fps: 1181};
  const plan = {...template.components.model.execution_plan, model: {...template.components.model.execution_plan.model, batch}};
  const component = (stages) => ({execution_plan: plan, mla_layer_stats: {status: 'ok', layers: []},
    mla_stage_stats: {status: 'ok', stages},
    ...(scope === 'components' ? {metrics, telemetry: template.telemetry, workload: 'one image'} : {})});
  const components = Object.fromEntries(Object.entries(stagesByComponent).map(([id, stages]) => [id, component(stages)]));
  if (scope === 'components') return {...template, scope, metrics: undefined, telemetry: undefined, components};
  return {...template, metrics, components};
}

const read = (value) => readPerformance({run, parameters: {}, report: value}).value;
const tiles = (html) => [...html.matchAll(/<div class="kpi"><span>([^<]+)/g)].map(([, label]) => label);
const performanceCard = (html) => html.slice(html.indexOf('<h4>'), html.indexOf('</table>'));

test('a component sums its MLA stages and derives its rate from its batch', () => {
  assert.deepEqual(read(report({model: [stage(0, 782, 836)]})).components[0].mlaOnlyLatency,
    {ms: 0.836, inferencesPerSecond: 1000 / 0.836});
  const twoStages = read(report({model: [stage(0, 300, 336), stage(2, 450, 500)]}, {batch: 4})).components[0];
  assert.deepEqual(twoStages.mlaOnlyLatency, {ms: 0.836, inferencesPerSecond: 4000 / 0.836});
});

test('a component without a positive MLA-only latency on every stage, or without a batch, has none', () => {
  assert.equal(read(report({model: [stage(0, 0, 0), stage(2, 0, 0)]})).components[0].mlaOnlyLatency, null);
  assert.equal(read(report({model: [stage(0, 782, 836), stage(2, 0, 0)]})).components[0].mlaOnlyLatency, null);
  const unbatched = report({model: [stage(0, 782, 836)]});
  delete unbatched.components.model.execution_plan.model.batch;
  assert.equal(read(unbatched).components[0].mlaOnlyLatency, null);

  const html = performanceSummary(read(report({model: [stage(0, 0, 0)]})), run, 'yolo26n');
  assert.deepEqual(tiles(html), ['Throughput', 'Average latency', 'SoC power', 'Inferences/Watt']);
  assert.doesNotMatch(html, /Infinity|NaN/);
  assert.doesNotMatch(performanceSummary(read(unbatched), run, 'yolo26n'), /MLA-only|NaN/);
});

test('a component with an MLA stage that lacks the field, or no profiled stages, has no MLA-only latency', () => {
  assert.equal(read(report({model: [stage(0, 300, 336), stage(2, 450)]})).components[0].mlaOnlyLatency, null);
  assert.equal(read(report({model: [stage(0, 782)]})).components[0].mlaOnlyLatency, null);
  const unprofiled = report({model: []});
  unprofiled.components.model.mla_stage_stats = {status: 'mla-rt not found', stages: []};
  assert.equal(read(unprofiled).components[0].mlaOnlyLatency, null);
});

test('the MLA-only latency takes the SoC power tile and gets its own Performance rows', () => {
  const html = performanceSummary(read(report({model: [stage(0, 782, 836)]})), run, 'yolo26n');

  assert.deepEqual(tiles(html), ['Throughput', 'Average latency', 'MLA-only latency', 'Inferences/Watt']);
  assert.match(html, /MLA-only latency<span class="info-mark"[^>]*data-tooltip="MLA only: mean time of one synchronous run/);
  assert.match(html, /<strong>0\.84<small>ms<\/small><\/strong>/);
  const card = performanceCard(html);
  assert.deepEqual([...card.matchAll(/<th scope="row">([^<]+)/g)].map(([, label]) => label),
    ['Throughput', 'Latency', 'MLA-only latency', 'MLA-only throughput']);
  assert.match(card, /<td>3\.94 \/ 3\.93 \/ 4\.10 \/ 4\.20<small>ms<\/small><\/td>/);
  assert.match(card, /MLA-only latency<span class="qualifier">\(mean\)<\/span><span class="info-mark"[^>]*>i<\/span><\/th><td>0\.84<small>ms<\/small><\/td>/);
  assert.match(card, /MLA-only throughput<span class="qualifier">\(synchronous\)<\/span><span class="info-mark"[^>]*>i<\/span><\/th><td>1196<small>inferences\/s<\/small><\/td>/);
  // The latency row leaves the rate to its own row, which says why the end-to-end throughput can be higher.
  const [latencyInfo, rateInfo] = [...card.matchAll(/MLA-only [^<]+<span class="qualifier">[^<]+<\/span><span class="info-mark"[^>]*data-tooltip="([^"]+)"/g)]
    .map(([, text]) => text);
  assert.doesNotMatch(latencyInfo, /inferences/i);
  assert.match(rateInfo, /one synchronous run after another, derived from the MLA-only latency\./);
  assert.match(rateInfo, /The end-to-end Throughput keeps several inputs in flight, so it can be higher\./);
});

test('the end-to-end tiles and rows say they cover the whole execution graph', () => {
  const html = performanceSummary(read(report({model: [stage(0, 782, 836)]})), run, 'yolo26n');
  const tooltips = [...html.matchAll(/data-tooltip="([^"]+)"/g)].map(([, text]) => text);

  const endToEnd = tooltips.filter((text) => text.startsWith('End to end: '));
  assert.equal(endToEnd.length, 4);
  assert.ok(endToEnd.every((text) => text.includes('over the whole execution graph, from input to result')));
  assert.equal(endToEnd.filter((text) => text.includes('The Execution Graph below shows the stages it covers.')).length, 2);
  assert.ok(endToEnd.some((text) => text.includes('mean: the average time.') && text.includes('p99: 99% are faster.')));
});

test('a report without the MLA-only latency shows the SoC power tile and no MLA-only row', () => {
  const html = performanceSummary(read(report({model: [stage(0, 782)]})), run, 'yolo26n');

  assert.deepEqual(tiles(html), ['Throughput', 'Average latency', 'SoC power', 'Inferences/Watt']);
  assert.doesNotMatch(html, /MLA-only/);
});

test('a model measured as a whole across several components keeps SoC power and lists each component', () => {
  const html = performanceSummary(read(report({backbone: [stage(0, 782, 836)], decoder: [stage(0, 400)]})), run, 'rf_detr_nano');

  assert.deepEqual(tiles(html), ['Throughput', 'Average latency', 'SoC power', 'Inferences/Watt']);
  const card = performanceCard(html);
  const heading = (name, qualifier) => `<tr><th scope="row">${name}<span class="qualifier">\\(${qualifier}\\)<\\/span><span class="info-mark"[^>]*>i<\\/span><\\/th><td><\\/td><\\/tr>`;
  const component = (name, cell) => `<tr class="depth-1"><th scope="row">${name}<\\/th><td>${cell}<\\/td><\\/tr>`;
  assert.match(card, new RegExp(heading('MLA-only latency', 'mean') + component('Backbone', '0\\.84<small>ms<\\/small>')
    + component('Decoder', '—') + heading('MLA-only throughput', 'synchronous')
    + component('Backbone', '1196<small>inferences\\/s<\\/small>') + component('Decoder', '—')));
});

test('independent components each show their own MLA-only latency tile', () => {
  const value = report({image_encoder: [stage(0, 782, 836)], text_encoder: [stage(0, 400)]}, {scope: 'components'});
  const variant = {performance: {run, report: value},
    details: ['image_encoder', 'text_encoder'].map((id) => ({summary: {run: {metadata: {component_id: id}}}}))};

  const html = modelPerformance(variant, 'clip');

  const [image, text] = html.split('<div data-component-panel="').slice(1);
  assert.deepEqual(tiles(image), ['Throughput', 'Average latency', 'MLA-only latency', 'Inferences/Watt']);
  assert.deepEqual(tiles(text), ['Throughput', 'Average latency', 'SoC power', 'Inferences/Watt']);
});

test('the CSV lists the MLA-only latency and its synchronous throughput with the performance readings', () => {
  const html = performanceSummary(read(report({model: [stage(0, 782, 836)]})), run, 'yolo26n');
  const csv = decodeURIComponent(/href="data:text\/csv;charset=utf-8,([^"]+)"/.exec(html)[1]);

  assert.match(csv, /\r\nPerformance,MLA-only latency \(mean\),0\.84,ms,,Sum of mla_only_latency_us over the MLA stages\r\n/);
  assert.match(csv, /\r\nPerformance,MLA-only throughput \(synchronous\),1196,inferences\/s,,Derived from the MLA-only latency/);
});

test('the customer report keeps the MLA-only latency', () => {
  const value = report({model: [stage(0, 782, 836)]});

  assert.deepEqual(customerPerformanceReport(value).components.model.mla_stage_stats,
    value.components.model.mla_stage_stats);
});

test('MLA Utilization keeps reading the MLA hardware time', () => {
  const stats = read(report({model: [stage(0, 782, 836)]})).components[0].mlaStageStats;
  const simulated = {status: 'ok', stages: [{stage_index: 0, effective_ops: 1, total_ops: 1, simulated_latency_us: 700}]};

  assert.equal(matchMlaStages(stats, simulated).stages[0].measuredUs, 782);
});
