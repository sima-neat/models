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

// The fields an MLA stage of a published report may hold, which every report already carries.
const STAGE_FIELDS = Object.keys(JSON.parse(readFileSync(new URL('../../schemas/model-report.schema.json', import.meta.url),
  'utf8')).$defs.mla_stage_stats.properties.stages.items.properties);

const LATENCY_INFO = 'MLA only: mean time the MLA spends executing the compiled model, over 200 consecutive runs. '
  + 'It excludes preprocessing, postprocessing, and runtime overhead.';
const THROUGHPUT_INFO = 'MLA only: inferences per second calculated as 1 / MLA-only latency. '
  + 'It excludes preprocessing, postprocessing, and runtime overhead.';

// The ResNet-50 report the preview starts from, with one MLA stage whose latency_us (mla-rt tile.lat) is 782 µs,
// as yolo26n w8a8 measured on a DevKit at 1 GHz, and illustrative end-to-end readings.
const fixture = () => JSON.parse(readFileSync(
  new URL('../../artifact-browser/fixtures/model-report-performance.json', import.meta.url), 'utf8'));
const run = {id: 'run-1', metadata: {model_id: 'yolo26n', build_profile_id: 'w8a8', stage: 'performance'}};
const stage = (index, latency) => ({stage_index: index, ...(latency === undefined ? {} : {latency_us: latency})});

function report(stagesByComponent, {batch = 1, scope = 'model', status = 'ok'} = {}) {
  const template = fixture();
  const metrics = {...template.metrics, latency_avg_ms: 3.94, latency_p50_ms: 3.93, latency_p95_ms: 4.1,
    latency_p99_ms: 4.2, throughput_fps: 1181};
  const plan = {...template.components.model.execution_plan, model: {...template.components.model.execution_plan.model, batch}};
  const component = (stages) => ({execution_plan: plan, mla_layer_stats: {status: 'ok', layers: []},
    mla_stage_stats: {status, stages},
    ...(scope === 'components' ? {metrics, telemetry: template.telemetry, workload: 'one image'} : {})});
  const components = Object.fromEntries(Object.entries(stagesByComponent).map(([id, stages]) => [id, component(stages)]));
  if (scope === 'components') return {...template, scope, metrics: undefined, telemetry: undefined, components};
  return {...template, metrics, components};
}

const read = (value) => readPerformance({run, parameters: {}, report: value}).value;
const mlaOnly = (value) => read(value).components[0].mlaOnlyLatency;
const tiles = (html) => [...html.matchAll(/<div class="kpi"><span>([^<]+)/g)].map(([, label]) => label);
const performanceCard = (html) => html.slice(html.indexOf('<h4>'), html.indexOf('</table>'));
const rowLabels = (html) => [...performanceCard(html).matchAll(/<th scope="row">([^<]+)/g)].map(([, label]) => label);
const csv = (html) => decodeURIComponent(/href="data:text\/csv;charset=utf-8,([^"]+)"/.exec(html)[1]);
const attribute = (text) => text.replaceAll('"', '&quot;');

test('a component sums the latency_us of its MLA stages and divides its batch by the sum', () => {
  assert.deepEqual(mlaOnly(report({model: [stage(0, 782)]})), {ms: 0.782, inferencesPerSecond: 1000 / 0.782});
  assert.deepEqual(mlaOnly(report({model: [stage(0, 300), stage(2, 482)]}, {batch: 4})),
    {ms: 0.782, inferencesPerSecond: 4000 / 0.782});
});

test('a component has no MLA-only latency unless its stage stats are ok and every stage took time', () => {
  assert.equal(mlaOnly(report({model: [stage(0, 782)]}, {status: 'mla-rt not found'})), null);
  assert.equal(mlaOnly(report({model: [stage(0, 782)]}, {status: 'not requested'})), null);
  assert.equal(mlaOnly(report({model: []})), null);
  assert.equal(mlaOnly(report({model: [stage(0, 782), stage(2, 0)]})), null);
  assert.equal(mlaOnly(report({model: [stage(0, 782), stage(2)]})), null);
  assert.equal(mlaOnly(report({model: [stage(0, 782), {stage_index: 2, latency_us: null}]})), null);
  const missing = report({model: []});
  delete missing.components.model.mla_stage_stats;
  assert.equal(mlaOnly(missing), null);
});

test('without a usable MLA-only latency the page keeps SoC power and draws no MLA-only row', () => {
  for (const value of [report({model: [stage(0, 0)]}), report({model: [stage(0, 782)]}, {status: 'not requested'})]) {
    const html = performanceSummary(read(value), run, 'yolo26n');

    assert.deepEqual(tiles(html), ['Throughput', 'Average latency', 'SoC power', 'Inferences/Watt']);
    assert.doesNotMatch(html, /MLA-only|Infinity|NaN/);
  }
});

test('a component without a batch has an MLA-only latency but no MLA-only throughput', () => {
  for (const batch of [undefined, 0, -1, Number.NaN]) {
    const value = report({model: [stage(0, 782)]}, {batch});
    if (batch === undefined) delete value.components.model.execution_plan.model.batch;
    assert.deepEqual(mlaOnly(value), {ms: 0.782, inferencesPerSecond: null});

    const html = performanceSummary(read(value), run, 'yolo26n');
    assert.deepEqual(tiles(html), ['Throughput', 'Average latency', 'MLA-only latency', 'Inferences/Watt']);
    assert.deepEqual(rowLabels(html), ['Throughput', 'Latency', 'MLA-only latency']);
    assert.doesNotMatch(csv(html), /MLA-only throughput/);
    assert.doesNotMatch(html, /Infinity|NaN/);
  }
});

test('the MLA-only latency takes the SoC power tile and gets its own Performance rows', () => {
  const html = performanceSummary(read(report({model: [stage(0, 782)]})), run, 'yolo26n');

  assert.deepEqual(tiles(html), ['Throughput', 'Average latency', 'MLA-only latency', 'Inferences/Watt']);
  assert.match(html, /MLA-only latency<span class="info-mark"[^>]*>i<\/span><\/span><strong>0\.78<small>ms<\/small><\/strong>/);
  assert.deepEqual(rowLabels(html), ['Throughput', 'Latency', 'MLA-only latency', 'MLA-only throughput']);
  const card = performanceCard(html);
  assert.match(card, /<td>3\.94 \/ 3\.93 \/ 4\.10 \/ 4\.20<small>ms<\/small><\/td>/);
  assert.match(card, /MLA-only latency<span class="qualifier">\(mean\)<\/span><span class="info-mark"[^>]*>i<\/span><\/th><td>0\.78<small>ms<\/small><\/td>/);
  assert.match(card, /MLA-only throughput<span class="qualifier">\(mean\)<\/span><span class="info-mark"[^>]*>i<\/span><\/th><td>1279<small>inferences\/s<\/small><\/td>/);
});

test('the MLA-only tile and rows say what the MLA alone measures', () => {
  const html = performanceSummary(read(report({model: [stage(0, 782)]})), run, 'yolo26n');
  const tooltip = (label) => new RegExp(`${label}(?:<span class="qualifier">[^<]+</span>)?<span class="info-mark"[^>]*`
    + `data-tooltip="([^"]+)"`, 'g');
  const tooltips = (label) => [...html.matchAll(tooltip(label))].map(([, text]) => text);

  assert.deepEqual(tooltips('MLA-only latency'), [attribute(LATENCY_INFO), attribute(LATENCY_INFO)]);
  assert.deepEqual(tooltips('MLA-only throughput'), [attribute(THROUGHPUT_INFO)]);
});

test('the end-to-end tiles and rows say they cover the whole execution graph', () => {
  const html = performanceSummary(read(report({model: [stage(0, 782)]})), run, 'yolo26n');
  const tooltips = [...html.matchAll(/data-tooltip="([^"]+)"/g)].map(([, text]) => text);

  const endToEnd = tooltips.filter((text) => text.startsWith('End to end: '));
  assert.equal(endToEnd.length, 4);
  assert.ok(endToEnd.every((text) => text.includes('over the whole execution graph, from input to result')));
  assert.equal(endToEnd.filter((text) => text.includes('The Execution Graph below shows the stages it covers.')).length, 2);
  assert.ok(endToEnd.some((text) => text.includes('mean: the average time.') && text.includes('p99: 99% are faster.')));
});

test('a report with only the fields every report already carries shows the MLA-only latency tile', () => {
  const value = report({model: [stage(0, 782)]});
  assert.deepEqual(STAGE_FIELDS, ['stage_index', 'latency_us']);
  assert.deepEqual(Object.keys(value.components.model.mla_stage_stats.stages[0]), STAGE_FIELDS);

  const html = performanceSummary(read(value), run, 'yolo26n');

  assert.deepEqual(tiles(html), ['Throughput', 'Average latency', 'MLA-only latency', 'Inferences/Watt']);
});

test('a model measured as a whole across several components keeps SoC power and lists each component', () => {
  const html = performanceSummary(read(report({backbone: [stage(0, 782)], decoder: [stage(0, 0)]})), run, 'rf_detr_nano');

  assert.deepEqual(tiles(html), ['Throughput', 'Average latency', 'SoC power', 'Inferences/Watt']);
  const heading = (name, qualifier = '') => `<tr><th scope="row">${name}${qualifier}<span class="info-mark"[^>]*>i<\\/span>`
    + '<\\/th><td><\\/td><\\/tr>';
  const component = (name, cell) => `<tr class="depth-1"><th scope="row">${name}<\\/th><td>${cell}<\\/td><\\/tr>`;
  assert.match(performanceCard(html), new RegExp(heading('MLA-only latency', '<span class="qualifier">\\(mean\\)<\\/span>')
    + component('Backbone', '0\\.78<small>ms<\\/small>') + component('Decoder', '—') + heading('MLA-only throughput', '<span class="qualifier">\\(mean\\)<\\/span>')
    + component('Backbone', '1279<small>inferences\\/s<\\/small>') + component('Decoder', '—')));
  const lines = csv(html).split('\r\n').filter((line) => line.includes('MLA-only'));
  assert.deepEqual(lines, [
    'Performance,"MLA-only latency (mean), Backbone",0.78,ms,,Sum of latency_us over the MLA stages in mla_stage_stats',
    'Performance,"MLA-only throughput (mean), Backbone",1279,inferences/s,,Batch of the execution plan / MLA-only latency',
  ]);
});

test('independent components each show their own MLA-only latency tile', () => {
  const value = report({image_encoder: [stage(0, 782)], text_encoder: [stage(0, 0)]}, {scope: 'components'});
  const variant = {performance: {run, report: value},
    details: ['image_encoder', 'text_encoder'].map((id) => ({summary: {run: {metadata: {component_id: id}}}}))};

  const html = modelPerformance(variant, 'clip');

  const [image, text] = html.split('<div data-component-panel="').slice(1);
  assert.deepEqual(tiles(image), ['Throughput', 'Average latency', 'MLA-only latency', 'Inferences/Watt']);
  assert.deepEqual(tiles(text), ['Throughput', 'Average latency', 'SoC power', 'Inferences/Watt']);
});

test('the CSV lists the MLA-only latency and throughput with the performance readings', () => {
  const lines = csv(performanceSummary(read(report({model: [stage(0, 300), stage(2, 482)]})), run, 'yolo26n'))
    .split('\r\n');
  const latency = lines.indexOf('Performance,MLA-only latency (mean),0.78,ms,,Sum of latency_us over the MLA stages in mla_stage_stats');

  assert.ok(latency > lines.findIndex((line) => line.startsWith('Performance,Average latency,')));
  assert.equal(lines[latency + 1], 'Performance,MLA-only throughput (mean),1279,inferences/s,,Batch of the execution plan / MLA-only latency');
});

test('the customer report keeps the stage latencies the MLA-only latency comes from', () => {
  const value = report({model: [stage(0, 782)]});

  assert.deepEqual(customerPerformanceReport(value).components.model.mla_stage_stats,
    value.components.model.mla_stage_stats);
});

test('MLA Utilization keeps reading the same stage latency', () => {
  const stats = read(report({model: [stage(0, 782)]})).components[0].mlaStageStats;
  const simulated = {status: 'ok', stages: [{stage_index: 0, effective_ops: 1, total_ops: 1, simulated_latency_us: 700}]};

  assert.equal(matchMlaStages(stats, simulated).stages[0].measuredUs, 782);
});
