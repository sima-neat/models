import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {test} from 'node:test';

const {executionGraph, readPerformance} = await import(new URL('../../artifact-browser/model-report.js', import.meta.url));
const plan = {
  schema: 'sima.neat.execution_plan', schema_version: 1,
  model: {name: 'yolo26n', batch: 1},
  nodes: [
    {id: 'p0', kind: 'Input', runs_on: 'A65'},
    {id: 'p1', kind: 'Quant', runs_on: 'EV74', kernel: 'quantize'},
    {id: 'p2', kind: 'ModelFragment', runs_on: 'MLA'},
    {id: 'p3', kind: 'SimaBoxDecode', runs_on: 'A65', kernel: 'boxdecode', settings: {decode_type: 'yolo26', num_classes: 80}},
    {id: 'p4', kind: 'Output', runs_on: 'A65'},
  ],
  edges: [
    {from: 'p0', to: 'p1', tensors: [{name: 'input', shape: [1, 640, 640, 3], dtype: 'float32'}]},
    {from: 'p1', to: 'p2', tensors: [{name: 'input', shape: [1, 640, 640, 3], dtype: 'int8', quant: {scale: 256.1254, zero_point: -128}}]},
    {from: 'p2', to: 'p3', tensors: [
      {name: 'boxes', shape: [1, 80, 80, 4], dtype: 'int8', quant: {scale: 33.0187, zero_point: -117}},
      {name: 'mask', shape: [1, 32, 160, 160], dtype: 'int8', quant: {scale: 0.0039063, zero_point: 0}},
      {name: 'scores', shape: [1, 80, 80, 80], dtype: 'int8', quant: {scale: [0.5, 0.25], zero_point: [0, 1], axis: 3}},
    ]},
    {from: 'p3', to: 'p4'},
  ],
};

test('names each step by its node kind, the MLA step as the compiled model, and keeps the graph ends', () => {
  assert.deepEqual(executionGraph(plan).steps, [
    {name: 'Input', runsOn: null},
    {name: 'Quant', runsOn: 'DSP'},
    {name: 'Compiled Model', runsOn: 'MLA'},
    {name: 'SimaBoxDecode', runsOn: 'CPU'},
    {name: 'Output', runsOn: null},
  ]);
});

// The browser's name and description of each processor, and the accent colour of its steps.
const section = readFileSync(new URL('../../artifact-browser/execution-section.js', import.meta.url), 'utf8');
const descriptions = new Function(`return ${section.match(/const PROCESSOR_LABELS = (\{[^}]*\});/)[1]}`)();
const styles = readFileSync(new URL('../../artifact-browser/styles.css', import.meta.url), 'utf8');
const accent = (processor) => styles.match(
  new RegExp(`\\.execution-step\\[data-runs-on="${processor}"\\][^{]*\\{ --accent: var\\(--([a-z]+)\\)`))?.[1];

test('shows the processors Core writes as EV74 and A65 as DSP and CPU, and keeps DSP, CPU, and MLA', () => {
  const runsOn = (values) => executionGraph({...plan, edges: [], nodes: values.map((value, index) => (
    {id: `p${index}`, kind: 'Step', runs_on: value}))}).steps.map((step) => step.runsOn);
  assert.deepEqual(runsOn(['EV74', 'A65', 'DSP', 'CPU', 'MLA', 'APU']), ['DSP', 'CPU', 'DSP', 'CPU', 'MLA', 'APU']);
  assert.deepEqual(descriptions, {DSP: 'Vector Processor', MLA: 'Machine Learning Accelerator', CPU: 'Arm CPU'});
  assert.deepEqual(['DSP', 'MLA', 'CPU'].map(accent), ['violet', 'blue', 'amber']);
  assert.doesNotMatch(styles, /data-runs-on="(EV74|A65)"/);
});

test('lists each connection once above its tensors and skips a connection that reports none', () => {
  assert.deepEqual(executionGraph(plan).tensors, [
    {connection: 'Input → Quant', dtype: 'float32', shape: '1×640×640×3', scale: '—', zeroPoint: '—'},
    {connection: 'Quant → Compiled Model', dtype: 'int8', shape: '1×640×640×3', scale: '256.13', zeroPoint: '-128'},
    {connection: 'Compiled Model → SimaBoxDecode', dtype: 'int8', shape: '1×80×80×4', scale: '33.02', zeroPoint: '-117'},
    {connection: '', dtype: 'int8', shape: '1×32×160×160', scale: '0.00391', zeroPoint: '0'},
    {connection: '', dtype: 'int8', shape: '1×80×80×80', scale: 'per channel', zeroPoint: 'per channel'},
  ]);
});

const report = () => JSON.parse(readFileSync(
  new URL('../../artifact-browser/fixtures/model-report-performance.json', import.meta.url), 'utf8'));

test('reads the plan the performance script recorded and shows nothing for another plan schema', () => {
  const saved = report();
  saved.components.model.execution_plan = plan;
  assert.deepEqual(readPerformance({report: saved}).value.components[0].executionGraph, executionGraph(plan));
  saved.components.model.execution_plan = {...plan, schema_version: 2};
  assert.equal(readPerformance({report: saved}).value.components[0].executionGraph, null);
  assert.equal(executionGraph(null), null);
});

test('reads a multi-component report as one score with each component\'s layers and execution graph', () => {
  const saved = report();
  const layers = [{stage_index: 0, name: 'MLA_0/conv2d_0', latency_us: 120.5}];
  saved.components = {
    backbone: {mla_layer_stats: {status: 'ok', layers}, execution_plan: plan},
    decoder: {mla_layer_stats: {status: 'not requested', layers: []}, execution_plan: null},
  };
  const benchmark = readPerformance({report: saved}).value;
  assert.equal(benchmark.measurements.throughput_fps.value, saved.metrics.throughput_fps);
  assert.deepEqual(benchmark.components.map(({id}) => id), ['backbone', 'decoder']);
  assert.deepEqual(benchmark.components[0].executionGraph, executionGraph(plan));
  assert.equal(benchmark.components[0].layerAnalysis.layers.length, 1);
  assert.equal(benchmark.components[1].executionGraph, null);
  assert.equal(benchmark.components[1].layerAnalysis, null);
});

test('orders components as the model runs them, though the registry stores the report keys reordered', () => {
  const saved = report();
  saved.components = {decoder: {execution_plan: plan}, backbone: {execution_plan: plan}, extra: {execution_plan: plan}};
  const ids = (order) => readPerformance({report: saved}, order).value.components.map(({id}) => id);
  assert.deepEqual(ids(['backbone', 'decoder']), ['backbone', 'decoder', 'extra']);
  assert.deepEqual(ids(), ['decoder', 'backbone', 'extra']);
});
