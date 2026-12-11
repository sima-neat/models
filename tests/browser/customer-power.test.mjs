import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {test} from 'node:test';

// The audience is read once, when the page code loads, so the customer view needs a file of its own.
globalThis.window = {MODEL_REGISTRY_CONFIG: {repository: {organization: 'sima-neat', name: 'models'}, uiMode: 'customer'}};
globalThis.location = {search: ''};
globalThis.document = {documentElement: {dataset: {}}, getElementById: () => null};

const {customerPerformanceReport, readPerformance} = await import(new URL('../../artifact-browser/model-report.js', import.meta.url));
const {generativeBenchmark, performanceSummary} = await import(new URL('../../artifact-browser/performance-section.js', import.meta.url));

const fixture = (name) => JSON.parse(readFileSync(new URL(`../../artifact-browser/fixtures/${name}.json`, import.meta.url), 'utf8'));
const run = {id: 'run-1', metadata: {model_id: 'resnet_50', build_profile_id: 'w8a8', stage: 'performance'}};
const read = (report) => readPerformance({run, parameters: {}, report: customerPerformanceReport(report)}).value;

// The page and every CSV it offers, which its links hold percent-encoded.
function shown(html) {
  const csv = [...html.matchAll(/href="data:text\/csv;charset=utf-8,([^"]*)"/g)].map(([, text]) => decodeURIComponent(text));
  assert.ok(csv.length > 0);
  return {html, csv, text: [html, ...csv].join('\n')};
}

const INTERNAL = /MLA power|Non-MLA|MLA core|0\.68 V|VDD|DRAM|HDMI|PHY|SoM platform|power_rail|rail-split|rail-dot|SoM temperature|board_temperature/;

function visionPage() {
  const report = fixture('model-report-performance');
  report.components.model.mla_stage_stats = {status: 'not requested', stages: []};
  return shown(performanceSummary(read(report), run, 'resnet_50'));
}

test('a customer sees total SoC and SoM power and no part of them', () => {
  const {html, csv, text} = visionPage();

  assert.doesNotMatch(text, INTERNAL);
  assert.match(html, /SoC power[^]*?<strong>5\.93</);
  assert.match(html, /SoM<span class="qualifier">\(including SoC\)<\/span>[^]*?<td>11\.32</);
  assert.match(html, /<tr><th scope="row">SoC<[^]*?<td>5\.93</, 'SoC power is a line of its own, not nested');
  assert.match(csv[0], /^Power,SoC power,5\.93,W,/m);
  assert.match(csv[0], /^Power,Peak SoC power,6\.25,W,.*0\.5 W.*upper bound/m);
  for (const label of ['SoC power', 'Inferences\/Watt']) {
    assert.match(html, new RegExp(`<div class="kpi"><span>${label}[^]*?data-tooltip="[^"]*fixed 0\\.5 W estimate`), label);
  }
});

test('a customer sees the junction temperature and no SoM temperature', () => {
  const {html, csv} = visionPage();

  assert.match(html, /Temperature \(Junction\)<\/h4>/);
  assert.match(csv[0], /^Temperature \(Junction\),SoC temperature,42\.3,/m);
});

test('a generation workload and its baseline show a customer no part of the power either', () => {
  const report = fixture('genai-model-report');
  const {telemetry} = fixture('model-report-performance');
  const workload = {...report.generation.workloads[0], telemetry};
  report.generation.workloads = [{...workload, baseline: workload}];
  const {csv, text} = shown(generativeBenchmark(read(report), run, ''));

  assert.equal(csv.length, 2);
  assert.doesNotMatch(text, INTERNAL);
  for (const table of csv) assert.match(table, /^Power,SoC power,/m);
});
