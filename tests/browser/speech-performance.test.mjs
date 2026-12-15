import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {test} from 'node:test';

globalThis.window = {MODEL_REGISTRY_CONFIG: {repository: {organization: 'sima-neat', name: 'models'}}};
globalThis.location = {search: ''};
globalThis.document = {documentElement: {dataset: {}}, getElementById: () => null};

const {readPerformance} = await import(new URL('../../artifact-browser/model-report.js', import.meta.url));
const {performanceSummary} = await import(new URL('../../artifact-browser/performance-section.js', import.meta.url));
const {tablePerformance} = await import(new URL('../../artifact-browser/catalog-view.js', import.meta.url));

const fixture = readFileSync(new URL('../../artifact-browser/fixtures/model-report-performance.json', import.meta.url), 'utf8');
const run = {id: 'run-1', metadata: {model_id: 'speech', build_profile_id: 'w8a16', stage: 'performance'}};

// A speech recognition report: RTFx and the stages of a step, without throughput or energy per inference.
function speechReport() {
  const report = JSON.parse(fixture);
  const {throughput_fps, energy_per_inference_joules, ...metrics} = report.metrics;
  return {...report, metrics: {
    ...metrics, rtfx: 8.24, latency_avg_ms: 61.5, latency_p50_ms: 60, latency_p95_ms: 70, latency_p99_ms: 75,
    feature_latency_ms: 4.25, encoder_latency_ms: 45, decoder_latency_ms: 12.25,
  }};
}

const result = (report) => ({run, parameters: {}, report});
const page = (report) => performanceSummary(readPerformance(result(report)).value, run, 'speech');
const tiles = (html) => [...html.matchAll(/<div class="kpi"><span>([^<]+)/g)].map(([, label]) => label);
const card = (html) => html.slice(html.indexOf('<h4>'), html.indexOf('</table>'));

test('a speech report leads with RTFx and the latency of one step, and shows no rate per watt', () => {
  const html = page(speechReport());

  assert.deepEqual(tiles(html), ['RTFx', 'Pipeline latency', 'SoC power']);
  assert.match(html, /Mean of the step latency\. Time for one step whose audio is ready/);
  assert.match(html, /audio features, encoder, and decoder run one after another, never in parallel/);
  assert.doesNotMatch(html, /Inferences\/Watt|inferences completed per second/);
  assert.doesNotMatch(decodeURIComponent(html.match(/href="data:text\/csv;charset=utf-8,([^"]*)"/)[1]), /^Power,Inferences\/Watt,/m);
});

test('the performance card lists the stages of a step under its latency', () => {
  const rows = [...card(page(speechReport())).matchAll(/<tr( class="depth-1")?><th scope="row">([^<]+)/g)]
    .map(([, depth, label]) => `${depth ? '  ' : ''}${label}`);

  assert.deepEqual(rows, ['RTFx', 'Pipeline latency', '  Audio features', '  Encoder', '  Decoder']);
  assert.match(card(page(speechReport())), /Encoder<span class="info-mark"[^>]*>i<\/span><\/th><td>45\.00<small>ms/);
});

test('a speech report without stage latencies lists none and points to the workload for its step', () => {
  const {feature_latency_ms, encoder_latency_ms, decoder_latency_ms, ...metrics} = speechReport().metrics;
  const html = page({...speechReport(), metrics});
  const rows = [...card(html).matchAll(/<th scope="row">([^<]+)/g)].map(([, label]) => label);

  assert.deepEqual(tiles(html), ['RTFx', 'Pipeline latency', 'SoC power']);
  assert.deepEqual(rows, ['RTFx', 'Pipeline latency']);
  assert.match(html, /Mean of the step latency\. Time for one step whose audio is ready\. The Workload says what one step holds\./);
  assert.doesNotMatch(html, /first step is left out|never in parallel/);
});

test('a report with throughput keeps its end-to-end latency explanation', () => {
  const html = page(JSON.parse(fixture));

  assert.deepEqual(tiles(html).slice(0, 2), ['Pipeline throughput', 'Pipeline latency']);
  assert.match(html, /Mean time for one inference through the whole pipeline: preprocessing, model inference, and postprocessing\./);
  assert.doesNotMatch(html, /whose audio is ready/);
});

test('the catalog row of a speech model shows RTFx with the latency of one step, named as on the model page', () => {
  const html = tablePerformance(result(speechReport()), 'automatic_speech_recognition', ['model']);

  assert.equal(html.replace(/<[^>]+>/g, '|').replace(/\|[\s|]*/g, '|'),
    '|RTFx:|8.2|Pipeline latency:|61.5 ms|');
});
