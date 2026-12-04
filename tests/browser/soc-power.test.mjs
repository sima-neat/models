import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {test} from 'node:test';

globalThis.window = {MODEL_REGISTRY_CONFIG: {repository: {organization: 'sima-neat', name: 'models'}}};
globalThis.location = {search: ''};
globalThis.document = {documentElement: {dataset: {}}, getElementById: () => null};

const {readPerformance} = await import(new URL('../../artifact-browser/model-report.js', import.meta.url));
const {performanceSummary} = await import(new URL('../../artifact-browser/performance-section.js', import.meta.url));

const fixture = JSON.parse(readFileSync(new URL('../../artifact-browser/fixtures/model-report-performance.json', import.meta.url), 'utf8'));
const run = {id: 'run-1', metadata: {model_id: 'yolo26n', build_profile_id: 'w8a8', stage: 'performance'}};

// The fixture without MLA stage timings, so the page shows the SoC power tile.
function page() {
  const report = structuredClone(fixture);
  report.components.model.mla_stage_stats = {status: 'not requested', stages: []};
  return performanceSummary(readPerformance({run, parameters: {}, report}).value, run, 'yolo26n');
}

const tile = (html, label) => html.match(new RegExp(`<div class="kpi"><span>${label}[^]*?<strong>([^<]+)`))?.[1];
const powerRows = (html) => {
  const card = html.slice(html.indexOf('>Power</h4>'));
  return [...card.slice(0, card.indexOf('</table>')).matchAll(/<tr class="depth-(\d)"><th scope="row">(?:<i[^>]*><\/i>)?([^<]+)/g)]
    .map(([, depth, label]) => `${depth} ${label}`);
};

// Fixture rail means: MLA 1.9333 W, VDD 3.5 W, PCIe and Ethernet PHY 0.6625 W.
test('SoC power adds the MLA rail and the Non-MLA rails, VDD and PCIe and Ethernet PHY', () => {
  const html = page();

  assert.equal(tile(html, 'SoC power'), '6.10');
  assert.equal(tile(html, 'Inferences/Watt'), '145.5');
});

test('the power card shows MLA and Non-MLA under SoC and the power bar outlines the three SoC rails as one block', () => {
  const html = page();

  assert.deepEqual(powerRows(html).slice(0, 4), ['1 SoC', '2 MLA', '2 Non-MLA', '1 DRAM I/O']);
  assert.match(html, /Non-MLA<span class="info-mark"[^]*?<td>4\.16<small>W/);
  const block = html.match(/<span class="rail-soc"[^>]*>((?:<span [^>]*><\/span>)+)<\/span>/)?.[1] || '';
  assert.equal(block.match(/<span /g)?.length, 3);
});
