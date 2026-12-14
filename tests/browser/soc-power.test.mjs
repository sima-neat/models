import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {test} from 'node:test';

globalThis.window = {MODEL_REGISTRY_CONFIG: {repository: {organization: 'sima-neat', name: 'models'}}};
globalThis.location = {search: ''};
globalThis.document = {documentElement: {dataset: {}}, getElementById: () => null};

const {readPerformance} = await import(new URL('../../artifact-browser/model-report.js', import.meta.url));
const {performanceSummary} = await import(new URL('../../artifact-browser/performance-section.js', import.meta.url));

const fixture = JSON.parse(readFileSync(new URL('../../artifact-browser/fixtures/model-report-performance.json', import.meta.url), 'utf8'));
const run = {id: 'run-1', metadata: {model_id: 'resnet_50', build_profile_id: 'w8a8', stage: 'performance'}};

// The fixture without MLA stage timings, so the page shows the SoC power tile.
function page(change = () => {}) {
  const report = structuredClone(fixture);
  report.components.model.mla_stage_stats = {status: 'not requested', stages: []};
  change(report);
  return performanceSummary(readPerformance({run, parameters: {}, report}).value, run, 'resnet_50');
}

const tile = (html, label) => html.match(new RegExp(`<div class="kpi"><span>${label}[^]*?<strong>([^<]+)`))?.[1];
const card = (html, title) => html.slice(html.indexOf(`>${title}</h4>`)).split('</table>')[0];
const rows = (markup) => [...markup.matchAll(/<tr(?: class="depth-(\d)")?><th scope="row">(?:<i[^>]*><\/i>)?([^<]+)[^]*?<\/th><td>([^<]*)<[^]*?<td>([^<]*)</g)]
  .map(([, depth = 0, label, average, peak]) => [Number(depth), label, average, peak]);

test('Performance Details groups temperature with power in the right column', () => {
  const columns = page(report => { report.devkit = {som_memory_gb: 16}; }).split('<div class="detail-column">').slice(1);
  const titles = columns.map(column => [...column.matchAll(/<h4>[^]*?<\/i>([^<]+)</g)].map(match => match[1]));
  assert.deepEqual(titles, [['Performance', 'CPU'], ['Power', 'Temperature (Junction)', 'Memory', 'Other measurements', 'DevKit']]);
});

// Fixture rails, mean and peak: MLA 1.9333 and 2.0 W, VDD 3.5 and 3.75 W.
test('SoC power is the MLA rail plus the VDD rail plus 0.5 W', () => {
  const html = page();

  assert.equal(tile(html, 'SoC power'), '5.93');
  assert.equal(tile(html, 'Inferences/Watt'), '149.5');
});

test('the developer power card lists MLA and Non-MLA under SoC, then the other rails', () => {
  const html = page();

  assert.deepEqual(rows(card(html, 'Power')).slice(0, 5), [
    [0, 'SoM', '11.32', '11.66'], [1, 'SoC', '5.93', '6.25'], [2, 'MLA', '1.93', '2.00'],
    [2, 'Non-MLA', '3.50', '3.75'], [1, 'DRAM I/O', '0.10', '0.13'],
  ]);
  assert.match(html, /class="rail-split"/);
});

test('the temperature card shows the junction temperature alone', () => {
  assert.deepEqual(rows(card(page(), 'Temperature (Junction)')), [[0, 'SoC', '42.3', '43.3']]);
});

test('a report without one of the SoC rails shows no SoC power', () => {
  const html = page((report) => {
    report.telemetry.power_rails_watts = report.telemetry.power_rails_watts.filter(({key}) => key !== 'power_rail_soc_ddr_vdd_watts');
  });

  assert.equal(tile(html, 'SoC power'), undefined);
  assert.equal(tile(html, 'Inferences/Watt'), undefined);
  assert.ok(!rows(card(html, 'Power')).some(([, label]) => label === 'SoC'));
});
