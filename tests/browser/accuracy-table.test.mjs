import assert from 'node:assert/strict';
import {test} from 'node:test';

globalThis.window = {MODEL_REGISTRY_CONFIG: {repository: {organization: 'sima-neat', name: 'models'}}};
globalThis.location = {search: ''};
globalThis.document = {documentElement: {dataset: {}}, getElementById: () => null};

const {accuracyPanel} = await import(new URL('../../artifact-browser/accuracy-section.js', import.meta.url));

const run = {id: 'run-1', target_platform: 'modalix'};
const fleurs = {id: 'fleurs', split: 'test', evaluated_samples: 647, available_samples: 647};
const librispeech = {id: 'librispeech', split: 'test-other', evaluated_samples: 2000, available_samples: 2939};

// The Accuracy section of a build whose report scores `datasets`, beside the model's `reference` scores.
function section(datasets, reference = []) {
  const report = {schema: 'sima.model-report', schema_version: 1, stage: 'accuracy', runtime: {}, datasets};
  const datasetNames = {fleurs: 'FLEURS', librispeech: 'LibriSpeech', 'coco-2017': 'COCO 2017'};
  return accuracyPanel({profile: 'w8a16', reference, accuracy: {run, parameters: {}, report, datasetNames}}, 'speech');
}

const table = (html) => html.slice(html.indexOf('<table'), html.indexOf('</table>'));
const headings = (html) => [...table(html).matchAll(/<th scope="col">([^<]+)/g)].map(([, label]) => label.replace('&nbsp;', ''));
const rows = (html) => table(html).split(/<tr data-accuracy-dataset="[^"]*">/).slice(1)
  .map((row) => row.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim());
const caption = (html) => html.match(/<p id="accuracy-caption" class="accuracy-caption">(.*?)<\/p>/s)?.[1].replace(/<svg.*?<\/svg>/gs, '');

const speech = {
  'fleurs-en-us-test': {...fleurs, metrics: {cer: 0.02, wer: 0.047}},
  'librispeech-val': {...librispeech, metrics: {wer: 0.0391, cer: 0.0166}},
};
const baseline = (dataset, metrics) => ({origin: 'baseline', dataset, metrics});
const published = (dataset, metrics, extra = {}) => ({dataset, metrics, source: 'https://example.com/paper', ...extra});

test('every dataset is a row and every metric a column marked with its better direction', () => {
  const html = section(speech, [
    baseline({id: 'fleurs', split: 'test'}, {wer: 0.0462, cer: 0.0196}),
    baseline({id: 'librispeech', split: 'test-other'}, {wer: 0.0401, cer: 0.0175}),
  ]);
  assert.deepEqual(headings(html), ['Dataset', 'Samples', 'WER', 'CER']);
  assert.equal(table(html).match(/aria-label="Lower is better" title="Lower is better">↓/g).length, 2);
  // At phone width a cell is its own heading, so its label names the direction too.
  assert.match(table(html), /<td data-label="WER ↓">/);
  assert.deepEqual(rows(html), [
    'FLEURS 647 4.70% (+0.08) 2.00% (+0.04)',
    'LibriSpeech 2,000 of 2,939 3.91% (−0.10) 1.66% (−0.09)',
  ]);
  assert.match(html, /aria-label="\+0\.08 from Baseline 4\.62%" data-tooltip="Baseline 4\.62%"/);
  assert.equal(caption(html), '(±) Difference from the baseline, in percentage points.');
  assert.match(html, /evaluated on FLEURS using 647 samples and on LibriSpeech using 2,000 of 2,939 samples\./);
});

test('a legacy FP32 baseline from an older catalog shows under the neutral Baseline label', () => {
  const html = section({'fleurs-en-us-test': speech['fleurs-en-us-test']}, [
    {origin: 'fp32_baseline', dataset: {id: 'fleurs', split: 'test'}, metrics: {wer: 0.0462}, conditions: 'FP32'},
  ]);
  assert.doesNotMatch(html, /FP32 baseline/);
  assert.match(html, /<p class="disclosure-text">FP32\.<\/p>/);
  assert.match(html, /aria-label="\+0\.08 from Baseline 4\.62%"/);
  assert.equal(caption(html), '(±) Difference from the baseline, in percentage points.');
});

test('published scores never show, even where they score a metric the baseline does not', () => {
  const html = section({'fleurs-en-us-test': speech['fleurs-en-us-test']}, [
    published({id: 'fleurs', split: 'test'}, {wer: 0.0451, cer: 0.01}, {note: 'Paper note'}),
    baseline({id: 'fleurs', split: 'test'}, {wer: 0.0462}),
  ]);
  // The baseline scores no CER, so CER has no difference.
  assert.deepEqual(rows(html), ['FLEURS 647 4.70% (+0.08) 2.00%']);
  assert.equal(caption(html), '(±) Difference from the baseline, in percentage points.');
  assert.doesNotMatch(html, /Published|published score|example\.com\/paper|Paper note|4\.51%/);
});

test('a dataset without a baseline shows its DevKit scores without a difference', () => {
  const html = section(speech, [
    baseline({id: 'fleurs', split: 'test'}, {wer: 0.0462}),
    published({id: 'librispeech', split: 'test-other'}, {wer: 0.0381}),
  ]);
  assert.deepEqual(rows(html), ['FLEURS 647 4.70% (+0.08) 2.00%', 'LibriSpeech 2,000 of 2,939 3.91% 1.66%']);
  assert.equal(caption(html), '(±) Difference from the baseline, in percentage points.');
  assert.doesNotMatch(html, /Published|3\.81%/);
});

test('a model with only published scores shows DevKit scores alone, and no section without a result', () => {
  const reference = [published({id: 'fleurs', split: 'test'}, {wer: 0.0451})];
  const html = section(speech, reference);
  assert.deepEqual(rows(html), ['FLEURS 647 4.70% 2.00%', 'LibriSpeech 2,000 of 2,939 3.91% 1.66%']);
  assert.equal(caption(html), undefined);
  assert.doesNotMatch(html, /Published|published-scores|4\.51%/);
  assert.equal(accuracyPanel({profile: 'w8a16', reference}, 'speech'), '');
});

test('a build without a result lists its baseline with the precision its conditions name', () => {
  const html = accuracyPanel({profile: 'w8a16', reference: [
    published({id: 'fleurs', split: 'test'}, {wer: 0.0451}),
    {...baseline({id: 'fleurs', split: 'test'}, {wer: 0.0462}), conditions: 'BF16, 16 kHz', script: 'scripts/baseline_accuracy.py'},
  ]}, 'speech');
  assert.match(html, /No accuracy result for this build yet\./);
  assert.match(html, /<th scope="col">Baseline<\/th>/);
  assert.match(html, /BF16, 16 kHz\. Measured by scripts\/baseline_accuracy\.py\./);
  assert.doesNotMatch(html, /Published|4\.51%/);
});

test('a result with no reference score shows its scores alone', () => {
  const html = section(speech);
  assert.deepEqual(rows(html), [
    'FLEURS 647 4.70% 2.00%',
    'LibriSpeech 2,000 of 2,939 3.91% 1.66%',
  ]);
  assert.equal(caption(html), undefined);
});

test('the table shows four metrics, and a dataset without one of them shows a dash', () => {
  const coco = {id: 'coco-2017', split: 'val', evaluated_samples: 5000, available_samples: 5000};
  const html = section({
    'coco-2017-val': {...coco, metrics: {coco_ar1: 0.3, coco_ap_small: 0.2, coco_ap75: 0.43, coco_ap50: 0.57, coco_map: 0.401}},
    'fleurs-en-us-test': {...fleurs, metrics: {coco_map: 0.39}},
  });
  assert.deepEqual(headings(html), ['Dataset', 'Samples', 'mAP 50–95', 'AP50', 'AP75', 'AP small']);
  assert.deepEqual(rows(html), [
    'COCO 2017 5,000 40.10% 57.00% 43.00% 20.00%',
    'FLEURS 647 39.00% — — —',
  ]);
  // The developer view lists the fifth metric under each dataset's Evaluation details.
  assert.match(html, /Evaluation details: COCO 2017/);
  assert.match(html, /<h4>Additional metrics<\/h4>.*AR@1/s);
});

test('only metrics with differences contribute units to the caption', () => {
  const html = section({'scene-flow-val': {id: 'scene-flow', evaluated_samples: 10, available_samples: 10, metrics: {epe: 0.75, d1_all: 0.96}}},
    [baseline({id: 'scene-flow', split: 'test'}, {epe: 0.73})]);
  assert.deepEqual(rows(html), ['scene-flow 10 0.750 px (+0.020) 0.96%']);
  assert.equal(caption(html), '(±) Difference from the baseline, in pixels.');
});

test('a reference entry\'s note follows the caption, so a gap that is not only quantization says so', () => {
  const note = 'The deployment decodes greedily, so the gap includes decoding differences';
  const html = section({'fleurs-en-us-test': speech['fleurs-en-us-test']}, [
    {...baseline({id: 'fleurs', split: 'test'}, {wer: 0.0462}), note},
    published({id: 'fleurs', split: 'test'}, {wer: 0.0451}, {note: 'A note of a reference the table does not use'}),
  ]);
  assert.equal(caption(html), `(±) Difference from the baseline, in percentage points. ${note}.`);
  assert.match(html, /<table aria-describedby="accuracy-caption">/);
});

test('datasets that share a display name go by their model.yaml names', () => {
  const html = section({
    'fleurs-en-us-test': speech['fleurs-en-us-test'],
    'fleurs-de-de-test': {...fleurs, metrics: {wer: 0.06}},
  }, [baseline({id: 'fleurs', split: 'test'}, {wer: 0.0462})]);
  assert.deepEqual(rows(html).map((row) => row.split(' ')[0]), ['fleurs-en-us-test', 'fleurs-de-de-test']);
  assert.match(html, /Evaluation details: fleurs-de-de-test/);
  assert.match(html, /evaluated on fleurs-en-us-test using 647 samples and on fleurs-de-de-test using 647 samples\./);
});

test('a result that records no sample counts shows a dash for them', () => {
  const html = section({'fleurs-en-us-test': {id: 'fleurs', split: 'test', metrics: {wer: 0.047}}});
  assert.deepEqual(rows(html), ['FLEURS — 4.70%']);
  assert.match(html, /evaluated on FLEURS\./);
  assert.doesNotMatch(html, /aria-describedby/);
});

test('names and notes from the registry are escaped', () => {
  const html = section({'<b>set': {id: 'x', evaluated_samples: 1, available_samples: 1, metrics: {'<i>metric': 0.5}}},
    [{...baseline({id: 'x'}, {'<i>metric': 0.4}), note: '<script>'}]);
  assert.doesNotMatch(html, /<b>|<i>|<script>/);
  assert.match(html, /data-accuracy-dataset="&lt;b&gt;set"/);
});

test('mixed differences name the unit of each metric', () => {
  const dataset = {id: 'scene-flow', split: 'test'};
  const html = section({val: {...dataset, metrics: {epe: 0.85, d1_all: 3.55}}},
    [baseline(dataset, {epe: 0.8345, d1_all: 3.3486})]);
  assert.match(caption(html), /EPE in pixels and D1-all in percentage points/);
});

test('each compared metric names its own baseline source and note', () => {
  const dataset = {id: 'fleurs', split: 'test'};
  const sourced = (metrics, path, note) => ({...baseline(dataset, metrics), source: 'https://example.com/' + path, note});
  const html = section(speech, [
    sourced({wer_as_written: 0.05}, 'unused', 'Unused note'),
    sourced({wer: 0.04}, 'words', 'Word note'),
    sourced({cer: 0.01}, 'characters', 'Character note'),
    baseline({id: 'librispeech'}, {wer: 0.04}),
  ]);
  assert.match(caption(html), /FLEURS WER from the <a [^>]*href="https:\/\/example\.com\/words"/);
  assert.match(caption(html), /FLEURS CER from the <a [^>]*href="https:\/\/example\.com\/characters"/);
  assert.match(caption(html), /FLEURS WER: Word note\. FLEURS CER: Character note\./);
  assert.doesNotMatch(caption(html), /unused|Unused/);
});

test('a note names its dataset when two datasets share the same origin', () => {
  const html = section(speech, [
    {...baseline(fleurs, {wer: 0.04}), note: 'Different decoder'},
    baseline(librispeech, {wer: 0.04}),
  ]);
  assert.match(caption(html), /FLEURS: Different decoder\./);
});
