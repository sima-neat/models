import assert from 'node:assert/strict';
import {test} from 'node:test';
import {accuracyProblems} from '../../website/scripts/portal-checks.mjs';

const expected = {
  measured: true,
  units: {'WER ↓': '%', 'CER ↓': '%', 'EPE ↓': 'px'},
  datasets: {
    'fleurs-en': {label: 'FLEURS English', required: ['WER ↓', 'CER ↓'], baselines: ['WER ↓', 'CER ↓']},
    'fleurs-ja': {label: 'FLEURS Japanese', required: ['CER ↓'], baselines: ['CER ↓']},
  },
};

// The table a correct page shows. Japanese requires no WER, so its cell holds the placeholder.
const table = () => [
  {dataset: 'fleurs-en', label: 'FLEURS English', samples: '647', scores: [
    {metric: 'WER ↓', score: '8.90%', difference: '(+0.67)'}, {metric: 'CER ↓', score: '3.83%', difference: '(+0.15)'},
  ]},
  {dataset: 'fleurs-ja', label: 'FLEURS Japanese', samples: '650', scores: [
    {metric: 'WER ↓', score: '—', difference: ''}, {metric: 'CER ↓', score: '12.43%', difference: '(+0.46)'},
  ]},
];

test('a table that shows what the model declares has no problem', () => {
  assert.deepEqual(accuracyProblems(table(), expected), []);
});

for (const [name, breakTable, problem] of [
  ['a lost dataset name', (rows) => { rows[1].label = 'fleurs-ja-jp test'; }, '"fleurs-ja-jp test" must read "FLEURS Japanese"'],
  ['a lost baseline', (rows) => { rows[1].scores[1].difference = ''; }, 'FLEURS Japanese: CER ↓ has a measured baseline but shows no difference'],
  ['a missing row', (rows) => { rows.pop(); }, 'FLEURS Japanese: the row is missing'],
  ['a missing required score', (rows) => { rows[1].scores[1] = {metric: 'CER ↓', score: '—', difference: ''}; }, 'FLEURS Japanese: no CER ↓ score'],
  ['an empty cell', (rows) => { rows[1].scores[0].score = ''; }, 'FLEURS Japanese: the WER ↓ cell is empty'],
  ['a lost unit', (rows) => { rows[0].scores[0].score = '0.089'; }, 'FLEURS English: WER ↓ reads "0.089", without its unit "%"'],
  ['a reversed direction', (rows) => { rows[0].scores[1].metric = 'CER ↑'; }, 'FLEURS English: "CER ↑" is not a metric\'s label and direction'],
  ['a malformed baseline difference', (rows) => { rows[0].scores[0].difference = 'changed'; }, 'FLEURS English: WER ↓ difference "changed" is not a signed number'],
]) {
  test(`${name} is reported`, () => {
    const rows = table();
    breakTable(rows);
    assert.ok(accuracyProblems(rows, expected).includes(problem), accuracyProblems(rows, expected).join('\n'));
  });
}

test('a published score alone shows no difference', () => {
  const published = {...expected, datasets: {'fleurs-ja': {...expected.datasets['fleurs-ja'], baselines: []}}};
  const [, row] = table();
  assert.match(accuracyProblems([row], published).join(), /without a measured baseline/);
  row.scores[1].difference = '';
  assert.deepEqual(accuracyProblems([row], published), []);
});

test('a missing table passes only where nothing was measured', () => {
  assert.deepEqual(accuracyProblems(null, null), []);
  assert.deepEqual(accuracyProblems(null, {...expected, measured: false}), []);
  assert.deepEqual(accuracyProblems(null, expected), ['the accuracy table is missing']);
});

test('a four-column table still requires the leading metrics and checks Evaluation details for the rest', () => {
  const coco = {
    measured: true,
    units: {
      'mAP 50–95 ↑': '%',
      'AP50 ↑': '%',
      'AP75 ↑': '%',
      'AP small ↑': '%',
      'AP medium ↑': '%',
    },
    datasets: {
      'coco-2017-val': {
        label: 'COCO 2017',
        required: ['mAP 50–95 ↑', 'AP50 ↑', 'AP75 ↑', 'AP small ↑', 'AP medium ↑'],
        baselines: ['mAP 50–95 ↑'],
      },
    },
  };
  // Missing the leading required metric must fail even when four later metrics fill the table.
  const shifted = [{
    dataset: 'coco-2017-val',
    label: 'COCO 2017',
    samples: '5,000',
    scores: [
      {metric: 'AP50 ↑', score: '54.46%', difference: ''},
      {metric: 'AP75 ↑', score: '42.38%', difference: ''},
      {metric: 'AP small ↑', score: '18.24%', difference: ''},
      {metric: 'AP medium ↑', score: '42.82%', difference: ''},
    ],
    details: null,
  }];
  assert.ok(accuracyProblems(shifted, coco).includes('COCO 2017: no mAP 50–95 ↑ column'));

  // Leading four metrics in the table with the fifth overflowing into Evaluation details.
  const valid = [{
    dataset: 'coco-2017-val',
    label: 'COCO 2017',
    samples: '5,000',
    scores: [
      {metric: 'mAP 50–95 ↑', score: '39.07%', difference: '(−0.12)'},
      {metric: 'AP50 ↑', score: '54.46%', difference: ''},
      {metric: 'AP75 ↑', score: '42.38%', difference: ''},
      {metric: 'AP small ↑', score: '18.24%', difference: ''},
    ],
    details: [{label: 'AP medium', score: '42.82%'}],
  }];
  assert.deepEqual(accuracyProblems(valid, coco), []);
  // Customer view omits Evaluation details (details: null), so the fifth metric passes by overflow order alone.
  assert.deepEqual(accuracyProblems([{...valid[0], details: null}], coco), []);
  // Developer view renders Evaluation details, so a missing fifth metric there must fail.
  assert.ok(
    accuracyProblems([{...valid[0], details: []}], coco).includes('COCO 2017: no AP medium ↑ in Evaluation details')
  );
});
