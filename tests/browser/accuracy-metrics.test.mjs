import assert from 'node:assert/strict';
import {test} from 'node:test';

const {
  accuracyDisplay, accuracyMetricLabel, comparisonOrigin, formatAccuracy, formatAccuracyDifference, orderedMetricNames,
  referenceOrigin, referenceScores, shownReferences,
} = await import(new URL('../../artifact-browser/accuracy-metrics.js', import.meta.url));

test('detection metrics follow the label order whatever order the registry returns', () => {
  // The registry returned RF-DETR Small's metrics in this order.
  const metrics = ['coco_ar1', 'coco_map', 'coco_ap50', 'coco_ap75', 'coco_ar10', 'coco_ar100', 'coco_ap_large',
    'coco_ap_small', 'coco_ar_large', 'coco_ar_small', 'coco_ap_medium', 'coco_ar_medium'];
  assert.deepEqual(orderedMetricNames(['custom_b', ...metrics, 'custom_a']), [
    'coco_map', 'coco_ap50', 'coco_ap75', 'coco_ap_small', 'coco_ap_medium', 'coco_ap_large',
    'coco_ar1', 'coco_ar10', 'coco_ar100', 'coco_ar_small', 'coco_ar_medium', 'coco_ar_large',
    'custom_b', 'custom_a',
  ]);
});

test('pose metrics lead with keypoint mAP', () => {
  const metrics = ['coco_person_box_ap50', 'coco_keypoint_ar', 'coco_keypoint_ap_large', 'coco_person_box_map',
    'coco_keypoint_ar75', 'coco_keypoint_map', 'coco_keypoint_ar_medium', 'coco_keypoint_ap75',
    'coco_keypoint_ar_large', 'coco_keypoint_ap50', 'coco_keypoint_ar50', 'coco_keypoint_ap_medium'];
  assert.deepEqual(orderedMetricNames(metrics), [
    'coco_keypoint_map', 'coco_keypoint_ap50', 'coco_keypoint_ap75', 'coco_keypoint_ap_medium',
    'coco_keypoint_ap_large', 'coco_keypoint_ar', 'coco_keypoint_ar50', 'coco_keypoint_ar75',
    'coco_keypoint_ar_medium', 'coco_keypoint_ar_large', 'coco_person_box_map', 'coco_person_box_ap50',
  ]);
});

test('segmentation metrics lead with mask mAP', () => {
  const metrics = ['coco_box_ap50', 'coco_mask_ar100', 'coco_mask_ap_large', 'coco_box_map', 'coco_mask_ar1',
    'coco_mask_map', 'coco_mask_ar_medium', 'coco_mask_ap75', 'coco_mask_ar_large', 'coco_mask_ap50',
    'coco_mask_ar10', 'coco_mask_ap_medium', 'coco_mask_ap_small', 'coco_mask_ar_small'];
  assert.deepEqual(orderedMetricNames(metrics), [
    'coco_mask_map', 'coco_mask_ap50', 'coco_mask_ap75', 'coco_mask_ap_small', 'coco_mask_ap_medium',
    'coco_mask_ap_large', 'coco_mask_ar1', 'coco_mask_ar10', 'coco_mask_ar100', 'coco_mask_ar_small',
    'coco_mask_ar_medium', 'coco_mask_ar_large', 'coco_box_map', 'coco_box_ap50',
  ]);
});

const reference = [
  {origin: 'baseline', dataset: {id: 'coco-2017', split: 'val'}, metrics: {coco_map: 0.53, coco_ap50: 0.721}},
  {origin: 'baseline', dataset: {id: 'coco-2014', split: 'minival'}, metrics: {coco_ap75: 0.6}},
];

test('reference scores sit beside measurements of the same dataset only', () => {
  assert.deepEqual(referenceScores(reference, 'coco-2017'), {coco_map: 0.53, coco_ap50: 0.721});
  assert.deepEqual(referenceScores(reference, 'imagenet-2012'), {});
  assert.deepEqual(referenceScores(undefined, 'coco-2017'), {});
});

test('published scores are never reference scores, and a legacy FP32 baseline reads as a baseline', () => {
  const published = {dataset: {id: 'coco-2017', split: 'val'}, metrics: {coco_map: 0.99, coco_ar1: 0.4}, source: 'https://example.com'};
  const legacy = {origin: 'fp32_baseline', dataset: {id: 'coco-2017', split: 'val'}, metrics: {coco_map: 0.51}};
  assert.deepEqual(referenceScores([published], 'coco-2017'), {});
  assert.deepEqual(referenceScores([published, legacy], 'coco-2017'), {coco_map: 0.51});
  assert.equal(referenceOrigin(legacy), 'baseline');
  assert.equal(referenceOrigin(published), 'published');
  assert.deepEqual(shownReferences([published, legacy, ...reference]), [legacy, ...reference]);
  assert.deepEqual(shownReferences(undefined), []);
});

test('a GenAI baseline is compared on its own dataset, whatever its precision', () => {
  const gsm8k = {origin: 'baseline', dataset: {id: 'gsm8k', split: 'test'}, metrics: {gsm8k_exact_match: 0.85}, conditions: 'BF16 on GPU'};
  assert.deepEqual(referenceScores([...reference, gsm8k], 'gsm8k'), {gsm8k_exact_match: 0.85});
  assert.deepEqual(referenceScores([gsm8k], 'gsm8k', 'published'), {});
  assert.deepEqual(shownReferences([gsm8k]), [gsm8k]);
});

test('a dataset compares with its baseline only', () => {
  assert.equal(comparisonOrigin({baseline: {matching_score: 0.28}}), 'baseline');
  assert.equal(comparisonOrigin({baseline: {}}), null);
  assert.equal(comparisonOrigin({published: {pose_auc_5: 0.3902}}), null);
  assert.equal(comparisonOrigin({published: {pose_auc_5: 0.3902}, baseline: {matching_score: 0.28}}), 'baseline');
});

test('a difference is signed and in the score\'s display unit', () => {
  assert.equal(formatAccuracyDifference('wer', 0.047, 0.0462), '+0.08');
  assert.equal(formatAccuracyDifference('coco_map', 0.401, 0.53), '−12.90');
  assert.equal(formatAccuracyDifference('epe', 0.7763, 0.73), '+0.046');
  assert.equal(formatAccuracyDifference('d1_all', 2.8183, 3), '−0.18');
  assert.equal(formatAccuracyDifference('abs_rel', 0.0924, 0.1), '−0.008');
  // Two scores that show the same number have no difference, whichever way they lean.
  assert.equal(formatAccuracyDifference('wer', 0.04621, 0.0462), '±0.00');
  assert.equal(formatAccuracyDifference('wer', 0.04619, 0.0462), '±0.00');
  // The difference is between the scores as shown: 4.70% against 4.62%, not 0.088 points rounded up.
  assert.equal(formatAccuracyDifference('wer', 0.04704, 0.04616), '+0.08');
  assert.equal(formatAccuracyDifference('wer', 0.047, undefined), '');
  assert.equal(formatAccuracyDifference('wer', undefined, 0.0462), '');
});

test('ratios show as percentages and other units as reported, each with its direction', () => {
  assert.equal(formatAccuracy('coco_map', 0.401), '40.10%');
  assert.equal(formatAccuracy('epe', 0.7763), '0.776 px');
  assert.equal(formatAccuracy('d1_all', 2.8183), '2.82%');
  assert.equal(formatAccuracy('epe', undefined), '—');
  assert.equal(formatAccuracy('epe', undefined, {blank: true}), '');
  assert.deepEqual(accuracyDisplay('coco_map', 0.401), {number: 40.1, unit: '%', direction: 'higher'});
  assert.deepEqual(accuracyDisplay('epe', 0.73), {number: 0.73, unit: 'px', direction: 'lower'});
  assert.deepEqual(accuracyDisplay('d1_all', 2.82), {number: 2.82, unit: '%', direction: 'lower'});
});

test('disparity metrics lead with EPE', () => {
  assert.deepEqual(orderedMetricNames(['d1_all', 'epe']), ['epe', 'd1_all']);
});

test('depth error is dimensionless and unbounded, while delta1 is a percentage', () => {
  assert.equal(formatAccuracy('abs_rel', 0.0924), '0.092');
  assert.equal(formatAccuracy('abs_rel', 1.25), '1.250');
  assert.equal(formatAccuracy('delta1', 0.893), '89.30%');
  assert.deepEqual(accuracyDisplay('abs_rel', 0.0924), {number: 0.0924, unit: '', direction: 'lower'});
  assert.deepEqual(orderedMetricNames(['delta1', 'abs_rel']), ['abs_rel', 'delta1']);
});

test('speech error rates are lower-is-better percentages that may exceed 100%', () => {
  assert.equal(accuracyMetricLabel('wer'), 'WER');
  assert.equal(formatAccuracy('wer', 0.0842), '8.42%');
  assert.equal(formatAccuracy('wer', 1.25), '125.00%');
  assert.deepEqual(accuracyDisplay('cer', 0.031), {number: 3.1, unit: '%', direction: 'lower'});
  assert.equal(accuracyMetricLabel('wer_as_written'), 'WER as written');
  assert.equal(formatAccuracy('wer_as_written', 0.0651), '6.51%');
  assert.deepEqual(orderedMetricNames(['cer', 'wer_as_written', 'wer']), ['wer', 'wer_as_written', 'cer']);
});
