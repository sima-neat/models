// Accuracy metric labels in display order; tools/model_report/metrics.json gives the same labels.
export const ACCURACY_METRIC_LABELS = {
  top1_accuracy: "Top-1",
  top5_accuracy: "Top-5",
  knn_top1_accuracy: "k-NN top-1",
  coco_map: "mAP 50–95",
  coco_ap50: "AP50",
  coco_ap75: "AP75",
  coco_ap_small: "AP small",
  coco_ap_medium: "AP medium",
  coco_ap_large: "AP large",
  coco_ar1: "AR@1",
  coco_ar10: "AR@10",
  coco_ar100: "AR@100",
  coco_ar_small: "AR small",
  coco_ar_medium: "AR medium",
  coco_ar_large: "AR large",
  coco_keypoint_map: "Keypoint mAP 50–95",
  coco_keypoint_ap50: "Keypoint AP50",
  coco_keypoint_ap75: "Keypoint AP75",
  coco_keypoint_ap_medium: "Keypoint AP medium",
  coco_keypoint_ap_large: "Keypoint AP large",
  coco_keypoint_ar: "Keypoint AR",
  coco_keypoint_ar50: "Keypoint AR50",
  coco_keypoint_ar75: "Keypoint AR75",
  coco_keypoint_ar_medium: "Keypoint AR medium",
  coco_keypoint_ar_large: "Keypoint AR large",
  coco_person_box_map: "Person box mAP 50–95",
  coco_person_box_ap50: "Person box AP50",
  coco_mask_map: "Mask mAP 50–95",
  coco_mask_ap50: "Mask AP50",
  coco_mask_ap75: "Mask AP75",
  coco_mask_ap_small: "Mask AP small",
  coco_mask_ap_medium: "Mask AP medium",
  coco_mask_ap_large: "Mask AP large",
  coco_mask_ar1: "Mask AR@1",
  coco_mask_ar10: "Mask AR@10",
  coco_mask_ar100: "Mask AR@100",
  coco_mask_ar_small: "Mask AR small",
  coco_mask_ar_medium: "Mask AR medium",
  coco_mask_ar_large: "Mask AR large",
  coco_box_map: "Box mAP 50–95",
  coco_box_ap50: "Box AP50",
  dota_obb_map50: "DOTA mAP50",
  dota_obb_map: "DOTA mAP 50–95",
  keypoint_repeatability: "Repeatability",
  homography_accuracy: "Homography accuracy",
  jf_mean: "J&F",
  j_mean: "J (region overlap)",
  f_mean: "F (boundary)",
  pose_auc_5: "Pose AUC@5°",
  pose_auc_10: "Pose AUC@10°",
  pose_auc_20: "Pose AUC@20°",
  match_precision: "Match precision",
  matching_score: "Matching score",
  recall_at_1: "Recall@1",
  recall_at_5: "Recall@5",
  recall_at_10: "Recall@10",
  epe: "EPE",
  d1_all: "D1-all",
  abs_rel: "AbsRel",
  delta1: "δ1",
  miou: "mIoU",
  widerface_ap_easy: "AP (easy)",
  widerface_ap_medium: "AP (medium)",
  widerface_ap_hard: "AP (hard)",
  wer: "WER",
  wer_as_written: "WER as written",
  cer: "CER",
  gsm8k_exact_match: "GSM8K exact match",
  realworldqa_accuracy: "RealWorldQA accuracy",
  ifeval_prompt_strict_accuracy: "IFEval prompt-level strict accuracy",
  ocrbench_accuracy: "OCRBench score",
  mmstar_accuracy: "MMStar accuracy",
};

// Accuracy metrics with non-default units, directions or display settings; matches metrics.json.
export const ACCURACY_METRIC_SCALES = {
  epe: { unit: "px", direction: "lower" },
  d1_all: { unit: "%", direction: "lower" },
  abs_rel: { unit: "ratio", direction: "lower", display: {unit: "", scale: 1} },
  wer: { unit: "ratio", direction: "lower" },
  wer_as_written: { unit: "ratio", direction: "lower" },
  cer: { unit: "ratio", direction: "lower" },
};

export function accuracyMetricLabel(name) {
  return ACCURACY_METRIC_LABELS[name] || name;
}

// How a metric is shown: its display unit, the factor from its stored value, and its better direction. Ratios
// default to percentages; an explicit display setting overrides that without changing the metric's unit.
export function accuracyMetricDisplay(name) {
  const metric = ACCURACY_METRIC_SCALES[name] || {unit: "ratio", direction: "higher"};
  const display = metric.display || (metric.unit === "ratio" ? {unit: "%", scale: 100} : {unit: metric.unit, scale: 1});
  return {...display, direction: metric.direction};
}

export function accuracyDisplay(name, value) {
  const { unit, scale, direction } = accuracyMetricDisplay(name);
  return {number: value * scale, unit, direction};
}

// Percentages show two decimals and every other unit three.
function displayDecimals(unit) {
  return unit === "%" ? 2 : 3;
}

// A score as text: "40.10%" for a ratio or a percentage, "0.776 px" for pixels, and "—" (or blank) when missing.
export function formatAccuracy(name, value, { blank = false } = {}) {
  if (!Number.isFinite(value)) return blank ? "" : "—";
  const { number, unit } = accuracyDisplay(name, value);
  const text = number.toFixed(displayDecimals(unit));
  return unit && unit !== "%" ? `${text} ${unit}` : `${text}${unit}`;
}

// A score minus its reference score as the page shows them, signed: "+0.08" for 4.70% against 4.62%, so a
// percentage differs in percentage points. Both are rounded first, so the difference agrees with the two scores
// a reader sees. Equal shown scores read "±0.00".
export function formatAccuracyDifference(name, value, reference) {
  if (!Number.isFinite(value) || !Number.isFinite(reference)) return "";
  const { unit, scale } = accuracyMetricDisplay(name);
  const decimals = displayDecimals(unit);
  const shown = (score) => Number((score * scale).toFixed(decimals));
  const difference = (shown(value) - shown(reference)).toFixed(decimals);
  if (Number(difference) === 0) return `±${difference.replace("-", "")}`;
  return difference.startsWith("-") ? `−${difference.slice(1)}` : `+${difference}`;
}

// Known metrics follow the label order and any others follow them in the order given.
export function orderedMetricNames(names) {
  const known = Object.keys(ACCURACY_METRIC_LABELS);
  const rank = (name) => (known.includes(name) ? known.indexOf(name) : known.length);
  return [...names].sort((left, right) => rank(left) - rank(right));
}

// The only reference the browser shows: the source model scored by the model's baseline script on the
// package's own inputs, at the precision its conditions name. Scores the source model's authors published stay
// in model.yaml for engineers and are never shown or compared.
export const REFERENCE_ORIGINS = {
  baseline: { label: "Baseline", phrase: "baseline", title: "Baseline", id: "baseline-scores" },
};

// An entry without an origin is a published score. fp32_baseline is the earlier name of a baseline, which
// catalogs published before the rename still carry.
export function referenceOrigin(entry) {
  const origin = entry.origin || "published";
  return origin === "fp32_baseline" ? "baseline" : origin;
}

// The reference entries the browser shows: measured baselines only.
export function shownReferences(reference) {
  return (reference || []).filter((entry) => Object.hasOwn(REFERENCE_ORIGINS, referenceOrigin(entry)));
}

// The reference score of one origin for each metric on a dataset. A result measured on a different dataset has
// no comparable reference score, even when the metric names match.
export function referenceScores(reference, datasetId, origin = "baseline") {
  const scores = {};
  for (const entry of reference || []) {
    if (entry.dataset?.id !== datasetId || referenceOrigin(entry) !== origin) continue;
    for (const [name, value] of Object.entries(entry.metrics || {})) {
      if (Number.isFinite(value)) scores[name] = value;
    }
  }
  return scores;
}

// The reference a dataset's scores are compared with: its measured baseline. Null without one, so a model with
// only published scores shows its DevKit measurements without a difference.
export function comparisonOrigin(scoresByOrigin) {
  return Object.keys(scoresByOrigin.baseline || {}).length ? "baseline" : null;
}

// A dataset as readers know it: the name datasets/<id>.yaml gives it, such as "COCO 2017". A dataset without
// one goes by its Dataset Registry archive, such as "coco-2017 val".
export function datasetName(dataset) {
  return dataset.name || registryArchive(dataset);
}

// A Dataset Registry archive: its ID and variant, such as "coco-2017 val".
export function registryArchive(dataset) {
  return [dataset.id, dataset.variant].filter(Boolean).join(" ");
}
