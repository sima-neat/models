// Accuracy section of the model page: one table of measured scores per dataset, each beside its difference from
// the FP32 baseline or the published score, then coverage and the reference scores.
import {
  REFERENCE_ORIGINS, accuracyDisplay, accuracyMetricDisplay, accuracyMetricLabel, comparisonOrigin, datasetName,
  formatAccuracy, formatAccuracyDifference, orderedMetricNames, referenceOrigin, referenceScores, registryArchive,
} from "./accuracy-metrics.js";
import { formatDate } from "./metrics.js";
import { readAccuracy } from "./model-report.js";
import { shows } from "./state.js";
import { icons, escapeHtml, disclosure } from "./ui.js";
import {
  humanize, keyValue, measurementSource, targetName, trustedHttpsUrl, variantSectionTitle,
} from "./page-parts.js";

// The first metrics in display order are the table's columns; Evaluation details lists any further metrics.
const ACCURACY_TABLE_METRICS = 4;

// The registry does not preserve a result's metric order, so known metrics follow the label order and
// any others follow them in the order they arrive.
function orderedAccuracyMetrics(metrics) {
  return orderedMetricNames(Object.keys(metrics)).map((name) => [name, metrics[name]]);
}

// The first accuracy metric of a build's first dataset and the source model's reference score, for the Compare
// page and the catalog.
export function accuracyHeadline(variant) {
  const result = readAccuracy(variant.accuracy);
  if (result.kind === "missing" && variant.trial?.measurement) {
    // A lab measurement has no registry dataset hash. Never plot it against another build or quote a delta.
    const { metrics, dataset } = variant.trial.measurement;
    const [name, value] = orderedAccuracyMetrics(metrics)[0];
    return { label: `${accuracyMetricLabel(name)} (lab)`, value: formatAccuracy(name, value), dataset, comparisonKey: null };
  }
  if (result.kind !== "supported" || !result.value.datasets.length) return null;
  const { metrics, dataset } = result.value.datasets[0];
  const [name, value] = orderedAccuracyMetrics(metrics)[0] || [];
  if (!name) return null;
  const display = accuracyDisplay(name, value);
  return {
    label: accuracyMetricLabel(name), value: formatAccuracy(name, value),
    reference: formatAccuracy(name, referenceScores(variant.reference, dataset.id)[name], { blank: true }),
    numericValue: display.number,
    unit: display.unit,
    direction: display.direction,
    dataset,
    comparisonKey: dataset.id ? JSON.stringify([dataset.id, dataset.variant, dataset.split, dataset.sha256, name]) : null,
  };
}

// The build profile's accuracy run, with the published and FP32 baseline scores on the same dataset.
export function accuracyPanel(variant, modelId) {
  const reference = variant.reference?.length ? variant.reference : variant.trial?.reference || [];
  const referenceMarkup = shows.referenceTables ? referenceDisclosures(reference) : "";
  const result = readAccuracy(variant.accuracy);
  if (result.kind === "missing") return referenceAccuracySection(reference, variant);
  if (result.kind === "unsupported") {
    return `<section id="accuracy-section" class="accuracy-section" tabindex="-1">
      ${variantSectionTitle("Accuracy", variant)}
      <p class="muted-message">This result format is not supported by this browser.</p>
      ${referenceMarkup}
    </section>`;
  }
  const { datasets, tool, timestamp } = result.value;
  const measured = `${timestamp ? `Measured ${escapeHtml(formatDate(timestamp, false))}` : ""}${measurementSource(variant.accuracy.run, modelId)}`;
  const results = datasets.map((entry) => ({
    ...entry, label: datasetLabel(entry, datasets), ...datasetReferences(reference, entry.dataset.id),
  }));
  const columns = orderedMetricNames([...new Set(results.flatMap(({ metrics }) => Object.keys(metrics)))])
    .slice(0, ACCURACY_TABLE_METRICS);
  const details = shows.evaluationDetails
    ? results.map((entry) => evaluationDetails(entry, tool, columns, results.length > 1)).join("") : "";
  return `<section id="accuracy-section" class="accuracy-section" tabindex="-1">
    ${variantSectionTitle("Accuracy", variant, evaluatedOn(results, targetName(variant.accuracy.run)))}
    <p class="accuracy-scope">${measured}</p>
    ${accuracyTable(results, columns)}
    ${details}
    ${referenceMarkup}
  </section>`;
}

// A dataset as its row names it: its display name, or its model.yaml name when another dataset of the result
// has the same display name, such as two variants of one dataset.
function datasetLabel({ name, dataset }, datasets) {
  const display = datasetName(dataset);
  const shared = datasets.filter((entry) => datasetName(entry.dataset) === display).length > 1;
  return display && !shared ? display : name;
}

// Each origin's reference scores on a dataset, keyed by origin.
function scoresByOrigin(reference, datasetId) {
  return Object.fromEntries(Object.keys(REFERENCE_ORIGINS).map((origin) => [origin, referenceScores(reference, datasetId, origin)]));
}

// Keep the entries alongside the scores so each difference can cite its own source and note.
function datasetReferences(reference, datasetId) {
  return {
    scores: scoresByOrigin(reference, datasetId),
    entries: reference.filter((entry) => entry.dataset?.id === datasetId),
  };
}

// A score's difference from the dataset's reference score, in brackets after the score. Its tooltip gives the
// reference score.
function accuracyDifference(metric, value, origin, scores) {
  const reference = scores[origin]?.[metric];
  const difference = formatAccuracyDifference(metric, value, reference);
  if (!difference) return "";
  const score = `${REFERENCE_ORIGINS[origin].label} ${formatAccuracy(metric, reference)}`;
  return ` <span class="accuracy-difference" tabindex="0" role="img" aria-label="${escapeHtml(`${difference} from ${score}`)}" data-tooltip="${escapeHtml(score)}">(${escapeHtml(difference)})</span>`;
}

// A metric's better direction as an arrow and in words: ↓ when a lower score is better.
function metricDirection(metric) {
  const lower = accuracyMetricDisplay(metric).direction === "lower";
  return { arrow: lower ? "↓" : "↑", meaning: `${lower ? "Lower" : "Higher"} is better` };
}

// A metric's column heading with its better direction, such as "WER ↓".
function metricHeading(metric) {
  const { arrow, meaning } = metricDirection(metric);
  return `${escapeHtml(accuracyMetricLabel(metric))}&nbsp;<span role="img" aria-label="${meaning}" title="${meaning}">${arrow}</span>`;
}

// The reference a dataset's differences compare with, linked to its source when it names one.
function referencePhrase(origin, source) {
  const phrase = escapeHtml(REFERENCE_ORIGINS[origin].phrase);
  return source
    ? `<a class="measurement-link" href="${escapeHtml(source)}" target="_blank" rel="noreferrer">${phrase}${icons.external}</a>`
    : phrase;
}

// One published source can cover several metrics. Cite only entries that supplied a visible difference.
function comparedReferences(label, entries, origin, metrics) {
  const compared = [];
  for (const entry of entries) {
    if (referenceOrigin(entry) !== origin) continue;
    const names = metrics.filter((name) => Number.isFinite(entry.metrics?.[name]));
    if (!names.length) continue;
    const reference = referencePhrase(origin, trustedHttpsUrl(entry.source)?.href);
    compared.push({ label, names, reference, note: entry.note });
  }
  if (compared.length > 1) {
    for (const entry of compared) {
      entry.label += ` ${entry.names.map(accuracyMetricLabel).join(", ")}`;
    }
  }
  return compared;
}

// A percentage changes by percentage points. Other differences keep the displayed score's unit.
function differenceUnits(metric) {
  const { unit } = accuracyMetricDisplay(metric);
  if (unit === "%") return "in percentage points";
  if (unit === "px") return "in pixels";
  return "as a decimal";
}

function comparisonCaption(compared, multipleDatasets) {
  if (!compared.length) return "";
  const metrics = [...new Set(compared.flatMap((entry) => entry.names))];
  const units = metrics.map(differenceUnits);
  const sameUnit = units.every((value) => value === units[0]);
  const unit = sameUnit ? units[0] : new Intl.ListFormat("en").format(
    metrics.map((name, index) => `${accuracyMetricLabel(name)} ${units[index]}`),
  );
  const [{ reference }] = compared;
  const shared = compared.every((entry) => entry.reference === reference);
  const unitLabel = sameUnit ? escapeHtml(unit) : `(${escapeHtml(unit)})`;
  const text = shared
    ? `Difference from the ${reference}, ${escapeHtml(unit)}.`
    : `Difference ${unitLabel}: ${compared.map((entry) => `${escapeHtml(entry.label)} from the ${entry.reference}`).join(", ")}.`;
  const labelNotes = multipleDatasets || compared.length > 1;
  const notes = compared.filter((entry) => entry.note).map(({ label, note }) =>
    ` ${labelNotes ? escapeHtml(label) + ": " : ""}${escapeHtml(sentence(note))}`);
  return `<p id="accuracy-caption" class="accuracy-caption">(±) ${text}${notes.join("")}</p>`;
}

// One row per dataset and one column per metric. Each score is followed by its difference from the dataset's
// reference: the FP32 baseline, or the published score when the model has no baseline there.
function accuracyTable(results, columns) {
  if (!results.length) return "";
  const compared = [];
  const rows = results.map(({ name, label, metrics, dataset, scores, entries }) => {
    const origin = comparisonOrigin(scores);
    const differences = columns.map((metric) => accuracyDifference(metric, metrics[metric], origin, scores));
    const comparedMetrics = columns.filter((_, index) => differences[index]);
    compared.push(...comparedReferences(label, entries, origin, comparedMetrics));
    // At phone width each cell carries its own heading, so the label holds the direction too.
    const cells = columns.map((metric, index) => (
      `<td data-label="${escapeHtml(`${accuracyMetricLabel(metric)} ${metricDirection(metric).arrow}`)}"><span class="accuracy-score">${escapeHtml(formatAccuracy(metric, metrics[metric]))}</span>${differences[index]}</td>`
    )).join("");
    return `<tr data-accuracy-dataset="${escapeHtml(name)}"><th scope="row">${escapeHtml(label)}</th><td data-label="Samples">${escapeHtml(evaluatedSamples(dataset) || "—")}</td>${cells}</tr>`;
  }).join("");
  const headings = columns.map((metric) => `<th scope="col">${metricHeading(metric)}</th>`).join("");
  const caption = comparisonCaption(compared, results.length > 1);
  return `<div class="accuracy-table"><table${caption ? ' aria-describedby="accuracy-caption"' : ""}><thead><tr><th scope="col">Dataset</th><th scope="col">Samples</th>${headings}</tr></thead><tbody>${rows}</tbody></table>${caption}</div>`;
}

// The metrics the accuracy table has no column for. The Published column always shows; the FP32 baseline column
// only when the model has a baseline here.
function additionalMetricTable(metrics, scores, columns) {
  const origins = Object.keys(REFERENCE_ORIGINS).filter((origin) => origin === "published" || Object.keys(scores[origin]).length);
  const rows = orderedAccuracyMetrics(metrics).filter(([name]) => !columns.includes(name)).map(([name, value]) => (
    `<tr><th scope="row">${escapeHtml(accuracyMetricLabel(name))}</th><td>${escapeHtml(formatAccuracy(name, value))}</td>${origins.map((origin) => `<td>${escapeHtml(formatAccuracy(name, scores[origin][name]))}</td>`).join("")}</tr>`
  )).join("");
  if (!rows) return "";
  const headers = origins.map((origin) => `<th scope="col">${escapeHtml(REFERENCE_ORIGINS[origin].label)}</th>`).join("");
  return `<div class="metric-table"><h4>Additional metrics</h4><div class="metric-table-wrap"><table><thead><tr><th scope="col">Metric</th><th scope="col">Value</th>${headers}</tr></thead><tbody>${rows}</tbody></table></div></div>`;
}

// Conditions are written as a phrase, such as "640x640, FP32"; notes may already end a sentence.
function sentence(text = "") {
  return !text || /[.!?]$/.test(text) ? text : `${text}.`;
}

// One row per origin the model has, listing that origin's entries.
function referenceDisclosures(reference) {
  return Object.entries(REFERENCE_ORIGINS).map(([origin, { title, id }]) => {
    const entries = reference.filter((entry) => referenceOrigin(entry) === origin);
    if (!entries.length) return "";
    return disclosure(id, title, referenceTables(entries), `${entries.length} ${entries.length === 1 ? "source" : "sources"}`);
  }).join("");
}

// Each reference entry with the dataset and conditions it was measured on, and where it came from.
function referenceTables(reference) {
  return reference.map((entry) => {
    const { label } = REFERENCE_ORIGINS[referenceOrigin(entry)] || REFERENCE_ORIGINS.published;
    const metrics = entry.metrics || {};
    const rows = orderedMetricNames(Object.keys(metrics)).map((name) => (
      `<tr><th scope="row">${escapeHtml(accuracyMetricLabel(name))}</th><td>${escapeHtml(formatAccuracy(name, metrics[name]))}</td></tr>`
    )).join("");
    const source = trustedHttpsUrl(entry.source);
    const link = source
      ? ` <a class="measurement-link" href="${escapeHtml(source.href)}" target="_blank" rel="noreferrer">Source${icons.external}</a>`
      : entry.script ? ` Measured by ${escapeHtml(entry.script)}.` : "";
    return `<div class="metric-table published-scores"><h4>${escapeHtml(`${entry.dataset?.id || ""} ${entry.dataset?.split || ""}`.trim())}</h4>
      <p class="disclosure-text">${escapeHtml(sentence(entry.conditions))}${entry.note ? ` ${escapeHtml(sentence(entry.note))}` : ""}${link}</p>
      <div class="metric-table-wrap"><table><thead><tr><th scope="col">Metric</th><th scope="col">${escapeHtml(label)}</th></tr></thead><tbody>${rows}</tbody></table></div></div>`;
  }).join("");
}

// Render the same score table as a registry result, but cite the lab report rather than a CI workflow.
// The source model's published scores may cover different splits, so keep them separate from the measurement.
function trialMeasurement({ dataset, metrics, conditions, note, source }) {
  const url = trustedHttpsUrl(source);
  const link = url ? ` <a class="measurement-link" href="${escapeHtml(url.href)}" target="_blank" rel="noreferrer">Lab report${icons.external}</a>` : "";
  const row = { name: dataset.id, label: datasetName(dataset), dataset, metrics, ...datasetReferences([], dataset.id) };
  return `<p class="accuracy-scope"><strong>Lab measurement.</strong> ${escapeHtml(conditions)}${link}</p>
    ${accuracyTable([row], orderedMetricNames(Object.keys(metrics)))}
    ${note ? `<p class="accuracy-scope">${escapeHtml(note)}</p>` : ""}`;
}

// A build without a registry accuracy result still shows each reference origin under its own explanation.
const REFERENCE_SCOPES = {
  published: "The model's authors published these scores for the source model.",
  fp32_baseline: "The FP32 source model scores these on the package's own inputs.",
};

function referenceAccuracySection(reference, variant) {
  const { measurement, reason } = variant.trial || {};
  if (!reference.length && !measurement) return "";
  const result = measurement ? trialMeasurement(measurement)
    : `<p class="accuracy-scope">No accuracy result for this build yet.${reason ? " " + escapeHtml(reason) : ""}</p>`;
  const groups = Object.keys(REFERENCE_ORIGINS).map((origin) => {
    const entries = reference.filter((entry) => referenceOrigin(entry) === origin);
    return entries.length ? `<p class="accuracy-scope">${escapeHtml(REFERENCE_SCOPES[origin])}</p>${referenceTables(entries)}` : "";
  }).join("");
  return `<section id="accuracy-section" class="accuracy-section" tabindex="-1">
    ${variantSectionTitle("Accuracy", variant)}
    ${result}
    ${groups}
  </section>`;
}

// A run that evaluated every sample of its split has full coverage; any other run evaluated a sampled subset.
function fullCoverage(dataset) {
  return Number.isInteger(dataset.evaluated_samples) && dataset.evaluated_samples === dataset.available_samples;
}

// The samples a run evaluated, such as "5,000", or "500 of 5,000" for a sampled subset.
function evaluatedSamples(dataset) {
  if (!Number.isInteger(dataset.evaluated_samples) || !Number.isInteger(dataset.available_samples)) return "";
  const evaluated = dataset.evaluated_samples.toLocaleString();
  return fullCoverage(dataset) ? evaluated : `${evaluated} of ${dataset.available_samples.toLocaleString()}`;
}

// How an accuracy result was measured, such as "The compiled model ran on the Modalix DevKit and was evaluated
// on COCO 2017 using 5,000 samples."
function evaluatedOn(results, target) {
  if (!results.length) return "";
  const evaluations = results.map(({ label, dataset }) => {
    const samples = evaluatedSamples(dataset);
    return `on ${label}${samples ? ` using ${samples} samples` : ""}`;
  });
  return `The compiled model ran on the ${target} DevKit and was evaluated ${new Intl.ListFormat("en").format(evaluations)}.`;
}

// How one dataset was evaluated, for the developer view. With several datasets, each row names its dataset.
function evaluationDetails({ name, label, metrics, dataset, details, scores }, tool, columns, titled) {
  const full = fullCoverage(dataset);
  const coverageLabel = full ? "Full coverage" : "Sampled coverage";
  const coverageExplanation = full
    ? "Every sample in the dataset split was evaluated."
    : "A deterministic subset of the dataset split was evaluated.";
  const context = `${keyValue("Dataset archive", registryArchive(dataset))}${keyValue("Measured on", "DevKit")}${keyValue("Runtime", tool)}${Object.entries(details)
    .map(([key, value]) => keyValue(humanize(key), typeof value === "object" ? JSON.stringify(value) : String(value))).join("")}`;
  const evaluation = `<p class="disclosure-text"><strong>${coverageLabel}.</strong> ${escapeHtml(coverageExplanation)}</p>
      <dl class="key-grid">${context}</dl>
      ${additionalMetricTable(metrics, scores, columns)}`;
  const title = titled ? `Evaluation details: ${label}` : "Evaluation details";
  return disclosure(`accuracy:${name}`, title, evaluation, coverageLabel);
}
