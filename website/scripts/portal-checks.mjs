// What smoke-portal.mjs and capture-portal.mjs share: the preview server, the page problems both report, and the
// comparison of a rendered accuracy table with what model.yaml and datasets/ promise.
import {spawn} from 'node:child_process';
import {dirname, join} from 'node:path';
import {fileURLToPath} from 'node:url';

const siteDirectory = join(dirname(fileURLToPath(import.meta.url)), '..');
const preview = join(siteDirectory, '..', 'artifact-browser', 'preview.py');
const pageAssets = new Set(['document', 'script', 'stylesheet']);

export const portal = join(siteDirectory, 'portal-build');

export function startPreview({port, uiMode}) {
  const server = spawn(process.env.PYTHON || 'python3', [preview, '--root', portal, '--port', String(port)], {
    env: {...process.env, MODEL_BROWSER_UI_MODE: uiMode},
    stdio: ['ignore', 'pipe', 'inherit'],
  });
  const ready = new Promise((resolve, reject) => {
    server.once('exit', (code) => reject(new Error(`preview server exited with code ${code}`)));
    server.stdout.on('data', (chunk) => {
      const url = String(chunk).match(/Model browser preview: (\S+)/)?.[1];
      if (url) resolve(new URL(url));
    });
  });
  return {server, ready};
}

// Collect what stops a page from starting: an asset that does not load, an uncaught error, or a console error.
export function watchPage(page) {
  const problems = [];
  page.on('pageerror', (error) => problems.push(`uncaught error: ${error.message}`));
  page.on('console', (message) => {
    // Handled API 404s also log "Failed to load resource"; asset failures are caught below.
    if (message.type() === 'error' && !message.text().startsWith('Failed to load resource')) {
      problems.push(`console error: ${message.text()}`);
    }
  });
  page.on('response', (response) => {
    if (response.status() >= 400 && pageAssets.has(response.request().resourceType())) {
      problems.push(`${response.status()} ${response.url()}`);
    }
  });
  page.on('requestfailed', (request) => {
    if (pageAssets.has(request.resourceType())) {
      problems.push(`${request.failure()?.errorText} ${request.url()}`);
    }
  });
  return problems;
}

// The accuracy table as a visitor reads it, or null when the page has none. When Evaluation details is rendered
// (developer view), each row also carries the Additional metrics rows from its disclosure.
export function readAccuracyTable(page) {
  return page.evaluate(() => {
    const table = document.querySelector('.accuracy-table table');
    if (!table) return null;
    return [...table.querySelectorAll('tbody tr')].map((row) => {
      const [samples, ...scores] = [...row.querySelectorAll('td')];
      const dataset = row.dataset.accuracyDataset;
      const disclosure = document.querySelector(`details[data-disclosure="accuracy:${CSS.escape(dataset)}"]`);
      const details = disclosure
        ? [...disclosure.querySelectorAll('.metric-table tbody tr')].map((detail) => ({
            label: detail.querySelector('th').textContent.trim(),
            score: detail.querySelector('td')?.textContent.trim() || '',
          }))
        : null;
      return {
        dataset,
        label: row.querySelector('th').textContent.trim(),
        samples: samples.textContent.trim(),
        scores: scores.map((cell) => ({
          metric: cell.dataset.label,
          score: cell.querySelector('.accuracy-score').textContent.trim(),
          difference: cell.querySelector('.accuracy-difference')?.textContent.trim() || '',
        })),
        details,
      };
    });
  });
}

// Signed difference as formatAccuracyDifference renders it, such as "(+0.67)", "(−0.12)", or "(±0.00)".
const SIGNED_DIFFERENCE = /^\([+−±]\d+\.\d{2,3}\)$/;

// Every way the rendered table differs from what the model declares. expected comes from scripts/verify.py.
export function accuracyProblems(rows, expected) {
  if (!expected?.measured && !rows) return [];
  if (!rows) return ['the accuracy table is missing'];
  if (!expected) return ['the page shows accuracy for a build that declares none'];
  const problems = [];
  const rendered = new Map(rows.map((row) => [row.dataset, row]));
  const displayOrder = new Map(Object.keys(expected.units).map((metric, index) => [metric, index]));
  const rankOf = (metric) => displayOrder.get(metric) ?? Infinity;
  for (const row of rows) {
    if (!expected.datasets[row.dataset]) problems.push(`"${row.label}" is not a dataset this model declares`);
  }
  for (const [name, {label, required, baselines}] of Object.entries(expected.datasets)) {
    const row = rendered.get(name);
    if (!row) {
      problems.push(`${label}: the row is missing`);
      continue;
    }
    if (row.label !== label) problems.push(`"${row.label}" must read "${label}"`);
    if (!/\d/.test(row.samples)) problems.push(`${label}: no sample count`);
    const scores = new Map(row.scores.map((entry) => [entry.metric, entry]));
    const detailScores = Array.isArray(row.details)
      ? new Map(row.details.map((entry) => [entry.label, entry.score]))
      : null;
    // The table takes the first four metrics in display order; Evaluation details lists any that follow them.
    for (const metric of required) {
      const cell = scores.get(metric);
      if (cell) {
        if (cell.score === '—') problems.push(`${label}: no ${metric} score`);
        continue;
      }
      const overflowed = row.scores.length >= 4 && row.scores.every((entry) => rankOf(entry.metric) < rankOf(metric));
      if (!overflowed) {
        problems.push(`${label}: no ${metric} column`);
        continue;
      }
      if (!detailScores) continue;
      const bareLabel = metric.replace(/\s+[↑↓]$/, '');
      const detailScore = detailScores.get(bareLabel);
      if (detailScore === undefined) {
        problems.push(`${label}: no ${metric} in Evaluation details`);
      } else if (!detailScore || detailScore === '—') {
        problems.push(`${label}: no ${metric} score in Evaluation details`);
      } else {
        const unit = expected.units[metric];
        if (unit !== undefined && detailScore.replace(/^-?[\d.,]+\s*/, '') !== unit) {
          problems.push(`${label}: ${metric} in Evaluation details reads "${detailScore}", without its unit "${unit}"`);
        }
      }
    }
    for (const {metric, score, difference} of row.scores) {
      if (!Object.hasOwn(expected.units, metric)) problems.push(`${label}: "${metric}" is not a metric's label and direction`);
      if (!score) problems.push(`${label}: the ${metric} cell is empty`);
      if (!score || score === '—') continue;
      const unit = expected.units[metric];
      if (unit !== undefined && score.replace(/^-?[\d.,]+\s*/, '') !== unit) {
        problems.push(`${label}: ${metric} reads "${score}", without its unit "${unit}"`);
      }
      if (baselines.includes(metric) && !difference) {
        problems.push(`${label}: ${metric} has a measured baseline but shows no difference`);
      } else if (baselines.includes(metric) && !SIGNED_DIFFERENCE.test(difference)) {
        problems.push(`${label}: ${metric} difference "${difference}" is not a signed number`);
      }
      if (!baselines.includes(metric) && difference) problems.push(`${label}: ${metric} shows a difference without a measured baseline`);
    }
  }
  return problems;
}

// Layout faults a measurement can prove at the current width. A reviewer judges the rest.
export function layoutProblems(page) {
  return page.evaluate(async () => {
    const problems = [];
    // A lazy image below the fold has not been requested yet, so it could not have failed.
    await Promise.all([...document.images].filter((image) => image.loading === 'lazy').map((image) => {
      image.loading = 'eager';
      return image.complete || new Promise((resolve) => { image.onload = image.onerror = resolve; });
    }));
    const overflow = document.documentElement.scrollWidth - innerWidth;
    if (overflow > 0) problems.push(`the page is ${overflow}px wider than the screen`);
    // Guides and model READMEs may name these words, but a value on the page never reads as one.
    const nodes = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    while (nodes.nextNode()) {
      const {parentElement, data} = nodes.currentNode;
      const text = data.match(/\b(undefined|NaN)\b|\[object Object\]/)?.[0];
      if (!text || parentElement.closest('article, .model-documentation-body, script, style') || !parentElement.checkVisibility()) continue;
      problems.push(`the page shows the text "${text}"`);
    }
    for (const image of document.images) {
      if (image.complete && !image.naturalWidth && image.offsetParent) problems.push(`an image did not load: ${image.alt || image.src}`);
    }
    // A cell that scrolls inside its own region is reachable, so only the others must fit their card or table.
    const scrolls = (element) => element && (['auto', 'scroll'].includes(getComputedStyle(element).overflowX) || scrolls(element.parentElement));
    for (const cell of document.querySelectorAll('.accuracy-table th, .accuracy-table td, .detail-card th, .detail-card td')) {
      // Phones hide the heading row, because each stacked cell carries its own heading.
      if (cell.closest('thead')?.getBoundingClientRect().width <= 1) continue;
      const frame = cell.closest('.detail-card, .accuracy-table');
      const range = document.createRange();
      range.selectNodeContents(cell);
      const right = range.getBoundingClientRect().right;
      if (right > Math.min(cell.getBoundingClientRect().right, frame.getBoundingClientRect().right) + 1 && !scrolls(cell.parentElement)) {
        problems.push(`"${cell.textContent.trim()}" does not fit its ${frame.matches('.detail-card') ? 'card' : 'table cell'}`);
      }
    }
    return problems;
  });
}
