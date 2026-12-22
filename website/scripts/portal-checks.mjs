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

// The accuracy table as a visitor reads it, or null when the page has none.
export function readAccuracyTable(page) {
  return page.evaluate(() => {
    const table = document.querySelector('.accuracy-table table');
    if (!table) return null;
    return [...table.querySelectorAll('tbody tr')].map((row) => {
      const [samples, ...scores] = [...row.querySelectorAll('td')];
      return {
        dataset: row.dataset.accuracyDataset,
        label: row.querySelector('th').textContent.trim(),
        samples: samples.textContent.trim(),
        scores: scores.map((cell) => ({
          metric: cell.dataset.label,
          score: cell.querySelector('.accuracy-score').textContent.trim(),
          difference: cell.querySelector('.accuracy-difference')?.textContent.trim() || '',
        })),
      };
    });
  });
}

// Every way the rendered table differs from what the model declares. expected comes from scripts/verify.py.
export function accuracyProblems(rows, expected) {
  if (!expected?.measured && !rows) return [];
  if (!rows) return ['the accuracy table is missing'];
  if (!expected) return ['the page shows accuracy for a build that declares none'];
  const problems = [];
  const rendered = new Map(rows.map((row) => [row.dataset, row]));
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
    // The table has four metric columns; Evaluation details lists the rest.
    for (const metric of required) {
      if (!scores.has(metric) && row.scores.length < 4) problems.push(`${label}: no ${metric} column`);
      if (scores.get(metric)?.score === '—') problems.push(`${label}: no ${metric} score`);
    }
    for (const {metric, score, difference} of row.scores) {
      if (!Object.hasOwn(expected.units, metric)) problems.push(`${label}: "${metric}" is not a metric's label and direction`);
      if (!score) problems.push(`${label}: the ${metric} cell is empty`);
      if (!score || score === '—') continue;
      const unit = expected.units[metric];
      if (unit !== undefined && score.replace(/^-?[\d.,]+\s*/, '') !== unit) {
        problems.push(`${label}: ${metric} reads "${score}", without its unit "${unit}"`);
      }
      if (baselines.includes(metric) && !difference) problems.push(`${label}: ${metric} has a measured baseline but shows no difference`);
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
