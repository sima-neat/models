// Check each page scripts/verify.py planned in the assembled portal, and capture the ones a reviewer must see.
import {writeFileSync, readFileSync} from 'node:fs';
import {join} from 'node:path';
import {chromium} from 'playwright';
import {accuracyProblems, layoutProblems, readAccuracyTable, startPreview, watchPage} from './portal-checks.mjs';
import {portalConfig} from './portal-config.mjs';

const WIDTHS = [390, 768, 1440];
const THEMES = ['light', 'dark'];
const PARALLEL_PAGES = 4;

const [requestPath, output, resultsPath] = process.argv.slice(2);
const pages = JSON.parse(readFileSync(requestPath, 'utf8'));
const {uiMode: audience} = portalConfig();

async function settle(page) {
  // A model page adds its README after the first render, which moves everything below it.
  if (await page.locator('[data-model-card-body]').count()) {
    await page.locator('[data-model-card-body] .model-documentation-body').waitFor({timeout: 15_000});
  }
  await page.waitForFunction(() => !document.querySelector('.catalog-pending'), null, {timeout: 15_000});
  await page.evaluate(() => document.fonts.ready);
}

// Switch as a reader's choice does. The `data-theme` attribute alone leaves a guide's code blocks and the theme button behind.
async function switchTheme(page, theme) {
  await page.emulateMedia({colorScheme: theme});
  await page.evaluate((value) => {
    // A guide follows the system setting, and a model page follows its button.
    if (document.documentElement.dataset.theme !== value) document.querySelector('#theme-toggle')?.click();
  }, theme);
  await page.waitForFunction((value) => document.documentElement.dataset.theme === value, theme);
}

async function checkPage(browser, base, entry) {
  const page = await browser.newPage({viewport: {width: WIDTHS.at(-1), height: 1000}, reducedMotion: 'reduce'});
  const problems = watchPage(page);
  const layouts = new Map(); // each layout problem, with the widths and themes that show it
  const checkLayout = async (view) => {
    for (const problem of await layoutProblems(page)) layouts.set(problem, [...(layouts.get(problem) || []), view]);
  };
  const notes = [];
  const captures = [];
  // Capture from the top of the page, because a sticky header covers whatever it has been scrolled over.
  const shoot = async (name, section) => {
    const file = `${audience}/${entry.slug}/${name}.png`;
    await page.evaluate(() => scrollTo(0, 0));
    const clip = section ? await section.boundingBox() : undefined;
    await page.screenshot({path: join(output, file), fullPage: true, clip});
    captures.push(file);
  };
  try {
    await page.goto(new URL(entry.url, base).href);
    await page.locator(entry.ready).first().waitFor({timeout: 15_000});
    await settle(page);
    // A theme change fades, and a capture taken during the fade shows colors no visitor reads.
    await page.addStyleTag({content: '*, *::before, *::after { transition: none !important; animation: none !important; }'});
    if (entry.title && await page.locator('.detail-title h2').innerText() !== entry.title) {
      problems.push(`the page title must read "${entry.title}"`);
    }
    if (entry.compare_task) {
      const shown = await page.locator('.compare-filters select').first().inputValue();
      if (shown !== entry.compare_task) problems.push(`Compare shows ${shown} in place of ${entry.compare_task}`);
    }
    if (entry.model) {
      const rows = await readAccuracyTable(page);
      problems.push(...accuracyProblems(rows, entry.accuracy));
      if (entry.accuracy && !rows) notes.push('the preview has no accuracy result for this build, so its score rows were not checked');
    }
    if (audience === 'customer' && await page.locator('.developer-only:visible').count()) {
      problems.push('the customer view shows a developer-only part');
    }
    for (const width of WIDTHS) {
      await page.setViewportSize({width, height: 1000});
      for (const theme of THEMES) {
        await switchTheme(page, theme);
        await checkLayout(`${width}px ${theme}`);
        if (entry.same_as) continue;
        await shoot(`${width}-${theme}`);
        const accuracy = page.locator('#accuracy-section');
        if (await accuracy.count()) await shoot(`${width}-${theme}-accuracy`, accuracy);
      }
    }
    if (!entry.same_as && await page.locator('details:not([open])').count()) {
      await page.evaluate(() => document.querySelectorAll('details').forEach((details) => { details.open = true; }));
      for (const [width, theme] of [[390, 'dark'], [1440, 'light']]) {
        await page.setViewportSize({width, height: 1000});
        await switchTheme(page, theme);
        await checkLayout(`${width}px ${theme} with details open`);
        await shoot(`${width}-${theme}-open`);
      }
    }
  } catch (error) {
    problems.push(`the check stopped: ${error.message.split('\n')[0]}`);
  } finally {
    await page.close();
  }
  for (const [problem, views] of layouts) problems.push(`${problem} (${views.join(', ')})`);
  return {url: entry.url, audience, same_as: entry.same_as, problems, notes, captures};
}

const {server, ready} = startPreview({port: 0, uiMode: audience});
// A stopped run must not leave the preview behind.
for (const signal of ['SIGINT', 'SIGTERM']) process.once(signal, () => { server.kill(); process.exit(1); });
try {
  const base = await ready;
  const browser = await chromium.launch();
  try {
    const waiting = [...pages];
    const results = [];
    await Promise.all(Array.from({length: PARALLEL_PAGES}, async () => {
      while (waiting.length) results.push(await checkPage(browser, base, waiting.shift()));
    }));
    writeFileSync(resultsPath, JSON.stringify(results));
  } finally {
    await browser.close();
  }
} finally {
  server.kill();
}
