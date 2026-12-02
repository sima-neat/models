import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {test} from 'node:test';

const source = readFileSync(new URL('../../artifact-browser/model-view.js', import.meta.url), 'utf8');
const start = source.indexOf('function pipelineDiagram(');
const end = source.indexOf('\n}\n', start) + 2;
const pipelineDiagram = new Function('escapeHtml', 'humanize', `return (${source.slice(start, end)});`)(
  (value) => String(value).replaceAll('<', '&lt;'), (id) => id.replaceAll('_', ' '));

test('every step is one row between Input and Output, labelled with the processor it runs on', () => {
  const html = pipelineDiagram([
    {cpu: 'Resize the frame'}, {component: 'image_encoder'}, {cpu: 'Top 300 proposals'}, {component: 'decoder'},
  ]);
  const rows = [...html.matchAll(/<li class="([^"]+)">/g)].map((match) => match[1]);
  assert.deepEqual(rows, ['pipeline-end', 'pipeline-cpu', 'pipeline-component', 'pipeline-cpu', 'pipeline-component',
    'pipeline-end']);
  assert.match(html, /<span class="component-number">1<\/span><span class="pipeline-row"><span class="pipeline-processor">\(MLA\)<\/span>image encoder</);
  assert.match(html, /<span class="component-number">2<\/span><span class="pipeline-row"><span class="pipeline-processor">\(MLA\)<\/span>decoder</);
  assert.match(html, /<span class="pipeline-processor">\(CPU\)<\/span>Resize the frame</);
  assert.match(html, /<span class="pipeline-processor">\(CPU\)<\/span>Top 300 proposals</);
});
