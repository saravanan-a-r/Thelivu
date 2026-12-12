// The page: load the model and index, then ask questions. The model lives in worker.js.

import { CACHE_NAME, CONFIG, downloadGroups, downloadList } from './config.js';

const $ = (id) => document.getElementById(id);
const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const megabytes = (bytes) => `${(bytes / 1e6).toFixed(bytes < 10e6 ? 1 : 0)} MB`;
const seconds = (ms) => (ms < 1000 ? `${ms < 10 ? ms.toFixed(1) : Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`);
const element = (tag, className, text) => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
};

let files = downloadList(); // the engine's size is corrected once the worker has chosen it
let bootFiles = files.filter((file) => file.startup); // loaded with the page
const modelFiles = files.filter((file) => !file.startup); // loaded by the button
const groups = downloadGroups(); // one table row per model or adapter
const bytesOf = (list) => list.reduce((sum, file) => sum + file.bytes, 0);
const OUTSIDE_QUESTION = 'How do I set up single sign-on?'; // not covered by the guide

let worker;
let catalogue;

/**
 * Several CPU threads need a "cross-origin isolated" page. GitHub Pages cannot send
 * those headers, so a small service worker (sw.js) adds them, after one reload.
 * Without it the demo still works, on one thread.
 */
async function isolate() {
  if (self.crossOriginIsolated || !('serviceWorker' in navigator)) return;
  try {
    if (sessionStorage.getItem('isolated')) return; // already tried: do not reload again
    sessionStorage.setItem('isolated', '1');
    await navigator.serviceWorker.register('sw.js');
    // Where service workers are blocked, `ready` may never settle: do not wait for ever.
    if (!(await Promise.race([navigator.serviceWorker.ready, wait(4000)]))) return;
    location.reload();
    await wait(10_000);
  } catch {
    // Blocked (private window, strict settings): carry on without it.
  }
}

async function cachedAlready() {
  try {
    const cache = await caches.open(CACHE_NAME);
    const kept = modelFiles.filter((file) => !file.fresh);
    return (await Promise.all(kept.map((file) => cache.match(file.url)))).every(Boolean);
  } catch {
    return false;
  }
}

// ---------------------------------------------------------------- loading

const rows = new Map();
const shares = new Map();
let samples = [];

function componentRow(file) { // `file` is a group: base model or adapter
  const row = element('tr');
  const name = element('td');
  const source = element('small');
  if (file.page) {
    const link = element('a', '', file.detail);
    link.href = file.page;
    link.target = '_blank';
    link.rel = 'noopener';
    source.append(link);
  } else {
    source.textContent = file.detail;
  }
  name.append(element('b', '', file.label), source);
  const status = element('td', 'status');
  const text = element('span', '', 'Waiting');
  const bar = element('progress');
  bar.max = 1;
  bar.value = 0;
  bar.setAttribute('aria-label', file.label);
  status.append(text, bar);
  row.append(name, element('td', '', file.purpose), element('td', 'num', megabytes(file.bytes)), status);
  return { row, text, bar };
}

function buildComponentTable() {
  rows.clear();
  shares.clear();
  samples = [];
  $('files').replaceChildren(
    ...groups.map((group) => {
      const parts = componentRow(group);
      rows.set(group.key, parts);
      return parts.row;
    }),
  );
  if (!CONFIG.answering) {
    const row = element('tr', 'unavailable');
    const name = element('td');
    name.append(element('b', '', 'Answering adapter'), element('small', '', 'not yet published'));
    row.append(
      name,
      element('td', '', 'Will let the model write an answer from the retrieved passages.'),
      element('td', 'num', '–'),
      element('td', 'status', 'In training'),
    );
    $('files').append(row);
  }
}

function onFile({ key, loaded, total, cached }) {
  const complete = loaded >= total;
  shares.set(key, loaded / total);
  const file = files.find((item) => item.key === key);
  const group = groups.find((item) => item.key === file.group);
  if (group) {
    const { row, text, bar } = rows.get(group.key);
    const members = files.filter((item) => item.group === group.key);
    const arrived = members.reduce((sum, item) => sum + item.bytes * (shares.get(item.key) ?? 0), 0);
    const all = members.every((item) => shares.get(item.key) >= 1);
    bar.value = arrived / group.bytes;
    row.classList.toggle('done', all);
    text.textContent = all ? (cached ? 'Ready (cached)' : 'Downloaded') : `${megabytes(Math.min(arrived, group.bytes))} of ${megabytes(group.bytes)}`;
  }

  // Weighted by the expected sizes, so an approximate size cannot push past 100%.
  const set = file.startup && booting ? bootFiles : modelFiles;
  const groupBytes = bytesOf(set);
  const done = set.reduce((sum, item) => sum + item.bytes * (shares.get(item.key) ?? 0), 0);
  const fraction = Math.min(1, done / groupBytes);
  if (booting) {
    $('boot-progress').value = fraction;
    $('boot-step').textContent = complete ? 'Ready' : `${file.label} · ${megabytes(loaded)} of ${megabytes(total)}`;
    return;
  }
  $('overall').value = fraction;
  $('percent').textContent = `${Math.floor(fraction * 100)}%`;
  $('phase').textContent = complete || !group ? '' : `Downloading the ${group.label.toLowerCase()}`;

  if (cached) return;
  const now = performance.now();
  samples.push({ now, done });
  samples = samples.filter((sample) => now - sample.now < 8000);
  const first = samples[0];
  if (now - first.now < 1500) return;
  const speed = (done - first.done) / ((now - first.now) / 1000);
  if (speed <= 0) return;
  const left = (groupBytes - done) / speed;
  const remaining = left > 90 ? `about ${Math.ceil(left / 60)} min left` : `about ${Math.ceil(left)} s left`;
  $('rate').textContent = fraction < 1 ? `${(speed / 1e6).toFixed(1)} MB/s · ${remaining}` : '';
}

function startWorker() {
  worker?.terminate();
  worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
  worker.onmessage = ({ data }) => handle(data);
  worker.onerror = (event) => {
    const message = event.message || 'The model stopped. This browser may be out of memory.';
    worker = null; // a new one is started on retry
    if (booting) return bootFailed(message);
    if ($('ask-section').hidden) return fail(message);
    return handle({ type: 'error', during: 'ask', message: `${message} Reload the page to start again.` });
  };
}

function startLoading() {
  $('start').disabled = true;
  $('start').textContent = 'Loading…';
  $('load-error').hidden = true;
  $('overall-block').hidden = false;
  $('components').open = true;
  $('phase').textContent = 'Starting';
  $('rate').textContent = '';

  if (!worker) startWorker();
  worker.postMessage({ type: 'load' });
}

function fail(message) {
  const hint = /memory|alloc/i.test(message)
    ? 'This device ran out of memory. Please use a desktop or laptop browser.'
    : 'Files that already arrived are kept, so a retry is quicker.';
  $('load-error-text').textContent = `${hint} (${message})`;
  $('load-error').hidden = false;
  $('start').textContent = 'Download and start';
  $('start').disabled = false;
}

let device = 'CPU';

function deviceText(where) {
  if (where.kind === 'webgpu') {
    device = 'GPU';
    return `Running on the GPU with WebGPU${where.name ? ` (${where.name})` : ''} in this tab.`;
  }
  device = 'CPU';
  const threads = `${where.threads} CPU thread${where.threads > 1 ? 's' : ''}`;
  return `Running on ${threads} in this tab${where.reason ? `, because ${where.reason}` : ''}.`;
}

function ready(data) {
  catalogue = data.catalogue;
  $('overall-block').hidden = true;
  $('start').hidden = true;
  $('setup-title').textContent = 'Step 1. Model loaded';
  $('setup-note').textContent = `${deviceText(data.device)} Nothing you type leaves your computer.`;
  $('components').open = false;

  $('examples').replaceChildren(
    ...[...catalogue.examples, OUTSIDE_QUESTION].map((question) => {
      const button = element('button', 'example', question);
      button.type = 'button';
      if (question === OUTSIDE_QUESTION) button.append(element('small', '', 'not in the guide'));
      button.onclick = () => {
        $('question').value = question;
        ask(question);
      };
      return button;
    }),
  );
  $('ask-section').hidden = false;
  $('question').focus({ preventScroll: true });
  $('ask-section').scrollIntoView({ block: 'start' });
}

// ---------------------------------------------------------------- start-up screen

let booting = true;
let booted;

function bootFailed(message) {
  $('boot-progress').hidden = true;
  $('boot-step').hidden = true;
  $('boot-error-text').textContent = `The demo could not load: ${message}`;
  $('boot-error').hidden = false;
}

function bootDone() {
  booting = false;
  const screen = $('boot');
  screen.classList.add('leaving');
  setTimeout(() => screen.remove(), 450);
}

// ---------------------------------------------------------------- the document viewer

const canEmbed = () => navigator.pdfViewerEnabled && 'credentialless' in HTMLIFrameElement.prototype && innerWidth > 800;

function read(page) {
  const frame = element('iframe');
  frame.credentialless = true;
  frame.title = 'The guide';
  frame.src = page ? `${$('open-pdf').href}#page=${page}` : $('open-pdf').href;
  $('reader-frame').replaceChildren(frame);
  $('reader').showModal();
}

// ---------------------------------------------------------------- asking

let current = 0;
let busy = false;
let retrieval = null;

function stage(name, state, note) {
  const item = $(`stage-${name}`);
  item.dataset.state = state;
  item.querySelector('em').textContent = note;
}

function setBusy(value) {
  busy = value;
  $('send').disabled = value;
  $('send').textContent = value ? 'Working…' : CONFIG.answering ? 'Ask' : 'Search';
  for (const button of $('examples').children) button.disabled = value;
}

function ask(raw) {
  const question = raw.trim();
  if (!question || busy) return;
  setBusy(true);
  current += 1;
  retrieval = null;
  $('ask-error').hidden = true;
  $('result').hidden = false;
  $('answer').hidden = true;
  $('passages-note').hidden = true;
  $('passages').replaceChildren(...Array.from({ length: CONFIG.topK }, () => element('li', 'passage placeholder')));
  $('asked').textContent = `“${question}”`;
  stage('embed', 'busy', 'Running the model…');
  stage('retrieve', 'waiting', 'Waiting');
  stage('generate', 'waiting', 'Waiting');
  $('result').scrollIntoView({ block: 'start' });
  worker.postMessage({ type: 'ask', id: current, question });
}

function showPassages({ scores, top }) {
  $('passages').replaceChildren(
    ...top.map((index, position) => {
      const chunk = catalogue.chunks[index];
      const item = element('li', 'passage');
      item.id = `passage-${position + 1}`;
      item.style.animationDelay = `${position * 60}ms`;

      const head = element('div', 'passage-head');
      const meta = element('span', 'meta');
      const score = scores[index];
      const similarity = element('span', 'similarity');
      const meter = element('span', 'meter');
      meter.style.setProperty('--score', Math.max(0, Math.min(1, score)));
      similarity.append(meter, element('span', '', score.toFixed(3)));
      similarity.title = 'Cosine similarity between the question and this passage';
      const link = element('a', '', `Page ${chunk.page} ↗`);
      link.href = `${$('open-pdf').href}#page=${chunk.page}`;
      link.target = '_blank';
      link.rel = 'noopener';
      meta.append(link);
      if (canEmbed()) {
        const view = element('button', '', 'View here');
        view.type = 'button';
        view.onclick = () => read(chunk.page);
        meta.append(view);
      }
      head.append(element('span', 'rank', String(position + 1)), element('span', 'crumb', chunk.section.slice(-2).join(' › ')), similarity);
      const text = element('p', 'passage-text clamped', chunk.text);
      const more = element('button', 'more', 'Show more');
      more.type = 'button';
      more.onclick = () => {
        more.textContent = text.classList.toggle('clamped') ? 'Show more' : 'Show less';
      };
      meta.prepend(more);
      item.append(head, text, meta);
      return item;
    }),
  );
  $('passages-note').hidden = false;
  $('passages').scrollTop = 0;
}

/** Answer text, with [1]-style citations turned into links to the passages. */
function writeInto(node, text) {
  node.replaceChildren(
    ...text.split(/(\[\d\])/).map((part) => {
      const cited = /^\[(\d)\]$/.exec(part);
      if (!cited || Number(cited[1]) < 1 || Number(cited[1]) > CONFIG.topK) return document.createTextNode(part);
      const link = element('a', 'cite', cited[1]);
      link.href = `#passage-${cited[1]}`;
      return link;
    }),
  );
}

function answerPanel(title, bodyClass, body, unavailable = false) {
  const panel = $('answer');
  panel.hidden = false;
  panel.classList.toggle('unavailable', unavailable);
  panel.replaceChildren(element('h4', '', title), element('p', bodyClass, body));
  return panel.lastChild;
}

function handle(data) {
  if (data.type === 'file') return onFile(data);
  if (data.type === 'stage') {
    $('phase').textContent = data.text;
    return $('rate').replaceChildren();
  }
  if (data.type === 'engine') {
    files = downloadList(CONFIG, data.kind);
    bootFiles = files.filter((file) => file.startup);
    return undefined;
  }
  if (data.type === 'prepared') {
    catalogue = data.catalogue;
    return booted?.();
  }
  if (data.type === 'ready') return ready(data);
  if (data.type === 'error') {
    if (data.during === 'prepare') return bootFailed(data.message);
    if (data.during === 'load') return fail(data.message);
    stage('embed', 'waiting', 'Stopped');
    $('ask-error').textContent = `The question could not be processed: ${data.message}`;
    $('ask-error').hidden = false;
    return setBusy(false);
  }
  if (data.id !== current) return undefined;

  if (data.type === 'embedded') {
    stage('embed', 'done', `${data.tokens} tokens · ${seconds(data.ms)} · ${device}`);
    stage('retrieve', 'busy', 'Comparing vectors…');
  } else if (data.type === 'results') {
    retrieval = data;
    stage('retrieve', 'done', `${catalogue.chunks.length} passages · ${seconds(data.ms)}`);
    showPassages(data);
  } else if (data.type === 'writing') {
    stage('generate', 'busy', 'Writing…');
    answerPanel('Answer', 'writing', 'The model is reading the passages…');
  } else if (data.type === 'partial') {
    const body = $('answer').lastChild;
    body.className = 'written';
    writeInto(body, data.text);
  } else if (data.type === 'answer') {
    if (data.available) {
      stage('generate', 'done', seconds(data.ms));
      writeInto(answerPanel('Answer', 'written', ''), data.text || 'The model returned an empty answer.');
      if (!data.finished) $('answer').append(element('p', 'note', 'Cut off at the length limit.'));
    } else {
      stage('generate', 'skipped', 'Not available yet');
      const section = catalogue.chunks[retrieval.top[0]].section.at(-1);
      answerPanel(
        'Answer generation is not available yet',
        '',
        `The answering adapter is still in training. The passages on the right come straight from the guide; the closest one is from “${section}”.`,
        true,
      );
    }
    setBusy(false);
  }
  return undefined;
}

// ---------------------------------------------------------------- start

async function main() {
  await isolate();
  buildComponentTable();
  if (CONFIG.answering) {
    $('generation-tag').textContent = 'Available';
    $('generation-tag').className = 'tag live';
  }
  $('reader').onclose = () => $('reader-frame').replaceChildren();
  $('boot-retry').onclick = () => location.reload();

  if (!('Worker' in window) || !('WebAssembly' in window)) {
    bootDone();
    $('setup-note').textContent = 'This browser cannot run the model. Please use a current desktop browser.';
    return;
  }

  // The vector index and the inference engine load with the page.
  $('boot-step').textContent = 'Loading the vector index and inference engine';
  const prepared = new Promise((resolve) => {
    booted = resolve;
  });
  startWorker();
  // ?engine=cpu or ?engine=webgpu in the address overrides the automatic choice.
  worker.postMessage({ type: 'prepare', engine: new URLSearchParams(location.search).get('engine') });
  await prepared;
  bootDone();

  $('setup-note').textContent = `About ${Math.round(bytesOf(modelFiles) / 1e6)} MB from Hugging Face, downloaded once and kept in your browser’s cache.`;
  if (await cachedAlready()) {
    $('setup-note').textContent = 'The model files are already in your browser’s cache, so this starts without a large download.';
    $('start').textContent = 'Start';
  }
  if (innerWidth < 800 || (navigator.deviceMemory && navigator.deviceMemory < 4)) {
    $('device-warning').textContent = 'This looks like a small device. The model needs a lot of memory; a laptop or desktop is recommended.';
    $('device-warning').hidden = false;
  }
  $('start').disabled = false;
  $('start').onclick = startLoading;
  $('retry').onclick = startLoading;
  $('ask').onsubmit = (event) => {
    event.preventDefault();
    ask($('question').value);
  };
}

main().catch((error) => {
  if (booting) return bootFailed(error.message);
  $('setup-note').textContent = `The demo could not start: ${error.message}. Reload to try again.`;
  return undefined;
});
