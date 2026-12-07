// The page: welcome, download, then the desk. The model lives in worker.js.

import { CACHE_NAME, CATALOGUE_URL, CONFIG, downloadList } from './config.js';
import { readCatalogue } from './lib/catalogue.js';
import { startQuiz } from './quiz.js';

const $ = (id) => document.getElementById(id);
const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
const megabytes = (bytes) => `${(bytes / 1e6).toFixed(bytes < 10e6 ? 1 : 0)} MB`;
const element = (tag, className, text) => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
};

const files = downloadList();
const totalBytes = files.reduce((sum, file) => sum + file.bytes, 0);
let catalogue;
let worker;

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

function show(screen) {
  for (const section of document.querySelectorAll('.screen')) section.hidden = section.id !== screen;
  scrollTo({ top: 0 });
}

async function cachedAlready() {
  try {
    const cache = await caches.open(CACHE_NAME);
    return (await Promise.all(files.map((file) => cache.match(file.url)))).every(Boolean);
  } catch {
    return false;
  }
}

// ---------------------------------------------------------------- download

const rows = new Map();
const progress = new Map();
const MOODS = [
  [0, 'Negotiating with your Wi-Fi…'],
  [0.08, 'Carrying very heavy books up the stairs…'],
  [0.3, 'Still carrying. They are mostly numbers.'],
  [0.5, 'Halfway. The librarian is doing stretches.'],
  [0.7, 'Alphabetising 750 million parameters…'],
  [0.9, 'Nearly there. Someone find the librarian’s glasses.'],
  [1, 'Delivered. Setting up the desk…'],
];
const FACTS = [
  'The guide is cut into short passages of whole sentences, each turned into a list of 1,024 numbers.',
  'Your question gets the same treatment. The closest lists of numbers win.',
  'Searching the whole guide takes a few thousandths of a second. Reading your question takes longer.',
  'The adapter that teaches the model to search is about 60 MB. It plugs into the base model while it runs.',
  'In our test of 96 questions, the right passage was in the top five 93 times out of 100.',
  'Nothing you type is sent anywhere. You could unplug the internet after this download.',
];

let samples = [];
let moodShown = '';

function buildFileList() {
  rows.clear();
  progress.clear();
  samples = [];
  moodShown = '';
  $('rate').textContent = '';
  $('files').replaceChildren(
    ...files.map((file) => {
      const row = element('li');
      const name = element('span', 'file-name', file.label);
      name.append(element('small', '', file.detail));
      const bar = element('progress');
      bar.max = 1;
      bar.value = 0;
      bar.setAttribute('aria-label', file.detail);
      const amount = element('span', 'amount', megabytes(file.bytes));
      row.append(name, bar, amount);
      rows.set(file.key, { row, bar, amount });
      return row;
    }),
  );
  if (!CONFIG.answering) {
    const later = element('li', 'later');
    const name = element('span', 'file-name', 'The writer');
    name.append(element('small', '', 'answering adapter'));
    later.append(name, element('span', 'later-note', 'still at school, arrives later'));
    $('files').append(later);
  }
  $('shelf').replaceChildren(
    ...Array.from({ length: 36 }, (_, i) => {
      const spine = element('i');
      spine.style.setProperty('--h', `${62 + ((i * 37) % 36)}%`);
      spine.style.setProperty('--tint', i % 5);
      return spine;
    }),
  );
}

function onFile({ key, loaded, total, cached }) {
  const row = rows.get(key);
  row.bar.value = loaded / total;
  row.row.classList.toggle('done', loaded >= total);
  row.amount.textContent = loaded >= total ? (cached ? 'saved earlier' : '✓') : `${megabytes(loaded)} of ${megabytes(total)}`;
  progress.set(key, { share: loaded / total, cached });

  // Weighted by the expected sizes, so an approximate size cannot push past 100%.
  const done = files.reduce((sum, file) => sum + file.bytes * (progress.get(file.key)?.share ?? 0), 0);
  const fraction = Math.min(1, done / totalBytes);
  $('overall').value = fraction;
  $('percent').textContent = `${Math.floor(fraction * 100)}%`;
  [...$('shelf').children].forEach((spine, i, all) => spine.classList.toggle('in', i < Math.round(fraction * all.length)));
  const mood = MOODS.filter(([from]) => fraction >= from).at(-1)[1];
  if (mood !== moodShown) $('mood').textContent = moodShown = mood;

  if (cached) return;
  const now = performance.now();
  samples.push({ now, done });
  samples = samples.filter((sample) => now - sample.now < 8000);
  const first = samples[0];
  if (now - first.now < 1500) return;
  const speed = (done - first.done) / ((now - first.now) / 1000);
  if (speed <= 0) return;
  const seconds = (totalBytes - done) / speed;
  const left = seconds > 90 ? `about ${Math.ceil(seconds / 60)} minutes left` : `about ${Math.ceil(seconds)} seconds left`;
  $('rate').textContent = `${(speed / 1e6).toFixed(1)} MB/s · ${left}`;
}

function startLoading() {
  show('loading');
  $('load-error').hidden = true;
  buildFileList();
  let fact = 0;
  const nextFact = () => ($('fact').textContent = FACTS[fact++ % FACTS.length]);
  nextFact();
  clearInterval(startLoading.timer);
  startLoading.timer = setInterval(nextFact, 9000);
  startQuiz(catalogue.quiz);

  worker?.terminate();
  worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
  worker.onmessage = ({ data }) => handle(data);
  worker.onerror = (event) => {
    const message = event.message || 'The model stopped. This browser may be out of memory.';
    if ($('desk').hidden) return fail(message);
    return handle({ type: 'error', during: 'ask', message: `${message} Reload the page to start again.` });
  };
  worker.postMessage({ type: 'load' });
}

function fail(message) {
  clearInterval(startLoading.timer);
  const hint = /memory|alloc/i.test(message)
    ? 'This device ran out of memory. A desktop or laptop browser works best.'
    : 'Whatever already arrived is saved, so trying again is quicker.';
  $('load-error-text').textContent = `${hint} (${message})`;
  $('load-error').hidden = false;
}

// ---------------------------------------------------------------- the desk

function openDesk() {
  clearInterval(startLoading.timer);
  const { document: doc, outline, examples, chunks } = catalogue;
  $('doc-publisher').textContent = doc.publisher;
  $('doc-title').textContent = doc.title;
  $('doc-subtitle').textContent = doc.subtitle;
  $('doc-meta').textContent = `${doc.release} · updated ${doc.updated} · ${doc.pages} pages`;
  $('open-pdf').href = doc.url;

  // An embedded PDF needs a browser with a built-in viewer and credential-less frames.
  const canEmbed = navigator.pdfViewerEnabled && 'credentialless' in HTMLIFrameElement.prototype && innerWidth > 800;
  $('read-here').hidden = !canEmbed;
  $('read-here').onclick = () => read(doc.url);

  $('outline').replaceChildren(
    ...outline
      .filter((section) => section.names.length === 2)
      .map((section) => {
        const item = element('li');
        const link = element('a', '', section.names[1]);
        link.href = `${doc.url}#page=${section.page}`;
        link.target = '_blank';
        link.rel = 'noopener';
        item.append(link, element('span', '', `p. ${section.page}`));
        return item;
      }),
  );

  $('examples').replaceChildren(
    ...[...examples, 'How do I bake a chocolate cake?'].map((question) => {
      const chip = element('button', 'chip', question);
      chip.type = 'button';
      chip.onclick = () => {
        $('question').value = question;
        ask(question);
      };
      return chip;
    }),
  );

  $('drawers').replaceChildren(
    ...chunks.map((chunk, i) => {
      const drawer = element('i');
      drawer.title = `${chunk.section.at(-1)} (page ${chunk.page})`;
      drawer.style.setProperty('--i', i);
      return drawer;
    }),
  );
  $('drawer-caption').textContent = `${chunks.length} cards, one per passage`;
  show('desk');
  $('question').focus({ preventScroll: true });
}

function read(url) {
  const frame = element('iframe');
  frame.credentialless = true;
  frame.title = 'The guide';
  frame.src = url;
  $('reader-frame').replaceChildren(frame);
  $('reader').showModal();
}

let current = 0;
let busy = false;
let shown = Promise.resolve();

function step(name, state, note = '') {
  const item = $(`step-${name}`);
  item.dataset.state = state;
  item.querySelector('em').textContent = note;
}

function setBusy(value) {
  busy = value;
  $('send').disabled = value;
  $('send').textContent = value ? 'Working…' : 'Ask the librarian';
  for (const chip of $('examples').children) chip.disabled = value;
}

function ask(raw) {
  const question = raw.trim();
  if (!question || busy) return;
  setBusy(true);
  current += 1;
  shown = Promise.resolve();
  $('ask-error').hidden = true;
  $('result').hidden = false;
  $('answer').hidden = true;
  $('cards').replaceChildren();
  $('cards-title').hidden = $('cards-note').hidden = true;
  step('read', 'busy');
  step('search', 'waiting');
  step('write', 'waiting');
  $('drawers').className = 'drawers thinking';
  for (const drawer of $('drawers').children) {
    drawer.removeAttribute('data-rank');
    drawer.style.removeProperty('--heat');
  }
  $('result').scrollIntoView({ behavior: calm ? 'auto' : 'smooth', block: 'nearest' });
  worker.postMessage({ type: 'ask', id: current, question });
}

/** The search itself is instant; this paces how it is shown. */
async function showResults(id, scores, top) {
  step('search', 'busy');
  $('drawers').className = 'drawers';
  const lowest = Math.min(...scores);
  const range = Math.max(...scores) - lowest || 1;
  [...$('drawers').children].forEach((drawer, i) => drawer.style.setProperty('--heat', (((scores[i] - lowest) / range) ** 2).toFixed(3)));
  await wait(calm ? 0 : 700);
  if (id !== current) return;
  top.forEach((chunk, rank) => ($('drawers').children[chunk].dataset.rank = rank + 1));
  step('search', 'done', `${catalogue.chunks.length} cards compared`);
  $('cards-title').hidden = false;

  for (const [rank, index] of top.entries()) {
    const chunk = catalogue.chunks[index];
    const card = element('li', 'card passage');
    card.id = `passage-${rank + 1}`;
    const head = element('p', 'passage-head');
    const page = element('a', '', `page ${chunk.page} ↗`);
    page.href = `${catalogue.document.url}#page=${chunk.page}`;
    page.target = '_blank';
    page.rel = 'noopener';
    head.append(element('b', '', String(rank + 1)), element('span', '', chunk.section.slice(-2).join(' › ')), page);
    const meter = element('p', 'meter');
    const fill = element('i');
    fill.style.width = `${Math.max(4, Math.min(100, scores[index] * 100))}%`;
    meter.append(fill);
    meter.title = `similarity ${scores[index].toFixed(2)}`;
    card.append(head, element('p', 'passage-text', chunk.text), meter);
    $('cards').append(card);
    await wait(calm ? 0 : 140);
    if (id !== current) return;
  }
  $('cards-note').hidden = false;
}

/** Answer text, with [1]-style citations turned into links to the cards. */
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

function answerPanel(title, bodyClass, body) {
  const panel = $('answer');
  panel.hidden = false;
  panel.replaceChildren(element('h3', '', title), element('p', bodyClass, body));
  return panel.lastChild;
}

async function handle(data) {
  switch (data.type) {
    case 'file':
      return onFile(data);
    case 'stage':
      $('mood').textContent = moodShown = data.text;
      return undefined;
    case 'ready':
      return openDesk();
    case 'error':
      if (data.during === 'load') return fail(data.message);
      step('read', 'waiting');
      $('drawers').className = 'drawers';
      $('ask-error').textContent = `The librarian tripped over something: ${data.message}`;
      $('ask-error').hidden = false;
      return setBusy(false);
    default:
      break;
  }
  if (data.id !== current) return undefined;

  if (data.type === 'embedded') {
    step('read', 'done', `${(data.ms / 1000).toFixed(1)} s on your computer`);
  } else if (data.type === 'results') {
    shown = showResults(data.id, data.scores, data.top);
  } else if (data.type === 'writing') {
    step('write', 'busy', 'one word at a time');
    answerPanel('The answering model is writing', 'writing', 'Reading the passages');
  } else if (data.type === 'partial') {
    const body = $('answer').lastChild;
    body.className = 'written';
    writeInto(body, data.text);
  } else if (data.type === 'answer') {
    await shown;
    if (data.id !== current) return undefined;
    if (data.available) {
      step('write', 'done', `${(data.ms / 1000).toFixed(0)} s`);
      const body = answerPanel('Answer', 'written', '');
      writeInto(body, data.text || 'The writer had nothing to say.');
      if (!data.finished) $('answer').append(element('p', 'fine', 'Cut off at the length limit.'));
    } else {
      step('write', 'skipped', 'not yet');
      answerPanel(
        'The writer is still in training',
        'pending',
        'The part of the model that writes answers hasn’t finished its lessons. Until it does, start with card 1: it is the librarian’s best guess.',
      );
    }
    setBusy(false);
  }
  return undefined;
}

// ---------------------------------------------------------------- start

async function main() {
  await isolate();
  if (!('Worker' in window) || !('WebAssembly' in window)) {
    show('welcome');
    $('start').disabled = true;
    $('size-note').textContent = 'This browser cannot run the model. Please try a current desktop browser.';
    return;
  }
  show('welcome');
  $('start').disabled = true;
  const response = await fetch(CATALOGUE_URL);
  if (!response.ok) throw new Error(`HTTP ${response.status} for the catalogue`);
  catalogue = readCatalogue(await response.arrayBuffer());

  $('size-note').textContent = (await cachedAlready())
    ? 'The books are already on your shelf. No download this time.'
    : `One-time download of about ${Math.round(totalBytes / 1e6)} MB. Wi-Fi recommended.`;
  if (innerWidth < 800 || (navigator.deviceMemory && navigator.deviceMemory < 4)) {
    $('device-warning').textContent = 'This looks like a small device. The model needs a lot of memory, so a laptop or desktop is safer.';
    $('device-warning').hidden = false;
  }
  $('start').disabled = false;
  $('start').onclick = startLoading;
  $('retry').onclick = startLoading;
  $('ask').onsubmit = (event) => {
    event.preventDefault();
    ask($('question').value);
  };
  $('question').onkeydown = (event) => {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      ask($('question').value);
    }
  };
  $('reader').onclose = () => $('reader-frame').replaceChildren();
}

main().catch((error) => {
  show('welcome');
  $('size-note').textContent = `The desk could not open: ${error.message}. Reload to try again.`;
});
