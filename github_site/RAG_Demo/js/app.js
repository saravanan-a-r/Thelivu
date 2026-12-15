// The page: load the model and index, then ask questions. The model lives in worker.js, and the
// views are in ui/: the start-up screen, the download panel, and the question's results.

import { CONFIG } from './config.js';
import { seconds } from './lib/format.js';
import { wait } from './lib/wait.js';
import { EVENT, REQUEST } from './protocol.js';
import { bootScreen } from './ui/boot.js';
import { byId, element } from './ui/dom.js';
import { DownloadPanel } from './ui/downloads.js';
import { setUpReader } from './ui/reader.js';
import { answerBody, answerPanel, appendNote, showError, showPassages, stage, startResult, writeInto } from './ui/results.js';

const OUTSIDE_QUESTION = 'How do I issue a refund to a customer?'; // not covered by the guide
const ISOLATION_WAIT_MS = 4000;

const downloads = new DownloadPanel();

const state = {
  worker: null,
  catalogue: null,
  booting: true, // the start-up screen is showing
  booted: null, // resolves the start-up once the worker has prepared
  device: 'CPU', // where the model runs, shown with each question
  current: 0, // the id of the latest question; answers to older ones are ignored
  busy: false,
  retrieval: null, // the latest question's search results
};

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
    if (!(await Promise.race([navigator.serviceWorker.ready, wait(ISOLATION_WAIT_MS)]))) return;
    location.reload();
    await wait(10_000);
  } catch {
    // Blocked (private window, strict settings): carry on without it.
  }
}

// ---------------------------------------------------------------- the worker

function startWorker() {
  state.worker?.terminate();
  state.worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
  state.worker.onmessage = ({ data }) => handle(data);
  state.worker.onerror = (event) => {
    const message = event.message || 'The model stopped. This browser may be out of memory.';
    state.worker = null; // a new one is started on retry
    if (state.booting) return bootScreen.fail(message);
    if (byId('ask-section').hidden) return downloads.failed(message);
    return handle({ type: EVENT.ERROR, during: REQUEST.ASK, message: `${message} Reload the page to start again.` });
  };
}

function startLoading() {
  downloads.starting();
  if (!state.worker) startWorker();
  state.worker.postMessage({ type: REQUEST.LOAD });
}

// ---------------------------------------------------------------- loading

function deviceText(where) {
  if (where.kind === 'webgpu') {
    state.device = 'GPU';
    return `Running on the GPU with WebGPU${where.name ? ` (${where.name})` : ''} in this tab.`;
  }
  state.device = 'CPU';
  const threads = `${where.threads} CPU thread${where.threads > 1 ? 's' : ''}`;
  return `Running on ${threads} in this tab${where.reason ? `, because ${where.reason}` : ''}.`;
}

function ready(data) {
  state.catalogue = data.catalogue;
  byId('overall-block').hidden = true;
  byId('start').hidden = true;
  byId('setup-title').textContent = 'Step 1. Model loaded';
  byId('setup-note').textContent = `${deviceText(data.device)} Nothing you type leaves your computer.`;
  byId('components').open = false;

  byId('examples').replaceChildren(...[...state.catalogue.examples, OUTSIDE_QUESTION].map(exampleButton));
  byId('ask-section').hidden = false;
  byId('question').focus({ preventScroll: true });
  byId('ask-section').scrollIntoView({ block: 'start' });
}

function exampleButton(question) {
  const button = element('button', 'example', question);
  button.type = 'button';
  if (question === OUTSIDE_QUESTION) button.append(element('small', '', 'not in the guide'));
  button.onclick = () => {
    byId('question').value = question;
    ask(question);
  };
  return button;
}

function leaveBoot() {
  state.booting = false;
  bootScreen.leave();
}

// ---------------------------------------------------------------- asking

function setBusy(value) {
  state.busy = value;
  byId('send').disabled = value;
  byId('send').textContent = value ? 'Working…' : CONFIG.answering ? 'Ask' : 'Search';
  for (const button of byId('examples').children) button.disabled = value;
}

function ask(raw) {
  const question = raw.trim();
  if (!question || state.busy) return;
  setBusy(true);
  state.current += 1;
  state.retrieval = null;
  startResult(question, CONFIG.topK);
  state.worker.postMessage({ type: REQUEST.ASK, id: state.current, question });
}

function showAnswer(data) {
  if (data.available) {
    stage('generate', 'done', seconds(data.ms));
    writeInto(answerPanel('Answer', 'written', ''), data.text || 'The model returned an empty answer.', CONFIG.topK);
    if (!data.finished) appendNote('Cut off at the length limit.');
  } else {
    stage('generate', 'skipped', 'Not available yet');
    const section = state.catalogue.chunks[state.retrieval.top[0]].section.at(-1);
    answerPanel(
      'Answer generation is not available yet',
      '',
      `The answering adapter is still in training. The passages on the right come straight from the guide; the closest one is from “${section}”.`,
      true,
    );
  }
  setBusy(false);
}

/** Every message from the worker. */
function handle(data) {
  switch (data.type) {
    case EVENT.FILE:
      return downloads.update(data, state.booting ? bootScreen : null);
    case EVENT.STAGE:
      return downloads.phase(data.text);
    case EVENT.ENGINE:
      return downloads.setEngine(data.kind);
    case EVENT.PREPARED:
      state.catalogue = data.catalogue;
      return state.booted?.();
    case EVENT.READY:
      return ready(data);
    case EVENT.ERROR:
      if (data.during === REQUEST.PREPARE) return bootScreen.fail(data.message);
      if (data.during === REQUEST.LOAD) return downloads.failed(data.message);
      stage('embed', 'waiting', 'Stopped');
      showError(`The question could not be processed: ${data.message}`);
      return setBusy(false);
    default:
      if (data.id === state.current) handleAnswerEvent(data);
      return undefined;
  }
}

/** Progress of the current question. */
function handleAnswerEvent(data) {
  switch (data.type) {
    case EVENT.EMBEDDED:
      stage('embed', 'done', `${data.tokens} tokens · ${seconds(data.ms)} · ${state.device}`);
      stage('retrieve', 'busy', 'Comparing vectors…');
      break;
    case EVENT.RESULTS:
      state.retrieval = data;
      stage('retrieve', 'done', `${state.catalogue.chunks.length} passages · ${seconds(data.ms)}`);
      showPassages(state.catalogue, data);
      break;
    case EVENT.WRITING:
      stage('generate', 'busy', 'Writing…');
      answerPanel('Answer', 'writing', 'The model is reading the passages…');
      break;
    case EVENT.PARTIAL: {
      const body = answerBody();
      body.className = 'written';
      writeInto(body, data.text, CONFIG.topK);
      break;
    }
    case EVENT.ANSWER:
      showAnswer(data);
      break;
    default:
      break;
  }
}

// ---------------------------------------------------------------- start

async function main() {
  await isolate();
  downloads.buildTable();
  setUpReader();
  bootScreen.onRetry(() => location.reload());

  if (!('Worker' in window) || !('WebAssembly' in window)) {
    leaveBoot();
    byId('setup-note').textContent = 'This browser cannot run the model. Please use a current desktop browser.';
    return;
  }

  // The vector index and the inference engine load with the page.
  bootScreen.step('Loading the vector index and inference engine');
  const prepared = new Promise((resolve) => {
    state.booted = resolve;
  });
  startWorker();
  // ?engine=cpu or ?engine=webgpu in the address overrides the automatic choice.
  state.worker.postMessage({ type: REQUEST.PREPARE, engine: new URLSearchParams(location.search).get('engine') });
  await prepared;
  leaveBoot();

  byId('setup-note').textContent = `About ${Math.round(downloads.modelBytes / 1e6)} MB from Hugging Face, downloaded once and kept in your browser’s cache.`;
  if (await downloads.cachedAlready()) {
    byId('setup-note').textContent = 'The model files are already in your browser’s cache, so this starts without a large download.';
    byId('start').textContent = 'Start';
  }
  if (innerWidth < 800 || (navigator.deviceMemory && navigator.deviceMemory < 4)) {
    byId('device-warning').textContent = 'This looks like a small device. The model needs a lot of memory; a laptop or desktop is recommended.';
    byId('device-warning').hidden = false;
  }
  byId('start').disabled = false;
  byId('start').onclick = startLoading;
  byId('retry').onclick = startLoading;
  byId('ask').onsubmit = (event) => {
    event.preventDefault();
    ask(byId('question').value);
  };
}

main().catch((error) => {
  if (state.booting) return bootScreen.fail(error.message);
  byId('setup-note').textContent = `The demo could not start: ${error.message}. Reload to try again.`;
  return undefined;
});
