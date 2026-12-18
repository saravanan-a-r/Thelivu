// Runs a client-side setup over the question list and collects one result row per question.
//
// Address options:  ?threads=N   WebAssembly threads (default: logical cores - 1, at most 8)
//                   ?limit=N     only the first N questions
//                   ?run=1       start without waiting for the button (used by the headless driver)
// The results are kept in window.benchmark and can be saved from the page as JSONL.

const params = new URLSearchParams(location.search);
const $ = (id) => document.getElementById(id);

export const threads = () => {
  const asked = Number(params.get('threads'));
  if (Number.isInteger(asked) && asked > 0) return self.crossOriginIsolated ? asked : 1;
  return self.crossOriginIsolated ? Math.min(8, Math.max(1, (navigator.hardwareConcurrency || 4) - 1)) : 1;
};

/** Memory this page uses, as Chrome measures it (needs cross-origin isolation); null elsewhere. */
async function pageMemory() {
  if (!self.crossOriginIsolated || !performance.measureUserAgentSpecificMemory) return null;
  try {
    return (await performance.measureUserAgentSpecificMemory()).bytes;
  } catch {
    return null;
  }
}

const state = { setup: null, status: 'idle', environment: null, load: null, results: [], error: null };
window.benchmark = state;

function show(text) {
  $('status').textContent = text;
}

function offerDownload() {
  const lines = state.results.map((row) => JSON.stringify(row)).join('\n');
  const link = $('save');
  link.href = URL.createObjectURL(new Blob([`${lines}\n`], { type: 'application/x-ndjson' }));
  link.download = `${state.setup}.jsonl`;
  link.hidden = false;
}

/**
 * `load(threads, onStage)` resolves to { model, downloads, loadMs }; `answer(model, question)` resolves
 * to one result row (without the id and question).
 */
export function startHarness({ setup, load, answer }) {
  state.setup = setup;
  const run = async () => {
    $('run').disabled = true;
    state.status = 'running';
    try {
      const questions = await (await fetch('/questions.json')).json();
      const limit = Number(params.get('limit')) || questions.length;
      const n = threads();
      state.environment = { userAgent: navigator.userAgent, crossOriginIsolated: self.crossOriginIsolated, threads: n,
                            logicalCores: navigator.hardwareConcurrency ?? null, deviceMemoryGb: navigator.deviceMemory ?? null };
      const { model, downloads, loadMs } = await load(n, show);
      state.load = { ms: loadMs, downloads, downloadBytes: downloads.reduce((sum, file) => sum + file.bytes, 0), memoryBytes: await pageMemory() };
      for (const [i, item] of questions.slice(0, limit).entries()) {
        show(`Question ${i + 1} of ${limit}`);
        state.results.push({ id: item.id, question: item.question, ...(await answer(model, item.question)) });
      }
      state.memoryBytesAfter = await pageMemory();
      state.status = 'done';
      show(`Done: ${state.results.length} questions.`);
      offerDownload();
    } catch (error) {
      state.status = 'failed';
      state.error = String(error?.stack ?? error);
      show(`Failed: ${error?.message ?? error}`);
      if (state.results.length) offerDownload();
    }
  };
  $('run').addEventListener('click', run);
  $('run').disabled = false;
  show(self.crossOriginIsolated ? 'Ready.' : 'Ready, but without cross-origin isolation: one thread only. Open the page through localhost.');
  if (params.get('run') === '1') run();
}
