// "Step 1. Load the model": the table of what is downloaded, and the overall progress with its speed.

import { CACHE_NAME, CONFIG, downloadGroups, downloadList } from '../config.js';
import { megabytes } from '../lib/format.js';
import { byId, element, externalLink } from './dom.js';

const bytesOf = (list) => list.reduce((sum, file) => sum + file.bytes, 0);
const SPEED_WINDOW_MS = 8000; // the download speed is measured over the last 8 s
const SPEED_MIN_MS = 1500; // and shown once there is 1.5 s of it

export class DownloadPanel {
  constructor() {
    this.files = downloadList(); // the engine's size is corrected once the worker has chosen it
    this.bootFiles = this.files.filter((file) => file.startup); // loaded with the page
    this.modelFiles = this.files.filter((file) => !file.startup); // loaded by the button
    this.groups = downloadGroups(); // one table row per model or adapter
    this.rows = new Map();
    this.shares = new Map();
    this.samples = [];
  }

  /** The worker chose its engine: the engine's file, and so the start-up sizes, follow it. */
  setEngine(kind) {
    this.files = downloadList(CONFIG, kind);
    this.bootFiles = this.files.filter((file) => file.startup);
  }

  /** Bytes the button downloads. */
  get modelBytes() {
    return bytesOf(this.modelFiles);
  }

  /** Whether every model file is already in the browser's cache. */
  async cachedAlready() {
    try {
      const cache = await caches.open(CACHE_NAME);
      const kept = this.modelFiles.filter((file) => !file.fresh);
      return (await Promise.all(kept.map((file) => cache.match(file.url)))).every(Boolean);
    } catch {
      return false;
    }
  }

  buildTable() {
    this.rows.clear();
    this.shares.clear();
    this.samples = [];
    byId('files').replaceChildren(
      ...this.groups.map((group) => {
        const parts = componentRow(group);
        this.rows.set(group.key, parts);
        return parts.row;
      }),
    );
    if (!CONFIG.answering) byId('files').append(unpublishedRow());
  }

  /**
   * Progress of one file. While `boot` is given, it reports the start-up files to it; afterwards it
   * updates the overall bar, the phase and the speed.
   */
  update({ key, loaded, total, cached }, boot) {
    const complete = loaded >= total;
    this.shares.set(key, loaded / total);
    const file = this.files.find((item) => item.key === key);
    const group = this.groups.find((item) => item.key === file.group);
    if (group) this.updateRow(group, cached);

    // Weighted by the expected sizes, so an approximate size cannot push past 100%.
    const set = file.startup && boot ? this.bootFiles : this.modelFiles;
    const setBytes = bytesOf(set);
    const done = set.reduce((sum, item) => sum + item.bytes * (this.shares.get(item.key) ?? 0), 0);
    const fraction = Math.min(1, done / setBytes);
    if (boot) {
      boot.progress(fraction, complete ? 'Ready' : `${file.label} · ${megabytes(loaded)} of ${megabytes(total)}`);
      return;
    }
    byId('overall').value = fraction;
    byId('percent').textContent = `${Math.floor(fraction * 100)}%`;
    byId('phase').textContent = complete || !group ? '' : `Downloading the ${group.label.toLowerCase()}`;
    if (!cached) this.updateSpeed(done, setBytes, fraction);
  }

  updateRow(group, cached) {
    const { row, text, bar } = this.rows.get(group.key);
    const members = this.files.filter((item) => item.group === group.key);
    const arrived = members.reduce((sum, item) => sum + item.bytes * (this.shares.get(item.key) ?? 0), 0);
    const all = members.every((item) => this.shares.get(item.key) >= 1);
    bar.value = arrived / group.bytes;
    row.classList.toggle('done', all);
    text.textContent = all ? (cached ? 'Ready (cached)' : 'Downloaded') : `${megabytes(Math.min(arrived, group.bytes))} of ${megabytes(group.bytes)}`;
  }

  updateSpeed(done, setBytes, fraction) {
    const now = performance.now();
    this.samples.push({ now, done });
    this.samples = this.samples.filter((sample) => now - sample.now < SPEED_WINDOW_MS);
    const first = this.samples[0];
    if (now - first.now < SPEED_MIN_MS) return;
    const speed = (done - first.done) / ((now - first.now) / 1000);
    if (speed <= 0) return;
    const left = (setBytes - done) / speed;
    const remaining = left > 90 ? `about ${Math.ceil(left / 60)} min left` : `about ${Math.ceil(left)} s left`;
    byId('rate').textContent = fraction < 1 ? `${(speed / 1e6).toFixed(1)} MB/s · ${remaining}` : '';
  }

  /** The button was pressed: show the overall progress. */
  starting() {
    byId('start').disabled = true;
    byId('start').textContent = 'Loading…';
    byId('load-error').hidden = true;
    byId('overall-block').hidden = false;
    byId('components').open = true;
    byId('phase').textContent = 'Starting';
    byId('rate').textContent = '';
  }

  /** A loading step that is not a download, such as starting the model. */
  phase(text) {
    byId('phase').textContent = text;
    byId('rate').replaceChildren();
  }

  failed(message) {
    const hint = /memory|alloc/i.test(message)
      ? 'This device ran out of memory. Please use a desktop or laptop browser.'
      : 'Files that already arrived are kept, so a retry is quicker.';
    byId('load-error-text').textContent = `${hint} (${message})`;
    byId('load-error').hidden = false;
    byId('start').textContent = 'Download and start';
    byId('start').disabled = false;
  }
}

function componentRow(group) {
  const row = element('tr');
  const name = element('td');
  const source = element('small');
  if (group.page) source.append(externalLink(group.detail, group.page));
  else source.textContent = group.detail;
  name.append(element('b', '', group.label), source);
  const status = element('td', 'status');
  const text = element('span', '', 'Waiting');
  const bar = element('progress');
  bar.max = 1;
  bar.value = 0;
  bar.setAttribute('aria-label', group.label);
  status.append(text, bar);
  row.append(name, element('td', '', group.purpose), element('td', 'num', megabytes(group.bytes)), status);
  return { row, text, bar };
}

/** Shown while the answering adapter is not configured. */
function unpublishedRow() {
  const row = element('tr', 'unavailable');
  const name = element('td');
  name.append(element('b', '', 'Answering adapter'), element('small', '', 'not yet published'));
  row.append(
    name,
    element('td', '', 'Will let the model write an answer from the retrieved passages.'),
    element('td', 'num', '–'),
    element('td', 'status', 'In training'),
  );
  return row;
}
