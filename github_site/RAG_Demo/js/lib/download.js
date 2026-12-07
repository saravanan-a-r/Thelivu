// Downloads one file with progress, checks it, and keeps it in the browser's cache so
// the next visit does not fetch it again.

const hex = (buffer) => Array.from(new Uint8Array(buffer), (b) => b.toString(16).padStart(2, '0')).join('');

async function openCache(name) {
  try {
    return await caches.open(name);
  } catch {
    return null; // private windows and some browsers refuse; the demo still works
  }
}

async function readBody(response, expected, exact, onProgress) {
  const reader = response.body.getReader();
  let target = exact ? new Uint8Array(expected) : null;
  const parts = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (target && loaded + value.length > expected) throw new Error('the file is larger than expected');
    if (target) target.set(value, loaded);
    else parts.push(value);
    loaded += value.length;
    onProgress(loaded);
  }
  if (target) {
    if (loaded !== expected) throw new Error('the download stopped early');
    return target;
  }
  target = new Uint8Array(loaded);
  let at = 0;
  for (const part of parts) {
    target.set(part, at);
    at += part.length;
  }
  return target;
}

/** `file` = { url, bytes, sha256?, approximate?, fresh? }. Resolves to the file's bytes. */
export async function download(file, cacheName, onProgress) {
  const cache = file.fresh ? null : await openCache(cacheName);
  const exact = !file.approximate;
  const saved = await cache?.match(file.url);
  if (saved) {
    const bytes = new Uint8Array(await saved.arrayBuffer());
    if (!exact || bytes.length === file.bytes) {
      onProgress(bytes.length, bytes.length, true);
      return bytes;
    }
    await cache.delete(file.url);
  }

  const response = await fetch(file.url);
  if (!response.ok) throw new Error(`HTTP ${response.status} for ${file.url}`);
  const bytes = await readBody(response, file.bytes, exact, (loaded) => onProgress(loaded, Math.max(file.bytes, loaded), false));
  if (file.sha256 && hex(await crypto.subtle.digest('SHA-256', bytes)) !== file.sha256) {
    throw new Error(`the downloaded file does not match its checksum: ${file.url}`);
  }
  try {
    await cache?.put(file.url, new Response(bytes, { headers: { 'content-length': String(bytes.length) } }));
  } catch {
    // Out of storage space: carry on without caching.
  }
  onProgress(bytes.length, bytes.length, false);
  return bytes;
}
