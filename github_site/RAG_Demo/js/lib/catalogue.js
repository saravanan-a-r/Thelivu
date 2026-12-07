// data/catalogue.trag (written by tools/build_index.py) and the search over it.

export function readCatalogue(buffer) {
  const view = new DataView(buffer);
  if (new TextDecoder().decode(new Uint8Array(buffer, 0, 4)) !== 'TRAG' || view.getUint32(4, true) !== 1) {
    throw new Error('not a version 1 catalogue file');
  }
  const headerLength = view.getUint32(8, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 12, headerLength)));
  const start = Math.ceil((12 + headerLength) / 4) * 4;
  const vectors = new Float32Array(buffer, start);
  if (vectors.length !== header.chunks.length * header.dimensions) throw new Error('catalogue file is incomplete');
  return { ...header, vectors };
}

/** Cosine similarity of a unit query vector with every chunk, and the best `topK`. */
export function search(catalogue, query, topK) {
  const { vectors, dimensions } = catalogue;
  const scores = new Float32Array(catalogue.chunks.length);
  for (let i = 0; i < scores.length; i++) {
    let sum = 0;
    for (let j = 0, at = i * dimensions; j < dimensions; j++, at++) sum += vectors[at] * query[j];
    scores[i] = sum;
  }
  const top = [...scores.keys()].sort((a, b) => scores[b] - scores[a]).slice(0, topK);
  return { scores, top };
}

/** Mean of the token vectors (flat [tokens, dimensions]), scaled to unit length. */
export function meanPool(hidden, dimensions) {
  const tokens = hidden.length / dimensions;
  const out = new Float32Array(dimensions);
  for (let i = 0; i < tokens; i++) {
    for (let j = 0; j < dimensions; j++) out[j] += hidden[i * dimensions + j] / tokens;
  }
  const norm = Math.hypot(...out);
  return out.map((v) => v / norm);
}
