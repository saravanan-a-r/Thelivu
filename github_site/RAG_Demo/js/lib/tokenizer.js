// Thelivu's tokenizer from its tokenizer.json: spaces become "▁", then SentencePiece
// Unigram segmentation with byte fallback. A port of chrome_extension/src/engine/tokenizer.

const SPACE = '▁';
const UNKNOWN_PENALTY = 10;
const BYTE_TOKEN = /^<0x([0-9A-F]{2})>$/;

export class Tokenizer {
  constructor(json) {
    const model = json.model;
    if (model?.type !== 'Unigram' || json.normalizer !== null || json.pre_tokenizer?.type !== 'Metaspace') {
      throw new Error('unsupported tokenizer.json');
    }
    this.vocab = model.vocab;
    this.unknownId = model.unk_id;
    this.ids = new Map();
    this.trie = new Map();
    let lowest = Infinity;
    this.vocab.forEach(([piece, score], id) => {
      this.ids.set(piece, id);
      if (score < lowest) lowest = score;
      let node = this.trie;
      for (const char of piece) {
        if (!node.has(char)) node.set(char, new Map());
        node = node.get(char);
      }
      node.end = id;
    });
    this.unknownScore = lowest - UNKNOWN_PENALTY;
  }

  tokenToId(token) {
    return this.ids.get(token);
  }

  /** Highest-scoring cover of `text` by vocabulary pieces (Viterbi). */
  encode(text) {
    const chars = Array.from(text.replaceAll(' ', SPACE));
    const best = new Array(chars.length + 1).fill(null);
    best[0] = { from: 0, id: -1, score: 0 };
    const offer = (end, from, id, score) => {
      if (best[end] === null || score > best[end].score) best[end] = { from, id, score };
    };
    for (let start = 0; start < chars.length; start++) {
      const { score } = best[start];
      let node = this.trie;
      let single = false;
      for (let end = start; end < chars.length; end++) {
        node = node.get(chars[end]);
        if (!node) break;
        if (node.end !== undefined) {
          offer(end + 1, start, node.end, this.vocab[node.end][1] + score);
          if (end === start) single = true;
        }
      }
      if (!single) offer(start + 1, start, this.unknownId, this.unknownScore + score);
    }

    const pieces = [];
    for (let end = chars.length; end > 0; end = best[end].from) {
      const { from, id } = best[end];
      const piece = chars.slice(from, end).join('');
      const previous = pieces[pieces.length - 1];
      if (id === this.unknownId && previous?.unknown) previous.text = piece + previous.text;
      else pieces.push({ text: piece, unknown: id === this.unknownId });
    }

    const output = [];
    const utf8 = new TextEncoder();
    for (let i = pieces.length - 1; i >= 0; i--) {
      const id = this.ids.get(pieces[i].text);
      if (id !== undefined) {
        output.push(id);
        continue;
      }
      const bytes = Array.from(utf8.encode(pieces[i].text), (byte) => this.ids.get(`<0x${byte.toString(16).toUpperCase().padStart(2, '0')}>`));
      if (bytes.every((value) => value !== undefined)) output.push(...bytes);
      else output.push(this.unknownId);
    }
    return output;
  }

  decode(ids) {
    let text = '';
    let bytes = [];
    const flush = () => {
      if (bytes.length) text += new TextDecoder().decode(Uint8Array.from(bytes));
      bytes = [];
    };
    for (const id of ids) {
      const piece = this.vocab[id]?.[0];
      if (piece === undefined) continue;
      const byte = BYTE_TOKEN.exec(piece);
      if (byte) {
        bytes.push(Number.parseInt(byte[1], 16));
      } else {
        flush();
        text += piece.replaceAll(SPACE, ' ');
      }
    }
    flush();
    return text;
  }
}
