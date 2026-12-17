// node --test github_site/RAG_Demo/test/demo.test.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import { answeringInputs, graphOf, loraParameters, neutralParameters, readSafetensors, writeAdapter } from '../js/lib/adapter.js';
import { cleanAnswer } from '../js/lib/answer.js';
import { meanPool, readCatalogue, search } from '../js/lib/catalogue.js';
import { answerInput, escapeText, unescapeText } from '../js/lib/prompt.js';
import { Tokenizer } from '../js/lib/tokenizer.js';
import { citationParts } from '../js/lib/citations.js';
import { megabytes, seconds } from '../js/lib/format.js';
import { argmaxLast, greedyDecode } from '../js/lib/generate.js';
import { EVENT, REQUEST } from '../js/protocol.js';

const file = readFileSync(new URL('../data/catalogue.trag', import.meta.url));
const catalogue = readCatalogue(file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength));

test('the committed catalogue is complete and its vectors are unit length', () => {
  assert.equal(catalogue.chunks.length, 477);
  for (let i = 0; i < catalogue.chunks.length; i++) {
    const vector = catalogue.vectors.subarray(i * 1024, (i + 1) * 1024);
    assert.ok(Math.abs(Math.hypot(...vector) - 1) < 1e-4);
  }
  assert.ok(catalogue.examples.length > 0);
});

test('a chunk is its own nearest neighbour', () => {
  for (const i of [0, 240, 476]) {
    assert.equal(search(catalogue, catalogue.vectors.subarray(i * 1024, (i + 1) * 1024), 5).top[0], i);
  }
});

test('mean pooling returns a unit vector', () => {
  assert.deepEqual([...meanPool(Float32Array.of(3, 0, 3, 8), 2)].map((v) => v.toFixed(1)), ['0.6', '0.8']);
});

test('tokenizer picks the best-scoring pieces and falls back to bytes', () => {
  const vocab = [['<pad>', 0], ['</s>', 0], ['<unk>', 0], ['▁a', -1], ['b', -1], ['▁ab', -1], ['<0x63>', -3]];
  const tokenizer = new Tokenizer({ normalizer: null, pre_tokenizer: { type: 'Metaspace' }, model: { type: 'Unigram', unk_id: 2, vocab } });
  assert.deepEqual(tokenizer.encode(' abc'), [5, 6]);
  assert.equal(tokenizer.decode([5, 6]), ' abc');
});

test('escaping survives a round trip', () => {
  for (const text of ['plain', 'a ▁ b', '▁']) {
    assert.ok(!escapeText(text).includes('▁'));
    assert.equal(unescapeText(escapeText(text)), text);
  }
});

test('answer input frames the question and keeps only the passages that fit', () => {
  const ids = { '<reserved_5>': 5, '<reserved_6>': 6, '<reserved_7>': 7, '<reserved_8>': 8, '<reserved_9>': 9, '</s>': 1 };
  const tokenizer = { tokenToId: (t) => ids[t], encode: (t) => Array(t.length).fill(100) };
  const passages = [{ title: 't', text: 'x' }, { title: 't', text: 'y'.repeat(50) }];
  const { ids: out, used } = answerInput(tokenizer, 'q', passages, 30);
  assert.equal(used, 1);
  assert.deepEqual([out[0], out[1], out[3], out[4], out.at(-2), out.at(-1)], [5, 6, 7, 8, 9, 1]);
});

test('adapter weights go to the graph that holds them, transposed and scaled', () => {
  assert.equal(graphOf('decoder.layers.0.cross_attn.k_proj.lora_A'), 'encoder');
  assert.equal(graphOf('decoder.layers.0.cross_attn.q_proj.lora_A'), 'decoder');
  const header = JSON.stringify({ 'encoder.layers.0.self_attn.q_proj.lora_B': { dtype: 'F32', shape: [2, 1], data_offsets: [0, 8] } });
  const bytes = new Uint8Array(8 + header.length + 8);
  new DataView(bytes.buffer).setBigUint64(0, BigInt(header.length), true);
  bytes.set(new TextEncoder().encode(header), 8);
  bytes.set(new Uint8Array(Float32Array.of(1, 2).buffer), 8 + header.length);
  const { encoder, decoder } = loraParameters(readSafetensors(bytes), 3);
  assert.deepEqual([encoder[0].dims, [...encoder[0].data], decoder.length], [[1, 2], [3, 6], 0]);
  assert.equal(new TextDecoder().decode(writeAdapter(encoder).subarray(4, 8)), 'TORT');
});

test('the GPU stand-ins are non-empty zeros for exactly the inputs an adapter leaves out', () => {
  const inputs = answeringInputs(24, 1024);
  assert.equal(inputs.length, 2 + 24 * 4); // the 98 inputs the embedding adapter does not set
  const given = [{ name: 'decoder.layers.0.cross_attn.k_proj.lora_A', dims: [1024, 32], data: new Float32Array(0) }];
  const fill = neutralParameters(given, inputs);
  assert.equal(fill.length, 97);
  assert.ok(!fill.some((p) => p.name === given[0].name));
  const byName = Object.fromEntries(fill.map((p) => [p.name, p]));
  assert.deepEqual(byName['token_delta.ids'].dims, [1]);
  assert.equal(byName['token_delta.ids'].data[0], -1n); // an id that never occurs
  assert.deepEqual(byName['token_delta.values'].dims, [1, 1024]);
  assert.deepEqual(byName['decoder.layers.0.cross_attn.k_proj.lora_B'].dims, [1, 1024]);
  assert.deepEqual(byName['decoder.layers.5.cross_attn.v_proj.lora_A'].dims, [1024, 1]);
  const values = fill.filter((p) => p.name !== 'token_delta.ids');
  assert.ok(values.every((p) => p.data.length > 0 && p.data.every((v) => v === 0)));
  assert.equal(new TextDecoder().decode(writeAdapter(fill).subarray(4, 8)), 'TORT');
});

test('cleanAnswer drops a step that repeats an earlier one and renumbers the rest', () => {
  const text = [
    'To add multiple users, follow these steps:',
    '1. From Setup, enter Users in the Quick Find box, then select Users [1].',
    '2. Select a profile, which specifies the user’s minimum permissions and access settings [4].',
    '3. Select a profile, which specifies the user’s minimum permissions and access settings [4].',
    '4. Click Save [5].',
  ].join('\n');
  assert.equal(cleanAnswer(text), [
    'To add multiple users, follow these steps:',
    '1. From Setup, enter Users in the Quick Find box, then select Users [1].',
    '2. Select a profile, which specifies the user’s minimum permissions and access settings [4].',
    '3. Click Save [5].',
  ].join('\n'));
});

test('cleanAnswer keeps parallel lines that differ in what matters, and correct answers unchanged', () => {
  const parallel = '1. On Linux, create an environment variable named `JAVA_OPTS` with the agent path [1].\n'
    + '2. On Windows, create an environment variable named `CATALINA_OPTS` with the agent path [1].';
  assert.equal(cleanAnswer(parallel), parallel);
  const plain = 'You can add up to 10 users at a time [1]. Your edition sets the maximum [1].';
  assert.equal(cleanAnswer(plain), plain);
});

test('sizes and durations are written as on the page', () => {
  assert.equal(megabytes(4_200_000), '4.2 MB');
  assert.equal(megabytes(395_284_319), '395 MB');
  assert.equal(seconds(3.24), '3.2 ms');
  assert.equal(seconds(417.4), '417 ms');
  assert.equal(seconds(1534), '1.5 s');
});

test('only the numbers of retrieved passages are citations', () => {
  assert.deepEqual(citationParts('Open Settings [1]. Then [7] or [0], see [5].', 5), [
    { text: 'Open Settings ' }, { cite: 1 }, { text: '. Then ' }, { text: '[7]' }, { text: ' or ' }, { text: '[0]' }, { text: ', see ' }, { cite: 5 }, { text: '.' },
  ]);
  assert.deepEqual(citationParts('No citations [12].', 5), [{ text: 'No citations [12].' }]);
});

test('argmax reads the last position and keeps the first of equal values', () => {
  assert.equal(argmaxLast(Float32Array.from([9, 9, 9, 0, 2, 2, 1]), 4), 1);
  assert.equal(argmaxLast(Float32Array.from([5, 1, 5]), 3), 0);
});

/** A stand-in for ONNX Runtime and the decoder: it writes the token sequence it is given. */
function fakeDecoder(script) {
  const disposed = [];
  class Tensor {
    constructor(type, data, dims) {
      Object.assign(this, { type, data, dims });
    }
    dispose() {
      disposed.push(this);
    }
  }
  let step = 0;
  const decoder = {
    async run(feeds) {
      assert.ok('past_key.0' in feeds && 'cross_key.0' in feeds);
      const logits = new Float32Array(4);
      logits[script[step++]] = 1;
      return { logits: new Tensor('float32', logits, [1, 1, 4]), 'present_key.0': new Tensor(), 'present_value.0': new Tensor() };
    },
  };
  return { ort: { Tensor }, decoder, disposed };
}

test('greedy decoding stops at the end token and frees every cache tensor', async () => {
  const { ort, decoder, disposed } = fakeDecoder([2, 3, 1, 2]);
  const seen = [];
  const run = { ort, decoder, lora: null, memory: { 'cross_key.0': null }, mask: null, eos: 1, shape: { layers: 1, heads: 1, headDim: 1 } };
  const result = await greedyDecode({ ...run, maxTokens: 10, onToken: (written) => seen.push([...written]) });
  assert.deepEqual(result, { written: [2, 3], finished: true });
  assert.deepEqual(seen, [[2], [2, 3]]);
  assert.equal(disposed.length, 2 * 4); // the empty start cache, then the cache of each of the three steps
});

test('greedy decoding stops at the token limit unfinished', async () => {
  const { ort, decoder } = fakeDecoder([2, 2, 2, 2]);
  const run = { ort, decoder, lora: null, memory: { 'cross_key.0': null }, mask: null, eos: 1, shape: { layers: 1, heads: 1, headDim: 1 } };
  assert.deepEqual(await greedyDecode({ ...run, maxTokens: 3, onToken: () => {} }), { written: [2, 2, 2], finished: false });
});

test('the page and the worker share one message protocol', () => {
  const page = readFileSync(new URL('../js/app.js', import.meta.url), 'utf8');
  const worker = readFileSync(new URL('../js/worker.js', import.meta.url), 'utf8');
  assert.equal(new Set(Object.values(EVENT)).size, Object.keys(EVENT).length);
  for (const type of Object.keys(REQUEST)) assert.ok(page.includes(`REQUEST.${type}`) && worker.includes(`REQUEST.${type}`), type);
  for (const type of Object.keys(EVENT)) assert.ok(worker.includes(`EVENT.${type}`), type);
  assert.doesNotMatch(page + worker, /type: '(?!module')/); // every message type comes from protocol.js
});
