// node --test github_site/RAG_Demo/test/demo.test.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import { answeringInputs, graphOf, loraParameters, neutralParameters, readSafetensors, writeAdapter } from '../js/lib/adapter.js';
import { cleanAnswer } from '../js/lib/answer.js';
import { meanPool, readCatalogue, search } from '../js/lib/catalogue.js';
import { answerInput, escapeText, unescapeText } from '../js/lib/prompt.js';
import { Tokenizer } from '../js/lib/tokenizer.js';

const file = readFileSync(new URL('../data/catalogue.trag', import.meta.url));
const catalogue = readCatalogue(file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength));

test('the committed catalogue is complete and its vectors are unit length', () => {
  assert.equal(catalogue.chunks.length, 97);
  for (let i = 0; i < catalogue.chunks.length; i++) {
    const vector = catalogue.vectors.subarray(i * 1024, (i + 1) * 1024);
    assert.ok(Math.abs(Math.hypot(...vector) - 1) < 1e-4);
  }
  assert.ok(catalogue.examples.length > 0);
});

test('a chunk is its own nearest neighbour', () => {
  for (const i of [0, 40, 96]) {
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
