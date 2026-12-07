// Everything heavy runs here, off the page's thread: downloads, the model, the search.
//
//   page -> worker   { type: 'load' } | { type: 'ask', id, question }
//   worker -> page   file, stage, ready | embedded, results, writing, partial, answer | error

import * as ort from '../vendor/ort/ort.wasm.min.mjs';
import { CACHE_NAME, CATALOGUE_URL, CONFIG, RUNTIME_DIR, downloadList } from './config.js';
import { loraParameters, readSafetensors, writeAdapter } from './lib/adapter.js';
import { meanPool, readCatalogue, search } from './lib/catalogue.js';
import { download } from './lib/download.js';
import { hiddenStatePatch } from './lib/model-patch.js';
import { answerInput, unescapeText } from './lib/prompt.js';
import { Tokenizer } from './lib/tokenizer.js';

let model = null;
const send = (message, transfer) => self.postMessage(message, transfer ?? []);

const int64 = (values) => new ort.Tensor('int64', BigInt64Array.from(values, BigInt), [1, values.length]);
const ones = (length) => new ort.Tensor('int64', new BigInt64Array(length).fill(1n), [1, length]);

async function load() {
  const files = {};
  for (const file of downloadList()) {
    let reported = 0;
    files[file.key] = await download(file, CACHE_NAME, (loaded, total, cached) => {
      const now = performance.now();
      if (loaded < total && now - reported < 100) return;
      reported = now;
      send({ type: 'file', key: file.key, loaded, total, cached });
    });
  }

  send({ type: 'stage', text: 'Unpacking the books…' });
  const response = await fetch(CATALOGUE_URL);
  if (!response.ok) throw new Error(`HTTP ${response.status} for the catalogue`);
  const catalogue = readCatalogue(await response.arrayBuffer());
  const tokenizer = new Tokenizer(JSON.parse(new TextDecoder().decode(files.tokenizer)));

  const threads = self.crossOriginIsolated ? Math.min(8, Math.max(1, (navigator.hardwareConcurrency || 4) - 1)) : 1;
  ort.env.wasm.wasmPaths = RUNTIME_DIR;
  ort.env.wasm.wasmBinary = files.runtime.buffer;
  ort.env.wasm.numThreads = threads;
  ort.env.wasm.proxy = false; // already in a worker, and LoRA adapters need the standard run path
  ort.env.logLevel = 'error';
  const options = { executionProviders: ['wasm'], graphOptimizationLevel: 'all', logSeverityLevel: 3 };

  send({ type: 'stage', text: 'Waking the librarian…' });
  const patch = hiddenStatePatch(CONFIG.base.hiddenTensor);
  let bytes = new Uint8Array(files.encoder.length + patch.length);
  bytes.set(files.encoder);
  bytes.set(patch, files.encoder.length);
  delete files.encoder;
  const encoder = await ort.InferenceSession.create(bytes, options);
  bytes = null;

  const embedding = loraParameters(readSafetensors(files.adapter), CONFIG.embedding.scale);
  delete files.adapter;
  const embedder = await ort.LoraAdapter.create(writeAdapter(embedding.encoder));

  model = { catalogue, tokenizer, encoder, embedder, answering: null };
  if (CONFIG.answering) model.answering = await loadAnswering(files, options, tokenizer);
  send({ type: 'ready', threads });
}

async function loadAnswering(files, options, tokenizer) {
  send({ type: 'stage', text: 'Handing the writer a pen…' });
  const settings = JSON.parse(new TextDecoder().decode(files.answerConfig));
  const parameters = loraParameters(readSafetensors(files.answerAdapter), settings.scaling, {
    ids: Object.values(settings.trainable_tokens),
  });
  const decoder = await ort.InferenceSession.create(files.decoder, options);
  delete files.decoder;
  return {
    decoder,
    encoderLora: await ort.LoraAdapter.create(writeAdapter(parameters.encoder)),
    decoderLora: await ort.LoraAdapter.create(writeAdapter(parameters.decoder)),
    eos: tokenizer.tokenToId('</s>'),
  };
}

async function embedQuestion(question) {
  const { tokenizer, encoder, embedder } = model;
  const { queryPrefix, maxQueryTokens } = CONFIG.embedding;
  const ids = tokenizer.encode(queryPrefix + question).slice(0, maxQueryTokens - 1);
  ids.push(tokenizer.tokenToId('</s>'));
  const outputs = await encoder.run({ input_ids: int64(ids), attention_mask: ones(ids.length) }, ['last_hidden_state'], {
    activeLoraAdapters: [embedder],
  });
  return meanPool(outputs.last_hidden_state.data, model.catalogue.dimensions);
}

/** Greedy decoding with a KV cache, one token per step. */
async function writeAnswer(id, question, top) {
  const { tokenizer, encoder, answering, catalogue } = model;
  const { layers, heads, headDim } = CONFIG.base;
  const passages = top.map((i) => ({ title: catalogue.chunks[i].section.at(-1), text: catalogue.chunks[i].text }));
  const { ids } = answerInput(tokenizer, question, passages, CONFIG.maxSourceTokens);

  const names = [];
  for (let i = 0; i < layers; i++) names.push(`cross_key.${i}`, `cross_value.${i}`);
  const mask = ones(ids.length);
  const memory = await encoder.run({ input_ids: int64(ids), attention_mask: mask }, names, {
    activeLoraAdapters: [answering.encoderLora],
  });

  let cache = {};
  for (let i = 0; i < layers; i++) {
    for (const kind of ['key', 'value']) cache[`past_${kind}.${i}`] = new ort.Tensor('float32', new Float32Array(0), [1, heads, 0, headDim]);
  }
  const written = [];
  let token = 0; // decoder start
  let finished = false;
  while (written.length < CONFIG.maxAnswerTokens) {
    const outputs = await answering.decoder.run(
      { input_ids: int64([token]), encoder_attention_mask: mask, ...cache, ...memory },
      { activeLoraAdapters: [answering.decoderLora] },
    );
    const next = {};
    for (let i = 0; i < layers; i++) {
      for (const kind of ['key', 'value']) {
        next[`past_${kind}.${i}`] = outputs[`present_${kind}.${i}`];
        cache[`past_${kind}.${i}`].dispose();
      }
    }
    cache = next;
    const logits = outputs.logits.data;
    const vocabulary = outputs.logits.dims.at(-1);
    token = 0;
    for (let i = 1, from = logits.length - vocabulary; i < vocabulary; i++) {
      if (logits[from + i] > logits[from + token]) token = i;
    }
    if (token === answering.eos) {
      finished = true;
      break;
    }
    written.push(token);
    send({ type: 'partial', id, text: unescapeText(tokenizer.decode(written)) });
  }
  for (const tensor of [...Object.values(cache), ...Object.values(memory)]) tensor.dispose();
  return { text: unescapeText(tokenizer.decode(written)), finished, tokens: written };
}

async function ask(id, question) {
  let started = performance.now();
  const vector = await embedQuestion(question);
  send({ type: 'embedded', id, ms: performance.now() - started });

  const { scores, top } = search(model.catalogue, vector, CONFIG.topK);
  send({ type: 'results', id, scores, top });

  if (!model.answering) {
    send({ type: 'answer', id, available: false });
    return;
  }
  send({ type: 'writing', id });
  started = performance.now();
  const answer = await writeAnswer(id, question, top);
  send({ type: 'answer', id, available: true, ...answer, ms: performance.now() - started });
}

self.onmessage = async ({ data }) => {
  try {
    if (data.type === 'load') await load();
    else if (data.type === 'ask') await ask(data.id, data.question);
  } catch (error) {
    send({ type: 'error', id: data.id, during: data.type, message: String(error?.message ?? error) });
  }
};
