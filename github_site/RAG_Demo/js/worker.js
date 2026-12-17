// Everything heavy runs here, off the page's thread: downloads, the model, the search.
// The messages it takes and sends are listed in protocol.js.
//
// The model runs on the GPU through WebGPU when the browser has a usable GPU, and on the
// CPU through WebAssembly otherwise, or when the GPU fails a check of its output.

import { CACHE_NAME, CONFIG, ENGINES, RUNTIME_DIR, downloadList } from './config.js';
import { answeringInputs, loraParameters, neutralParameters, readSafetensors, writeAdapter } from './lib/adapter.js';
import { cleanAnswer } from './lib/answer.js';
import { meanPool, readCatalogue, search } from './lib/catalogue.js';
import { download } from './lib/download.js';
import { greedyDecode } from './lib/generate.js';
import { findGpu } from './lib/gpu.js';
import { hiddenStatePatch } from './lib/model-patch.js';
import { answerInput, unescapeText } from './lib/prompt.js';
import { int64, ones } from './lib/tensors.js';
import { Tokenizer } from './lib/tokenizer.js';
import { EVENT, REQUEST } from './protocol.js';

let ort = null; // ONNX Runtime Web, imported once the engine is chosen
let engine = null; // { kind: 'webgpu' | 'cpu', adapter?, name?, reason? }
let model = null;
let catalogue = null;
const files = {}; // downloaded so far, by key
const send = (message, transfer) => self.postMessage(message, transfer ?? []);

async function fetchAll(list) {
  for (const file of list) {
    if (files[file.key]) continue;
    let reported = 0;
    files[file.key] = await download(file, CACHE_NAME, (loaded, total, cached) => {
      const now = performance.now();
      if (loaded < total && now - reported < 100) return;
      reported = now;
      send({ type: EVENT.FILE, key: file.key, loaded, total, cached });
    });
  }
  catalogue ??= readCatalogue(files.catalogue.buffer);
}

const pageData = () => {
  const { vectors, ...rest } = catalogue; // the page needs the text, not the vectors
  return rest;
};

/** With the page: choose the engine, then fetch the vector index and that engine. */
async function prepare(choice) {
  const gpu = choice === 'cpu' ? { reason: 'the CPU was chosen in the address' } : await findGpu(choice === 'webgpu');
  engine = gpu.adapter ? { kind: 'webgpu', adapter: gpu.adapter, name: gpu.name, forced: choice === 'webgpu' } : { kind: 'cpu', reason: gpu.reason };
  send({ type: EVENT.ENGINE, kind: engine.kind });
  await fetchAll(downloadList(CONFIG, engine.kind).filter((file) => file.startup));
  ort = await import(ENGINES[engine.kind].module);
  send({ type: EVENT.PREPARED, catalogue: pageData() });
}

/**
 * Embeds one passage of the manual and compares it with its stored vector, which was made on
 * the CPU. A GPU or driver that computes wrongly is caught here, before any question.
 */
async function gpuAgrees(encoder, embedder, tokenizer) {
  const index = 0;
  const { dimensions, chunks, vectors } = catalogue;
  const { vector } = await embed(encoder, embedder, tokenizer, CONFIG.embedding.passagePrefix + chunks[index].text, 512);
  const stored = vectors.subarray(index * dimensions, (index + 1) * dimensions);
  let cosine = 0;
  for (let i = 0; i < dimensions; i++) cosine += vector[i] * stored[i];
  return cosine;
}

async function load() {
  if (!engine) await prepare();
  await fetchAll(downloadList(CONFIG, engine.kind));

  send({ type: EVENT.STAGE, text: 'Preparing the tokenizer' });
  const tokenizer = new Tokenizer(JSON.parse(new TextDecoder().decode(files.tokenizer)));

  const threads = self.crossOriginIsolated ? Math.min(8, Math.max(1, (navigator.hardwareConcurrency || 4) - 1)) : 1;
  ort.env.wasm.wasmPaths = RUNTIME_DIR;
  ort.env.wasm.wasmBinary = files.runtime.buffer;
  ort.env.wasm.numThreads = threads;
  ort.env.wasm.proxy = false; // already in a worker, and LoRA adapters need the standard run path
  ort.env.logLevel = 'error';
  const cpu = { executionProviders: ['wasm'], graphOptimizationLevel: 'all', logSeverityLevel: 3 };
  let options = cpu;

  const patch = hiddenStatePatch(CONFIG.base.hiddenTensor);
  let bytes = new Uint8Array(files.encoder.length + patch.length);
  bytes.set(files.encoder);
  bytes.set(patch, files.encoder.length);
  delete files.encoder;

  const embedding = loraParameters(readSafetensors(files.adapter), CONFIG.embedding.scale).encoder;
  delete files.adapter;
  // Created after the first session, which is what starts ONNX Runtime's WebAssembly.
  let embedder = null;
  const adapter = async () => (embedder ??= await ort.LoraAdapter.create(writeAdapter(embedding)));

  let encoder = null;
  let device = { kind: 'cpu', threads, reason: engine.reason };
  if (engine.kind === 'webgpu') {
    send({ type: EVENT.STAGE, text: 'Starting the model on the GPU' });
    const gpu = { ...cpu, executionProviders: ['webgpu'] };
    try {
      ort.env.webgpu.adapter = engine.adapter;
      ort.env.webgpu.powerPreference = 'high-performance';
      encoder = await ort.InferenceSession.create(bytes, gpu);
      send({ type: EVENT.STAGE, text: 'Checking the GPU’s output' });
      // The GPU cannot bind the graph's empty defaults for the inputs this adapter leaves out.
      const fill = neutralParameters(embedding, answeringInputs(CONFIG.base.layers, CONFIG.base.heads * CONFIG.base.headDim));
      embedder = await ort.LoraAdapter.create(writeAdapter([...embedding, ...fill]));
      const cosine = await gpuAgrees(encoder, embedder, tokenizer);
      if (!(cosine > 0.99)) throw new Error(`its output differs from the CPU’s (cosine ${cosine.toFixed(3)})`);
      // The first run also compiles the GPU programs; time a second, question-sized one.
      const started = performance.now();
      await embed(encoder, embedder, tokenizer, `${CONFIG.embedding.queryPrefix}How do I add users?`, CONFIG.embedding.maxQueryTokens);
      const ms = performance.now() - started;
      if (ms > 3000 && !engine.forced) {
        throw Object.assign(new Error('too slow'), { reason: `WebGPU took ${(ms / 1000).toFixed(1)} s for one question, slower than the CPU` });
      }
      device = { kind: 'webgpu', name: engine.name };
      options = gpu;
    } catch (error) {
      await encoder?.release().catch(() => {});
      encoder = null;
      embedder = null; // the CPU uses the adapter without the stand-ins
      device.reason = error.reason ?? `WebGPU failed: ${error.message}`;
    }
  }
  if (!encoder) {
    send({ type: EVENT.STAGE, text: 'Starting the model on the CPU' });
    encoder = await ort.InferenceSession.create(bytes, cpu);
  }
  bytes = null;
  await adapter();

  model = { catalogue, tokenizer, encoder, embedder, device: device.kind, answering: null };
  if (CONFIG.answering) model.answering = await loadAnswering(files, options, tokenizer);
  send({ type: EVENT.READY, device, catalogue: pageData() });
}

async function loadAnswering(files, options, tokenizer) {
  send({ type: EVENT.STAGE, text: 'Starting the answering model' });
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

async function embed(encoder, embedder, tokenizer, text, limit) {
  const ids = tokenizer.encode(text).slice(0, limit - 1);
  ids.push(tokenizer.tokenToId('</s>'));
  const outputs = await encoder.run({ input_ids: int64(ort, ids), attention_mask: ones(ort, ids.length) }, ['last_hidden_state'], {
    activeLoraAdapters: [embedder],
  });
  const hidden = outputs.last_hidden_state;
  const vector = meanPool(hidden.data, catalogue.dimensions);
  hidden.dispose();
  return { vector, tokens: ids.length };
}

function embedQuestion(question) {
  const { tokenizer, encoder, embedder } = model;
  const { queryPrefix, maxQueryTokens } = CONFIG.embedding;
  return embed(encoder, embedder, tokenizer, queryPrefix + question, maxQueryTokens);
}

/** Encodes the question and passages, then writes the answer greedily, sending each partial answer. */
async function writeAnswer(id, question, top) {
  const { tokenizer, encoder, answering, catalogue } = model;
  const { layers, heads, headDim } = CONFIG.base;
  // "Page › Section", the two-level breadcrumb the adapter's document training rows use.
  const passages = top.map((i) => ({ title: catalogue.chunks[i].section.slice(-2).join(' › '), text: catalogue.chunks[i].text }));
  const { ids } = answerInput(tokenizer, question, passages, CONFIG.maxSourceTokens);

  const names = [];
  for (let i = 0; i < layers; i++) names.push(`cross_key.${i}`, `cross_value.${i}`);
  const mask = ones(ort, ids.length);
  const memory = await encoder.run({ input_ids: int64(ort, ids), attention_mask: mask }, names, {
    activeLoraAdapters: [answering.encoderLora],
  });

  try {
    const { written, finished } = await greedyDecode({
      ort,
      decoder: answering.decoder,
      lora: answering.decoderLora,
      memory,
      mask,
      eos: answering.eos,
      shape: { layers, heads, headDim },
      maxTokens: CONFIG.maxAnswerTokens,
      onToken: (tokens) => send({ type: EVENT.PARTIAL, id, text: unescapeText(tokenizer.decode(tokens)) }),
    });
    return { text: cleanAnswer(unescapeText(tokenizer.decode(written))), finished, tokens: written };
  } finally {
    for (const tensor of Object.values(memory)) tensor.dispose();
  }
}
async function ask(id, question) {
  let started = performance.now();
  const { vector, tokens } = await embedQuestion(question);
  send({ type: EVENT.EMBEDDED, id, tokens, device: model.device, ms: performance.now() - started });

  started = performance.now();
  const { scores, top } = search(model.catalogue, vector, CONFIG.topK);
  send({ type: EVENT.RESULTS, id, scores, top, ms: performance.now() - started });

  if (!model.answering) {
    send({ type: EVENT.ANSWER, id, available: false });
    return;
  }
  send({ type: EVENT.WRITING, id });
  started = performance.now();
  const answer = await writeAnswer(id, question, top);
  send({ type: EVENT.ANSWER, id, available: true, ...answer, ms: performance.now() - started });
}

self.onmessage = async ({ data }) => {
  try {
    if (data.type === REQUEST.PREPARE) await prepare(data.engine);
    else if (data.type === REQUEST.LOAD) await load();
    else if (data.type === REQUEST.ASK) await ask(data.id, data.question);
  } catch (error) {
    send({ type: EVENT.ERROR, id: data.id, during: data.type, message: String(error?.message ?? error) });
  }
};
