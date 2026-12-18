// Thelivu-750M in the browser on onnxruntime-web (WebAssembly, CPU), loaded from this server's /models/.
// The computation is the RAG demo's (its libraries are served at /lib/ and used unchanged): the encoder
// with the embedding adapter makes the question vector, and with the answering adapter it encodes the
// question and passages for the decoder.

import { loraParameters, readSafetensors, writeAdapter } from '/lib/adapter.js';
import { meanPool } from '/lib/catalogue.js';
import { hiddenStatePatch } from '/lib/model-patch.js';
import { answerInput } from '/lib/prompt.js';
import { int64, ones } from '/lib/tensors.js';
import { Tokenizer } from '/lib/tokenizer.js';

export const SETTINGS = {
  layers: 24,
  heads: 16,
  headDim: 64,
  hidden: 1024,
  hiddenTensor: 'rms_norm__3493',
  queryPrefix: 'query: ',
  maxQueryTokens: 64,
  maxSourceTokens: 2048,
  maxAnswerTokens: 512,
};

const BASE = '/models/Thelivu-750M/onnx';
const EMBEDDING = '/models/Thelivu-750M-Embedding';
const ANSWERING = '/models/Thelivu-750M-Answering';
const SESSION_OPTIONS = { executionProviders: ['wasm'], graphOptimizationLevel: 'all', logSeverityLevel: 3 };

/** Fetches one file; records its size and download time in `downloads`. */
async function fetchFile(path, downloads) {
  const started = performance.now();
  const response = await fetch(path);
  if (!response.ok) throw new Error(`HTTP ${response.status} for ${path}`);
  const bytes = new Uint8Array(await response.arrayBuffer());
  downloads.push({ path, bytes: bytes.length, ms: performance.now() - started });
  return bytes;
}

const fetchJson = async (path, downloads) => JSON.parse(new TextDecoder().decode(await fetchFile(path, downloads)));

/** The decoder layer a LoRA parameter belongs to, or null for parameters outside the layers. */
const layerOf = (name) => {
  const match = /^decoder\.layers\.(\d+)\./.exec(name);
  return match ? Number(match[1]) : null;
};

/**
 * Loads the tokenizer, the encoder, both adapters and the decoder graphs. `decoders` names the decoder
 * files under onnx/ (['int8/decoder.onnx'], or the split client and head); `decoderLayers(layer)` says
 * whether the browser's decoder holds that layer. Resolves to the model and what loading cost.
 */
export async function loadThelivu({ threads, decoders, decoderLayers = () => true, sessionExtras = {}, onStage = () => {} }) {
  const started = performance.now();
  const downloads = [];
  onStage('Downloading the runtime');
  const ort = await import('/ort/ort.wasm.min.mjs');
  ort.env.wasm.wasmPaths = new URL('/ort/', location.href).href;
  ort.env.wasm.numThreads = threads;
  ort.env.wasm.proxy = false;
  ort.env.logLevel = 'error';

  onStage('Downloading the model');
  const tokenizer = new Tokenizer(await fetchJson(`${BASE}/int8/tokenizer.json`, downloads));
  const encoderBytes = await fetchFile(`${BASE}/int8/encoder.onnx`, downloads);
  const decoderBytes = {};
  for (const file of decoders) decoderBytes[file] = await fetchFile(`${BASE}/${file}`, downloads);
  const embeddingTensors = readSafetensors(await fetchFile(`${EMBEDDING}/adapter.safetensors`, downloads));
  const embeddingConfig = (await fetchJson(`${EMBEDDING}/adapter_config.json`, downloads)).adapter;
  const answeringTensors = readSafetensors(await fetchFile(`${ANSWERING}/adapter.safetensors`, downloads));
  const answeringConfig = await fetchJson(`${ANSWERING}/adapter_config.json`, downloads);

  onStage('Starting the model');
  const patch = hiddenStatePatch(SETTINGS.hiddenTensor);
  const encoderModel = new Uint8Array(encoderBytes.length + patch.length);
  encoderModel.set(encoderBytes);
  encoderModel.set(patch, encoderBytes.length);
  const encoder = await ort.InferenceSession.create(encoderModel, SESSION_OPTIONS);
  const sessions = {};
  for (const file of decoders) {
    const extra = sessionExtras[file] ? { extra: sessionExtras[file] } : {};
    sessions[file] = await ort.InferenceSession.create(decoderBytes[file], { ...SESSION_OPTIONS, ...extra });
  }

  const { rank, alpha, use_rslora: rsLora } = embeddingConfig;
  const embedding = loraParameters(embeddingTensors, alpha / (rsLora ? Math.sqrt(rank) : rank)).encoder;
  const answering = loraParameters(answeringTensors, answeringConfig.scaling, { ids: Object.values(answeringConfig.trainable_tokens) });
  const browserDecoder = answering.decoder.filter((p) => layerOf(p.name) === null || decoderLayers(layerOf(p.name)));
  const adapters = {
    embedding: await ort.LoraAdapter.create(writeAdapter(embedding)),
    answeringEncoder: await ort.LoraAdapter.create(writeAdapter(answering.encoder)),
    answeringDecoder: await ort.LoraAdapter.create(writeAdapter(browserDecoder)),
  };

  // The runtime's own files are fetched by onnxruntime-web itself (one helper per thread); the browser's
  // resource timing has their sizes. Each file counts once, as a browser cache would serve the repeats.
  const runtimeFiles = new Set();
  for (const entry of performance.getEntriesByType('resource')) {
    const path = new URL(entry.name).pathname;
    if (!path.startsWith('/ort/') || runtimeFiles.has(path)) continue;
    runtimeFiles.add(path);
    downloads.push({ path, bytes: entry.encodedBodySize, ms: entry.duration });
  }
  const model = new BrowserModel(ort, tokenizer, encoder, sessions, adapters);
  return { model, downloads, loadMs: performance.now() - started };
}

export class BrowserModel {
  constructor(ort, tokenizer, encoder, sessions, adapters) {
    Object.assign(this, { ort, tokenizer, encoder, sessions, adapters });
    this.eos = tokenizer.tokenToId('</s>');
  }

  /** The question's unit vector (mean of the encoder's final hidden states, embedding adapter). */
  async embedQuestion(question) {
    const ids = this.tokenizer.encode(SETTINGS.queryPrefix + question).slice(0, SETTINGS.maxQueryTokens - 1);
    ids.push(this.eos);
    const outputs = await this.encoder.run({ input_ids: int64(this.ort, ids), attention_mask: ones(this.ort, ids.length) }, ['last_hidden_state'], {
      activeLoraAdapters: [this.adapters.embedding],
    });
    const vector = meanPool(outputs.last_hidden_state.data, SETTINGS.hidden);
    outputs.last_hidden_state.dispose();
    return vector;
  }

  /** Encodes question and passages for the decoder: every layer's cross-attention keys and values. */
  async encodeAnswerInput(question, passages) {
    const { ids, used } = answerInput(this.tokenizer, question, passages, SETTINGS.maxSourceTokens);
    const names = [];
    for (let i = 0; i < SETTINGS.layers; i++) names.push(`cross_key.${i}`, `cross_value.${i}`);
    const mask = ones(this.ort, ids.length);
    const memory = await this.encoder.run({ input_ids: int64(this.ort, ids), attention_mask: mask }, names, {
      activeLoraAdapters: [this.adapters.answeringEncoder],
    });
    return { ids, used, mask, memory };
  }

  /** An empty self-attention cache for the given decoder layers. */
  emptyCache(layers) {
    const { heads, headDim } = SETTINGS;
    const cache = {};
    for (const i of layers) {
      for (const kind of ['key', 'value']) cache[`past_${kind}.${i}`] = new this.ort.Tensor('float32', new Float32Array(0), [1, heads, 0, headDim]);
    }
    return cache;
  }
}

/** POST /search with the vector as raw float32; resolves to the passages and what the request cost. */
export async function searchPassages(vector) {
  const body = new Float32Array(vector).buffer;
  const started = performance.now();
  const response = await fetch('/search', { method: 'POST', body, headers: { 'Content-Type': 'application/octet-stream' } });
  if (!response.ok) throw new Error(`search failed: HTTP ${response.status} ${await response.text()}`);
  const reply = await response.arrayBuffer();
  const { passages } = JSON.parse(new TextDecoder().decode(reply));
  return { passages, ms: performance.now() - started, bytesSent: body.byteLength, bytesReceived: reply.byteLength };
}

export const range = (from, to) => Array.from({ length: to - from }, (_, i) => from + i);
