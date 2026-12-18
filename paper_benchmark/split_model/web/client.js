// Setup 4 in the browser: as setup 1 up to the encoder, then the decoder is split. For each new token the
// browser runs decoder layers 1-18, the server layers 19-24, and the browser the output head.

import { startHarness } from '/common/harness.js';
import { SETTINGS, loadThelivu, searchPassages } from '/common/thelivu.js';
import { Channel, pack } from '/common/wire.js';
import { cleanAnswer } from '/lib/answer.js';
import { argmaxLast } from '/lib/generate.js';
import { unescapeText } from '/lib/prompt.js';
import { int64 } from '/lib/tensors.js';

const CLIENT = 'split/decoder_client.onnx';
const HEAD = 'split/decoder_head.onnx';
const SPLIT_INFO = '/models/Thelivu-750M/onnx/split/split_info.json';

/** split_info.json's runtime settings ({"a.b": "v"}) as onnxruntime-web's nested `extra` option. */
function nested(entries = {}) {
  const out = {};
  for (const [key, value] of Object.entries(entries)) {
    const parts = key.split('.');
    let node = out;
    for (const part of parts.slice(0, -1)) node = node[part] ??= {};
    node[parts.at(-1)] = value;
  }
  return out;
}

let split = null; // split_info.json

async function load(threads, onStage) {
  const started = performance.now();
  const response = await fetch(SPLIT_INFO);
  if (!response.ok) throw new Error(`HTTP ${response.status} for ${SPLIT_INFO}`);
  const bytes = await response.arrayBuffer();
  split = JSON.parse(new TextDecoder().decode(bytes));
  const serverLayers = new Set(split.server_layers);
  const sessionExtras = Object.fromEntries(Object.entries(split.runtime ?? {}).map(([file, entries]) => [`split/${file}`, nested(entries)]));
  const loaded = await loadThelivu({ threads, decoders: [CLIENT, HEAD], decoderLayers: (layer) => !serverLayers.has(layer), sessionExtras, onStage });
  loaded.downloads.unshift({ path: SPLIT_INFO, bytes: bytes.byteLength, ms: 0 });
  return { ...loaded, loadMs: performance.now() - started };
}

const pick = (memory, layers) => {
  const out = {};
  for (const i of layers) for (const kind of ['key', 'value']) out[`cross_${kind}.${i}`] = memory[`cross_${kind}.${i}`];
  return out;
};

/** Greedy decoding across browser and server; resolves to the tokens and what the server reported. */
async function splitDecode(model, input, onToken) {
  const { ort } = model;
  const toServer = split.boundary.client_to_server;
  const fromServer = split.boundary.server_to_client;
  const channel = await Channel.open(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/decode`);
  const memory = pick(input.memory, split.client_layers);
  let cache = model.emptyCache(split.client_layers);
  const written = [];
  let token = 0; // decoder start
  let finished = false;
  try {
    const serverMemory = Object.entries(pick(input.memory, split.server_layers)).map(([name, t]) => ({ name, dims: t.dims, data: t.data }));
    channel.send(pack(serverMemory));
    const startBytes = channel.bytesSent;
    while (written.length < SETTINGS.maxAnswerTokens) {
      const outputs = await model.sessions[CLIENT].run(
        { input_ids: int64(ort, [token]), encoder_attention_mask: input.mask, ...cache, ...memory },
        { activeLoraAdapters: [model.adapters.answeringDecoder] },
      );
      const next = {};
      for (const name of Object.keys(cache)) {
        next[name] = outputs[name.replace('past_', 'present_')];
        cache[name].dispose();
      }
      cache = next;
      channel.send(outputs[toServer].data);
      outputs[toServer].dispose();
      const reply = await channel.receive();
      if (typeof reply === 'string') throw new Error(`unexpected reply from the server: ${reply}`);
      const head = await model.sessions[HEAD].run({ [fromServer]: new ort.Tensor('float32', new Float32Array(reply), [1, 1, SETTINGS.hidden]) });
      token = argmaxLast(head.logits.data, head.logits.dims.at(-1));
      head.logits.dispose();
      if (token === model.eos) {
        finished = true;
        break;
      }
      written.push(token);
      onToken();
    }
    channel.send('end');
    const server = JSON.parse(await channel.receive());
    return { written, finished, server: { ...server, start_bytes: startBytes }, bytesSent: channel.bytesSent, bytesReceived: channel.bytesReceived };
  } finally {
    for (const tensor of Object.values(cache)) tensor.dispose();
    channel.close();
  }
}

async function answer(model, question) {
  const started = performance.now();
  const vector = await model.embedQuestion(question);
  const embedded = performance.now();
  const search = await searchPassages(vector);
  const searched = performance.now();

  const input = await model.encodeAnswerInput(question, search.passages);
  const encoded = performance.now();
  let firstToken = null;
  let decoded;
  try {
    decoded = await splitDecode(model, input, () => {
      firstToken ??= performance.now();
    });
  } finally {
    for (const tensor of Object.values(input.memory)) tensor.dispose();
  }
  const finished = performance.now();

  return {
    passages: search.passages.map(({ id, title, score }) => ({ id, title, score })),
    passages_used: input.used,
    input_tokens: input.ids.length,
    answer: cleanAnswer(unescapeText(model.tokenizer.decode(decoded.written))),
    answer_ids: decoded.written,
    finished: decoded.finished,
    timings_ms: {
      embed: embedded - started,
      search: search.ms,
      encode: encoded - searched,
      first_token: (firstToken ?? finished) - started,
      answer: finished - searched,
      total: finished - started,
    },
    network: { bytes_sent: search.bytesSent + decoded.bytesSent, bytes_received: search.bytesReceived + decoded.bytesReceived },
    server: decoded.server,
  };
}

startHarness({ setup: 'split_model', load, answer });
