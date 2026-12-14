// Greedy decoding with the decoder's KV cache, one token per step.

import { int64 } from './tensors.js';

/** The index of the largest of the last `vocabulary` values of `logits` (the first one on a tie). */
export function argmaxLast(logits, vocabulary) {
  let best = 0;
  for (let i = 1, from = logits.length - vocabulary; i < vocabulary; i++) {
    if (logits[from + i] > logits[from + best]) best = i;
  }
  return best;
}

/**
 * Decodes greedily from the encoder's cross-attention keys and values (`memory`) until the end token or
 * `maxTokens`. `onToken(written)` runs after each new token. Resolves to { written, finished }.
 */
export async function greedyDecode({ ort, decoder, lora, memory, mask, eos, shape, maxTokens, onToken }) {
  const { layers, heads, headDim } = shape;
  let cache = {};
  for (let i = 0; i < layers; i++) {
    for (const kind of ['key', 'value']) cache[`past_${kind}.${i}`] = new ort.Tensor('float32', new Float32Array(0), [1, heads, 0, headDim]);
  }
  const written = [];
  let token = 0; // decoder start
  let finished = false;
  try {
    while (written.length < maxTokens) {
      const outputs = await decoder.run(
        { input_ids: int64(ort, [token]), encoder_attention_mask: mask, ...cache, ...memory },
        { activeLoraAdapters: [lora] },
      );
      const next = {};
      for (let i = 0; i < layers; i++) {
        for (const kind of ['key', 'value']) {
          next[`past_${kind}.${i}`] = outputs[`present_${kind}.${i}`];
          cache[`past_${kind}.${i}`].dispose();
        }
      }
      cache = next;
      token = argmaxLast(outputs.logits.data, outputs.logits.dims.at(-1));
      if (token === eos) {
        finished = true;
        break;
      }
      written.push(token);
      onToken(written);
    }
  } finally {
    for (const tensor of Object.values(cache)) tensor.dispose();
  }
  return { written, finished };
}
