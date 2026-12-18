// Setup 1 in the browser: make the question vector, get passages from the server, write the answer here
// with the full decoder.

import { startHarness } from '/common/harness.js';
import { SETTINGS, loadThelivu, searchPassages } from '/common/thelivu.js';
import { cleanAnswer } from '/lib/answer.js';
import { greedyDecode } from '/lib/generate.js';
import { unescapeText } from '/lib/prompt.js';

const DECODER = 'int8/decoder.onnx';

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
    decoded = await greedyDecode({
      ort: model.ort,
      decoder: model.sessions[DECODER],
      lora: model.adapters.answeringDecoder,
      memory: input.memory,
      mask: input.mask,
      eos: model.eos,
      shape: SETTINGS,
      maxTokens: SETTINGS.maxAnswerTokens,
      onToken: () => {
        firstToken ??= performance.now();
      },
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
    network: { bytes_sent: search.bytesSent, bytes_received: search.bytesReceived },
  };
}

startHarness({
  setup: 'client_answers',
  load: (threads, onStage) => loadThelivu({ threads, decoders: [DECODER], onStage }),
  answer,
});
