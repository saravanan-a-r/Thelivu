// What the page downloads. Revisions are pinned so a later change to a model repository
// cannot silently stop matching the vectors in data/catalogue.trag.

export const CONFIG = {
  base: {
    repo: 'Thelivu/Thelivu-750M',
    revision: '80579ae72ccb264e6ca03c3a9c63e55093b4ff1a',
    encoder: { path: 'onnx/int8/encoder.onnx', bytes: 395284319, sha256: 'f5c8b9b13f888ecd244c7b263f5a106b36a42615d62fa2f598b7958259981b50' },
    decoder: { path: 'onnx/int8/decoder.onnx', bytes: 395417019, sha256: 'ccc8b7268b368a3b2caa1ab3bdcc308d67a59b1d43e8c85ec59fac95b1845038' },
    tokenizer: { path: 'onnx/int8/tokenizer.json', bytes: 2160691, sha256: '98ac32ea00c1ceb866b895c45783d693fecd0388ba70c647feeb58bb1a54ed57' },
    // The encoder's final hidden state inside that revision's graph.
    hiddenTensor: 'rms_norm__3493',
    layers: 24,
    heads: 16,
    headDim: 64,
  },

  embedding: {
    repo: 'Thelivu/Thelivu-750M-Embedding',
    revision: '56ae8b932dff060bf746311936aceb4f1f659d6d',
    adapter: { path: 'adapter.safetensors', bytes: 60592448, sha256: 'b6193ad72a54b2cf37d385b7b10a9a87e65b19cae39cf76f34fcfe005817ab85' },
    scale: 8 / Math.sqrt(32), // rsLoRA: alpha / sqrt(rank)
    queryPrefix: 'query: ',
    maxQueryTokens: 64,
  },

  // The answering adapter is still in training. Once it is published, replace null with:
  //   {
  //     repo: 'Thelivu/<answering adapter repository>',
  //     revision: '<commit>',
  //     adapter: { path: 'adapter.safetensors', bytes: <size>, sha256: '<hash>' },
  //     config: { path: 'adapter_config.json', bytes: <size>, sha256: '<hash>' },
  //   }
  // The page then also downloads the decoder and writes answers.
  answering: null,

  maxSourceTokens: 2048,
  maxAnswerTokens: 256,
  topK: 5,
};

export const modelUrl = (source, file) => `https://huggingface.co/${source.repo}/resolve/${source.revision}/${file.path}`;

const here = (path) => new URL(path, import.meta.url).href;
export const CATALOGUE_URL = here('../data/catalogue.trag');
export const RUNTIME_DIR = here('../vendor/ort/');
// The version in the address keeps an older cached engine from being used after an upgrade
// (the same version the Pages workflow downloads).
export const RUNTIME_WASM = { url: here('../vendor/ort/ort-wasm-simd-threaded.wasm?v=1.31.1'), bytes: 14_848_852 };
export const CACHE_NAME = 'thelivu-rag-demo-v1';

/** Every file of one visit, in download order. */
export function downloadList(config = CONFIG) {
  const { base, embedding, answering } = config;
  const list = [
    { key: 'runtime', label: 'The engine', detail: 'ONNX Runtime Web', url: RUNTIME_WASM.url, bytes: RUNTIME_WASM.bytes, approximate: true }, // its checksum is verified by the Pages workflow
    { key: 'tokenizer', label: 'The dictionary', detail: 'tokenizer', url: modelUrl(base, base.tokenizer), ...base.tokenizer },
    { key: 'adapter', label: 'The librarian’s training', detail: 'embedding adapter', url: modelUrl(embedding, embedding.adapter), ...embedding.adapter },
    { key: 'encoder', label: 'The brain, reading half', detail: 'Thelivu-750M encoder', url: modelUrl(base, base.encoder), ...base.encoder },
  ];
  if (answering) {
    list.push(
      { key: 'decoder', label: 'The brain, writing half', detail: 'Thelivu-750M decoder', url: modelUrl(base, base.decoder), ...base.decoder },
      { key: 'answerConfig', label: 'Writing instructions', detail: 'answering settings', url: modelUrl(answering, answering.config), ...answering.config },
      { key: 'answerAdapter', label: 'Writing lessons', detail: 'answering adapter', url: modelUrl(answering, answering.adapter), ...answering.adapter },
    );
  }
  return list;
}
