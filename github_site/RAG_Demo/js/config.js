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
    passagePrefix: 'passage: ', // used by the GPU self-test, as in tools/build_index.py
    maxQueryTokens: 64,
  },

  // With the answering adapter (null turns answers off), the page also downloads the decoder and writes answers.
  answering: {
    repo: 'Thelivu/Thelivu-750M-Answering',
    revision: '9acb9a37f67ad80a50140d560676d54faeb5f0e2',
    adapter: { path: 'adapter.safetensors', bytes: 73263120, sha256: 'fb0af8513ed7415381a260577d7429c5bbb47980fd66025327c6cfa2cc18dd30' },
    config: { path: 'adapter_config.json', bytes: 5518, sha256: 'a61df35d7604a3fe97ca0649d7ce4e0e483788437887b5eb16568cb477cd020a' },
  },

  maxSourceTokens: 2048,
  maxAnswerTokens: 512, // the adapter is trained on answers up to 512 tokens (step lists run long)
  topK: 5,
};

export const modelUrl = (source, file) => `https://huggingface.co/${source.repo}/resolve/${source.revision}/${file.path}`;

const here = (path) => new URL(path, import.meta.url).href;
export const CATALOGUE_URL = here('../data/catalogue.trag');
export const RUNTIME_DIR = here('../vendor/ort/');
// Two builds of ONNX Runtime Web 1.31.1 (the version the Pages workflow downloads): one with
// WebGPU, which can also run on the CPU, and a smaller one for the CPU only. The version in
// the wasm address keeps an older cached engine from being used after an upgrade.
export const ENGINES = {
  webgpu: { module: here('../vendor/ort/ort.webgpu.min.mjs'), wasm: 'ort-wasm-simd-threaded.asyncify.wasm', bytes: 28_747_738 },
  cpu: { module: here('../vendor/ort/ort.wasm.min.mjs'), wasm: 'ort-wasm-simd-threaded.wasm', bytes: 14_848_852 },
};
export const CACHE_NAME = 'thelivu-rag-demo-v1';

const page = (source) => `https://huggingface.co/${source.repo}`;

/**
 * Every file of one visit, in download order. `startup` files load with the page, the rest
 * when the visitor starts the model. `fresh` files are small and fetched each time, so a
 * rebuilt index is never served stale from the browser cache. `group` is the row of the
 * download table a file belongs to.
 */
export function downloadList(config = CONFIG, engine = 'cpu') {
  const { base, embedding, answering } = config;
  const model = (key, group, source, file) => ({ key, group, url: modelUrl(source, file), ...file });
  const runtime = ENGINES[engine];
  const list = [
    { key: 'catalogue', label: 'Vector index', url: CATALOGUE_URL, bytes: 457_264, approximate: true, fresh: true, startup: true },
    {
      key: 'runtime', label: `Inference engine (${engine === 'webgpu' ? 'WebGPU' : 'CPU'})`, startup: true,
      url: here(`../vendor/ort/${runtime.wasm}?v=1.31.1`),
      bytes: runtime.bytes, approximate: true, // its checksum is verified by the Pages workflow
    },
    model('tokenizer', 'base', base, base.tokenizer),
    model('encoder', 'base', base, base.encoder),
  ];
  if (answering) list.push(model('decoder', 'base', base, base.decoder));
  list.push(model('adapter', 'embedding', embedding, embedding.adapter));
  if (answering) list.push(model('answerConfig', 'answering', answering, answering.config), model('answerAdapter', 'answering', answering, answering.adapter));
  return list;
}

/** The rows of the download table: the base model and the adapters. */
export function downloadGroups(config = CONFIG) {
  const { base, embedding, answering } = config;
  const groups = [
    {
      key: 'base', label: 'Base model', detail: base.repo, page: page(base),
      purpose: answering
        ? 'Thelivu-750M, 8-bit, with its tokenizer. Reads the question and writes the answer.'
        : 'Thelivu-750M, 8-bit encoder with its tokenizer. Reads your question and produces its vector.',
    },
    { key: 'embedding', label: 'Embedding adapter', detail: embedding.repo, page: page(embedding), purpose: 'LoRA weights that teach the base model to match questions with passages.' },
  ];
  if (answering) {
    groups.push({ key: 'answering', label: 'Answering adapter', detail: answering.repo, page: page(answering), purpose: 'LoRA weights that teach the model to answer from passages and cite them.' });
  }
  const list = downloadList(config);
  return groups.map((group) => {
    const files = list.filter((file) => file.group === group.key);
    return { ...group, keys: files.map((file) => file.key), bytes: files.reduce((sum, file) => sum + file.bytes, 0) };
  });
}
