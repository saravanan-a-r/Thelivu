// Turns a LoRA adapter published as safetensors into the .onnx_adapter bytes that
// ONNX Runtime Web's LoraAdapter loads, so nothing extra has to be published.
// Same layout as SFT_adapter_rephrase/tools/export_onnx_adapter.py.

const FLOAT = 1; // onnx TensorProto data types
const INT64 = 7;

export function readSafetensors(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const headerLength = Number(view.getBigUint64(0, true));
  const header = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + headerLength)));
  const tensors = new Map();
  for (const [name, info] of Object.entries(header)) {
    if (name === '__metadata__') continue;
    if (info.dtype !== 'F32') throw new Error(`${name}: expected F32, got ${info.dtype}`);
    const [start, end] = info.data_offsets;
    // slice() copies into its own buffer, which is therefore 4-byte aligned.
    const data = new Float32Array(bytes.slice(8 + headerLength + start, 8 + headerLength + end).buffer);
    tensors.set(name, { shape: info.shape, data });
  }
  return tensors;
}

/** The encoder graph also holds the decoder's cross-attention keys and values. */
export const graphOf = (name) => (name.startsWith('encoder.') || /\.cross_attn\.[kv]_proj\./.test(name) ? 'encoder' : 'decoder');

function transpose({ shape: [rows, columns], data }, scale) {
  const out = new Float32Array(data.length);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < columns; c++) out[c * rows + r] = data[r * columns + c] * scale;
  }
  return { shape: [columns, rows], data: out };
}

/**
 * { encoder: [parameter], decoder: [parameter] } ready for writeAdapter.
 * `tokenDelta` = { ids } adds the learned frame-token embeddings, whose rows are in id order.
 */
export function loraParameters(tensors, scale, tokenDelta = null) {
  const graphs = { encoder: [], decoder: [] };
  for (const [name, tensor] of tensors) {
    if (!/\.lora_[AB]$/.test(name)) continue;
    const { shape, data } = transpose(tensor, name.endsWith('.lora_B') ? scale : 1);
    graphs[graphOf(name)].push({ name, dims: shape, type: FLOAT, data });
  }
  if (tokenDelta) {
    const delta = tensors.get('token_embedding_delta');
    const ids = [...tokenDelta.ids].sort((a, b) => a - b);
    if (!delta || delta.shape[0] !== ids.length) throw new Error('token_embedding_delta does not match the trainable tokens');
    for (const parameters of Object.values(graphs)) {
      if (parameters.length === 0) continue;
      parameters.push(
        { name: 'token_delta.ids', dims: [ids.length], type: INT64, data: BigInt64Array.from(ids, BigInt) },
        { name: 'token_delta.values', dims: delta.shape, type: FLOAT, data: delta.data },
      );
    }
  }
  return graphs;
}

/**
 * Zero-valued, non-empty stand-ins for the graph's adapter inputs that `parameters` leaves
 * out. Their defaults in the graph have zero size, which WebGPU cannot bind; these add
 * exactly nothing: a rank-1 LoRA of zeros, and one embedding delta for the id -1, which
 * never occurs. `inputs` = [{ name, shape }].
 */
export function neutralParameters(parameters, inputs, hidden = 1024) {
  const have = new Set(parameters.map((p) => p.name));
  const size = (value) => (Number.isInteger(value) && value > 0 ? value : hidden);
  const out = [];
  for (const { name, shape = [] } of inputs) {
    if (have.has(name)) continue;
    if (name === 'token_delta.ids') out.push({ name, dims: [1], type: INT64, data: BigInt64Array.of(-1n) });
    else if (name === 'token_delta.values') out.push({ name, dims: [1, size(shape[1])], type: FLOAT, data: new Float32Array(size(shape[1])) });
    else if (name.endsWith('.lora_A')) out.push({ name, dims: [size(shape[0]), 1], type: FLOAT, data: new Float32Array(size(shape[0])) });
    else if (name.endsWith('.lora_B')) out.push({ name, dims: [1, size(shape[1])], type: FLOAT, data: new Float32Array(size(shape[1])) });
  }
  return out;
}

/** The encoder graph's adapter inputs that only the answering adapter sets. */
export function answeringInputs(layers, hidden) {
  const inputs = [{ name: 'token_delta.ids', shape: [0] }, { name: 'token_delta.values', shape: [0, hidden] }];
  for (let i = 0; i < layers; i++) {
    for (const kind of ['k', 'v']) {
      const name = `decoder.layers.${i}.cross_attn.${kind}_proj`;
      inputs.push({ name: `${name}.lora_A`, shape: [hidden, 0] }, { name: `${name}.lora_B`, shape: [0, hidden] });
    }
  }
  return inputs;
}

const align = (value, to) => Math.ceil(value / to) * to;

/**
 * The FlatBuffer ONNX Runtime reads:
 *   Adapter   { format_version, adapter_version, model_version: int; parameters: [Parameter] }
 *   Parameter { name: string; dims: [int64]; data_type: int; raw_data: [uint8] }
 */
export function writeAdapter(parameters) {
  const encoder = new TextEncoder();
  const names = parameters.map((p) => encoder.encode(p.name));

  // First pass: where everything goes. 64-bit values must sit on 8-byte boundaries.
  let position = 40 + 4 + 4 * parameters.length;
  const layout = parameters.map((p, i) => {
    const vtable = align(position, 4);
    const table = vtable + 12;
    const name = table + 20;
    const dims = align(name + 4 + names[i].length + 1 + 4, 8) - 4;
    const raw = align(dims + 4 + 8 * p.dims.length + 4, 8) - 4;
    position = raw + 4 + p.data.byteLength;
    return { vtable, table, name, dims, raw };
  });

  const bytes = new Uint8Array(align(position, 8));
  const view = new DataView(bytes.buffer);
  const u16 = (at, v) => view.setUint16(at, v, true);
  const u32 = (at, v) => view.setUint32(at, v, true);
  const offset = (at, target) => u32(at, target - at);
  const writeTable = (vtable, table) => {
    [12, 20, 4, 8, 12, 16].forEach((v, i) => u16(vtable + 2 * i, v));
    view.setInt32(table, table - vtable, true);
  };

  u32(0, 20); // root table
  bytes.set(encoder.encode('TORT'), 4);
  writeTable(8, 20);
  u32(24, 1); // format_version
  u32(28, 1); // adapter_version
  u32(32, 1); // model_version
  offset(36, 40);
  u32(40, parameters.length);

  parameters.forEach((p, i) => {
    const at = layout[i];
    offset(44 + 4 * i, at.table);
    writeTable(at.vtable, at.table);
    offset(at.table + 4, at.name);
    offset(at.table + 8, at.dims);
    u32(at.table + 12, p.type);
    offset(at.table + 16, at.raw);
    u32(at.name, names[i].length);
    bytes.set(names[i], at.name + 4);
    u32(at.dims, p.dims.length);
    p.dims.forEach((d, k) => view.setBigInt64(at.dims + 4 + 8 * k, BigInt(d), true));
    u32(at.raw, p.data.byteLength);
    bytes.set(new Uint8Array(p.data.buffer, p.data.byteOffset, p.data.byteLength), at.raw + 4);
  });
  return bytes;
}
