// The published encoder returns only the decoder's cross-attention keys and values.
// Searching needs the final hidden state, which the graph already computes. Appending
// a few bytes adds it as an output: protobuf merges a repeated `graph` field, so the
// downloaded file itself is not edited. Same as hidden_state_patch in tools/build_index.py.

const text = new TextEncoder();

function varint(value) {
  const out = [];
  while (value > 127) {
    out.push((value & 127) | 128);
    value >>>= 7;
  }
  out.push(value);
  return out;
}

const field = (number, payload) => [...varint((number << 3) | 2), ...varint(payload.length), ...payload];
const string = (number, value) => field(number, [...text.encode(value)]);

export function hiddenStatePatch(tensor) {
  const name = 'last_hidden_state';
  const node = [...string(1, tensor), ...string(2, name), ...string(4, 'Identity')];
  const dims = [...field(1, string(2, 'batch')), ...field(1, string(2, 'hidden_sequence')), ...field(1, [...varint(1 << 3), ...varint(1024)])];
  const tensorType = [...varint(1 << 3), ...varint(1), ...field(2, dims)]; // float
  const valueInfo = [...string(1, name), ...field(2, field(1, tensorType))];
  return Uint8Array.from(field(7, [...field(1, node), ...field(12, valueInfo)]));
}
