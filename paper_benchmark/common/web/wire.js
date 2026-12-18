// Binary messages between the browser and the split-model server (the same layout as common/wire.py):
//   u32 header bytes | header JSON {"tensors": [{"name", "shape"}, ...]} | zero padding to 4 bytes | float32 data

/** `tensors` = [{ name, dims, data: Float32Array }]; resolves to one ArrayBuffer. */
export function pack(tensors) {
  const header = new TextEncoder().encode(JSON.stringify({ tensors: tensors.map(({ name, dims }) => ({ name, shape: dims })) }));
  const start = Math.ceil((4 + header.length) / 4) * 4;
  const size = tensors.reduce((sum, t) => sum + t.data.byteLength, 0);
  const bytes = new Uint8Array(start + size);
  new DataView(bytes.buffer).setUint32(0, header.length, true);
  bytes.set(header, 4);
  let at = start;
  for (const { data } of tensors) {
    bytes.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength), at);
    at += data.byteLength;
  }
  return bytes.buffer;
}

/** A WebSocket used as request and reply: `send(data)` then `await receive()`. */
export class Channel {
  static open(url) {
    return new Promise((resolve, reject) => {
      const socket = new WebSocket(url);
      socket.binaryType = 'arraybuffer';
      socket.onopen = () => resolve(new Channel(socket));
      socket.onerror = () => reject(new Error(`could not connect to ${url}`));
    });
  }

  constructor(socket) {
    this.socket = socket;
    this.waiting = [];
    this.received = [];
    this.closed = null;
    this.bytesSent = 0;
    this.bytesReceived = 0;
    socket.onmessage = ({ data }) => {
      this.bytesReceived += typeof data === 'string' ? new TextEncoder().encode(data).length : data.byteLength;
      const next = this.waiting.shift();
      if (next) next.resolve(data);
      else this.received.push(data);
    };
    socket.onclose = ({ code, reason }) => {
      this.closed = new Error(`the server closed the connection (${code}${reason ? `: ${reason}` : ''})`);
      for (const next of this.waiting.splice(0)) next.reject(this.closed);
    };
  }

  send(data) {
    if (this.closed) throw this.closed;
    this.bytesSent += typeof data === 'string' ? new TextEncoder().encode(data).length : data.byteLength;
    this.socket.send(data);
  }

  receive() {
    if (this.received.length) return Promise.resolve(this.received.shift());
    if (this.closed) return Promise.reject(this.closed);
    return new Promise((resolve, reject) => this.waiting.push({ resolve, reject }));
  }

  close() {
    this.socket.close();
  }
}
