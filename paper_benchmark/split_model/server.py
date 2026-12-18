"""Setup 4: the model is split; the browser runs most of it and the server the last decoder layers.

The browser makes the question vector and gets passages from POST /search, as in setup 1. It then runs the
encoder and decoder layers 1-18, and the server runs decoder layers 19-24 (decoder_server.onnx, with those
layers' part of the answering adapter). The full model is never sent to the browser, and the server never
receives token ids, only hidden states.

    python -m paper_benchmark.split_model.server --models models --ort ort --questions questions.jsonl

WebSocket /decode, one connection per answer:
  1. browser -> server  a tensor bundle (common/wire.py) with cross_key.N and cross_value.N for the server's
                        layers: the encoder's keys and values for the question and passages
  2. per new token      browser -> server hidden_18 (HIDDEN float32), server -> browser hidden_24 (same size)
  3. browser -> server  the text "end"; the server replies with {"steps", "compute_ms"} as text and closes
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from fastapi import WebSocket, WebSocketDisconnect

from ..common.config import (HEAD_DIM, HEADS, HIDDEN, LAYERS, MAX_ANSWER_TOKENS, MAX_SOURCE_TOKENS, SPLIT_LAYER,
                             THELIVU_INDEX, ModelPaths)
from ..common.search import VectorIndex
from ..common.search_route import add_search_route
from ..common.serving import ModelPool, create_app, run_server, serve_browser_client, server_arguments
from ..common.thelivu import Adapter, Feeds, create_session, cross_names, empty_cache, restrict, session_input_names
from ..common.wire import unpack

WEB = Path(__file__).resolve().parent / "web"
SERVER_LAYERS = range(SPLIT_LAYER, LAYERS)
POLICY_VIOLATION, INTERNAL_ERROR = 1008, 1011


class ServerLayers:
    """decoder_server.onnx with the answering adapter's weights for its layers; shared by all connections."""

    def __init__(self, paths: ModelPaths, threads: int):
        info = json.loads((paths.split / "split_info.json").read_text())
        if info["server_layers"] != list(SERVER_LAYERS):
            raise SystemExit(f"split_info.json puts layers {info['server_layers']} on the server, "
                             f"expected {list(SERVER_LAYERS)}")
        self.session = create_session(paths.split / "decoder_server.onnx", threads)
        self.adapter = restrict(Adapter.answering(paths.answering).decoder, session_input_names(self.session))
        self.outputs = [o.name for o in self.session.get_outputs()]

    def start(self, bundle: dict[str, np.ndarray]) -> Decoding:
        expected = set(cross_names(SERVER_LAYERS))
        if set(bundle) != expected:
            raise ValueError(f"expected exactly {sorted(expected)}")
        first = bundle[f"cross_key.{SPLIT_LAYER}"]
        length = first.shape[2] if first.ndim == 4 else 0
        if not 0 < length <= MAX_SOURCE_TOKENS:
            raise ValueError(f"the input must have 1 to {MAX_SOURCE_TOKENS} tokens")
        for name, tensor in bundle.items():
            if tensor.shape != (1, HEADS, length, HEAD_DIM):
                raise ValueError(f"{name} has shape {tensor.shape}, expected {(1, HEADS, length, HEAD_DIM)}")
        memory = {name: np.array(tensor) for name, tensor in bundle.items()}   # own copies, off the message
        return Decoding(self, memory, np.ones((1, length), dtype=np.int64))


class Decoding:
    """One answer's state on the server: the cross-attention memory and the self-attention cache."""

    def __init__(self, layers: ServerLayers, memory: Feeds, mask: np.ndarray):
        self.layers, self.memory, self.mask = layers, memory, mask
        self.cache = empty_cache(SERVER_LAYERS)
        self.steps = 0
        self.compute_ms = 0.0

    def step(self, message: bytes) -> bytes:
        if len(message) != HIDDEN * 4:
            raise ValueError(f"a step carries {HIDDEN} float32 values ({HIDDEN * 4} bytes)")
        if self.steps > MAX_ANSWER_TOKENS:
            raise ValueError(f"more than {MAX_ANSWER_TOKENS + 1} steps")
        started = time.perf_counter()
        hidden = np.frombuffer(message, dtype="<f4").reshape(1, 1, HIDDEN)
        feeds = {f"hidden_{SPLIT_LAYER}": hidden, "encoder_attention_mask": self.mask,
                 **self.cache, **self.memory, **self.layers.adapter}
        outputs = dict(zip(self.layers.outputs, self.layers.session.run(None, feeds)))
        self.cache = {f"past_{kind}.{i}": outputs[f"present_{kind}.{i}"] for i in SERVER_LAYERS for kind in ("key", "value")}
        self.steps += 1
        self.compute_ms += (time.perf_counter() - started) * 1000
        return np.ascontiguousarray(outputs[f"hidden_{LAYERS}"], dtype="<f4").tobytes()


def main() -> None:
    parser = server_arguments(__doc__.split("\n")[0], browser=True)
    parser.add_argument("--index", default=THELIVU_INDEX)
    args = parser.parse_args()

    layers = ServerLayers(ModelPaths(args.models), args.threads)
    pool = ModelPool(args.workers)
    app = create_app("split_model")
    add_search_route(app, VectorIndex(args.elasticsearch, args.index), pool)

    @app.websocket("/decode")
    async def decode(socket: WebSocket) -> None:
        await socket.accept()
        try:
            decoding = layers.start(unpack(await socket.receive_bytes()))
            while True:
                message = await socket.receive()
                if message["type"] == "websocket.disconnect":
                    return
                if message.get("text") == "end":
                    await socket.send_text(json.dumps({"steps": decoding.steps, "compute_ms": decoding.compute_ms}))
                    await socket.close()
                    return
                if message.get("bytes") is None:
                    raise ValueError("expected a hidden state or \"end\"")
                await socket.send_bytes(await pool.run(decoding.step, message["bytes"]))
        except WebSocketDisconnect:
            return
        except (KeyError, TypeError, ValueError) as error:   # a malformed message from the client
            await socket.close(POLICY_VIOLATION, str(error)[:120])
        except Exception:
            await socket.close(INTERNAL_ERROR, "server error")
            raise

    serve_browser_client(app, WEB, args.models, args.ort, args.questions)
    run_server(app, args.host, args.port)


if __name__ == "__main__":
    main()
