"""Thelivu-750M on ONNX Runtime: the int8 encoder and decoder with the embedding and answering adapters.

The computation matches the RAG demo's browser code step for step (same graphs, same adapter weights, same
pooling and greedy decoding), and every session computes its int8 MatMuls in float32 as onnxruntime-web
does, so a server-side setup writes the same tokens as a browser-side one.

On a GPU (device "cuda") the adapter weights, the encoder output and the decoder's cache stay in GPU memory
between steps; only the token ids go up and the logits come back. The GPU's int8 kernels are not the CPU's,
so its answers could in principle differ from the browser's; on the benchmark questions they do not.

matmul="fast" lets the CPU compute the int8 MatMuls in int8 instead (see config.MATMUL_MODES).
"""
from __future__ import annotations

import json
import math
import re
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .config import ENCODER_HIDDEN_TENSOR, HEAD_DIM, HEADS, HIDDEN, LAYERS, MATMUL_MODES, ModelPaths

Feeds = dict[str, np.ndarray]
Values = dict[str, ort.OrtValue]
DEVICES = ("cpu", "cuda")


def create_session(model: Path | bytes, threads: int, device: str = "cpu",
                   matmul: str = "exact") -> ort.InferenceSession:
    """A session on the CPU or on the first CUDA GPU; refuses to fall back to the CPU silently."""
    if device not in DEVICES:
        raise ValueError(f"device must be one of {DEVICES}")
    if matmul not in MATMUL_MODES:
        raise ValueError(f"matmul must be one of {tuple(MATMUL_MODES)}")
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    for key, value in MATMUL_MODES[matmul].items():
        options.add_session_config_entry(key, value)
    if device == "cuda" and hasattr(ort, "preload_dlls"):
        ort.preload_dlls()   # the CUDA libraries installed with onnxruntime-gpu[cuda,cudnn]
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"]
    source = model if isinstance(model, bytes) else str(model)
    session = ort.InferenceSession(source, options, providers=providers)
    if device == "cuda" and session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("CUDA is not available to ONNX Runtime; install onnxruntime-gpu for this CUDA version")
    return session


def to_device(arrays: Feeds, device: str) -> Values:
    return {name: ort.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(a), device, 0) for name, a in arrays.items()}


def run_bound(session: ort.InferenceSession, inputs: Values, device: str, keep: list[str],
              fetch: list[str]) -> tuple[Values, dict[str, np.ndarray]]:
    """Runs with every input already on `device`; `keep` outputs stay there, `fetch` outputs come back as arrays."""
    binding = session.io_binding()
    for name, value in inputs.items():
        binding.bind_ortvalue_input(name, value)
    for name in keep:
        binding.bind_output(name, device)
    for name in fetch:
        binding.bind_output(name, "cpu")
    session.run_with_iobinding(binding)
    outputs = dict(zip(keep + fetch, binding.get_outputs()))
    return {name: outputs[name] for name in keep}, {name: outputs[name].numpy() for name in fetch}


def session_input_names(session: ort.InferenceSession) -> set[str]:
    """Graph inputs plus the initializers a run may override (the adapter weights)."""
    return {i.name for i in session.get_inputs() + session.get_overridable_initializers()}


# ---- encoder graph patch: also return the final hidden state (same bytes as the demo's model-patch.js)
def _varint(value: int) -> bytes:
    out = bytearray()
    while value > 127:
        out.append((value & 127) | 128)
        value >>= 7
    out.append(value)
    return bytes(out)


def _field(number: int, payload: bytes) -> bytes:
    return _varint((number << 3) | 2) + _varint(len(payload)) + payload


def _string(number: int, value: str) -> bytes:
    return _field(number, value.encode())


def hidden_state_patch(tensor: str = ENCODER_HIDDEN_TENSOR) -> bytes:
    """Protobuf bytes that, appended to encoder.onnx, add `last_hidden_state` as an output."""
    name = "last_hidden_state"
    node = _string(1, tensor) + _string(2, name) + _string(4, "Identity")
    dims = (_field(1, _string(2, "batch")) + _field(1, _string(2, "hidden_sequence"))
            + _field(1, _varint(1 << 3) + _varint(HIDDEN)))
    tensor_type = _varint(1 << 3) + _varint(1) + _field(2, dims)
    value_info = _string(1, name) + _field(2, _field(1, tensor_type))
    return _field(7, _field(1, node) + _field(12, value_info))


# ---- adapters
def read_safetensors(path: Path) -> dict[str, np.ndarray]:
    data = path.read_bytes()
    header_length = struct.unpack("<Q", data[:8])[0]
    header = json.loads(data[8:8 + header_length])
    tensors = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if info["dtype"] != "F32":
            raise ValueError(f"{path.name}: {name} is {info['dtype']}, expected F32")
        start, end = info["data_offsets"]
        raw = data[8 + header_length + start:8 + header_length + end]
        tensors[name] = np.frombuffer(raw, dtype=np.float32).reshape(info["shape"]).copy()
    return tensors


def graph_of(name: str) -> str:
    """The encoder graph also holds the decoder's cross-attention keys and values."""
    is_encoder = name.startswith("encoder.") or re.search(r"\.cross_attn\.[kv]_proj\.", name)
    return "encoder" if is_encoder else "decoder"


@dataclass(frozen=True)
class Adapter:
    """One adapter's weights as run-time feeds, per graph."""
    encoder: Feeds = field(default_factory=dict)
    decoder: Feeds = field(default_factory=dict)

    @classmethod
    def load(cls, folder: Path, scale: float, trainable_tokens: list[int] | None = None) -> Adapter:
        """Transposes every LoRA matrix and scales B, as adapter.js does (float64 product stored as float32)."""
        tensors = read_safetensors(folder / "adapter.safetensors")
        graphs: dict[str, Feeds] = {"encoder": {}, "decoder": {}}
        for name, tensor in tensors.items():
            if name.endswith((".lora_A", ".lora_B")):
                scaled = tensor.astype(np.float64) * scale if name.endswith(".lora_B") else tensor
                graphs[graph_of(name)][name] = np.ascontiguousarray(scaled.astype(np.float32).T)
        if trainable_tokens is not None:
            delta = tensors["token_embedding_delta"]
            ids = np.array(sorted(trainable_tokens), dtype=np.int64)
            if delta.shape[0] != len(ids):
                raise ValueError("token_embedding_delta does not match the trainable tokens")
            for feeds in graphs.values():
                if feeds:
                    feeds["token_delta.ids"], feeds["token_delta.values"] = ids, delta
        return cls(graphs["encoder"], graphs["decoder"])

    @classmethod
    def embedding(cls, folder: Path) -> Adapter:
        config = json.loads((folder / "adapter_config.json").read_text())["adapter"]
        rank = config["rank"]
        scale = config["alpha"] / (math.sqrt(rank) if config["use_rslora"] else rank)
        return cls.load(folder, scale)

    @classmethod
    def answering(cls, folder: Path) -> Adapter:
        config = json.loads((folder / "adapter_config.json").read_text())
        return cls.load(folder, config["scaling"], list(config["trainable_tokens"].values()))


def restrict(feeds: Feeds, names: set[str]) -> Feeds:
    """The feeds a graph takes; the split graphs each hold only some of the decoder's layers."""
    return {name: value for name, value in feeds.items() if name in names}


def empty_cache(layers: range) -> Feeds:
    return {f"past_{kind}.{i}": np.zeros((1, HEADS, 0, HEAD_DIM), np.float32)
            for i in layers for kind in ("key", "value")}


def cross_names(layers: range) -> list[str]:
    return [f"cross_{kind}.{i}" for i in layers for kind in ("key", "value")]


# ---- the model
@dataclass
class Generation:
    tokens: list[int]
    finished: bool          # ended with the end token, not at the length limit
    encode_ms: float        # the encoder pass over question and passages
    first_token_ms: float   # from the start, encoder included
    total_ms: float


class Thelivu:
    """Encoder and full decoder with both adapters, as one server process holds them."""

    def __init__(self, paths: ModelPaths, threads: int, device: str = "cpu", decoder: bool = True,
                 matmul: str = "exact"):
        self.device = device
        encoder = (paths.int8 / "encoder.onnx").read_bytes() + hidden_state_patch()
        self.encoder = create_session(encoder, threads, device, matmul)
        self.decoder = create_session(paths.int8 / "decoder.onnx", threads, device, matmul) if decoder else None
        embedding, answering = Adapter.embedding(paths.embedding), Adapter.answering(paths.answering)
        # uploaded once: every run then reads the adapter weights where the model runs
        self.embedding = to_device(embedding.encoder, device)
        self.answering_encoder = to_device(answering.encoder, device)
        self.answering_decoder = to_device(answering.decoder, device)
        self.decoder_outputs = [o.name for o in self.decoder.get_outputs()] if decoder else []

    def _ids(self, ids: list[int]) -> Values:
        x = np.array([ids], dtype=np.int64)
        return to_device({"input_ids": x, "attention_mask": np.ones_like(x)}, self.device)

    def embed(self, ids: list[int]) -> np.ndarray:
        """Unit-length mean of the final hidden states, with the embedding adapter."""
        _, out = run_bound(self.encoder, {**self._ids(ids), **self.embedding}, self.device, [], ["last_hidden_state"])
        vector = out["last_hidden_state"][0].mean(0)
        return (vector / np.linalg.norm(vector)).astype(np.float32)

    def memory(self, ids: list[int]) -> tuple[Values, ort.OrtValue]:
        """Every decoder layer's cross-attention keys and values, with the answering adapter, and the mask."""
        inputs = self._ids(ids)
        memory, _ = run_bound(self.encoder, {**inputs, **self.answering_encoder}, self.device, cross_names(range(LAYERS)), [])
        return memory, inputs["attention_mask"]

    def generate(self, ids: list[int], eos: int, max_tokens: int) -> Generation:
        """Greedy decoding with the KV cache, one token per step (the demo's generate.js)."""
        if self.decoder is None:
            raise RuntimeError("this model was loaded without its decoder")
        started = time.perf_counter()
        memory, mask = self.memory(ids)
        encode_ms = (time.perf_counter() - started) * 1000
        cache = to_device(empty_cache(range(LAYERS)), self.device)
        present = [name for name in self.decoder_outputs if name.startswith("present_")]
        written: list[int] = []
        token, finished, first_token_ms = 0, False, 0.0
        while len(written) < max_tokens:
            step = to_device({"input_ids": np.array([[token]], dtype=np.int64)}, self.device)
            inputs = {**step, "encoder_attention_mask": mask, **cache, **memory, **self.answering_decoder}
            kept, fetched = run_bound(self.decoder, inputs, self.device, present, ["logits"])
            cache = {name.replace("present_", "past_"): value for name, value in kept.items()}
            token = int(np.argmax(fetched["logits"][0, -1]))   # the first on a tie, as generate.js
            if not first_token_ms:
                first_token_ms = (time.perf_counter() - started) * 1000
            if token == eos:
                finished = True
                break
            written.append(token)
        return Generation(written, finished, encode_ms, first_token_ms, (time.perf_counter() - started) * 1000)
