"""Settings shared by every setup: model revisions, file locations and generation limits.

Model revisions are pinned so that every setup, and every later rerun, uses exactly the same weights.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_LIB = REPO_ROOT / "github_site" / "RAG_Demo" / "js" / "lib"   # the RAG demo's browser libraries, reused as-is


# What a Transformers model needs: configuration, tokenizer and safetensors weights (no other weight formats).
TRANSFORMERS_FILES = ("*.json", "*.safetensors", "*.txt", "*.model")


@dataclass(frozen=True)
class HubModel:
    repo: str
    revision: str
    files: tuple[str, ...] = TRANSFORMERS_FILES   # file names or patterns to download


BASE = HubModel(
    "Thelivu/Thelivu-750M", "3bbf7cec52d850969ffcdb0f84ab3ec8bce64c0d",
    ("onnx/int8/encoder.onnx", "onnx/int8/decoder.onnx", "onnx/int8/tokenizer.json",
     "onnx/split/decoder_client.onnx", "onnx/split/decoder_server.onnx", "onnx/split/decoder_head.onnx",
     "onnx/split/split_info.json"),
)
# The full-precision checkpoint, for running Thelivu on PyTorch (server_one_model --runtime torch).
BASE_TORCH = HubModel("Thelivu/Thelivu-750M", BASE.revision, ("config.json", "model.safetensors"))
EMBEDDING = HubModel("Thelivu/Thelivu-750M-Embedding", "56ae8b932dff060bf746311936aceb4f1f659d6d",
                     ("adapter.safetensors", "adapter_config.json"))
ANSWERING = HubModel("Thelivu/Thelivu-750M-Answering", "9acb9a37f67ad80a50140d560676d54faeb5f0e2",
                     ("adapter.safetensors", "adapter_config.json"))
THELIVU_MODELS = (BASE, EMBEDDING, ANSWERING)

# The traditional two-model setup: a separate retriever and a separate generator.
BGE = HubModel("BAAI/bge-base-en-v1.5", "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a")
GENERATORS = {
    "flan-t5-large": HubModel("google/flan-t5-large", "0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a"),
    "qwen2.5-0.5b-instruct": HubModel("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
}

# Architecture of the base model.
LAYERS, HEADS, HEAD_DIM, HIDDEN = 24, 16, 64, 1024
ENCODER_HIDDEN_TENSOR = "rms_norm__3493"   # the encoder's final hidden state inside the pinned int8 graph
SPLIT_LAYER = 18                           # split_model: the server runs decoder layers 18-23 (0-based)

# Retrieval and generation, identical in every setup.
QUERY_PREFIX = "query: "
MAX_QUERY_TOKENS = 64
TOP_K = 5
MAX_SOURCE_TOKENS = 2048
MAX_ANSWER_TOKENS = 512
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# ONNX Runtime: how the int8 MatMuls compute. "exact" does the arithmetic in float32, which is what
# onnxruntime-web computes, so the server and the browser run the same model and produce the same tokens.
# "fast" lets the CPU compute in int8 (ONNX Runtime's default): much faster on a CPU, but the answers can
# differ slightly from the browser's. The CUDA kernels ignore the setting.
MATMUL_MODES = {
    "exact": {"session.qdq_matmulnbits_accuracy_level": "0"},
    "fast": {"session.qdq_matmulnbits_accuracy_level": "4"},
}
EXACT_MATMUL = MATMUL_MODES["exact"]

ELASTICSEARCH_URL = "http://127.0.0.1:9200"
THELIVU_INDEX = "thelivu_passages"
BGE_INDEX = "bge_passages"


@dataclass(frozen=True)
class ModelPaths:
    """Where `python -m paper_benchmark.common.models` puts the Thelivu files."""
    root: Path

    @property
    def base(self) -> Path:
        return self.root / "Thelivu-750M"

    @property
    def torch_weights(self) -> Path:
        """config.json and model.safetensors of the full-precision checkpoint (models --torch)."""
        return self.base

    @property
    def int8(self) -> Path:
        return self.base / "onnx" / "int8"

    @property
    def split(self) -> Path:
        return self.base / "onnx" / "split"

    @property
    def embedding(self) -> Path:
        return self.root / "Thelivu-750M-Embedding"

    @property
    def answering(self) -> Path:
        return self.root / "Thelivu-750M-Answering"
