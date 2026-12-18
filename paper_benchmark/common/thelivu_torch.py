"""Thelivu-750M on PyTorch (Hugging Face Transformers), with the embedding and answering adapters.

The same base model, adapters, prompt, pooling and greedy decoding as common/thelivu.py, but run the way the
two-model setup runs its models: full-precision weights (float32 or bfloat16) and Transformers' generate().
Against setup 3 this is like for like (same runtime, same precision, same decoding code), so what remains is
one shared base model against two separate models.

Neither adapter is merged into the base weights. Every adapted projection holds both adapters' low-rank
matrices and applies the one the current request uses. The choice is per thread, so requests served at the
same time on different worker threads can use different adapters.
"""
from __future__ import annotations

import json
import math
import re
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import StoppingCriteriaList, T5ForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput

from .config import ModelPaths
from .generation import FirstTokenTimer
from .thelivu import Generation, read_safetensors

EMBEDDING, ANSWERING = "embedding", "answering"

# Adapter tensor names (the training code's) to Transformers' T5 module names. The feed-forward pair matters:
# Transformers applies the activation to wi_0, so gate_proj is wi_0 (as in model/src/huggingface.py).
_SUBLAYER = {"encoder": {"self_attn": 0, "ffn": 1}, "decoder": {"self_attn": 0, "cross_attn": 1, "ffn": 2}}
_BLOCK = {"self_attn": "SelfAttention", "cross_attn": "EncDecAttention", "ffn": "DenseReluDense"}
_PROJECTION = {"q_proj": "q", "k_proj": "k", "v_proj": "v", "o_proj": "o",
               "gate_proj": "wi_0", "up_proj": "wi_1", "down_proj": "wo"}
_LORA_NAME = re.compile(r"(encoder|decoder)\.layers\.(\d+)\.(self_attn|cross_attn|ffn)\.(\w+)\.lora_([AB])")


def module_name(tensor: str) -> tuple[str, str]:
    """'decoder.layers.3.cross_attn.k_proj.lora_A' -> ('decoder.block.3.layer.1.EncDecAttention.k', 'A')."""
    match = _LORA_NAME.fullmatch(tensor)
    if not match:
        raise ValueError(f"not a LoRA tensor name: {tensor}")
    stack, layer, block, projection, half = match.groups()
    if projection not in _PROJECTION or block not in _SUBLAYER[stack]:
        raise ValueError(f"no T5 module for {tensor}")
    return f"{stack}.block.{layer}.layer.{_SUBLAYER[stack][block]}.{_BLOCK[block]}.{_PROJECTION[projection]}", half


class _ActiveAdapter(threading.local):
    name: str | None = None


class MultiLoRALinear(nn.Module):
    """A frozen projection plus several named LoRA updates, of which the thread's active one is applied."""

    def __init__(self, base: nn.Linear, active: _ActiveAdapter):
        super().__init__()
        self.base = base
        self.active = active
        self.pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def add(self, adapter: str, lora_a: torch.Tensor, lora_b_scaled: torch.Tensor) -> None:
        self.pairs[adapter] = (lora_a, lora_b_scaled)

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        out = self.base(hidden_states)
        pair = self.pairs.get(self.active.name)
        if pair is not None:
            out = out + F.linear(F.linear(hidden_states, pair[0]), pair[1])
        return out


class MultiTokenDelta(nn.Module):
    """The input embedding lookup plus the active adapter's learned rows (the output head stays untouched)."""

    def __init__(self, base: nn.Embedding, active: _ActiveAdapter):
        super().__init__()
        self.base = base
        self.active = active
        self.deltas: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def add(self, adapter: str, token_ids: list[int], delta: torch.Tensor) -> None:
        slots = torch.zeros(self.base.num_embeddings, dtype=torch.long, device=delta.device)
        slots[torch.tensor(token_ids, device=delta.device)] = torch.arange(1, len(token_ids) + 1, device=delta.device)
        padded = torch.cat([delta.new_zeros(1, delta.shape[1]), delta])   # slot 0: no change
        self.deltas[adapter] = (slots, padded)

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        out = self.base(input_ids)
        delta = self.deltas.get(self.active.name)
        if delta is not None:
            out = out + F.embedding(delta[0][input_ids], delta[1])
        return out


class TorchThelivu:
    """One base model in memory, both adapters attached; same interface as thelivu.Thelivu."""

    def __init__(self, paths: ModelPaths, device: str = "cpu", dtype: str = "float32"):
        self.device = device
        self.dtype = getattr(torch, dtype)
        self.model = T5ForConditionalGeneration.from_pretrained(paths.torch_weights, dtype=self.dtype)
        self.model.to(device).eval()
        self.active = _ActiveAdapter()
        self._attach(EMBEDDING, paths.embedding, self._embedding_scale(paths.embedding), None)
        config = json.loads((paths.answering / "adapter_config.json").read_text())
        self._attach(ANSWERING, paths.answering, config["scaling"], sorted(config["trainable_tokens"].values()))

    @staticmethod
    def _embedding_scale(folder: Path) -> float:
        config = json.loads((folder / "adapter_config.json").read_text())["adapter"]
        rank = config["rank"]
        return config["alpha"] / (math.sqrt(rank) if config["use_rslora"] else rank)

    def _attach(self, adapter: str, folder: Path, scale: float, token_ids: list[int] | None) -> None:
        """Adds one adapter; B is scaled in float64 and then cast, as thelivu.Adapter.load does."""
        tensors = read_safetensors(folder / "adapter.safetensors")
        halves: dict[str, dict[str, np.ndarray]] = {}
        for name, tensor in tensors.items():
            if name.endswith((".lora_A", ".lora_B")):
                module, half = module_name(name)
                halves.setdefault(module, {})[half] = (tensor.astype(np.float64) * scale).astype(np.float32) \
                    if half == "B" else tensor
        put = lambda array: torch.from_numpy(np.ascontiguousarray(array)).to(self.device, self.dtype)
        for module, pair in halves.items():
            parent_name, _, child = module.rpartition(".")
            parent = self.model.get_submodule(parent_name)
            layer = getattr(parent, child)
            if not isinstance(layer, MultiLoRALinear):
                layer = MultiLoRALinear(layer, self.active)
                setattr(parent, child, layer)
            layer.add(adapter, put(pair["A"]), put(pair["B"]))
        if token_ids is not None:
            delta = tensors["token_embedding_delta"]
            if delta.shape[0] != len(token_ids):
                raise ValueError("token_embedding_delta does not match the trainable tokens")
            embed = self.model.encoder.embed_tokens
            if not isinstance(embed, MultiTokenDelta):
                embed = MultiTokenDelta(self.model.get_input_embeddings(), self.active)
                self.model.encoder.embed_tokens = self.model.decoder.embed_tokens = embed
            embed.add(adapter, token_ids, put(delta))

    def _ids(self, ids: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        return x, torch.ones_like(x)

    @torch.inference_mode()
    def embed(self, ids: list[int]) -> np.ndarray:
        """Unit-length mean of the encoder's final hidden states, with the embedding adapter."""
        self.active.name = EMBEDDING
        try:
            x, mask = self._ids(ids)
            hidden = self.model.encoder(input_ids=x, attention_mask=mask).last_hidden_state[0].float().mean(0)
        finally:
            self.active.name = None
        vector = hidden.cpu().numpy()
        return (vector / np.linalg.norm(vector)).astype(np.float32)

    @torch.inference_mode()
    def generate(self, ids: list[int], eos: int, max_tokens: int) -> Generation:
        """Greedy decoding with generate(), the answering adapter on encoder and decoder."""
        self.active.name = ANSWERING
        try:
            timer = FirstTokenTimer()
            x, mask = self._ids(ids)
            memory = self.model.encoder(input_ids=x, attention_mask=mask).last_hidden_state
            if self.device != "cpu":
                torch.cuda.synchronize()
            encode_ms = (time.perf_counter() - timer.started) * 1000
            output = self.model.generate(
                encoder_outputs=BaseModelOutput(last_hidden_state=memory), attention_mask=mask, do_sample=False,
                num_beams=1, max_new_tokens=max_tokens, decoder_start_token_id=0, eos_token_id=eos, pad_token_id=0,
                stopping_criteria=StoppingCriteriaList([timer]))
            total_ms = (time.perf_counter() - timer.started) * 1000
        finally:
            self.active.name = None
        generated = [int(t) for t in output[0, 1:]]   # after the decoder start token
        finished = bool(generated) and generated[-1] == eos
        tokens = generated[:-1] if finished else generated
        first_ms = timer.first_ms if timer.first_ms is not None else total_ms
        return Generation(tokens, finished, encode_ms, first_ms, total_ms)
