"""bge-base-en-v1.5, the retriever of the two-model setup: CLS pooling, unit length, query instruction."""
from __future__ import annotations

import numpy as np

from .config import BGE, BGE_QUERY_PREFIX


class BgeEmbedder:
    def __init__(self, device: str = "cpu", threads: int | None = None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        if threads:
            torch.set_num_threads(threads)
        self.torch = torch
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(BGE.repo, revision=BGE.revision)
        self.model = AutoModel.from_pretrained(BGE.repo, revision=BGE.revision).to(device).eval()

    def embed(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        out = []
        for start in range(0, len(texts), batch_size):
            inputs = self.tokenizer(texts[start:start + batch_size], padding=True, truncation=True, max_length=512,
                                    return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                cls = self.model(**inputs).last_hidden_state[:, 0]
            out.append(self.torch.nn.functional.normalize(cls, dim=-1).float().cpu().numpy())
        return np.concatenate(out).astype(np.float32)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self.embed(texts)

    def embed_query(self, question: str) -> np.ndarray:
        return self.embed([BGE_QUERY_PREFIX + question])[0]
