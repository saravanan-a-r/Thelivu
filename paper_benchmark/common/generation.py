"""Timing for Transformers' generate(), shared by every PyTorch model in the benchmark."""
from __future__ import annotations

import time

import torch
from transformers import StoppingCriteria


class FirstTokenTimer(StoppingCriteria):
    """Called by generate() after every new token: notes when the first one is out, never stops generation.

    The clock starts when the timer is made, so make it before any work that should count (an encoder pass,
    for example) to include that work in the time to the first token.
    """

    def __init__(self) -> None:
        self.started = time.perf_counter()
        self.first_ms: float | None = None

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor, **kwargs: object) -> torch.Tensor:
        if self.first_ms is None:
            self.first_ms = (time.perf_counter() - self.started) * 1000
        return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
