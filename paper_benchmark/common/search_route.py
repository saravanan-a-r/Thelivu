"""POST /search: the client-side setups send a question vector and get the best passages back.

The body is the vector as raw little-endian float32 (HIDDEN values), so the question text never reaches the
server. The reply lists the passages best first, with their text.
"""
from __future__ import annotations

import numpy as np
from fastapi import FastAPI, HTTPException, Request

from .config import HIDDEN, TOP_K
from .search import VectorIndex
from .serving import ModelPool


def parse_vector(body: bytes) -> np.ndarray:
    if len(body) != HIDDEN * 4:
        raise HTTPException(400, f"expected {HIDDEN} float32 values ({HIDDEN * 4} bytes), got {len(body)} bytes")
    vector = np.frombuffer(body, dtype="<f4")
    if not np.all(np.isfinite(vector)):
        raise HTTPException(400, "the vector holds values that are not finite")
    return vector


def add_search_route(app: FastAPI, index: VectorIndex, pool: ModelPool) -> None:
    @app.post("/search")
    async def search(request: Request) -> dict:
        vector = parse_vector(await request.body())
        passages = await pool.run(index.search, vector, TOP_K)
        return {"passages": [{"id": p.id, "title": p.title, "text": p.text, "score": p.score} for p in passages]}
