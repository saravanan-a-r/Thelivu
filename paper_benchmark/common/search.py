"""Vector search in Elasticsearch: approximate kNN (HNSW, cosine) over one index of passages."""
from __future__ import annotations

import httpx
import numpy as np

from .text import Passage

NUM_CANDIDATES = 200   # HNSW candidates per search; with 477 passages, top 5 equals exact search


class VectorIndex:
    def __init__(self, url: str, index: str, timeout: float = 30.0):
        self.index = index
        self.client = httpx.Client(base_url=url, timeout=timeout)

    def search(self, vector: np.ndarray, k: int) -> list[Passage]:
        body = {"knn": {"field": "vector", "query_vector": [float(x) for x in vector], "k": k,
                        "num_candidates": max(NUM_CANDIDATES, k)},
                "_source": ["title", "text"], "size": k}
        response = self.client.post(f"/{self.index}/_search", json=body)
        response.raise_for_status()
        return [Passage(hit["_id"], hit["_source"]["title"], hit["_source"]["text"], float(hit["_score"]))
                for hit in response.json()["hits"]["hits"]]

    def count(self) -> int:
        response = self.client.get(f"/{self.index}/_count")
        response.raise_for_status()
        return int(response.json()["count"])

    def close(self) -> None:
        self.client.close()
