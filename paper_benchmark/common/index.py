"""Load the passages into Elasticsearch: one index with Thelivu vectors, one with bge vectors.

    python -m paper_benchmark.common.index --catalogue github_site/RAG_Demo/data/catalogue.trag [--recreate]

The passages and their Thelivu vectors are read from the RAG demo's catalogue file (written by
github_site/RAG_Demo/tools/build_index.py), so the browser demo and every setup here search the same text
with the same vectors. The bge vectors are computed from the same passage text.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import httpx
import numpy as np

from .config import BGE_INDEX, ELASTICSEARCH_URL, THELIVU_INDEX


def read_catalogue(path: Path) -> tuple[list[dict], np.ndarray]:
    """Passages (id, page, title "Page › Section", text) and their unit vectors."""
    data = path.read_bytes()
    if data[:4] != b"TRAG" or struct.unpack("<I", data[4:8])[0] != 1:
        raise ValueError(f"{path} is not a version 1 catalogue file")
    header_length = struct.unpack("<I", data[8:12])[0]
    header = json.loads(data[12:12 + header_length])
    start = -(-(12 + header_length) // 4) * 4
    vectors = np.frombuffer(data[start:], dtype="<f4").reshape(len(header["chunks"]), header["dimensions"])
    passages = [{"id": str(i), "page": chunk["page"], "title": " › ".join(chunk["section"][-2:]), "text": chunk["text"]}
                for i, chunk in enumerate(header["chunks"])]
    return passages, vectors


def exists(client: httpx.Client, name: str) -> bool:
    return client.head(f"/{name}").status_code == 200


def create_index(client: httpx.Client, name: str, dims: int) -> None:
    """Creates the index, replacing one of the same name."""
    if exists(client, name):
        client.delete(f"/{name}").raise_for_status()
    mappings = {"properties": {
        "page": {"type": "keyword"}, "title": {"type": "text"}, "text": {"type": "text"}, "order": {"type": "integer"},
        "vector": {"type": "dense_vector", "dims": dims, "index": True, "similarity": "cosine",
                   "index_options": {"type": "hnsw"}}}}
    body = {"settings": {"number_of_shards": 1, "number_of_replicas": 0}, "mappings": mappings}
    client.put(f"/{name}", json=body).raise_for_status()


def load_index(client: httpx.Client, name: str, passages: list[dict], vectors: np.ndarray) -> int:
    lines = []
    for order, (passage, vector) in enumerate(zip(passages, vectors, strict=True)):
        lines.append(json.dumps({"index": {"_index": name, "_id": passage["id"]}}))
        document = {"page": passage["page"], "title": passage["title"], "text": passage["text"], "order": order,
                    "vector": [float(x) for x in vector]}
        lines.append(json.dumps(document, ensure_ascii=False))
    response = client.post("/_bulk?refresh=true", content="\n".join(lines) + "\n",
                           headers={"Content-Type": "application/x-ndjson"})
    response.raise_for_status()
    if response.json()["errors"]:
        failed = [item for item in response.json()["items"] if "error" in item["index"]]
        raise RuntimeError(f"{len(failed)} passages were not indexed, first: {failed[0]}")
    client.post(f"/{name}/_forcemerge?max_num_segments=1").raise_for_status()
    count = int(client.get(f"/{name}/_count").json()["count"])
    if count != len(passages):
        raise RuntimeError(f"{name} holds {count} passages, expected {len(passages)}")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--catalogue", type=Path, required=True, help="the RAG demo's catalogue.trag")
    parser.add_argument("--elasticsearch", default=ELASTICSEARCH_URL)
    parser.add_argument("--thelivu-index", default=THELIVU_INDEX)
    parser.add_argument("--bge-index", default=BGE_INDEX)
    parser.add_argument("--device", default="cpu", help="device for bge, e.g. cpu or cuda")
    parser.add_argument("--recreate", action="store_true", help="replace indexes that already exist")
    args = parser.parse_args()

    passages, vectors = read_catalogue(args.catalogue)
    with httpx.Client(base_url=args.elasticsearch, timeout=600) as client:
        taken = [name for name in (args.thelivu_index, args.bge_index) if exists(client, name)]
        if taken and not args.recreate:
            sys.exit(f"index {', '.join(taken)} already exists; pass --recreate to replace it")
        create_index(client, args.thelivu_index, vectors.shape[1])
        print(f"{args.thelivu_index}: {load_index(client, args.thelivu_index, passages, vectors)} passages")

        from .bge import BgeEmbedder
        bge_vectors = BgeEmbedder(args.device).embed_passages([p["text"] for p in passages])
        create_index(client, args.bge_index, bge_vectors.shape[1])
        print(f"{args.bge_index}: {load_index(client, args.bge_index, passages, bge_vectors)} passages")


if __name__ == "__main__":
    main()
