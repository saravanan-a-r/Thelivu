"""
Mines the passages a retriever ranks highest for each question: the raw material for hard distractors.

    /root/venv/bin/python -I adapter/answering_adapter/prep/mine.py --model ours --queries <q.jsonl> --pool wiki
    /root/venv/bin/python -I adapter/answering_adapter/prep/mine.py --model bge-large ...
    add --limit-files 1 --out-tag test for a timing run on one Wikipedia file

--model ours       the released Thelivu embedding adapter (runs/improved/merge_t3_s1_s2_r32), 1024 dims,
                   `query: ` / `passage: ` prefixes, 512 tokens, as in the adapter README benchmarks
--model bge-large  BAAI/bge-large-en-v1.5, CLS pooling, its query instruction, 512 tokens (the scorer that
                   reproduced the README numbers, fullcomp.py)

Streaming, like the full-corpus benchmark: units are encoded file by file and only the running top-DEPTH per
question is kept on the GPU; no unit vectors are stored. After every pool file the running top-k and the list of
finished files are saved, so a stopped run resumes where it was.
Queries file: one JSON per line {"qid": ..., "text": ...}.
Output: dataset/mined/<model>-<tag>/topk.npz (qids, unit row ids, scores) + rows.json (pool file order and sizes).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

DATASET = Path(__file__).resolve().parent.parent / "dataset"
EMB = Path("/home/admin1/projects/EchoMeBetter/adapter/embedding_adapter")
ADAPTER = EMB / "runs/improved/merge_t3_s1_s2_r32"
SHARD = 131072
DEPTH = 100


class Ours:
    def __init__(self):
        sys.path.insert(0, str(EMB))
        import embed as cli
        from src.adapter_io import load_adapter
        from src.base_model import load_base
        from src.encoding import encode_tokens
        from src.text import TextTokenizer
        args = cli.build_parser().parse_args(["evaluate", "--device", "gpu"])
        config = cli.read_config(args)
        self.plan = cli.device_plan(args, config)
        self.tok = TextTokenizer.from_checkpoint(config.base_checkpoint)
        self.base = load_base(config.base_checkpoint, load_decoder=False, device=self.plan.device)
        load_adapter(str(ADAPTER), self.base)
        self.encode_tokens, self.text, self.limit = encode_tokens, config.text, config.text.eval_max_tokens
        self.device = self.plan.device

    def tokenize(self, texts, query):
        return self.tok.encode_batch(texts, self.text.query_prefix if query else self.text.passage_prefix, self.limit)

    def encode(self, ids):
        return self.encode_tokens(self.base.encoder, ids, self.plan).to(torch.bfloat16)


class BgeLarge:
    def __init__(self):
        # fullcomp.py is the bge-large wrapper of the MTEB comparison; FULLCOMP_DIR is the folder that holds it.
        if "FULLCOMP_DIR" not in os.environ:
            sys.exit("--model bge-large needs FULLCOMP_DIR, the folder with fullcomp.py")
        sys.path.insert(0, os.environ["FULLCOMP_DIR"])
        import fullcomp
        self.m = fullcomp.Model("bge-large-en-v1.5", "cuda")
        self.device = "cuda"

    def tokenize(self, texts, query):
        return self.m.tokenize(texts, self.m.qpre if query else self.m.dpre)

    def encode(self, ids):
        return self.m.encode(ids).to(torch.bfloat16)


def pool_files(pool, limit):
    if pool == "wiki":
        files = sorted(glob.glob(str(DATASET / "wikipedia_units/units-*.parquet")))
    else:
        files = sorted(glob.glob(str(DATASET / f"pools/{pool}/*.parquet")))
    return files[:limit] if limit else files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["ours", "bge-large"], required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--pool", default="wiki")
    ap.add_argument("--out-tag", default=None)
    ap.add_argument("--limit-files", type=int, default=0)
    a = ap.parse_args()
    out = DATASET / "mined" / f"{a.model}-{a.out_tag or a.pool}"
    out.mkdir(parents=True, exist_ok=True)
    qs = [json.loads(l) for l in open(a.queries, encoding="utf-8")]
    qids = [q["qid"] for q in qs]
    files = pool_files(a.pool, a.limit_files)
    sizes = [pq.ParquetFile(f).metadata.num_rows for f in files]
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    model = BgeLarge() if a.model == "bge-large" else Ours()
    dev = model.device

    state = out / "state.npz"
    done = []
    vals = torch.full((len(qs), DEPTH), -1e9, device=dev)
    idxs = torch.full((len(qs), DEPTH), -1, dtype=torch.long, device=dev)
    if state.exists():
        st = np.load(state, allow_pickle=True)
        assert list(st["qids"]) == qids, "queries changed since the saved state"
        vals, idxs = torch.as_tensor(st["vals"], device=dev), torch.as_tensor(st["idxs"], device=dev)
        done = list(st["done"])
    t0 = time.time()
    qvec = model.encode(model.tokenize([q["text"] for q in qs], True))
    print(f"queries {len(qs)} encoded in {time.time() - t0:.0f}s", flush=True)
    (out / "rows.json").write_text(json.dumps({"files": [Path(f).name for f in files], "sizes": sizes}))

    for fi, f in enumerate(files):
        if Path(f).name in done:
            continue
        texts = pq.read_table(f, columns=["text"]).column("text").to_pylist()
        starts = list(range(0, len(texts), SHARD))
        ready = queue.Queue(maxsize=2)

        def producer():                       # tokenise the next shard while the GPU encodes this one
            for s in starts:
                ready.put((s, model.tokenize(texts[s:s + SHARD], False)))
            ready.put(None)

        threading.Thread(target=producer, daemon=True).start()
        tf = time.time()
        while (item := ready.get()) is not None:
            s, ids = item
            docs = model.encode(ids)
            base = int(offsets[fi]) + s
            for q0 in range(0, len(qs), 4096):
                sc = (qvec[q0:q0 + 4096] @ docs.T).float()
                tv, ti = torch.topk(sc, min(DEPTH, sc.shape[1]), dim=1)
                mv = torch.cat([vals[q0:q0 + 4096], tv], dim=1)
                mi = torch.cat([idxs[q0:q0 + 4096], ti + base], dim=1)
                top = torch.topk(mv, DEPTH, dim=1)
                vals[q0:q0 + 4096], idxs[q0:q0 + 4096] = top.values, torch.gather(mi, 1, top.indices)
        done.append(Path(f).name)
        np.savez(str(state) + ".tmp.npz", qids=np.array(qids, dtype=object), vals=vals.cpu().numpy(),
                 idxs=idxs.cpu().numpy(), done=np.array(done, dtype=object))
        Path(str(state) + ".tmp.npz").replace(state)
        print(f"{Path(f).name}: {len(texts)} units in {time.time() - tf:.0f}s ({len(done)}/{len(files)} files, "
              f"{time.time() - t0:.0f}s total)", flush=True)
    np.savez(out / "topk.npz", qids=np.array(qids, dtype=object), rows=idxs.cpu().numpy(), scores=vals.cpu().numpy())
    print("MINE DONE", out, flush=True)


if __name__ == "__main__":
    main()
