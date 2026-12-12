"""
Stage-3 candidate rows: questions + passages from document-style sources, without answers yet. A teacher model writes
the answers later (prep/stage3/teach.py); this step only builds the inputs.

    /root/venv/bin/python -I adapter/answering_adapter/prep/stage3/candidates.py

Reads dataset/stage_3/raw/ and writes dataset/stage_3/candidates/<source>.jsonl, one row per question:
    id, source, split (train / eval), history, question, chunks [{title, text}], gold (chunk numbers, 1-based, that
    hold the information the source marks as the answer; [] when the source gives none), kind "tbd"
The row keys are the dataset/final keys that exist before an answer is written; teach.py adds the rest.

Sources (licences: RAGBench CC BY 4.0, MultiDoc2Dial Apache-2.0):
  * multidoc2dial: help pages of four US government services (DMV, SSA, VA, studentaid) and conversations grounded
    in them. One row per user turn whose agent reply cites document spans: question = that user turn, history = the
    turns before it (at most 6), chunks = the grounding document cut into section-aligned chunks of about 60-220
    words (title "Doc title › section heading", like the RAG demo), the chunks holding the cited spans plus their
    neighbours and the best-overlapping chunks of other documents of the same service.
  * ragbench/<emanual, delucionqa, techqa, covidqa, hagrid, expertqa>: one row per distinct question with the
    retrieved documents RAGBench gives (TV and car manuals, IBM tech notes, COVID papers, Wikipedia, web pages);
    long documents are cut at paragraph / sentence boundaries into chunks of at most 220 words; when a row is over
    10 chunks or 2,048 tokens, chunks are dropped from the end (RAGBench lists documents in retrieval order). The RAGBench
    responses are not used (they come from commercial APIs).
Splits: MultiDoc2Dial and RAGBench train -> train, validation + test -> eval. Question text near-duplicates are kept
on one side. At most 10 chunks and 2,048 encoder tokens per row (checked here with the answering tokenizer).
"""
from __future__ import annotations

import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))
import train as T  # noqa: E402  (the codec only)

RAW = HERE / "dataset/stage_3/raw"
OUT = HERE / "dataset/stage_3/candidates"
SEED = 20261209
MAX_WORDS, MIN_WORDS = 220, 60
MAX_CHUNKS = 10
RAGBENCH = ("emanual", "delucionqa", "techqa", "covidqa", "hagrid", "expertqa")


def clean(t: str) -> str:
    t = t.replace(" ", " ")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r" ([,.;:!?)])", r"\1", t)                  # MultiDoc2Dial writes "decision , you"
    t = re.sub(r"([(]) ", r"\1", t)
    t = re.sub(r" ?\n ?", "\n", t)
    return re.sub(r"\n{3,}", "\n\n", t).strip()


def words(t: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", t.lower()))


def qnorm(q: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", q.lower()))


def split_long(text: str) -> list[str]:
    """Cut text into pieces of at most MAX_WORDS words at paragraph, then sentence boundaries."""
    out, cur = [], []
    units = []
    for para in re.split(r"\n\s*\n|\n", text):
        para = para.strip()
        if not para:
            continue
        if len(para.split()) <= MAX_WORDS:
            units.append(para)
        else:
            units += re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", para)
    for u in units:
        n = len(u.split())
        if n > MAX_WORDS:                                   # one unbroken run: cut by words
            ws = u.split()
            units_ = [" ".join(ws[i:i + MAX_WORDS]) for i in range(0, len(ws), MAX_WORDS)]
        else:
            units_ = [u]
        for v in units_:
            if cur and sum(len(x.split()) for x in cur) + len(v.split()) > MAX_WORDS:
                out.append("\n".join(cur))
                cur = []
            cur.append(v)
    if cur:
        out.append("\n".join(cur))
    return out


def fits(row, codec) -> bool:
    return len(codec.source(row)) <= T.MAX_SOURCE


def multidoc2dial(codec, rng):
    base = RAW / "multidoc2dial/multidoc2dial"
    docs = json.load(open(base / "multidoc2dial_doc.json"))["doc_data"]
    chunks_of, chunk_of_span = {}, {}
    for dom, dd in docs.items():
        for doc_id, d in dd.items():
            secs = {}
            for sp in sorted(d["spans"].values(), key=lambda s: s["start_sp"]):
                s = secs.setdefault(sp["id_sec"], {"spans": [], "head": " › ".join([x["text"] if isinstance(x, dict) else x
                                                                                   for x in sp["parent_titles"]] + ([sp["title"]] if sp["title"] else []))})
                s["spans"].append(sp)
            chunks, cur, cur_head, cur_spans = [], [], None, []
            for sid, s in secs.items():
                text = clean("".join(x["text_sp"] for x in s["spans"]))
                if not text:
                    continue
                n_cur = sum(len(x.split()) for x in cur)
                if cur and (n_cur >= MIN_WORDS and s["head"] != cur_head or n_cur + len(text.split()) > MAX_WORDS):
                    chunks.append((cur_head, "\n".join(cur), cur_spans))
                    cur, cur_spans = [], []
                if not cur:
                    cur_head = s["head"]
                cur.append(text)
                cur_spans += [x["id_sp"] for x in s["spans"]]
            if cur:
                chunks.append((cur_head, "\n".join(cur), cur_spans))
            title = clean(d["title"].split("#")[0])
            chunks_of[doc_id] = []
            for k, (head, text, spans) in enumerate(chunks):
                for piece in split_long(text):
                    chunks_of[doc_id].append({"title": title + (f" › {head.split(' › ')[-1]}" if head else ""), "text": piece,
                                              "dom": dom, "doc": doc_id})
                for sp in spans:
                    chunk_of_span[(doc_id, sp)] = len(chunks_of[doc_id]) - 1   # the last piece: rare split, close enough
    by_dom = defaultdict(list)
    for doc_id, cs in chunks_of.items():
        for i, c in enumerate(cs):
            by_dom[c["dom"]].append((doc_id, i, words(c["text"] + " " + c["title"])))
    rows = []
    for split, files in (("train", ["train"]), ("eval", ["validation", "test"])):
        for f in files:
            dial = json.load(open(base / f"multidoc2dial_dial_{f}.json"))["dial_data"]
            for dom, dl in dial.items():
                for di in dl:
                    turns = di["turns"]
                    for t_i, t in enumerate(turns[:-1]):
                        nxt = turns[t_i + 1]
                        if t["role"] != "user" or nxt["role"] != "agent" or not nxt["da"].startswith("respond_solution"):
                            continue
                        refs = [(r["doc_id"], r["id_sp"]) for r in nxt["references"] if (r["doc_id"], r["id_sp"]) in chunk_of_span]
                        if not refs:
                            continue
                        gold = sorted({(d, chunk_of_span[(d, s)]) for d, s in refs})
                        doc_id = gold[0][0]
                        pick = set(gold)
                        for d, i in gold:                                   # neighbours of the gold chunks
                            for j in (i - 1, i + 1):
                                if 0 <= j < len(chunks_of[d]):
                                    pick.add((d, j))
                        q = clean(t["utterance"])
                        qw = words(q + " " + " ".join(x["utterance"] for x in turns[max(0, t_i - 2):t_i]))
                        others = sorted((len(qw & w) / (len(w) ** 0.5 + 1), d, i) for d, i, w in by_dom[dom] if d != doc_id)
                        need = rng.randint(4, 8) - len(pick)
                        for _, d, i in reversed(others[-max(need, 1) * 3:]):
                            if need <= 0:
                                break
                            if (d, i) not in pick:
                                pick.add((d, i))
                                need -= 1
                        pick = list(pick)
                        rng.shuffle(pick)
                        pick = pick[:MAX_CHUNKS]
                        chunks = [{"title": chunks_of[d][i]["title"], "text": chunks_of[d][i]["text"]} for d, i in pick]
                        g = sorted(k + 1 for k, p in enumerate(pick) if p in gold)
                        hist = [{"role": "user" if x["role"] == "user" else "assistant", "text": clean(x["utterance"])}
                                for x in turns[max(0, t_i - 6):t_i]]
                        row = {"id": f"md2d:{di['dial_id']}:{t['turn_id']}", "source": f"multidoc2dial_{dom}", "split": split,
                               "history": hist, "question": q, "chunks": chunks, "gold": g, "kind": "tbd",
                               "agent_reply": clean(nxt["utterance"])}
                        if g and fits(row, codec):
                            rows.append(row)
    return rows


def ragbench(codec):
    rows = []
    for name in RAGBENCH:
        seen = {}
        for split, files in (("train", ["train"]), ("eval", ["validation", "test"])):
            for f in files:
                df = pd.read_parquet(next((RAW / f"ragbench/{name}").glob(f"{f}-*.parquet")))
                for r in df.itertuples():
                    q = clean(r.question)
                    key = qnorm(q)
                    if not key or key in seen:
                        continue
                    seen[key] = split
                    chunks = []
                    for d in r.documents:
                        for piece in split_long(clean(d)):
                            chunks.append({"title": "", "text": piece})
                    row = {"id": f"ragbench:{name}:{r.id}", "source": f"ragbench_{name}", "split": split, "history": [],
                           "question": q, "chunks": chunks[:MAX_CHUNKS], "gold": [], "kind": "tbd"}
                    while len(row["chunks"]) > 2 and not fits(row, codec):   # documents come ranked: drop from the end
                        row["chunks"].pop()
                    if len(row["chunks"]) >= 2 and fits(row, codec):
                        rows.append(row)
    return rows


def main():
    rng = random.Random(SEED)
    codec = T.Codec()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = multidoc2dial(codec, rng) + ragbench(codec)
    by = defaultdict(list)
    for r in rows:
        by[r["source"]].append(r)
    for src, rs in sorted(by.items()):
        with open(OUT / f"{src}.jsonl", "w", encoding="utf-8") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        n_tr = sum(r["split"] == "train" for r in rs)
        print(f"{src:28s} train {n_tr:6d} eval {len(rs) - n_tr:5d} chunks/row {sum(len(r['chunks']) for r in rs) / len(rs):.1f}")


if __name__ == "__main__":
    main()
