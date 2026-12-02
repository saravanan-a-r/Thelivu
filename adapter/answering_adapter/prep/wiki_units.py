"""
Cuts English Wikipedia (dataset/wikipedia_en, 2023-11-01 dump) into retrieval units for distractor mining.

    /root/venv/bin/python -I adapter/answering_adapter/prep/wiki_units.py [--workers 36]

A unit is up to TARGET tokens (our tokenizer) of whole sentences from one section of one article. Later steps
join neighbouring units of the same article into chunks of 100-400 tokens, so a unit is the smallest piece the
retriever ranks, not the final chunk size.

Dropped: disambiguation pages; boilerplate sections (References, External links, See also, ...); units under
MIN tokens. Section headings are kept as metadata, not as unit text.
Output: dataset/wikipedia_units/units-<shard>.parquet (uid, article, title, section, k, text, ntok) + report.json.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from multiprocessing import Pool
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import sentencepiece as spm

DATASET = Path(__file__).resolve().parent.parent / "dataset"
SRC = DATASET / "wikipedia_en/20231101.en"
OUT = DATASET / "wikipedia_units"
SPM = "/home/admin1/projects/EchoMeBetter/tokenizer/training/output/spm.model"
TARGET, MIN, HARD_MAX = 128, 24, 192
SKIP = {"references", "external links", "see also", "further reading", "notes", "bibliography", "sources",
        "footnotes", "citations", "works cited", "gallery", "notes and references", "references and notes",
        "external sources", "explanatory notes"}
HEADING = re.compile(r"^[^.!?:;。]{1,80}$")
SENT = re.compile(r"(?<=[.!?])[\"”’)]?\s+(?=[\"“(]?[A-Z0-9])")
_sp = None


def tok():
    global _sp
    if _sp is None:
        _sp = spm.SentencePieceProcessor(model_file=SPM)
    return _sp


def ntok(text):
    return len(tok().encode(text))


def sections(text):
    """[(section, [paragraph, ...])] in order; a heading is a short unpunctuated line followed by content."""
    lines = [l.strip() for l in text.split("\n")]
    out, name, paras = [], "", []
    for i, line in enumerate(lines):
        if not line:
            continue
        nxt = next((l for l in lines[i + 1:] if l), None)
        if HEADING.match(line) and len(line.split()) <= 10 and (nxt is None or HEADING.match(nxt) or len(nxt) > len(line)):
            if paras:
                out.append((name, paras))
            name, paras = line, []
        else:
            paras.append(line)
    if paras:
        out.append((name, paras))
    return out


def pieces(paragraph):
    """Sentences of a paragraph; a sentence longer than HARD_MAX tokens is cut by tokens (rare: tables, lists)."""
    for sent in SENT.split(paragraph):
        ids = tok().encode(sent)
        if len(ids) <= HARD_MAX:
            yield sent, len(ids)
        else:
            for a in range(0, len(ids), TARGET):
                part = tok().decode(ids[a:a + TARGET])
                yield part, len(ids[a:a + TARGET])


def units(paras):
    """Greedy packing of whole sentences up to TARGET tokens; a short tail joins the unit before it."""
    out, cur, n = [], [], 0
    for para in paras:
        for sent, k in pieces(para):
            if cur and n + k > TARGET:
                out.append((" ".join(cur), n))
                cur, n = [], 0
            cur.append(sent)
            n += k
    if cur:
        if out and n < MIN and out[-1][1] + n <= HARD_MAX:
            out[-1] = (out[-1][0] + " " + " ".join(cur), out[-1][1] + n)
        else:
            out.append((" ".join(cur), n))
    return out


def shard(path):
    name = Path(path).stem.split("-")[1]
    target = OUT / f"units-{name}.parquet"
    if target.exists():
        return json.loads(target.with_suffix(".json").read_text())
    stats = {"articles": 0, "disambiguation": 0, "skipped_sections": 0, "units": 0, "short_dropped": 0, "tokens": 0}
    cols = {k: [] for k in ("uid", "article", "title", "section", "k", "text", "ntok")}
    for art in pq.read_table(path, columns=["id", "title", "text"]).to_pylist():
        stats["articles"] += 1
        title, text = art["title"], art["text"]
        if title.endswith("(disambiguation)") or "may refer to" in text[:400]:
            stats["disambiguation"] += 1
            continue
        k = 0
        for section, paras in sections(text):
            if section.lower() in SKIP:
                stats["skipped_sections"] += 1
                continue
            for unit, n in units(paras):
                if n < MIN:
                    stats["short_dropped"] += 1
                    continue
                for key, val in (("uid", f"{art['id']}-{k}"), ("article", art["id"]), ("title", title),
                                 ("section", section), ("k", k), ("text", unit), ("ntok", n)):
                    cols[key].append(val)
                k += 1
                stats["units"] += 1
                stats["tokens"] += n
    tmp = target.with_suffix(".parquet.tmp")
    pq.write_table(pa.table(cols), tmp, compression="zstd")
    tmp.replace(target)
    target.with_suffix(".json").write_text(json.dumps(stats))
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=36)
    ap.add_argument("--only", default=None, help="one source file name, for a test")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    files = sorted(glob.glob(str(SRC / "*.parquet")))
    if a.only:
        files = [f for f in files if a.only in f]
    total = {}
    with Pool(min(a.workers, len(files))) as pool:
        for st in pool.imap_unordered(shard, files):
            for key, val in st.items():
                total[key] = total.get(key, 0) + val
            print(json.dumps(st), flush=True)
    if not a.only:
        (OUT / "report.json").write_text(json.dumps(total, indent=1))
    print("WIKI UNITS DONE", json.dumps(total))
