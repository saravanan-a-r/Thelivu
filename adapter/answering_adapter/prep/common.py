"""
The common record every source is converted to, and the helpers the converters share.

One record = one question to answer from passages:

    id            "<source>:<original id>"            unique across all sources
    source        dataset folder name                 e.g. "squad_v2"
    license       licence of the source               from dataset/MANIFEST.json
    split         "train" or "heldout"                heldout = the source's official dev/validation/test split
    history       [{"role": "user"|"assistant", "text": ...}, ...]   earlier turns, oldest first ([] if none)
    question      the question to answer now
    passages      [{"title": ..., "text": ...}, ...]  the source's own passages (gold and the source's own distractors)
    gold          indices into passages that hold the answer ([] when unanswerable or not marked by the source)
    answerable    False when the passages do not answer the question
    answer        reference answer text (None when unanswerable)
    short_answers answer strings/aliases used later to keep mined distractors free of the answer ([] if not applicable)
    answer_kind   "span" | "yesno" | "number" | "free" | "none"
    evidence      text snippets from the gold passages that support the answer (supporting sentences, marked spans,
                  the answer span itself); the chunking step uses them to find which chunk of a long passage is gold
    meta          source-specific extras (kept small)

No passage is cut or chunked here; chunking is a later, separate step.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

DATASET = Path(__file__).resolve().parent.parent / "dataset"
OUT = DATASET / "converted"
KINDS = {"span", "yesno", "number", "free", "none"}
_SPACE = re.compile(r"\s+")


def clean(text) -> str:
    """NFC, every run of whitespace to one space, stripped. Prose only; no other change."""
    if text is None:
        return ""
    return _SPACE.sub(" ", unicodedata.normalize("NFC", str(text))).strip()


def licences() -> dict[str, str]:
    manifest = json.loads((DATASET / "MANIFEST.json").read_text())
    rows = manifest if isinstance(manifest, list) else [dict(name=k, **v) for k, v in manifest.items()]
    return {(r.get("name") or r.get("folder") or r.get("repo")): r["license_final"] for r in rows}


def record(source, oid, split, question, passages, gold, answer, short_answers=(), answer_kind="span",
           history=(), meta=None, licence=None, evidence=()) -> dict:
    question = clean(question)
    passages = [{"title": clean(p.get("title", "")), "text": clean(p["text"])} for p in passages]
    answer = None if answer is None else clean(answer)
    answerable = answer is not None and answer != ""
    rec = {
        "id": f"{source}:{oid}", "source": source, "license": licence, "split": split,
        "history": [{"role": h["role"], "text": clean(h["text"])} for h in history],
        "question": question, "passages": passages, "gold": sorted(set(gold)) if answerable else [],
        "answerable": answerable, "answer": answer if answerable else None,
        "short_answers": sorted({clean(s) for s in short_answers if clean(s)}) if answerable else [],
        "answer_kind": answer_kind if answerable else "none",
        "evidence": [e for e in (clean(x) for x in evidence) if e] if answerable else [],
        "meta": meta or {},
    }
    return rec


def problems(rec) -> list[str]:
    """Why a record is unusable ([] if it is fine). Rejected records are counted, never silently fixed."""
    out = []
    if not rec["question"]:
        out.append("empty question")
    if not rec["passages"] or any(not p["text"] for p in rec["passages"]):
        out.append("empty passage")
    if rec["answer_kind"] not in KINDS:
        out.append("bad kind")
    if rec["answerable"] and any(g < 0 or g >= len(rec["passages"]) for g in rec["gold"]):
        out.append("gold out of range")
    if rec["split"] not in ("train", "heldout"):
        out.append("bad split")
    if any(h["role"] not in ("user", "assistant") or not h["text"] for h in rec["history"]):
        out.append("bad history")
    return out


class Writer:
    """Writes good records to converted/<source>.jsonl and counts every rejection by reason."""

    def __init__(self, source):
        OUT.mkdir(parents=True, exist_ok=True)
        self.source = source
        self.path = OUT / f"{source}.jsonl"
        self.tmp = self.path.with_suffix(".jsonl.tmp")
        self.handle = self.tmp.open("w", encoding="utf-8")
        self.ids, self.kept, self.rejected = set(), {"train": 0, "heldout": 0}, {}

    def add(self, rec):
        why = problems(rec)
        if rec["id"] in self.ids:
            why.append("duplicate id")
        if why:
            for w in why:
                self.rejected[w] = self.rejected.get(w, 0) + 1
            return
        self.ids.add(rec["id"])
        self.kept[rec["split"]] += 1
        self.handle.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def close(self):
        self.handle.close()
        self.tmp.replace(self.path)          # only a finished file gets the final name
        report = {"source": self.source, "kept": self.kept, "rejected": self.rejected}
        (OUT / f"{self.source}.report.json").write_text(json.dumps(report, indent=1))
        return report
