"""
Cross-source leakage and duplicate removal over dataset/converted/*.jsonl.

    /root/venv/bin/python -I adapter/answering_adapter/prep/dedup.py

1. Leakage: a training record is removed when its normalised question equals a held-out question (any source)
   about the same passage (same normalised start of the first gold passage, or the same non-empty passage
   title). Template questions asked about other passages ("how many yards was the longest touchdown?" in
   DROP) are not leaks and are kept.
2. Duplicates: training records with the same normalised question, history and gold passage text keep one copy
   (original sources before ragbench). Held-out records are only reported, never removed.
Output: dataset/clean/<source>.jsonl and clean/report.json (counts per source and reason).
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path

DATASET = Path(__file__).resolve().parent.parent / "dataset"
SRC, OUT = DATASET / "converted", DATASET / "clean"
_NORM = re.compile(r"[^0-9a-z]+")


def norm(text):
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return _NORM.sub(" ", text).strip()


def gold_start(rec):
    return norm(rec["passages"][rec["gold"][0]]["text"])[:100] if rec["gold"] else ""


def title(rec):
    return norm(rec["passages"][rec["gold"][0]]["title"]) if rec["gold"] else ""


def key(rec):
    gold = " ".join(rec["passages"][g]["text"] for g in rec["gold"]) if rec["gold"] else ""
    hist = " | ".join(h["text"] for h in rec["history"])
    raw = norm(rec["question"]) + "\x00" + norm(hist) + "\x00" + norm(gold)
    return hashlib.sha1(raw.encode()).hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    # original human-annotated sources first: ragbench re-uses questions of other datasets (techqa, hotpotqa,
    # pubmedqa), so on a duplicate the original record is the one kept
    files = sorted(SRC.glob("*.jsonl"), key=lambda f: (f.stem == "ragbench", f.stem))
    heldout, heldout_short = set(), set()
    for f in files:
        with f.open(encoding="utf-8") as handle:
            for line in handle:
                rec = json.loads(line)
                if rec["split"] == "heldout" and not rec["history"]:
                    q = norm(rec["question"])
                    heldout_short.add((q, gold_start(rec)))
                    if title(rec):
                        heldout.add((q, title(rec)))
    seen, report = set(), {}
    for f in files:
        rep = {"train_in": 0, "heldout_in": 0, "leak_removed": 0, "duplicate_removed": 0, "train_out": 0}
        tmp = (OUT / f.name).with_suffix(".jsonl.tmp")
        with f.open(encoding="utf-8") as src, tmp.open("w", encoding="utf-8") as dst:
            for line in src:
                rec = json.loads(line)
                if rec["split"] == "heldout":
                    rep["heldout_in"] += 1
                    dst.write(line)
                    continue
                rep["train_in"] += 1
                # conversational turns ("what else?") are only unique with their history, so leakage is
                # checked for first turns only; duplicates always include the history
                q = norm(rec["question"])
                if not rec["history"] and ((q, title(rec)) in heldout or (q, gold_start(rec)) in heldout_short):
                    rep["leak_removed"] += 1
                    continue
                k = key(rec)
                if k in seen:
                    rep["duplicate_removed"] += 1
                    continue
                seen.add(k)
                rep["train_out"] += 1
                dst.write(line)
        tmp.replace(OUT / f.name)
        report[f.stem] = rep
        print(f.stem, rep, flush=True)
    (OUT / "report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
