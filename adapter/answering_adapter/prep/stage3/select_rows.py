"""
Stage-3 teacher inputs: which candidate rows the teacher answers.

    /root/venv/bin/python -I adapter/answering_adapter/prep/stage3/select_rows.py

Writes dataset/stage_3/teach_in/train.jsonl and eval.jsonl (rows as candidates.py writes them, plus "variant").
  * multidoc2dial: only user turns that ask something (is_question), at most 2 per training dialogue and 1 per eval dialogue (turns of one dialogue share
    passages); eval capped at 150 per service.
  * ragbench: every training question; eval capped at 120 per source.
  * lfrqa is NOT re-taught: in the pilot the teacher's answers to its forum-style questions failed the checks 27 of
    30 times. build.py instead keeps the human LFRQA answers that MiniCheck finds fully supported.
  * stage-1 replay: the answer rows of dataset/stage_2/train/stage_1_train.jsonl, re-answered, so the replay teaches
    the same style instead of the one-sentence style (a fact question still gets one sentence: prompt rule 5).
    Its idk rows are not re-taught (they are copied as they are at build time).
  * an eval row whose question (4+ words) is also a training question is dropped; short conversational turns
    ("yes", "ok thanks") are kept, their meaning comes from the history.
  * unanswerable variants ("variant": "no_gold"): for 15% of the multidoc2dial rows, the same question with the
    gold chunks and their neighbours removed and replaced by other chunks of the same service; kept only if the
    teacher then says IDK.
Nothing in dataset/final or dataset/stage_2 is changed; those files are only read.
"""
from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
C = HERE / "dataset/stage_3/candidates"
OUT = HERE / "dataset/stage_3/teach_in"
S2 = HERE / "dataset/stage_2"
SEED = 20261209


QWORD = re.compile(r"^(how|what|when|where|which|who|whom|whose|why|can|could|do|does|did|is|are|was|were|will|would|"
                   r"should|shall|may|might|must|have|has|am|i need|i want|i would like|tell me|please)\b", re.I)


def is_question(q):
    """A MultiDoc2Dial user turn that asks something (many are thanks, confirmations or chit-chat)."""
    q = q.strip()
    if len(q.split()) < 4 or re.search(r"(.)\1{3}|\b\w \w \w\b", q):     # too short, or "F e e r" crowd noise
        return False
    last = re.split(r"(?<=[.!?])\s+", q)[-1]
    return q.endswith("?") or bool(QWORD.match(last))


def read(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def main():
    rng = random.Random(SEED)
    train, ev = [], []
    md2d_pool = defaultdict(list)                       # service -> chunks of its training rows, for no_gold fillers
    for f in sorted(C.glob("multidoc2dial_*.jsonl")):
        rows = read(f)
        by_dial = defaultdict(list)
        for r in rows:
            by_dial[(r["split"], r["id"].split(":")[1])].append(r)
        tr, e = [], []
        for (split, _), rs in by_dial.items():
            rs = [r for r in rs if is_question(r["question"])]
            rng.shuffle(rs)
            (tr if split == "train" else e).extend(rs[:2] if split == "train" else rs[:1])
        rng.shuffle(e)
        for r in tr:
            md2d_pool[r["source"]] += [c for k, c in enumerate(r["chunks"], 1) if k not in r["gold"]]
        train += tr
        ev += e[:150]
    for f in sorted(C.glob("ragbench_*.jsonl")):
        rows = read(f)
        train += [r for r in rows if r["split"] == "train"]
        e = [r for r in rows if r["split"] == "eval"]
        rng.shuffle(e)
        ev += e[:120]
    keep = ("id", "source", "history", "question", "chunks")
    for r in read(S2 / "train/stage_1_train.jsonl"):
        if r["kind"] == "answer":
            train.append({k: r[k] for k in keep} | {"split": "train", "gold": r["cited"], "kind": "tbd",
                                                    "source": "replay_" + r["source"]})
    variants = []
    for r in [x for x in train if x["source"].startswith("multidoc2dial")]:
        if rng.random() >= 0.15:
            continue
        drop = set(r["gold"]) | {g + d for g in r["gold"] for d in (-1, 1)}
        gold_text = {r["chunks"][g - 1]["text"] for g in r["gold"]}
        kept = [c for k, c in enumerate(r["chunks"], 1) if k not in drop]
        pool = [c for c in md2d_pool[r["source"]] if c["text"] not in gold_text and c not in kept]
        while len(kept) < 4 and pool:
            kept.append(pool.pop(rng.randrange(len(pool))))
        rng.shuffle(kept)
        variants.append(dict(r, id=r["id"] + "#no_gold", chunks=kept, gold=[], variant="no_gold"))
    train += variants
    norm = lambda q: re.sub(r"\W+", " ", q.lower()).strip()                    # noqa: E731
    seen = {norm(r["question"]) for r in train}
    ev = [r for r in ev if len(norm(r["question"]).split()) < 4 or norm(r["question"]) not in seen]   # "yes" turns stay
    for r in train + ev:
        r.setdefault("variant", "plain")
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("eval", ev)):
        ids = [r["id"] for r in rows]
        assert len(ids) == len(set(ids)), name
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    leak = sum(len(norm(r["question"]).split()) >= 4 and norm(r["question"]) in seen for r in ev)
    by = defaultdict(lambda: [0, 0])
    for r in train:
        by[r["source"].split("_")[0] + ("/no_gold" if r["variant"] == "no_gold" else "")][0] += 1
    for r in ev:
        by[r["source"].split("_")[0]][1] += 1
    for k, (a, b) in sorted(by.items()):
        print(f"{k:22s} train {a:6d} eval {b:5d}")
    print("train", len(train), "eval", len(ev), "eval questions (4+ words) also in train:", leak)


if __name__ == "__main__":
    main()
