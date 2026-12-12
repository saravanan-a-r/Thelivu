"""
Stage-3 training and eval files from the checked teacher rows.

    /root/venv/bin/python -I adapter/answering_adapter/prep/stage3/build.py --work <teaching work dir>

Inputs (<work>, written by the teaching runs): m_train.jsonl / m_eval.jsonl (teacher rows that passed check.py and
MiniCheck; their synthetic rows are ignored), sm_train.jsonl / sm_eval.jsonl (the synthetic run), hm_train.jsonl (hard no_gold rows, synth.py
nogold), hj_train.jsonl (answerability judge: a hard no_gold row the teacher answered but both judge runs call
unanswerable becomes an IDK row), nm_train.jsonl / nm_eval.jsonl (synth.py --negative: yes/no
questions whose answer is No; kept only if the teacher's answer starts with "No" — the doc data had 632 Yes vs 38 No
openers), pm_train.jsonl / pm_eval.jsonl (synth.py --procedure: how-to questions whose numbered steps continue across
chunks; kept if the answer cites >= 2 gold chunks, has >= 3 steps, and its steps cite chunks in page order), tm_train.jsonl / tm_eval.jsonl (synth.py --table: questions about one row or two
contrasted rows of a settings table; kept if the answer cites a gold chunk), fm_train.jsonl / fm_eval.jsonl
(synth.py --fact: one fact on a page with steps; kept if it cites a gold chunk, has no numbered step and <= 60
words), qm_train.jsonl / qm_eval.jsonl (synth.py rows --contrast: the procedure questions next to a similar procedure
of another page; same rules as the procedure rows), em_train.jsonl / em_eval.jsonl (synth.py --premise: a question
built on an assumption, often a neighbouring setting's scope; kept if the answer starts with "No" or "Yes" and cites a
gold chunk: the adapters answered "Yes, it applies only to that account" when the row said all linked accounts, and
stage3j, trained on the "No" answers only, answered "No, you cannot rename Accounts" when the text says you can),
dj_train.jsonl (the same judge on the teacher's training answers: an answer both
runs call unanswerable is DROPPED, not turned into IDK — on answerable control rows the judge says NO+NO 21% of the
time, mostly rightly (speculative synthetic questions), but not reliably enough to create IDK labels), m_lfrqa.jsonl (human LFRQA answers that passed MiniCheck). Read-only: dataset/stage_2 (replay idk rows,
stage-1 eval replay, LFRQA eval).

Writes dataset/stage_3/train/ and dataset/stage_3/eval/ (train.py --samples dataset/stage_3 reads every *.jsonl):
  train/docs.jsonl         MultiDoc2Dial, RAGBench and synthetic multi-chunk rows (teacher answers)
  train/replay.jsonl       the stage-2 replay rows (dataset/stage_2/train/stage_1_train.jsonl) unchanged: the first
                           stage-3 run re-answered them with the teacher and lost stage-1 skills (answer_hit 0.74 ->
                           0.67, citation recall 0.89 -> 0.69, false IDK 4.9% -> 8.3% on the replay eval)
  train/lfrqa.jsonl        LFRQA rows whose human answer is fully supported (MiniCheck)
  eval/docs.jsonl          held-out teacher rows (held-out dialogues, RAGBench validation/test, held-out pages)
  eval/stage_1_eval.jsonl  copy of dataset/stage_2/eval/stage_1_eval.jsonl (forgetting check)
  eval/lfrqa.jsonl         300 LFRQA eval rows of dataset/stage_2/eval/eval.jsonl (human answers)
and attribution.jsonl (row id -> source pages / documents) and REPORT counts on stdout.

Rules: a teacher answer with a repeated sentence / step, broken step numbers or a negated "Yes" is dropped
(check.structure_errors); a synthetic answer whose numbered steps cite a chunk of another page than its gold
window is dropped (steps_one_page); a synthetic plain row must cite at least two of its gold chunks (the point of the task) and must not be an
IDK; a no_gold variant is kept only as an IDK; a MultiDoc2Dial or replay plain row that the teacher called IDK is
dropped (its gold passage is there, so the IDK is the teacher's miss). Row keys are exactly the dataset/final keys.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check import IDK, structure_errors  # noqa: E402
S2 = HERE / "dataset/stage_2"
S3 = HERE / "dataset/stage_3"
KEYS = ("id", "source", "kind", "history", "question", "chunks", "cited", "target", "answer", "answer_kind",
        "short_answers")
SEED = 20261209


def read(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


_POS = None
_PAGES = None


def steps_one_page(r):
    """Every numbered step of a synthetic answer cites (first) a chunk of the page that holds the gold window. 273
    stage3g answers built one procedure from two pages (the Azure CLI restore steps in front of the portal restore
    steps), and the adapter then merged "Add Multiple Users" and "New User" into one Salesforce procedure (sf00)."""
    global _PAGES
    if _PAGES is None:
        _PAGES = {}
        for line in open(S3 / "docs/chunks.jsonl", encoding="utf-8"):
            c = json.loads(line)
            _PAGES.setdefault(c["text"], set()).add(c["page"])
    gold_pages = set().union(*[_PAGES.get(r["chunks"][k - 1]["text"], set()) for k in r["gold"]])
    for step in re.findall(r"^\d+\.\s.*$", r["target"], re.M):
        cites = [int(x) for x in re.findall(r"\[(\d+)\]", step) if 1 <= int(x) <= len(r["chunks"])]
        if cites and not _PAGES.get(r["chunks"][cites[0] - 1]["text"], set()) & gold_pages:
            return False
    return True


def steps_in_page_order(r):
    """The steps of a procedure answer cite chunks in the order the chunks stand on their page. The chunks of a row
    are shuffled, and the teacher listed the steps in chunk order instead of procedure order in 360 of 748 answers;
    the adapter trained on those wrote e.g. the first step of a procedure last (Salesforce sf06)."""
    global _POS
    if _POS is None:
        _POS = {}
        for line in open(S3 / "docs/chunks.jsonl", encoding="utf-8"):
            c = json.loads(line)
            _POS[c["text"]] = c["pos"]
    pos = []
    for step in re.findall(r"^\d+\.\s.*$", r["target"], re.M):
        cites = [int(x) for x in re.findall(r"\[(\d+)\]", step) if 1 <= int(x) <= len(r["chunks"])]
        if cites and r["chunks"][cites[0] - 1]["text"] in _POS:
            pos.append(_POS[r["chunks"][cites[0] - 1]["text"]])
    return all(a <= b for a, b in zip(pos, pos[1:]))


def keep_row(r):
    src = r["source"]
    variant = "no_gold" if r["id"].endswith("#no_gold") else r.get("variant", "plain")
    if variant == "no_gold":
        return r["kind"] == "idk"
    if src.startswith("synth_") and r["kind"] == "answer" and not steps_one_page(r):
        return False
    if r["id"].startswith("synthfact:"):                    # one fact on a page with steps: the fact, not the steps
        return (r["kind"] == "answer" and len(set(r["cited"]) & set(r["gold"])) >= 1
                and not re.search(r"^\d+\.\s", r["target"], re.M) and len(r["target"].split()) <= 60)
    if r["id"].startswith("synthproc:") or r["id"].startswith("synthpc:"):                    # how-to whose steps span chunks: all of them, in order
        return (r["kind"] == "answer" and len(set(r["cited"]) & set(r["gold"])) >= 2
                and len(re.findall(r"^\d+\.\s", r["target"], re.M)) >= 3 and steps_in_page_order(r))
    if r["id"].startswith("synthtab:"):                     # one row / two rows of a settings table
        return r["kind"] == "answer" and len(set(r["cited"]) & set(r["gold"])) >= 1
    if r["id"].startswith("synthprem:"):                    # an assumption to check: No + correction, or Yes when it holds
        copied = PREMISE_EXAMPLE.findall(r["question"])      # the question-writer copied the prompt's example
        return (r["kind"] == "answer" and r["target"].lower().startswith(("no", "yes"))
                and len(set(r["cited"]) & set(r["gold"])) >= 1
                and not any(w.lower() not in " ".join(c["text"] for c in r["chunks"]).lower() for w in copied))
    if r["id"].startswith("synthneg:"):                     # yes/no question written to have the answer No
        return r["kind"] == "answer" and r["target"].lower().startswith("no")
    if src.startswith("synth_"):
        return r["kind"] == "answer" and len(set(r["cited"]) & set(r["gold"])) >= 2
    if (src.startswith("multidoc2dial") or src.startswith("replay_")) and r["kind"] == "idk":
        return False                                         # the gold passage is there: the teacher missed it
    return True


HARD_IDK_CAP = 1200      # of ~2,970 judged unanswerable: all of them would raise the IDK share to ~22% (false-IDK risk)
PREMISE_EXAMPLE = re.compile(r"30-day trial|Basic plan|Premium plan", re.I)   # synth.py PREMISE example words
PLACEHOLDER = re.compile(r"\berror [A-Z]\b|\b[Xx]{3,}\b")   # "I get error X when ..." (question-writer template)


def clean(r):
    return {k: r[k] for k in KEYS}


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(clean(r), ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", default=str(S3), help="output folder (default dataset/stage_3); a snapshot rebuild uses another")
    a = ap.parse_args()
    out = Path(a.out)
    work = Path(a.work)
    rng = random.Random(SEED)
    stats = Counter()
    docs, replay, attribution = [], [], []
    judged_no = {}                                           # answerability judge on the training answers (dj_train)
    if (work / "dj_train.jsonl").exists():
        judged_no = {r["id"]: r.get("answerable_votes") == ["NO", "NO"] for r in read(work / "dj_train.jsonl")}
    def teacher_rows(split):
        """m_<split> (main teaching run) without its synthetic rows + sm_<split> (the synthetic run)."""
        rows = [r for r in read(work / f"m_{split}.jsonl") if not r["source"].startswith("synth_")]
        for extra in (f"sm_{split}.jsonl", f"hm_{split}.jsonl", f"nm_{split}.jsonl", f"pm_{split}.jsonl", f"tm_{split}.jsonl",
                      f"fm_{split}.jsonl", f"qm_{split}.jsonl", f"em_{split}.jsonl"):   # + no, procedures, tables, facts,
                                                                                         # contrasts, false premises
            if (work / extra).exists():
                rows += read(work / extra)
        return rows

    for r in teacher_rows("train"):
        ok = keep_row(r)
        stats[(r["source"].split("_")[0], "no_gold" if r["id"].endswith("#no_gold") else "plain", r["kind"],
               "kept" if ok else "dropped")] += 1
        if not ok:
            continue
        if r["source"].startswith("replay_"):
            continue                                         # replay = the stage-1 rows themselves (below)
        if r["kind"] == "answer" and judged_no.get(r["id"]):
            stats[(r["source"].split("_")[0], "judge NO+NO on an answer: dropped")] += 1
            continue
        if PLACEHOLDER.search(r["question"]):
            stats[(r["source"].split("_")[0], "placeholder in question: dropped")] += 1
            continue
        if r["kind"] == "answer" and structure_errors(r["target"]):
            stats[(r["source"].split("_")[0], "structure error: dropped")] += 1
            continue
        docs.append(r)
        if r.get("attribution"):
            attribution.append({"id": r["id"], "pages": r["attribution"]})
    if (work / "hj_train.jsonl").exists():                  # answerability judge on the hard no_gold rows
        have = {r["id"] for r in docs}
        hard = [r for r in read(work / "hj_train.jsonl") if r.get("answerable_votes") == ["NO", "NO"] and r["id"] not in have]
        random.Random(SEED + 3).shuffle(hard)
        for r in hard[:HARD_IDK_CAP]:
            h = int(hashlib.sha256(r["id"].encode()).hexdigest(), 16)
            docs.append({k: r[k] for k in ("id", "source", "history", "question", "chunks")} |
                        {"kind": "idk", "target": IDK[h % len(IDK)], "cited": [], "answer": None,
                         "answer_kind": "none", "short_answers": []})
            stats[("synth", "hard no_gold", "judge NO+NO -> idk")] += 1
    replay += read(S2 / "train/stage_1_train.jsonl")
    lfrqa = [r for r in read(work / "m_lfrqa.jsonl")]
    ev = [r for r in teacher_rows("eval") if keep_row(r)]
    lf_eval = [r for r in read(S2 / "eval/eval.jsonl") if r["source"].startswith("lfrqa")]
    rng.shuffle(lf_eval)
    for rows in (docs, replay, lfrqa, ev):
        rng.shuffle(rows)
    write(out / "train/docs.jsonl", docs)
    write(out / "train/replay.jsonl", replay)
    write(out / "train/lfrqa.jsonl", lfrqa)
    write(out / "eval/docs.jsonl", ev)
    write(out / "eval/lfrqa.jsonl", lf_eval[:300])
    (out / "eval/stage_1_eval.jsonl").write_bytes((S2 / "eval/stage_1_eval.jsonl").read_bytes())
    with open(out / "attribution.jsonl", "w", encoding="utf-8") as f:
        for x in attribution:
            f.write(json.dumps(x) + "\n")
    for k, v in sorted(stats.items()):
        print(*k, v)
    tr = docs + replay + lfrqa
    print("train", len(tr), dict(Counter(r["source"].split("_")[0] for r in tr)), "idk share",
          round(sum(r["kind"] == "idk" for r in tr) / len(tr), 3))
    print("eval docs", len(ev), "lfrqa 300 stage_1_eval", len(read(out / "eval/stage_1_eval.jsonl")))


if __name__ == "__main__":
    main()
