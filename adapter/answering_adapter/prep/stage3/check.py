"""
Stage-3 checks on teacher answers (prep/stage3/teach.py) and the training rows built from the accepted ones.

    /root/venv/bin/python -I adapter/answering_adapter/prep/stage3/check.py <teach_out.jsonl> <rows_out.jsonl>

An "answer" reply is accepted only if:
  * every [n] is a passage of the row, every sentence / list step carries at least one citation, and the reply has at
    least one citation;
  * each sentence's / step's content words appear in the passages it cites (>= 0.50 after a crude suffix strip, a
    loose screen; MiniCheck decides support afterwards) and its numbers appear there exactly; a line ending with ":"
    that introduces a numbered list needs no citation;
  * no "I don't know" phrase, no talk about "the passage / context / document", no markdown (headings, bold, bullets
    other than "1." steps), finished (not cut at the token limit), fits 512 answer tokens.
An uncited sentence first gets the citation of the passage covering >= 75% of its words (autocite; the teacher
often leaves the opening answer sentence uncited); MiniCheck must then confirm that support like any other.
An "IDK" reply becomes an unanswerable row with one of the stage-1 "I don't know" answers (chosen by a hash of the id).
A second, model-based check (MiniCheck per sentence) runs later on the accepted rows; this file is the rule check.

Row format = dataset/final: id, source, kind, history, question, chunks, cited, target, answer, answer_kind "free",
short_answers [] (+ split, gold kept for the build step).
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "prep"))
import train as T  # noqa: E402
from build_samples import IDK  # noqa: E402

STOP = set("a an the of to in on at for by with from and or but as is are was were be been being it its this that these "
           "those he she they his her their them him which who whom whose what when where why how also than then there "
           "into over after before during about not no can could would should may might will has have had do does did "
           "such so very more most other some any each all both one".split())


def stem(w):
    """Crude suffix strip so light paraphrase (plays / played / playing, city / cities) still matches."""
    for suf in ("ies", "ing", "ed", "es", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            return w[: -len(suf)] + ("y" if suf == "ies" else "")
    return w


def words(t):
    return [stem(w) for w in re.findall(r"[a-z0-9]+", t.lower())]


CITE = re.compile(r"\[(\d+)\]")
META = re.compile(r"\b(the|these|this|provided|given) (passage|text|context|document|source|excerpt)s?\b|"
                  r"\baccording to (the )?(passage|context|text|document)|\bpassage \d", re.I)
MARKDOWN = re.compile(r"^\s*(#{1,6} |[*•] |- )|\*\*", re.M)
STEP = re.compile(r"^\d+\.\s")
AUTOCITE = 0.75
COVERAGE = 0.50        # coarse screen for gross errors; MiniCheck (minicheck_rows.py) decides support


def units(text):
    """Sentences, and list steps as their own units (a step may hold several sentences; it is one unit)."""
    out = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if STEP.match(line):
            out.append(line)
            continue
        out += [s for s in re.split(r"(?<!\b[A-Z]\.)(?<!\b(?:Dr|Mr|Ms|St|Mt|Jr|Sr|vs|No)\.)(?<!\be\.g\.)(?<!\bi\.e\.)(?<=[.!?])\s+(?=[A-Z0-9\"'(])",
                                    line) if s.strip()]
    return out


def unit_errors(u, chunks):
    cites = [int(x) for x in CITE.findall(u)]
    if not cites:
        return [f"no citation: {u[:80]}"]
    if any(not 1 <= c <= len(chunks) for c in cites):
        return [f"citation out of range: {u[:80]}"]
    src = " ".join(chunks[c - 1]["title"] + " " + chunks[c - 1]["text"] for c in set(cites))
    have = set(words(src))
    body = re.sub(r"^\s*\d+\.\s", " ", CITE.sub(" ", u))
    content = [w for w in words(body) if w not in STOP]
    if not content:
        return [] if len(body.split()) <= 6 else [f"no content: {u[:80]}"]
    errs = []
    if any(w.isdigit() and w not in have for w in content):
        errs.append(f"number not in cited passages: {u[:80]}")
    cov = sum(w in have for w in content) / len(content)
    if cov < COVERAGE:
        errs.append(f"unsupported ({cov:.2f}): {u[:80]}")
    return errs


def coverage(u, chunk):
    have = set(words(chunk["title"] + " " + chunk["text"]))
    content = [w for w in words(CITE.sub(" ", u)) if w not in STOP]
    if not content or any(w.isdigit() and w not in have for w in content):
        return 0.0
    return sum(w in have for w in content) / len(content)


def autocite(text, chunks):
    """Give an uncited sentence (the teacher often leaves the opening answer uncited) the citation of the one passage
    that covers its words best, if that passage covers >= AUTOCITE of them; MiniCheck then has to confirm the support.
    Returns the new text and how many citations were added."""
    us, added = units(text), 0
    for k, u in enumerate(us):
        if CITE.search(u) or (u.endswith(":") and k + 1 < len(us) and STEP.match(us[k + 1])):
            continue
        best = max(range(len(chunks)), key=lambda i: coverage(u, chunks[i]))
        if coverage(u, chunks[best]) < AUTOCITE or u not in text:
            continue
        m = re.search(r"[.!?]$", u)
        new = (u[:m.start()] + f" [{best + 1}]" + u[m.start():]) if m else u + f" [{best + 1}]"
        text = text.replace(u, new, 1)
        added += 1
    return text, added


def structure_errors(text):
    """Repeated sentences / steps, step numbers that are not 1, 2, 3, ..., and a "Yes" that the same sentence then
    negates ("Yes, you can't ..."): all three were seen in the first stage-3 model's answers and traced to its data."""
    us, errs = units(text), []
    body = [re.sub(r"^\d+\.\s*", "", CITE.sub("", u)).strip().lower() for u in us]
    if len(set(body)) < len(body):
        errs.append("repeated sentence or step")
    steps = [int(m.group(1)) for u in us for m in [re.match(r"^(\d+)\.\s", u)] if m]
    if steps and steps != list(range(1, len(steps) + 1)):
        errs.append("step numbers not 1, 2, 3, ...")
    if re.match(r"^yes\b[^.\n]*?\b(not|never|cannot|\w+n['’]t)\b", text, re.I):
        errs.append("'Yes' followed by a negation")
    return errs


def check(row, codec):
    text = "\n".join(line.strip() for line in row["teacher"].strip().split("\n") if line.strip())
    if row["decision"] != "idk":
        text, row["autocited"] = autocite(text, row["chunks"])
    if row.get("finish") != "stop":
        return ["cut at the token limit"], None
    if row["decision"] == "idk":
        h = int(hashlib.sha256(row["id"].encode()).hexdigest(), 16)
        return [], {"kind": "idk", "target": IDK[h % len(IDK)], "cited": [], "answer": None, "answer_kind": "none",
                    "short_answers": []}
    errs = []
    if T.IDK_RE.search(text):
        errs.append("I-don't-know phrase in an answer")
    if META.search(text):
        errs.append("talks about the passages")
    if MARKDOWN.search(text):
        errs.append("markdown")
    if re.search(r"\S [1-9]\. [A-Z]", text):
        errs.append("numbered list not one step per line")
    if len(codec.target({"target": text})) > T.MAX_TARGET:
        errs.append("over the answer token limit")
    us = units(text)
    errs += structure_errors(text)
    for k, u in enumerate(us):
        if u.endswith(":") and k + 1 < len(us) and STEP.match(us[k + 1]) and not CITE.search(u):
            continue                                        # "Here is how:" before a list needs no citation
        errs += unit_errors(u, row["chunks"])
    if errs:
        return errs, None
    cited = sorted({int(x) for x in CITE.findall(text)})
    return [], {"kind": "answer", "target": text, "cited": cited, "answer": re.sub(r"\s*\[\d+\]", "", text),
                "answer_kind": "free", "short_answers": []}


def main():
    src, dst = sys.argv[1], sys.argv[2]
    codec = T.Codec()
    counts, reasons, kept = Counter(), Counter(), 0
    with open(dst, "w", encoding="utf-8") as f, open(Path(dst).with_suffix(".rejected.jsonl"), "w", encoding="utf-8") as rej:
        for line in open(src):
            r = json.loads(line)
            errs, new = check(r, codec)
            counts[(r["source"], r["decision"], "kept" if new else "rejected")] += 1
            if new is None:
                for e in errs:
                    reasons[e.split(":")[0].split(" (")[0]] += 1
                rej.write(json.dumps({"id": r["id"], "errors": errs, "teacher": r["teacher"]}, ensure_ascii=False) + "\n")
                continue
            row = {k: r[k] for k in ("id", "source", "history", "question", "chunks")}
            row.update(new)
            row.update({k: r[k] for k in ("split", "gold", "variant", "style", "attribution") if k in r})
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            kept += 1
    for k, v in sorted(counts.items()):
        print(*k, v)
    print("rejection reasons:", dict(reasons.most_common()))
    print("kept", kept)


if __name__ == "__main__":
    main()
