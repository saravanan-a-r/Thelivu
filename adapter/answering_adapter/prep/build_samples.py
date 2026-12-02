"""
Builds answering samples (question + history + 3-10 chunks -> cited answer or "I don't know") from dataset/clean
and the mined Wikipedia distractors.

    /root/venv/bin/python -I adapter/answering_adapter/prep/build_samples.py --name pilot --train 30000 --eval 1500
    /root/venv/bin/python -I adapter/answering_adapter/prep/build_samples.py --name full --full

--full takes every usable record instead of a sample: the anchored questions of each source (see anchored()),
DROP left out, 2WikiMultihopQA capped (FULL_CAP), the IDK share on top; the held-out split is capped per source
(FULL_EVAL_PER_SOURCE). Records are built in shards so only one shard's Wikipedia units are in memory.

Sources: the Wikipedia-based ones (make_queries.WIKI_SOURCES), whose distractors are the mined units
(dataset/mined/{ours,bge-large}-wiki). The other sources need their own distractor pools and are built later.

Per record:
  gold      the record's gold passages. A passage over CHUNK_MAX tokens is split into consecutive chunks at sentence
            ends; only the chunks holding the answer (or its evidence) are cited, the other parts stay as
            context. Long TriviaQA pages keep only the answer chunks.
  wrong     hard distractors: the record's own non-gold passages (HotpotQA, 2Wiki, MuSiQue) and the mined units
            ranked 1-TOP by our embedder and bge-large (alternating), each grown with the following units of the
            same article to a length drawn from 100-400 tokens. Rejected: same article as a gold passage, any
            answer string (answer + aliases, whole words), a 10-word run shared with a gold passage.
  chunks    3-10 in all, gold at random positions, the whole source within MAX_SOURCE tokens.
  target    the answer with its citations ("... [2]" / "... [1][3]"), or a varied "I don't know" sentence.
  IDK       natural: the source's unanswerable questions (SQuAD 2.0, QuAC CANNOTANSWER), gold passage kept.
            removed-gold: a span answer whose gold chunks are removed; every remaining chunk is checked free of
            the answer. Yes/no and calculated (DROP) answers are never made unanswerable this way: a chunk
            cannot be checked free of them.
Output: dataset/samples/<name>/{train,eval}.jsonl + report.json. Text level; the trainer frames and tokenizes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import sentencepiece as spm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_queries import WIKI_SOURCES  # noqa: E402

DATASET = Path(__file__).resolve().parent.parent / "dataset"
SPM = "/home/admin1/projects/EchoMeBetter/tokenizer/training/output/spm.model"
MINED = ["ours-wiki", "bge-large-wiki"]
TOP = 30                  # mined ranks used per retriever
CHUNK_MIN, CHUNK_MAX = 100, 400
MAX_SOURCE = 1900         # tokens for question + history + chunks; the frame and the margin fill the rest of 2048
MAX_HISTORY_TURNS = 6
IDK_SHARE = 0.15
NATURAL_IDK = {"squad_v2", "quac"}
# SQuAD questions lean on their passage ("the normal size disc" = 10-inch in that passage's era); a mined
# passage can answer them differently, so they are not made unanswerable by removing the gold
REMOVED_GOLD_IDK = {"triviaqa_wikipedia", "hotpotqa", "2wikimultihopqa", "musique"}
# --full: hard distractors make a question ambiguous when it does not name anything of its own document
# ("How many points were scored in the first half?" fits any game summary), so those records are left out.
# DROP: no titles and one-game / one-census paragraphs; even a named team matches its other games.
FULL_SKIP = {"drop"}
SELF_CONTAINED = {"boolq", "asqa", "triviaqa_wikipedia"}    # written as standalone search / trivia questions
FULL_CAP = {"2wikimultihopqa": 60000}                       # template questions: more would over-train one pattern
FULL_EVAL_PER_SOURCE = 400
FULL_SHARD = 25000
_ANCHOR_STOP = set("The A An In On What Who Which When Where How Why Is Are Was Were Did Do Does Of For And To By "
                   "From At As With That This He She It They His Her Any Other Also Tell".split())
IDK = [
    "I don't know. The sources I have don't answer that.",
    "I don't know; none of these passages mention it.",
    "I couldn't find that in the provided sources, so I don't know.",
    "The sources here don't say, so I don't know.",
    "I don't know. That isn't covered in the passages I was given.",
    "I'm not able to answer that from these sources.",
    "Nothing in the provided sources answers this, so I don't know.",
    "I don't know - the passages don't contain that information.",
]
_SENT = re.compile(r"(?<=[.!?])[\"”’)]?\s+(?=[\"“(]?[A-Z0-9])")
_NORM = re.compile(r"[^0-9a-z]+")
_sp = None


def sp():
    global _sp
    if _sp is None:
        _sp = spm.SentencePieceProcessor(model_file=SPM)
    return _sp


def ntok(text):
    return len(sp().encode(text))


def norm(text):
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return " " + _NORM.sub(" ", text).strip() + " "


def anchored(rec):
    """True when the question (or the conversation) names something found in its gold passage or title:
    a capitalised word or a 3-4 digit number. Self-contained sources always count as anchored."""
    if rec["source"] in SELF_CONTAINED:
        return True
    golds = [rec["passages"][g] for g in rec["gold"]] if rec["gold"] else rec["passages"]
    gold = " ".join(p.get("title", "") + " " + p["text"] for p in golds)
    ctx = rec["question"] + " " + " ".join(h["text"] for h in rec["history"])
    toks = [t for t in re.findall(r"\b[A-Z][\w'’\-]+|\b\d{3,4}\b", ctx) if t not in _ANCHOR_STOP]
    return any(t in gold for t in toks)


def answer_strings(rec):
    """Normalised answer strings a wrong chunk must not contain ([] for yes/no: not checkable)."""
    if rec["answer_kind"] == "yesno" or not rec["answerable"]:
        return []
    out = {norm(s).strip() for s in [rec["answer"], *rec["short_answers"]]}
    return [s for s in out if s]


def contains_any(text_norm, strings):
    return any(f" {s} " in text_norm for s in strings)


def shingles(text, n=10):
    w = norm(text).split()
    return {" ".join(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}


def split_chunks(text, limit=CHUNK_MAX):
    """Consecutive pieces of at most `limit` tokens at sentence ends (a longer sentence is its own piece)."""
    out, cur, n = [], [], 0
    for sent in _SENT.split(text):
        k = ntok(sent)
        if cur and n + k > limit:
            out.append(" ".join(cur))
            cur, n = [], 0
        cur.append(sent)
        n += k
    if cur:
        out.append(" ".join(cur))
    return out


def gold_chunks(rec, strings, rng):
    """[(title, text, cited)] for the gold passages; None when the gold cannot be located after splitting."""
    out = []
    keys = [norm(e).strip() for e in rec["evidence"] if len(e.split()) >= 1] + strings
    for g in rec["gold"]:
        p = rec["passages"][g]
        if ntok(p["text"]) <= CHUNK_MAX:
            out.append((p["title"], p["text"], True))
            continue
        parts = split_chunks(p["text"])
        hit = [i for i, t in enumerate(parts) if keys and contains_any(norm(t), keys)]
        if not hit:
            return None
        if rec["source"] == "triviaqa_wikipedia":         # whole pages: keep the answer chunks only (max 2)
            parts_kept = [(p["title"], parts[i], True) for i in hit[:2]]
        else:                                             # a split paragraph keeps all its parts, in order
            parts_kept = [(p["title"], t, i in hit) for i, t in enumerate(parts)]
        out += parts_kept
    return out


class Units:
    """Wikipedia units by global row id (only the rows a build needs are loaded)."""

    def __init__(self, rows):
        meta = json.loads((DATASET / "mined" / MINED[0] / "rows.json").read_text())
        files, sizes = meta["files"], meta["sizes"]
        offsets = np.concatenate([[0], np.cumsum(sizes)])
        want = defaultdict(list)
        for r in sorted(set(rows)):
            f = int(np.searchsorted(offsets, r, side="right") - 1)
            if 0 <= r < offsets[-1]:
                want[f].append(r)
        jobs = [(DATASET / "wikipedia_units" / files[f], int(offsets[f]), rs) for f, rs in want.items()]
        self.rows = {}
        with Pool(min(24, len(jobs))) as pool:
            for part in pool.imap_unordered(_load_rows, jobs):
                self.rows.update(part)


def _load_rows(job):
    path, base, rows = job
    t = pq.read_table(path, columns=["article", "title", "text", "ntok"])
    idx = [r - base for r in rows]
    sub = t.take(idx).to_pylist()
    return {r: s for r, s in zip(rows, sub)}


def mined_candidates(topk, qid):
    """Global row ids, ranks 1..TOP of each retriever, alternating, first occurrence kept."""
    lists = [m["rows"][m["pos"][qid]][:TOP] if qid in m["pos"] else [] for m in topk]
    seen, out = set(), []
    for i in range(TOP):
        for lst in lists:
            if i < len(lst) and int(lst[i]) not in seen:
                seen.add(int(lst[i]))
                out.append(int(lst[i]))
    return out


GROW = 3                  # following units of the same article a mined chunk may take


def grow(units, row, target):
    u = units.rows.get(row)
    if u is None:
        return None
    text, n = u["text"], u["ntok"]
    for nxt in range(row + 1, row + 1 + GROW):
        v = units.rows.get(nxt)
        if v is None or v["article"] != u["article"] or n + v["ntok"] > target:
            break
        text, n = text + " " + v["text"], n + v["ntok"]
    return u["title"], text, n


def build(rec, cands, units, idk_mode, rng):
    """One sample dict, or (None, reason)."""
    strings = answer_strings(rec)
    gold_titles = {norm(rec["passages"][g]["title"]) for g in rec["gold"]} if rec["gold"] else \
        {norm(p["title"]) for p in rec["passages"]}
    gold_sh = set().union(*[shingles(p["text"]) for p in rec["passages"]]) if rec["passages"] else set()
    hist = rec["history"][-MAX_HISTORY_TURNS:]
    budget = MAX_SOURCE - ntok(rec["question"]) - sum(ntok(h["text"]) + 3 for h in hist) - 8

    if not rec["answerable"]:                      # natural IDK: the source's own (non-answering) passage stays
        golds = []
        for p in rec["passages"]:
            golds += [(p["title"], t, False) for t in (split_chunks(p["text"]) if ntok(p["text"]) > CHUNK_MAX
                                                        else [p["text"]])]
    else:
        golds = gold_chunks(rec, strings, rng)
        if golds is None:
            return None, "gold_not_located"
        if idk_mode:                               # removed gold: keep only the non-cited context parts
            golds = [g for g in golds if not g[2]]
    used = sum(ntok(t) + 6 for _, t, _ in golds)
    if used > budget:
        return None, "gold_too_long"

    # wrong chunks: own non-gold passages first (shuffled), then mined
    own = [p for i, p in enumerate(rec["passages"]) if i not in rec["gold"]] if rec["answerable"] else []
    rng.shuffle(own)
    wrong, seen_titles = [], set()
    n_total = rng.randint(3, 10)
    want_wrong = max(0, n_total - len(golds))
    if idk_mode or not rec["answerable"]:
        want_wrong = max(want_wrong, 3 - len(golds), 2)
    pool = [("own", p["title"], p["text"]) for p in own[:max(0, want_wrong // 2)]]
    pool += [("mined", r, None) for r in cands]
    for kind, a, b in pool:
        if len(wrong) >= want_wrong:
            break
        if kind == "own":
            title, text = a, b
            if ntok(text) > CHUNK_MAX:
                continue
        else:
            g = grow(units, a, rng.randint(CHUNK_MIN, CHUNK_MAX))
            if g is None:
                continue
            title, text, _ = g
        tn = norm(title)
        if tn in gold_titles or tn in seen_titles:
            continue
        tnorm = norm(text)
        if strings and contains_any(tnorm, strings):
            continue
        if shingles(text) & gold_sh:
            continue
        k = ntok(text) + 6
        if used + k > budget:
            continue
        wrong.append((title, text, False))
        seen_titles.add(tn)
        used += k
    chunks = golds + wrong
    if len(chunks) < 3:
        return None, "too_few_chunks"
    if idk_mode:                                   # final check: nothing left holds the answer
        if not strings or any(contains_any(norm(t), strings) for _, t, _ in chunks):
            return None, "idk_answer_left"
    order = list(range(len(chunks)))
    rng.shuffle(order)
    # keep the parts of one split passage in their order (stable relative order of gold parts)
    gold_pos = sorted(order[i] for i in range(len(golds)))
    for i, pos in zip(range(len(golds)), gold_pos):
        order[i] = pos
    placed = [None] * len(chunks)
    for i, pos in enumerate(order):
        placed[pos] = chunks[i]
    cited = [i + 1 for i, c in enumerate(placed) if c[2]]
    if idk_mode or not rec["answerable"]:
        target, kind = rng.choice(IDK), "idk"
    else:
        if not cited:
            return None, "nothing_cited"
        ans = rec["answer"].strip().rstrip(",;:").strip()     # QuAC spans end mid-sentence: "motivation,"
        cite = "".join(f"[{i}]" for i in cited)
        target = (ans[:-1] + f" {cite}" + ans[-1]) if ans[-1] in ".!?" else f"{ans} {cite}"
        kind = "answer"
    return {
        "id": rec["id"] + ("#idk" if idk_mode else ""), "source": rec["source"], "kind": kind,
        "history": hist, "question": rec["question"],
        "chunks": [{"title": t, "text": x} for t, x, _ in placed], "cited": cited if kind == "answer" else [],
        "target": target, "answer": rec["answer"], "answer_kind": rec["answer_kind"],
        "short_answers": rec["short_answers"],
    }, "ok"


def select(split, n, rng):
    """Records for one split: answerable mix by source plus the IDK share (natural + removed-gold)."""
    by_src = defaultdict(lambda: {"ans": [], "una": []})
    for src in WIKI_SOURCES:
        f = DATASET / "clean" / f"{src}.jsonl"
        for line in f.open(encoding="utf-8"):
            r = json.loads(line)
            if r["split"] != split:
                continue
            by_src[src]["ans" if r["answerable"] else "una"].append(r)
    n_idk = int(n * IDK_SHARE)
    n_ans = n - n_idk
    srcs = [s for s in WIKI_SOURCES if by_src[s]["ans"]]
    per = n_ans // len(srcs)
    picked, short = [], 0
    for s in sorted(srcs, key=lambda s: len(by_src[s]["ans"])):
        take = min(len(by_src[s]["ans"]), per + short // max(1, len(srcs)))
        picked += [(r, False) for r in rng.sample(by_src[s]["ans"], take)]
        short += per - take
    nat = [r for s in sorted(NATURAL_IDK) for r in by_src[s]["una"]]   # sorted: set order changes per run
    rng.shuffle(nat)
    nat = nat[: n_idk * 6 // 10]
    rem_pool = [r for s in sorted(REMOVED_GOLD_IDK) for r in by_src[s]["ans"] if r["answer_kind"] in ("span",)]
    rem = rng.sample(rem_pool, min(len(rem_pool), (n_idk - len(nat)) * 2))   # some fail the checks
    return picked, nat, rem, n_idk - len(nat)


def select_full(split, rng):
    """--full: every anchored record (capped where FULL_CAP / FULL_EVAL_PER_SOURCE say), IDK share on top."""
    ans, una, skipped = defaultdict(list), [], Counter()
    for src in WIKI_SOURCES:
        if src in FULL_SKIP:
            continue
        for line in (DATASET / "clean" / f"{src}.jsonl").open(encoding="utf-8"):
            r = json.loads(line)
            if r["split"] != split:
                continue
            if not anchored(r):
                skipped[src] += 1
                continue
            (ans[src] if r["answerable"] else una).append(r)
    picked = []
    for src in sorted(ans):
        cap = FULL_EVAL_PER_SOURCE if split == "heldout" else FULL_CAP.get(src)
        rs = ans[src]
        picked += rng.sample(rs, cap) if cap and len(rs) > cap else rs
    n_idk = round(len(picked) * IDK_SHARE / (1 - IDK_SHARE))
    rng.shuffle(una)
    nat = [r for r in una if r["source"] in NATURAL_IDK][: n_idk * 6 // 10]
    rem_pool = [r for r in picked if r["source"] in REMOVED_GOLD_IDK and r["answer_kind"] == "span"]
    rem = rng.sample(rem_pool, min(len(rem_pool), (n_idk - len(nat)) * 2))   # some fail the checks
    print(split, "unanchored left out", dict(skipped), flush=True)
    return [(r, False) for r in picked], nat, rem, n_idk - len(nat)


def load_topk():
    out = []
    for m in MINED:
        z = np.load(DATASET / "mined" / m / "topk.npz", allow_pickle=True)
        out.append({"rows": z["rows"], "pos": {q: i for i, q in enumerate(z["qids"])}})
    return out


_G = {}


def _work(item):
    rec, idk_mode = item
    rng = random.Random(int(hashlib.sha1((rec["id"] + str(idk_mode)).encode()).hexdigest()[:12], 16))
    return build(rec, _G["cands"].get(rec["id"], []), _G["units"], idk_mode, rng)


def run_split(split, n, rng, topk, out_path, report, full=False):
    picked, nat, rem, n_rem = select_full(split, rng) if full else select(split, n, rng)
    items = [(r, False) for r, _ in picked] + [(r, False) for r in nat] + [(r, True) for r in rem]
    if full:                                       # removed-gold items spread over the shards, tried in order
        rng.shuffle(items)
    stats, samples, rem_kept = Counter(), [], 0
    shard = FULL_SHARD if full else len(items)
    for k in range(0, len(items), shard):
        part = items[k:k + shard]
        cands = {r["id"]: mined_candidates(topk, r["id"]) for r, _ in part}
        rows = set()
        for c in cands.values():
            for r in c:
                rows.update(range(r, r + 1 + GROW))
        _G["cands"], _G["units"] = cands, Units(rows)
        with Pool(36) as pool:
            for (rec, idk_mode), (s, why) in zip(part, pool.imap(_work, part, chunksize=64)):
                stats[f"{rec['source']}{'/idk-removed' if idk_mode else ''}:{why}"] += 1
                if s is None:
                    continue
                if idk_mode:
                    if rem_kept >= n_rem:
                        continue
                    rem_kept += 1
                samples.append(s)
        _G.clear()
        if full:
            print(split, f"shard {k // shard + 1}/{-(-len(items) // shard)}", len(samples), flush=True)
    rng.shuffle(samples)
    with out_path.open("w", encoding="utf-8") as h:
        for s in samples:
            h.write(json.dumps(s, ensure_ascii=False) + "\n")
    kinds = Counter(s["kind"] for s in samples)
    report[split] = {"samples": len(samples), "kinds": dict(kinds), "by_source": dict(Counter(s["source"] for s in samples)),
                     "chunks_mean": sum(len(s["chunks"]) for s in samples) / max(1, len(samples)),
                     "build": dict(sorted(stats.items()))}
    print(split, json.dumps(report[split]["kinds"]), len(samples), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="pilot")
    ap.add_argument("--train", type=int, default=30000)
    ap.add_argument("--eval", type=int, default=1500)
    ap.add_argument("--full", action="store_true", help="every usable record (see the module docstring)")
    a = ap.parse_args()
    out = DATASET / "samples" / a.name
    out.mkdir(parents=True, exist_ok=True)
    topk = load_topk()
    report = {}
    run_split("heldout", a.eval, random.Random(1), topk, out / "eval.jsonl", report, a.full)
    run_split("train", a.train, random.Random(2), topk, out / "train.jsonl", report, a.full)
    (out / "report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
