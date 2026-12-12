"""
Stage-2 answering-adapter data from LFRQA (RAG-QA Arena, awslabs/rag-qa-arena): long-form, human-written answers
that combine several Stack Exchange answers (LoTTE test collections, via RobustQA) with in-text citations.

    CUDA_VISIBLE_DEVICES= nice -n 19 /root/venv/bin/python -I adapter/answering_adapter/prep/stage2_lfrqa.py \
        [--work dataset/work/stage2] [--workers 8]

Reads (all under dataset/stage_2/raw/):
    rag-qa-arena/data/annotations_<domain>_with_citation.jsonl     LFRQA answers + gold_doc_ids (LoTTE test pids)
    lotte/lotte/<domain>/test/{collection.tsv,questions.*.tsv,qas.*.jsonl}
    ragqa_drive/complete_pairs/*.json                               the RAG-QA Arena 1,000-query comparison set
Writes dataset/stage_2/train/train.jsonl, dataset/stage_2/eval/eval.jsonl and <work>/stats.json (all filter counts).

Only the five LoTTE domains (Stack Exchange, CC BY-SA): FiQA (no licence) and BioASQ (not in LFRQA) are left out.

Row format = dataset/final (train.py): id, source, kind, history, question, chunks, cited, target, answer,
answer_kind, short_answers. answer_kind "free" with short_answers [] (like Dolly / ASQA free answers), so
train.score_outputs leaves the row out of answer_hit and scores it on citations, chrF, token F1, length, eval loss.

Choices (see dataset/stage_2/REPORT.md):
  * citations: the in-text "[1, 2]" lists of faithful_answer_w_citation (citation_numbers keeps only the first id of
    each list in a third of the rows), remapped to our chunk numbers and moved before the sentence's final . ! ?
    as in stage 1 ("... sentence [2][4].").
  * chunks: every CITED gold document (whole LoTTE document, never cut) + BM25 distractors from the same domain's
    test collection (the ColBERTv2 rankings LFRQA used are not published; recomputing them needs a GPU). Gold
    documents that the answer does not cite are left out (they are relevant, so they are neither gold nor
    distractor). Distractors exclude every LoTTE answer to the query (answer_pids), near-copies of a gold doc, gold
    docs of the other split, and any document that covers a cited answer sentence as well as its cited doc does.
  * eval = the 1,000 RAG-QA Arena complete-pair queries of the five domains (200 each); near-duplicate questions
    and questions that share a gold document are kept on the same side.
Also writes <work>/attribution.jsonl (per row and chunk: LoTTE pid, Stack Exchange answer URL, author, site).
"""
from __future__ import annotations

import argparse
import html
import json
import math
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent                    # adapter/answering_adapter
STAGE = HERE / "dataset/stage_2"
RAW = STAGE / "raw"
DOMAINS = ("lifestyle", "recreation", "science", "technology", "writing")
SEED = 20261208
MAX_SOURCE, MAX_TARGET = 2048, 512                               # train.py has 2048 / 256: MAX_TARGET must be raised
TARGET_CHUNKS = 5
CANDIDATES = 60

CITE_RE = re.compile(r"\[\s*(\d+(?:\s*,\s*\d+)*)\s*,?\s*\]")
BAD_CITE_RE = re.compile(r"(?:\(\s*\d+(?:\s*,\s*\d+)*\s*\]|\[\s*\d+(?:\s*,\s*\d+)*\s*\))\s*$", re.M)  # "(1, 2, 3]" ending a line
WORD = re.compile(r"[a-z0-9]+")
FILLER_RE = re.compile(r"\bfiller (?:characters?|text)\b|\b(?:30|thirty|15|fifteen)[- ]char|character (?:limit|minimum)"
                       r"|minimum (?:of )?\d+ char|characters? to (?:reach|meet|satisfy|get past|pass)", re.I)
STOP = set("""a about above after again against all am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further had has have having he her here
hers herself him himself his how i if in into is it its itself just me more most my myself no nor not now of off on
once only or other our ours ourselves out over own same she should so some such than that the their theirs them
themselves then there these they this those through to too under until up very was we were what when where which
while who whom why will with would you your yours yourself yourselves also one get use using used can't don't""".split())


# ---------------------------------------------------------------- text
def fix_text(t: str) -> str:
    """Mojibake / entity repair, NFC, whitespace collapsed (stage 1 has no newlines in chunks or targets)."""
    import ftfy
    t = ftfy.fix_text(t, unescape_html=False)
    if re.search(r"&(?:[a-z]{2,8}|#\d{2,6}|#x[0-9a-f]{2,5});", t, re.I):
        t = html.unescape(t)
    t = unicodedata.normalize("NFC", t)
    return re.sub(r"\s+", " ", t).strip()


def fix_lines(t: str) -> str:
    """fix_text per line, newlines kept (build_target uses them as sentence ends, then joins with spaces)."""
    return "\n".join(fix_text(x) for x in t.split("\n"))


def non_latin_share(t: str) -> float:
    letters = [c for c in t if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if not ("LATIN" in unicodedata.name(c, "") )) / len(letters)


def toks(t: str) -> list[str]:
    return [w for w in WORD.findall(t.lower()) if w not in STOP]


def stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def qnorm(q: str) -> str:
    return " ".join(WORD.findall(q.lower()))


# ---------------------------------------------------------------- citations -> target
_COUNTS = Counter()


def st_add(key):
    _COUNTS[key] += 1


def build_target(text: str, remap: dict[int, int]):
    """faithful_answer_w_citation -> (target, segments). Each citation list is remapped (LFRQA gold index -> our chunk
    number), de-duplicated in order, and placed before the final . ! ? of the text it follows. segments: [(plain
    text, [our numbers])] for the support check."""
    pieces, segs, pos = [], [], 0
    for m in CITE_RE.finditer(text):
        before = text[pos:m.start()]
        ids = sorted({remap[int(x)] for x in m.group(1).split(",")})
        tag = "".join(f"[{i}]" for i in ids)
        pos = m.end()
        tail = re.match(r"\s*([.!?;:,])", text[pos:])            # "... well. [2, 4]." -> drop the second "."
        after = ""
        if tail:
            pos += tail.end()
            after = tail.group(1)
        b = before.rstrip()
        b_lead = b.lstrip()
        if b_lead[:1] in ".,;:" and pieces:                        # punctuation left over from a previous citation
            b = b_lead[1:]
        mm = re.search(r"([.!?;:,]+)$", b)
        if mm:                                                     # "sentence." -> "sentence [1]."
            punct = mm.group(1)
            core = b[: mm.start()].rstrip()
            piece = f"{core} {tag}{punct}"
        elif after:
            piece = f"{b} {tag}{after}"
        elif re.match(r"\s*$|[ \t]*\n\s*[A-Z0-9\"'(]", text[pos:]) and re.search(r"[\w)\]\"'`$]$", b):
            piece = f"{b} {tag}."                                  # a line that ends without punctuation
            st_add("added_final_period")
        else:
            piece = f"{b} {tag}"
        pieces.append(piece)
        segs.append((before.strip(), ids))
    rest = text[pos:].strip()
    if rest:
        if rest[:1] in ".,;:" and pieces:
            rest = rest[1:].strip()
        if rest:
            pieces.append(rest)
            segs.append((rest, []))
    target = re.sub(r"\s+", " ", " ".join(p.strip() for p in pieces)).strip()
    target = re.sub(r"\s+([.,;:!?])", r"\1", target)
    return target, segs


# ---------------------------------------------------------------- LoTTE
def read_questions(path: Path) -> dict[int, str]:
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            qid, q = line.rstrip("\n").split("\t", 1)
            out[int(qid)] = q
    return out


def read_qas(path: Path) -> dict[int, list[int]]:
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out[int(r["qid"])] = [int(p) for p in r["answer_pids"]]
    return out


def _scan(args):
    """One slice of collection.tsv lines: doc lengths and tf of the query vocabulary only."""
    path, start, end, vocab = args
    lens, rows, cols, vals = [], [], [], []
    with open(path, "rb") as f:
        f.seek(start)
        while f.tell() < end:
            line = f.readline()
            if not line:
                break
            pid, _, text = line.decode("utf-8").rstrip("\n").partition("\t")
            ws = [stem(w) for w in toks(text)]
            lens.append((int(pid), len(ws)))
            for w, c in Counter(ws).items():
                j = vocab.get(w)
                if j is not None:
                    rows.append(int(pid))
                    cols.append(j)
                    vals.append(c)
    return lens, np.array(rows, np.int32), np.array(cols, np.int32), np.array(vals, np.float32)


def slices(path: Path, n: int):
    size = path.stat().st_size
    cuts = [0]
    with open(path, "rb") as f:
        for k in range(1, n):
            f.seek(size * k // n)
            f.readline()
            cuts.append(f.tell())
    cuts.append(size)
    return [(cuts[i], cuts[i + 1]) for i in range(n) if cuts[i] < cuts[i + 1]]


def bm25_rank(coll: Path, queries: dict[str, str], workers: int, k1=0.9, b=0.4):
    """BM25 (Pyserini defaults k1 0.9, b 0.4) over one collection; returns {key: [(pid, score), ...top CANDIDATES]}."""
    qt = {k: [stem(w) for w in toks(q)] for k, q in queries.items()}
    vocab = {w: i for i, w in enumerate(sorted({w for ws in qt.values() for w in ws}))}
    with Pool(workers) as pool:
        parts = pool.map(_scan, [(str(coll), s, e, vocab) for s, e in slices(coll, workers * 4)])
    n_docs = sum(len(p[0]) for p in parts)
    dl = np.zeros(n_docs, np.float32)
    for lens, *_ in parts:
        for pid, ln in lens:
            dl[pid] = ln
    rows = np.concatenate([p[1] for p in parts])
    cols = np.concatenate([p[2] for p in parts])
    vals = np.concatenate([p[3] for p in parts])
    order = np.argsort(cols, kind="stable")
    rows, cols, vals = rows[order], cols[order], vals[order]
    bounds = np.searchsorted(cols, np.arange(len(vocab) + 1))
    avg = float(dl.mean())
    out = {}
    for k, ws in qt.items():
        score = np.zeros(n_docs, np.float32)
        for w, qtf in Counter(ws).items():
            j = vocab[w]
            r, tf = rows[bounds[j]:bounds[j + 1]], vals[bounds[j]:bounds[j + 1]]
            df = len(r)
            if not df:
                continue
            idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
            score[r] += qtf * idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl[r] / avg))
        top = np.argpartition(-score, CANDIDATES)[:CANDIDATES]
        top = top[np.argsort(-score[top])]
        out[k] = [(int(p), float(score[p])) for p in top if score[p] > 0]
    return out, n_docs


def fetch_docs(coll: Path, pids: set[int]) -> dict[int, str]:
    out = {}
    with open(coll, encoding="utf-8") as f:
        for line in f:
            pid, _, text = line.rstrip("\n").partition("\t")
            if int(pid) in pids:
                out[int(pid)] = text
    return out


def shingles(t: str, n=5) -> set:
    w = WORD.findall(t.lower())
    return {" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}


def jacc(a: set, b: set) -> float:
    return len(a & b) / max(1, len(a | b))


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=str(HERE / "dataset/work/stage2"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--domains", default=",".join(DOMAINS))
    ap.add_argument("--out", default=str(STAGE), help="folder that gets train/train.jsonl and eval/eval.jsonl")
    args = ap.parse_args()
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(HERE))
    import train                                                   # the tokenizer only; no model, no GPU
    codec = train.Codec()

    stats = defaultdict(Counter)
    arena = defaultdict(set)
    for f in sorted((RAW / "ragqa_drive/complete_pairs").glob("*.json")):
        d = f.name.split("__")[1].split("_")[0]
        arena[d].update(qnorm(e["query"]) for e in json.loads(f.read_text()))
    stage1_eval = [json.loads(l)["question"] for l in open(HERE / "dataset/final/evals/evals.jsonl", encoding="utf-8")]

    rows = []
    for d in args.domains.split(","):
        st = stats[d]
        base = RAW / f"lotte/lotte/{d}/test"
        coll = base / "collection.tsv"
        lq = {t: read_questions(base / f"questions.{t}.tsv") for t in ("forum", "search")}
        lqa = {t: read_qas(base / f"qas.{t}.jsonl") for t in ("forum", "search")}
        ann = [json.loads(l) for l in open(RAW / f"rag-qa-arena/data/annotations_{d}_with_citation.jsonl", encoding="utf-8")]
        st["annotations"] = len(ann)
        cand = []
        for r in ann:
            qtype, idx = r["qid"].split("-")[1], int(r["qid"].split("-")[-1])
            lot_q = lq[qtype].get(idx)
            if lot_q is None or qnorm(lot_q) != qnorm(r["question"]):
                st["drop_question_not_matching_lotte"] += 1
                continue
            rel = set(lqa[qtype][idx])
            gold = [int(g) for g in r["gold_doc_ids"]]
            if not set(gold) <= rel:
                st["gold_not_in_lotte_answer_pids"] += 1          # informational
            text = r["faithful_answer_w_citation"]
            lists = [[int(x) for x in m.group(1).split(",")] for m in CITE_RE.finditer(text)]
            flat = [c for l in lists for c in l]
            if not flat:
                st["drop_no_citation"] += 1
                continue
            cn = r["citation_numbers"]
            # citation_numbers = the first id of every in-text list (2/3 of rows: identical). A list that disagrees
            # means a bracket was misread ("[0, 1]" interval, "[0]" index) or the two annotations differ: dropped.
            if len(lists) != len(cn) or not all(set(b) <= set(a) for a, b in zip(lists, cn)):
                st["drop_citations_disagree_with_citation_numbers"] += 1
                continue
            if BAD_CITE_RE.search(text):
                st["drop_malformed_citation"] += 1
                continue
            if any(c < 1 or c > len(gold) for c in flat):
                st["drop_citation_out_of_range"] += 1
                continue
            question = fix_text(lot_q)                             # LoTTE casing (RobustQA lower-cased its copy)
            cand.append(dict(qid=r["qid"], qtype=qtype, question=question, text=fix_lines(text),
                             gold=gold, cited_idx=sorted(set(flat)), rel=rel))
        st["after_annotation_checks"] = len(cand)

        print(f"[{d}] BM25 over {coll} for {len(cand)} questions", flush=True)
        ranks, n_docs = bm25_rank(coll, {c["qid"]: c["question"] for c in cand}, args.workers)
        st["collection_docs"] = n_docs
        need = {g for c in cand for g in c["gold"]} | {p for v in ranks.values() for p, _ in v}
        docs = {p: fix_text(t) for p, t in fetch_docs(coll, need).items()}

        for c in cand:
            gold_docs = [docs.get(c["gold"][i - 1], "") for i in c["cited_idx"]]
            if any(not g for g in gold_docs):
                st["drop_empty_gold_doc"] += 1
                continue
            if any(non_latin_share(g) > 0.2 for g in gold_docs) or non_latin_share(c["text"]) > 0.2 \
                    or non_latin_share(c["question"]) > 0.2:
                st["drop_not_english"] += 1
                continue
            if any(FILLER_RE.search(g) for g in gold_docs):
                st["drop_cited_doc_is_filler"] += 1                # "No. (These are filler characters to reach the 30 limit.)"
                continue
            c["gold_docs"] = gold_docs
            gsh = [shingles(g) for g in gold_docs]
            dist, dist_sh = [], []
            for p, s in ranks.get(c["qid"], []):
                t = docs.get(p, "")
                if p in c["rel"] or p in c["gold"] or t in gold_docs:
                    st["distractor_skip_relevant"] += 1
                    continue
                if len(WORD.findall(t)) < 8 or non_latin_share(t) > 0.2:
                    st["distractor_skip_short_or_non_english"] += 1
                    continue
                sh = shingles(t)
                if any(jacc(sh, g) > 0.5 for g in gsh) or any(jacc(sh, x) > 0.5 for x in dist_sh):
                    st["distractor_skip_near_copy"] += 1
                    continue
                dist.append((p, t))
                dist_sh.append(sh)
                if len(dist) >= 20:                                 # enough to choose from under the length budget
                    break
            c["dist"] = dist
            c["domain"] = d
            rows.append(c)
        st["after_doc_checks"] = sum(1 for c in rows if c["domain"] == d)

    # ---------------------------------------------------------------- duplicates and split groups
    total = stats["all"]
    keyed = defaultdict(list)
    for c in rows:              # words only; short questions keep their symbols ("what does $@ mean" != "what does !! mean")
        k = qnorm(c["question"])
        keyed[k if len(k.split()) >= 4 else " ".join(c["question"].lower().split()).rstrip(" ?")].append(c)
    uniq = []
    for k, group in keyed.items():
        group.sort(key=lambda c: (qnorm(c["question"]) not in arena[c["domain"]], -len(c["cited_idx"]), c["qid"]))
        uniq.append(group[0])
        total["drop_exact_duplicate_question"] += len(group) - 1
    rows = uniq

    sets = [set(stem(w) for w in toks(c["question"])) for c in rows]
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    inv = defaultdict(list)
    for i, s in enumerate(sets):
        for w in s:
            inv[w].append(i)
    near_pairs = []
    for i, s in enumerate(sets):
        seen = set()
        for w in s:
            if len(inv[w]) > 400:
                continue
            for j in inv[w]:
                if j > i and j not in seen:
                    seen.add(j)
                    if s and sets[j] and len(s & sets[j]) / len(s | sets[j]) >= 0.7:
                        near_pairs.append((i, j))
                        parent[find(i)] = find(j)
    total["near_duplicate_question_pairs"] = len(near_pairs)
    by_doc = defaultdict(list)                                     # rows that share a gold document stay together
    for i, c in enumerate(rows):
        for g in c["gold"]:
            by_doc[(c["domain"], g)].append(i)
    shared = 0
    for members in by_doc.values():
        for j in members[1:]:
            if find(j) != find(members[0]):
                shared += 1
                parent[find(j)] = find(members[0])
    total["rows_joined_by_shared_gold_doc"] = shared
    (work / "near_pairs.json").write_text(json.dumps([(rows[i]["qid"], rows[i]["question"], rows[j]["qid"],
                                                       rows[j]["question"]) for i, j in near_pairs], indent=0))

    s1 = [set(stem(w) for w in toks(q)) for q in stage1_eval]
    s1_exact = {qnorm(q) for q in stage1_eval}
    s1_hits = []
    for i, s in enumerate(sets):
        if qnorm(rows[i]["question"]) in s1_exact or any(s and t and len(s & t) / len(s | t) >= 0.7 for t in s1):
            s1_hits.append(rows[i]["qid"])
    total["overlap_with_stage1_eval"] = len(s1_hits)
    s1_hits = set(s1_hits)

    in_eval = defaultdict(bool)
    for i, c in enumerate(rows):
        if qnorm(c["question"]) in arena[c["domain"]]:
            in_eval[find(i)] = True
    total["arena_queries_found"] = sum(1 for c in rows if qnorm(c["question"]) in arena[c["domain"]])

    side_gold = {"train": set(), "eval": set()}                    # no distractor may be a gold doc of the other split
    for i, c in enumerate(rows):
        side_gold["eval" if in_eval[find(i)] else "train"].update((c["domain"], g) for g in c["gold"])

    # ---------------------------------------------------------------- build rows
    out = {"train": [], "eval": []}
    lens = {"source": [], "target": [], "target_all": []}
    support_log = []
    attrib = []
    for i, c in enumerate(rows):
        d = c["domain"]
        st = stats[d]
        if c["qid"] in s1_hits:
            st["drop_overlap_stage1_eval"] += 1
            continue
        rid = f"lfrqa:{d}:{c['qid']}"
        rng = random.Random(f"{SEED}:{rid}")
        n_gold = len(c["gold_docs"])
        want = max(1, TARGET_CHUNKS - n_gold)
        golds, gold_of, gold_pid = [], {}, []                      # identical cited documents (SE re-posts) -> one chunk
        for k, t in enumerate(c["gold_docs"]):
            same = next((j for j, g in enumerate(golds) if g["text"] == t), None)
            if same is None:
                same = len(golds)
                golds.append({"title": "", "text": t})
                gold_pid.append(c["gold"][c["cited_idx"][k] - 1])
            else:
                st["merged_identical_cited_docs"] += 1
            gold_of[c["cited_idx"][k]] = same
        gold_tok = sum(len(codec.enc(f"[0] {g['text']}")) + 2 for g in golds)
        q_tok = len(codec.enc(c["question"])) + 4
        if gold_tok + q_tok > MAX_SOURCE:
            st["drop_source_too_long_gold_alone"] += 1
            continue
        budget = MAX_SOURCE - gold_tok - q_tok - 32                # margin: chunk numbers, frame tokens
        split = "eval" if in_eval[find(i)] else "train"
        other = side_gold["train" if split == "eval" else "eval"]
        # likely false negatives: a distractor (another thread's answer) that covers a cited sentence of the answer as
        # well as the cited document does (>= 60% of its content words beyond the question's) would be a correct
        # citation the target leaves out, so it is skipped
        qw = {stem(w) for w in toks(c["question"])}
        gw = {idx: {stem(w) for w in toks(t)} for idx, t in zip(c["cited_idx"], c["gold_docs"])}
        seg_need = []
        for m_prev, m in zip([None] + list(CITE_RE.finditer(c["text"]))[:-1], CITE_RE.finditer(c["text"])):
            seg = c["text"][(m_prev.end() if m_prev else 0):m.start()]
            ws = {stem(w) for w in toks(seg)} - qw
            if len(ws) >= 4:
                ids = [int(x) for x in m.group(1).split(",")]
                seg_need.append((ws, max(len(ws & gw[i]) / len(ws) for i in ids)))
        picked, picked_pid, skipped_long = [], [], 0
        for p, t in c["dist"]:
            if len(picked) >= want:
                break
            if (d, p) in other:
                st["distractor_skip_gold_of_other_split"] += 1
                continue
            tw = {stem(w) for w in toks(t)}
            if any(len(ws & tw) / len(ws) >= max(0.6, g) for ws, g in seg_need):
                st["distractor_skip_covers_a_cited_sentence"] += 1
                continue
            n = len(codec.enc(f"[00] {t}")) + 2
            if n > budget:
                skipped_long += 1
                continue
            picked.append({"title": "", "text": t})
            picked_pid.append(p)
            budget -= n
        st["distractor_skipped_for_length"] += skipped_long
        st[f"distractors_{len(picked)}"] += 1
        chunks = [("g", k, g) for k, g in enumerate(golds)] + [("d", k, x) for k, x in enumerate(picked)]
        rng.shuffle(chunks)
        num = {k: n for n, (kind, k, _) in enumerate(chunks, 1) if kind == "g"}
        pos = {idx: num[k] for idx, k in gold_of.items()}          # LFRQA gold index -> our chunk number
        target, segs = build_target(c["text"], pos)
        if not target or not CITE_RE.search(target):
            st["drop_empty_target"] += 1
            continue
        # support: content words of each cited segment found in its cited chunks
        chunk_words = {n: {stem(w) for w in toks(x[2]["text"])} for n, x in enumerate(chunks, 1)}
        seg_support = []
        for seg, ids in segs:
            ws = {stem(w) for w in toks(CITE_RE.sub(" ", seg))}
            if ids and ws:
                have = set().union(*(chunk_words[n] for n in ids))
                seg_support.append(len(ws & have) / len(ws))
        min_sup = min(seg_support) if seg_support else 0.0
        answer = re.sub(r"\s+([.,;:!?])", r"\1", re.sub(r"\s*\[\d+\]", "", target)).strip()
        row = {"id": rid, "source": f"lfrqa_{d}", "kind": "answer", "history": [], "question": c["question"],
               "chunks": [x[2] for x in chunks], "cited": sorted(pos.values()), "target": target, "answer": answer,
               "answer_kind": "free", "short_answers": []}
        src_len, tgt_len = len(codec.source(row)), len(codec.target(row))
        lens["target_all"].append(tgt_len)
        support_log.append({"id": rid, "min_support": round(min_sup, 3), "segments": len(seg_support),
                            "target_tokens": tgt_len})
        if src_len > MAX_SOURCE:
            st["drop_source_over_2048"] += 1
            continue
        if tgt_len > MAX_TARGET:
            st["drop_target_over_512"] += 1
            continue
        out[split].append(row)
        attrib.append({"id": rid, "chunks": [{"n": n, "pid": gold_pid[k] if kind == "g" else picked_pid[k],
                                              "cited": kind == "g"} for n, (kind, k, _) in enumerate(chunks, 1)]})
        lens["source"].append(src_len)
        lens["target"].append(tgt_len)
        st[f"written_{split}"] += 1

    for split, rs in out.items():
        rs.sort(key=lambda r: r["id"])
        random.Random(SEED).shuffle(rs)
        path = Path(args.out) / split / f"{split}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # attribution (CC BY-SA): LoTTE metadata.jsonl maps every collection pid to its Stack Exchange answer URL + author
    need = defaultdict(set)
    for a in attrib:
        for ch in a["chunks"]:
            need[a["id"].split(":")[1]].add(ch["pid"])
    meta = {}
    for d, pids in need.items():
        with open(RAW / f"lotte/lotte/{d}/test/metadata.jsonl", encoding="utf-8") as f:
            for line in f:
                m = json.loads(line)
                for pid, url, au in zip(m["post_ids"], m["post_urls"], m["post_authors"]):
                    if pid in pids:
                        meta[(d, pid)] = {"url": "https://" + url, "author": au, "site": m["dataset"]}
    with open(work / "attribution.jsonl", "w", encoding="utf-8") as f:
        for a in attrib:
            d = a["id"].split(":")[1]
            for ch in a["chunks"]:
                ch.update(meta.get((d, ch["pid"]), {"url": None, "author": None, "site": None}))
            f.write(json.dumps(a, ensure_ascii=False) + "\n")
    stats["all"]["attribution_chunks_without_metadata"] = sum(1 for a in attrib for ch in a["chunks"] if not ch["url"])
    (work / "support.jsonl").write_text("\n".join(json.dumps(x) for x in support_log) + "\n")
    (work / "lengths.json").write_text(json.dumps(lens))
    stats["all"].update(_COUNTS)
    (work / "stats.json").write_text(json.dumps({k: dict(v) for k, v in stats.items()}, indent=1))
    print(json.dumps({k: dict(v) for k, v in stats.items()}, indent=1))


if __name__ == "__main__":
    main()
