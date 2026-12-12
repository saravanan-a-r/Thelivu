"""
Synthetic enterprise questions whose answer is spread over several chunks of one document.

    # 1. windows + question prompts -> teacher writes questions (GPU, vLLM)
    /root/venv_addsmiley/bin/python -I adapter/answering_adapter/prep/stage3/synth.py ask --n 12000
    # 2. rows: window chunks + retrieved distractors, ready for teach.py (CPU)
    /root/venv/bin/python -I adapter/answering_adapter/prep/stage3/synth.py rows

ask: from dataset/stage_3/docs/chunks.jsonl, windows of 2-5 consecutive chunks of one page (shares per corpus below);
the teacher (Qwen3-30B-A3B) writes ONE question a user of that product or service would really ask, which needs facts
from at least two of the window chunks, in an assigned style (how-to, troubleshooting, conditions, comparison, what
happens if, limits / values, yes-no with reason, follow-up in a conversation); or SKIP when the chunks do not allow
one. Output dataset/stage_3/synth/questions.jsonl.
rows: each question becomes a candidate row: the window chunks + distractors (TF-IDF top chunks of other pages of
the same corpus, and 0-2 other chunks of the same page) for 5-8 chunks in random order, gold = the window chunks.
"conversation" questions get a short synthetic history (the previous question, written by the teacher). 10% of the
rows also get a no_gold twin (window removed, more distractors) for the unanswerable case. The answers are written
by teach.py like every other stage-3 row; build keeps a synthetic answer only if it cites at least two gold chunks.
Split: pages are assigned to train / eval by a hash of the page (5% eval), so no eval page is seen in training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
DOCS = HERE / "dataset/stage_3/docs/chunks.jsonl"
OUT = HERE / "dataset/stage_3/synth"
SEED = 20261209
SHARE = {"azure": 0.45, "k8s": 0.30, "md2d": 0.25}
STYLES = [
    ("how-to", "a 'How do I ...?' question whose answer is a sequence of steps or settings"),
    ("troubleshooting", "a problem the user hit ('I get error X when ...', 'Why does ... fail?') and wants fixed"),
    ("conditions", "a question about requirements, eligibility, prerequisites or when something applies"),
    ("comparison", "a question asking the difference between two options, modes or features described in the chunks"),
    ("what-if", "a 'What happens if ...?' or 'What happens when ...?' question"),
    ("limits", "a question about limits, defaults, values, durations or supported versions, and what they mean for the user"),
    ("yes-no", "a yes/no question ('Can I ...?', 'Is it possible to ...?') whose full answer needs an explanation"),
    ("conversation", "a follow-up question in a conversation: also write the user's previous question"),
]
NEGATIVE = ("yes-no-negative", "a yes/no question ('Can I ...?', 'Is it possible to ...?', 'Does ... support ...?') whose "
            "correct answer, according to the excerpts, is NO: something that is not supported, not allowed, not possible, "
            "or only possible under a condition; the full answer needs the explanation")
PROCEDURE = ("how-to-split", "a 'How do I ...?' question whose answer is the COMPLETE procedure: its numbered steps "
             "continue from one excerpt into the next, so the answer needs every excerpt that holds a step")
STEP_LINE = re.compile(r"^\s*\d+\.\s", re.M)
TABLE = ("table-row", "a question about ONE specific row of the table or list of settings in the excerpts (what a named "
         "setting or option does, its scope, its default or limit), or one that contrasts TWO named rows (which one to use "
         "when, how their scope or effect differs); use the exact names from the excerpts; never mix up neighbouring rows")
TABLE_ROW = re.compile(r"^[^|\n]{2,80} \| [^\n]+$", re.M)
FACT = ("fact-in-procedure", "a short question about ONE specific fact stated in the excerpts: a number, limit, default, "
        "duration, name, permission or condition ('How many ... can I ...?', 'What is the maximum ...?', 'Which ... do I "
        "need?', 'How long ...?'); NOT a how-to question: the answer is that fact in one or two sentences, not the steps")
PREMISE = ("false-premise", "a question that ASSUMES something the excerpts contradict: take a property that the excerpts "
           "state for ONE named setting, option, plan or feature (its scope, default, limit, requirement or effect) and ask, "
           "as if it were true, whether it holds for a DIFFERENT named one that the excerpts describe differently (e.g. 'Is the "
           "30-day trial also available on the Basic plan?' when the excerpts give the trial only to the Premium plan; use "
           "the excerpts' own names and properties, never this example's words); or ask a yes/no question built on a wrong "
           "detail; the correct answer must say No and correct the assumption")
FACT_HINT = re.compile(r"\b\d+\b|\b(maximum|minimum|limit|default|up to|at most|at least|requires?|only)\b", re.I)
NEGATION = re.compile(r"\b(not supported|isn't supported|can't|cannot|can not|isn't|aren't|doesn't|don't|not allowed|"
                      r"not available|unsupported|only if|only when|must not|never)\b", re.I)

ASK_SYSTEM = """You create evaluation questions for a company's internal help assistant. You get a few consecutive excerpts from one product or service document. Write ONE question that a real user (an employee, an administrator or a customer) would type into a help chat about this product.

Requirements:
- The question must be fully answerable from the excerpts, and answering it well must need information from at least TWO different excerpts.
- Use the user's own words, as people really ask: short and natural, sometimes informal, no excerpt numbers, never "according to the document".
- Do not copy a heading as the question. Do not ask about trivia (author, dates of the page, file names of images).
- Follow the requested question style.

Reply with one JSON object and nothing else:
{"question": "...", "needs": [excerpt numbers needed], "previous_question": "..." (only for the conversation style, otherwise "")}
If the excerpts cannot support such a question (navigation lists, tables of contents, unrelated fragments), reply {"skip": true}."""


def page_split(page: str) -> str:
    return "eval" if int(hashlib.sha256(page.encode()).hexdigest(), 16) % 100 < 5 else "train"


def load_pages():
    pages = defaultdict(list)
    for l in open(DOCS, encoding="utf-8"):
        c = json.loads(l)
        pages[c["page"]].append(c)
    for p in pages.values():
        p.sort(key=lambda c: c["pos"])
    return pages


def windows(pages, n, rng):
    by_corpus = defaultdict(list)
    for page, cs in pages.items():
        by_corpus[cs[0]["corpus"].split("_")[0]].append(page)
    out = []
    for corpus, share in SHARE.items():
        want = int(n * share)
        plist = by_corpus[corpus]
        per_page = max(1, want // len(plist) + 1)
        picked = []
        for page in plist:
            cs = pages[page]
            for _ in range(per_page):
                k = rng.randint(2, min(5, len(cs)))
                s = rng.randrange(0, len(cs) - k + 1)
                picked.append((page, s, k))
        rng.shuffle(picked)
        seen = set()
        for page, s, k in picked:
            if (page, s) in seen:
                continue
            seen.add((page, s))
            out.append({"page": page, "start": s, "len": k, "corpus": corpus, "split": page_split(page),
                        "style": rng.choice(STYLES)[0]})
            if len([o for o in out if o["corpus"] == corpus]) >= want:
                break
    return out


def suffix(a):
    """File-name part of a question set: questions.jsonl / questions_negative.jsonl / questions_procedure.jsonl."""
    return ("_negative" if a.negative else "_procedure" if a.procedure else "_table" if a.table else "_fact" if a.fact
            else "_premise" if a.premise else "")


def ask(a):
    """--negative: only windows that state a limitation (NEGATION), all with the yes-no-negative style; written to
    questions_negative.jsonl. The first stage-3 data answered doc yes/no questions "Yes" 632 times and "No" 38 times,
    and the adapters learned to open with "Yes" even when the passage says no ("Yes, you can't delete ...")."""
    rng = random.Random(SEED + (7 if a.negative else 11 if a.procedure else 13 if a.table else 17 if a.fact else 19 if a.premise else 0))
    pages = load_pages()
    style = dict(STYLES + [NEGATIVE, PROCEDURE, TABLE, FACT, PREMISE])
    if a.premise:                                              # half settings tables, half any window
        tab = [w for w in windows(pages, a.n * 8, rng)
               if sum(len(TABLE_ROW.findall(c["text"])) for c in pages[w["page"]][w["start"]:w["start"] + w["len"]]) >= 4]
        ws = tab[:a.n // 2] + windows(pages, a.n - min(len(tab), a.n // 2), rng)
        for w in ws:
            w["style"] = PREMISE[0]
    elif a.fact:                                                 # a step chunk + a stated value in the window
        ws = [w for w in windows(pages, a.n * 8, rng)
              if any(STEP_LINE.search(c["text"]) for c in pages[w["page"]][w["start"]:w["start"] + w["len"]])
              and FACT_HINT.search(" ".join(c["text"] for c in pages[w["page"]][w["start"]:w["start"] + w["len"]]))][:a.n]
        for w in ws:
            w["style"] = FACT[0]
    elif a.table:                                              # >= 4 table rows ("name | description") in the window
        ws = [w for w in windows(pages, a.n * 8, rng)
              if sum(len(TABLE_ROW.findall(c["text"])) for c in pages[w["page"]][w["start"]:w["start"] + w["len"]]) >= 4][:a.n]
        for w in ws:
            w["style"] = TABLE[0]
    elif a.procedure:                                          # >= 2 window chunks hold numbered steps
        ws = [w for w in windows(pages, a.n * 8, rng)
              if sum(bool(STEP_LINE.search(c["text"])) for c in pages[w["page"]][w["start"]:w["start"] + w["len"]]) >= 2][:a.n]
        for w in ws:
            w["style"] = PROCEDURE[0]
    elif a.negative:
        ws = [w for w in windows(pages, a.n * 4, rng)
              if NEGATION.search(" ".join(c["text"] for c in pages[w["page"]][w["start"]:w["start"] + w["len"]]))][:a.n]
        for w in ws:
            w["style"] = NEGATIVE[0]
    else:
        ws = windows(pages, a.n, rng)
    convs = []
    for w in ws:
        cs = pages[w["page"]][w["start"]:w["start"] + w["len"]]
        if sum(len(c["text"]) for c in cs) > 8000:
            cs = []                                         # never happens after docs.py's size cap; kept as a guard
        ex = "\n\n".join(f"Excerpt {i}: {c['title']}\n{c['text']}" for i, c in enumerate(cs, 1))
        convs.append([{"role": "system", "content": ASK_SYSTEM},
                      {"role": "user", "content": f"Question style: {w['style']} — {style[w['style']]}.\n\n{ex}"}])
    from vllm import LLM, SamplingParams
    llm = LLM(model="Qwen/Qwen3-30B-A3B-GPTQ-Int4", dtype="float16", max_model_len=6144, gpu_memory_utilization=0.80,
              enable_prefix_caching=True, max_num_seqs=128)
    keep = [i for i, c in enumerate(convs) if "Excerpt 1:" in c[1]["content"]]
    ws, convs = [ws[i] for i in keep], [convs[i] for i in keep]
    res = llm.chat(convs, SamplingParams(temperature=0.8, top_p=0.9, top_k=20, max_tokens=300, seed=SEED),
                   chat_template_kwargs={"enable_thinking": False})
    OUT.mkdir(parents=True, exist_ok=True)
    kept = 0
    with open(OUT / f"questions{suffix(a)}.jsonl", "w", encoding="utf-8") as f:
        for w, r in zip(ws, res):
            t = r.outputs[0].text
            m = re.search(r"\{.*\}", t, re.S)
            try:
                j = json.loads(m.group(0)) if m else {}
            except ValueError:
                j = {}
            if j.get("skip") or not isinstance(j.get("question"), str) or len(j["question"].split()) < 3:
                continue
            needs = [x for x in j.get("needs", []) if isinstance(x, int) and 1 <= x <= w["len"]]
            if len(set(needs)) < (1 if (a.negative or a.table or a.fact or a.premise) else 2):
                continue
            w.update(question=j["question"].strip(), needs=sorted(set(needs)),
                     previous=(j.get("previous_question") or "").strip() if w["style"] == "conversation" else "")
            f.write(json.dumps(w, ensure_ascii=False) + "\n")
            kept += 1
    print("windows", len(ws), "questions kept", kept)


def rows(a):
    """--contrast (with the procedure questions): the distractors are numbered-step chunks of OTHER pages close to the
    question (TF-IDF), so a similar but different procedure stands next to the right one; written to
    rows_contrast_<split>.jsonl. The adapter trained on stage3g merged two procedures into one answer (Salesforce
    sf00: the "Add Multiple Users" steps followed by the "New User" steps), and 75 of its 394 procedure answers had
    cited chunks outside the gold window."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    rng = random.Random(SEED + (5 if a.contrast else 1))
    pages = load_pages()
    allc = [c for cs in pages.values() for c in cs]
    vec = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=2, max_df=0.3)
    M = vec.fit_transform([c["title"] + " " + c["text"] for c in allc])
    qs = [json.loads(l) for l in open(OUT / f"questions{'_procedure' if a.contrast else suffix(a)}.jsonl", encoding="utf-8")]
    Q = vec.transform([q["question"] for q in qs])
    S = (Q @ M.T).tocsr()
    out = {"train": [], "eval": []}
    for qi, q in enumerate(qs):
        cs = pages[q["page"]]
        win = cs[q["start"]:q["start"] + q["len"]]
        win_keys = {(c["page"], c["pos"]) for c in win}
        row_s = S.getrow(qi)
        order = row_s.indices[(-row_s.data).argsort()]
        same, other = [], []
        for i in order[:200]:
            c = allc[i]
            if (c["page"], c["pos"]) in win_keys or c["corpus"].split("_")[0] != q["corpus"]:
                continue
            if c["page"] == q["page"]:
                if abs(c["pos"] - q["start"]) > 1 and abs(c["pos"] - (q["start"] + q["len"] - 1)) > 1:
                    same.append(c)
            elif page_split(c["page"]) == q["split"] and (not a.contrast or STEP_LINE.search(c["text"])):
                other.append(c)
        total = rng.randint(max(5, q["len"] + 2), 8)
        dis = same[:rng.randint(0, 2)]
        dis += other[:max(0, total - q["len"] - len(dis))]
        chunks = [(c, True) for c in win] + [(c, False) for c in dis]
        rng.shuffle(chunks)
        if a.contrast and len(other) < 2:
            continue
        prefix = ("synthpc" if a.contrast else "synthneg" if a.negative else "synthproc" if a.procedure else "synthtab"
                  if a.table else "synthfact" if a.fact else "synthprem" if a.premise else "synth")
        row = {"id": f"{prefix}:{qi}", "source": f"synth_{q['corpus']}", "split": q["split"], "style": q["style"],
               "history": ([{"role": "user", "text": q["previous"]}] if q["previous"] else []),
               "question": q["question"], "chunks": [{"title": c["title"], "text": c["text"]} for c, _ in chunks],
               "gold": [k for k, (_, g) in enumerate(chunks, 1) if g], "kind": "tbd", "variant": "plain",
               "attribution": sorted({c["page"] for c, _ in chunks})}
        out[q["split"]].append(row)
        if rng.random() < 0.10 and q["split"] == "train" and not (a.negative or a.procedure or a.table or a.fact or a.contrast
                                                               or a.premise):
            more = other[len(dis):len(dis) + q["len"]]
            nog = [c for c, g in chunks if not g] + more
            rng.shuffle(nog)
            if len(nog) >= 4:
                out["train"].append(dict(row, id=row["id"] + "#no_gold", variant="no_gold", gold=[],
                                         chunks=[{"title": c["title"], "text": c["text"]} for c in nog]))
    for split, rs in out.items():
        with open(OUT / f"rows{'_contrast' if a.contrast else suffix(a)}_{split}.jsonl", "w", encoding="utf-8") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(split, len(rs))


def nogold(a):
    """Hard unanswerable rows: a training question with 5-7 chunks retrieved for it from OTHER pages of the same
    corpus (same product, close topic), leaving out any chunk whose TF-IDF similarity to the question's gold window
    is above --max-sim. The teacher then decides; build keeps only its IDK replies. The first stage-3 model invented
    answers to such questions ("Dreamforce is on April 25th"): the plain no_gold twins (window removed, same-page
    chunks kept) mostly still held the answer, so they gave the model almost no document-style IDK practice."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    rng = random.Random(SEED + 2)
    pages = load_pages()
    allc = [c for cs in pages.values() for c in cs]
    vec = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=2, max_df=0.3)
    M = vec.fit_transform([c["title"] + " " + c["text"] for c in allc])
    qs = [(qi, json.loads(l)) for qi, l in enumerate(open(OUT / "questions.jsonl", encoding="utf-8"))]
    qs = [x for x in qs if x[1]["split"] == "train"]
    rng.shuffle(qs)
    qs = qs[:a.n]
    S = (vec.transform([q["question"] for _, q in qs]) @ M.T).tocsr()
    W = vec.transform([" ".join(c["title"] + " " + c["text"] for c in pages[q["page"]][q["start"]:q["start"] + q["len"]])
                       for _, q in qs])
    out = []
    for k, (qi, q) in enumerate(qs):
        row_s = S.getrow(k)
        order = row_s.indices[(-row_s.data).argsort()][:300]
        cand = [i for i in order if allc[i]["page"] != q["page"] and allc[i]["corpus"].split("_")[0] == q["corpus"]
                and page_split(allc[i]["page"]) == "train"]
        if not cand:
            continue
        sim = (M[cand] @ W.getrow(k).T).toarray().ravel()
        keep = [i for i, s in zip(cand, sim) if s <= a.max_sim][:rng.randint(5, 7)]
        if len(keep) < 4:
            continue
        rng.shuffle(keep)
        out.append({"id": f"synth:{qi}#hard#no_gold", "source": f"synth_{q['corpus']}", "split": "train",
                    "style": q["style"], "history": ([{"role": "user", "text": q["previous"]}] if q["previous"] else []),
                    "question": q["question"], "chunks": [{"title": allc[i]["title"], "text": allc[i]["text"]} for i in keep],
                    "gold": [], "kind": "tbd", "variant": "no_gold", "attribution": sorted({allc[i]["page"] for i in keep})})
    with open(OUT / "rows_hard_nogold.jsonl", "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("hard no_gold rows", len(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["ask", "rows", "nogold"])
    ap.add_argument("--n", type=int, default=12000)
    ap.add_argument("--negative", action="store_true", help="ask/rows: yes/no questions whose answer is No")
    ap.add_argument("--procedure", action="store_true", help="ask/rows: how-to questions whose steps span >= 2 chunks")
    ap.add_argument("--table", action="store_true", help="ask/rows: questions about one row / two rows of a settings table")
    ap.add_argument("--fact", action="store_true", help="ask/rows: short fact questions on windows that hold steps")
    ap.add_argument("--premise", action="store_true",
                    help="ask/rows: questions built on a wrong assumption (often a neighbouring row's property); answer No")
    ap.add_argument("--contrast", action="store_true",
                    help="rows: the procedure questions with numbered-step distractors from other pages")
    ap.add_argument("--max-sim", type=float, default=0.25, help="nogold: max TF-IDF similarity of a chunk to the gold window")
    a = ap.parse_args()
    {"ask": ask, "rows": rows, "nogold": nogold}[a.cmd](a)
