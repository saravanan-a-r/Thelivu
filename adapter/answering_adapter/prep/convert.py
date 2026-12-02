"""
Converts each downloaded source to the common record (common.py), one process per source.

    /root/venv/bin/python -I adapter/answering_adapter/prep/convert.py            # every source below
    /root/venv/bin/python -I adapter/answering_adapter/prep/convert.py squad_v2   # one source

Held-out split = the source's official validation/dev split (its test split only where it has answers).
Sources not converted, and why:
  squad (v1)          its training questions are inside squad_v2
  doc2dial            86% of its utterances are inside multidoc2dial
  glaive_rag_v1       dropped by decision: half the answers may use outside knowledge
  rag_instruct        dropped by decision: GPT-4 generated, weakly grounded rows
  ragbench/msmarco    MS MARCO passages are non-commercial
  oasst1, natural_questions_st, pubmedqa, quality, narrativeqa, asqa   waiting for a decision (see the report)
"""
from __future__ import annotations

import ast
import glob
import hashlib
import json
import re
import sys
from multiprocessing import Pool

import pyarrow.parquet as pq

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import DATASET, Writer, clean, licences, record  # noqa: E402

LIC = licences()
REFUSAL = re.compile(r"(does not|doesn't|do not|did not) (provide|contain|mention|include|specify|state|say|give)|"
                     r"not (directly )?(relevant|mentioned|provided|specified|stated|available)|no (specific )?information|"
                     r"cannot (be )?(determine|answer|provide)|unable to (determine|answer|provide)|insufficient information",
                     re.I)


def rows(pattern):
    for path in sorted(glob.glob(str(DATASET / pattern), recursive=True)):
        yield from pq.read_table(path).to_pylist()


def contains(passage, answer):
    return clean(answer).lower() in clean(passage).lower()


def literal(value):
    return ast.literal_eval(value) if isinstance(value, str) else value


def yesno_kind(answer):
    return "yesno" if clean(answer).lower() in ("yes", "no") else "span"


# ---------------------------------------------------------------- single passage, extractive

def squad_v2():
    w = Writer("squad_v2")
    for split, name in (("train", "train"), ("heldout", "validation")):
        for r in rows(f"squad_v2/squad_v2/{name}-*.parquet"):
            texts = r["answers"]["text"]
            ans = texts[0] if texts else None
            if ans is not None and not contains(r["context"], ans):
                w.rejected["answer not in passage"] = w.rejected.get("answer not in passage", 0) + 1
                continue
            w.add(record("squad_v2", r["id"], split, r["question"], [{"title": r["title"], "text": r["context"]}],
                         [0], ans, texts, "span", evidence=[ans] if ans else [], licence=LIC["squad_v2"]))
    return w.close()


def quoref():
    w = Writer("quoref")
    for split, name in (("train", "train"), ("heldout", "validation")):
        for r in rows(f"quoref/default/{name}/*.parquet"):
            texts = r["answers"]["text"]
            if not texts or not all(contains(r["context"], t) for t in texts):
                w.rejected["answer not in passage"] = w.rejected.get("answer not in passage", 0) + 1
                continue
            w.add(record("quoref", r["id"], split, r["question"], [{"title": r["title"], "text": r["context"]}],
                         [0], ", ".join(texts), texts, "span", evidence=texts, licence=LIC["quoref"]))
    return w.close()


def boolq():
    w = Writer("boolq")
    for split, name in (("train", "train"), ("heldout", "validation")):
        for i, r in enumerate(rows(f"boolq/data/{name}-*.parquet")):
            w.add(record("boolq", f"{name}-{i}", split, r["question"], [{"title": "", "text": r["passage"]}],
                         [0], "yes" if r["answer"] else "no", (), "yesno", licence=LIC["boolq"]))
    return w.close()


def drop():
    w = Writer("drop")
    for split, name in (("train", "train"), ("heldout", "validation")):
        for r in rows(f"drop/data/{name}-*.parquet"):
            spans, types = r["answers_spans"]["spans"], r["answers_spans"]["types"]
            if not spans:
                w.rejected["no answer"] = w.rejected.get("no answer", 0) + 1
                continue
            numeric = all(t == "number" for t in types)
            # number answers can be computed (not copied), so only non-numbers must appear in the passage
            if not numeric and not all(contains(r["passage"], s) for s in spans):
                w.rejected["answer not in passage"] = w.rejected.get("answer not in passage", 0) + 1
                continue
            w.add(record("drop", r["query_id"], split, r["question"], [{"title": "", "text": r["passage"]}], [0],
                         ", ".join(spans), () if numeric else spans, "number" if numeric else "span",
                         evidence=() if numeric else spans, meta={"section": r["section_id"]}, licence=LIC["drop"]))
    return w.close()


def neural_bridge_rag_12000():
    w = Writer("neural_bridge_rag_12000")
    for split, name in (("train", "train"), ("heldout", "test")):
        for i, r in enumerate(rows(f"neural_bridge_rag_12000/data/{name}-*.parquet")):
            if not r["answer"] or not r["context"]:
                w.rejected["empty"] = w.rejected.get("empty", 0) + 1
                continue
            w.add(record("neural_bridge_rag_12000", f"{name}-{i}", split, r["question"],
                         [{"title": "", "text": r["context"]}], [0], r["answer"], (), "free",
                         meta={"synthetic": "teacher model not stated"}, licence=LIC["neural_bridge_rag_12000"]))
    return w.close()


def dolly15k():
    w = Writer("dolly15k")
    with open(DATASET / "dolly15k/databricks-dolly-15k.jsonl", encoding="utf-8") as handle:
        for i, line in enumerate(handle):
            r = json.loads(line)
            if r["category"] not in ("closed_qa", "information_extraction") or not clean(r["context"]):
                continue                                  # other categories have no passage or are other tasks
            split = "heldout" if int(hashlib.sha256(f"dolly-{i}".encode()).hexdigest(), 16) % 100 < 3 else "train"
            w.add(record("dolly15k", str(i), split, r["instruction"], [{"title": "", "text": r["context"]}], [0],
                         r["response"], (), "free", meta={"category": r["category"]}, licence=LIC["dolly15k"]))
    return w.close()


# ---------------------------------------------------------------- several passages (source's own distractors)

def _multihop(source, pattern_train, pattern_held):
    w = Writer(source)
    for split, pattern in (("train", pattern_train), ("heldout", pattern_held)):
        for r in rows(pattern):
            ctx, sup = literal(r["context"]), literal(r["supporting_facts"])
            passages = [{"title": t, "text": " ".join(s)} for t, s in zip(ctx["title"], ctx["sentences"])]
            titles = list(ctx["title"])
            gold = sorted({titles.index(t) for t in sup["title"] if t in titles})
            evidence = []
            for t, k in zip(sup["title"], sup["sent_id"]):
                if t in titles and k < len(ctx["sentences"][titles.index(t)]):
                    evidence.append(ctx["sentences"][titles.index(t)][k])
            ans = r["answer"]
            if not ans or not gold:
                w.rejected["no answer or no gold"] = w.rejected.get("no answer or no gold", 0) + 1
                continue
            kind = yesno_kind(ans)
            if kind == "span" and not any(contains(passages[g]["text"], ans) for g in gold):
                w.rejected["answer not in gold"] = w.rejected.get("answer not in gold", 0) + 1
                continue
            w.add(record(source, r["id"], split, r["question"], passages, gold, ans,
                         [ans] if kind == "span" else [], kind, evidence=evidence,
                         meta={"type": r.get("type")}, licence=LIC[source]))
    return w.close()


def hotpotqa():
    return _multihop("hotpotqa", "hotpotqa/distractor/train-*.parquet", "hotpotqa/distractor/validation-*.parquet")


def wikimultihop():
    return _multihop("2wikimultihopqa", "2wikimultihopqa/data/train-*.parquet",
                     "2wikimultihopqa/data/validation-*.parquet")


def musique():
    w = Writer("musique")
    for split, name in (("train", "train"), ("heldout", "dev")):
        with open(DATASET / f"musique/musique_ans_v1.0_{name}.jsonl", encoding="utf-8") as handle:
            for line in handle:
                r = json.loads(line)
                paras = r["paragraphs"]
                passages = [{"title": p["title"], "text": p["paragraph_text"]} for p in paras]
                gold = [i for i, p in enumerate(paras) if p["is_supporting"]]
                ans, aliases = r["answer"], [r["answer"]] + list(r.get("answer_aliases") or [])
                if not r.get("answerable", True) or not ans or not gold:
                    w.rejected["no answer or no gold"] = w.rejected.get("no answer or no gold", 0) + 1
                    continue
                kind = yesno_kind(ans)
                if kind == "span" and not any(contains(passages[g]["text"], a) for g in gold for a in aliases):
                    w.rejected["answer not in gold"] = w.rejected.get("answer not in gold", 0) + 1
                    continue
                w.add(record("musique", r["id"], split, r["question"], passages, gold, ans,
                             aliases if kind == "span" else [], kind, licence=LIC["musique"]))
    return w.close()


def triviaqa():
    w = Writer("triviaqa_wikipedia")
    for split, name in (("train", "train"), ("heldout", "validation")):
        for r in rows(f"triviaqa_wikipedia/rc.wikipedia/{name}-*.parquet"):
            pages = r["entity_pages"]
            passages = [{"title": t, "text": c} for t, c in zip(pages["title"], pages["wiki_context"]) if clean(c)]
            aliases = list(dict.fromkeys([r["answer"]["value"]] + list(r["answer"]["aliases"])))
            pattern = re.compile("|".join(r"\b" + re.escape(clean(a).lower()) + r"\b" for a in aliases if clean(a)))
            gold = [i for i, p in enumerate(passages) if pattern.search(clean(p["text"]).lower())]
            if not gold:
                w.rejected["answer not in any page"] = w.rejected.get("answer not in any page", 0) + 1
                continue
            w.add(record("triviaqa_wikipedia", r["question_id"], split, r["question"], passages, gold,
                         r["answer"]["value"], aliases, "span", meta={"distant_supervision": True},
                         licence=LIC["triviaqa_wikipedia"]))
    return w.close()


def techqa():
    w = Writer("techqa")
    notes = json.loads((DATASET / "techqa/TechQA/training_and_dev/training_dev_technotes.json").read_text())

    def note(doc):
        n = notes.get(doc)
        return None if n is None else {"title": n["title"], "text": n["text"]}

    for split, name in (("train", "training_Q_A.json"), ("heldout", "dev_Q_A.json")):
        for r in json.loads((DATASET / f"techqa/TechQA/training_and_dev/{name}").read_text()):
            candidates = [d for d in literal(r["DOC_IDS"]) if d in notes]
            question = clean(r["QUESTION_TITLE"]) + " " + clean(r["QUESTION_TEXT"])
            if r["ANSWERABLE"] == "Y":
                if r["DOCUMENT"] not in notes:
                    w.rejected["gold note missing"] = w.rejected.get("gold note missing", 0) + 1
                    continue
                docs = [r["DOCUMENT"]] + [d for d in candidates if d != r["DOCUMENT"]]
                ans = r["ANSWER"]
                if not contains(notes[r["DOCUMENT"]]["text"], ans):
                    w.rejected["answer not in gold"] = w.rejected.get("answer not in gold", 0) + 1
                    continue
                w.add(record("techqa", r["QUESTION_ID"], split, question, [note(d) for d in docs], [0], ans, (),
                             "span", evidence=[ans], licence=LIC["techqa"]))
            else:
                if not candidates:
                    w.rejected["no candidate notes"] = w.rejected.get("no candidate notes", 0) + 1
                    continue
                w.add(record("techqa", r["QUESTION_ID"], split, question, [note(d) for d in candidates], [], None,
                             licence=LIC["techqa"]))
    return w.close()


def qasper():
    w = Writer("qasper")
    for split, name in (("train", "train"), ("heldout", "validation"), ("heldout", "test")):
        for r in rows(f"qasper/qasper/{name}/*.parquet"):
            passages = [{"title": "Abstract", "text": r["abstract"]}]
            for section, paras in zip(r["full_text"]["section_name"], r["full_text"]["paragraphs"]):
                passages += [{"title": section or "", "text": p} for p in paras if clean(p)]
            texts = [clean(p["text"]) for p in passages]
            qas = r["qas"]
            for q, qid, answers in zip(qas["question"], qas["question_id"], qas["answers"]):
                given = answers["answer"]
                if not given:
                    continue
                unans = [a["unanswerable"] for a in given]
                if len(set(unans)) > 1:                    # annotators disagree on whether it is answerable
                    w.rejected["annotators disagree"] = w.rejected.get("annotators disagree", 0) + 1
                    continue
                a = given[0]
                if a["unanswerable"]:
                    w.add(record("qasper", qid, split, q, passages, [], None, licence=LIC["qasper"]))
                    continue
                if a["yes_no"] is not None:
                    ans, kind, short = ("yes" if a["yes_no"] else "no"), "yesno", []
                elif a["extractive_spans"]:
                    ans, kind, short = "; ".join(a["extractive_spans"]), "span", list(a["extractive_spans"])
                elif clean(a["free_form_answer"]):
                    ans, kind, short = a["free_form_answer"], "free", []
                else:
                    w.rejected["empty answer"] = w.rejected.get("empty answer", 0) + 1
                    continue
                evidence = [e for e in a["evidence"] if clean(e) and not e.startswith("FLOAT SELECTED")]
                gold = sorted({i for e in evidence for i, t in enumerate(texts) if clean(e) and clean(e) in t})
                if not gold:
                    w.rejected["evidence not found in paper"] = w.rejected.get("evidence not found in paper", 0) + 1
                    continue
                w.add(record("qasper", qid, split, q, passages, gold, ans, short, kind, evidence=evidence,
                             licence=LIC["qasper"]))
    return w.close()


# ---------------------------------------------------------------- conversations

def quac():
    w = Writer("quac")
    refusal = "I don't know."                       # what an earlier unanswered turn looks like in the history
    for split, name in (("train", "train"), ("heldout", "validation")):
        for r in rows(f"quac/plain_text/{name}/*.parquet"):
            context = re.sub(r"\s*CANNOTANSWER\s*$", "", r["context"])
            passage = [{"title": f"{r['wikipedia_page_title']} - {r['section_title']}", "text": context}]
            history = []
            for k, (tid, q, texts) in enumerate(zip(r["turn_ids"], r["questions"], r["answers"]["texts"])):
                ans = texts[0] if texts else "CANNOTANSWER"
                ok = ans != "CANNOTANSWER"
                if ok and not contains(context, ans):
                    w.rejected["answer not in passage"] = w.rejected.get("answer not in passage", 0) + 1
                else:
                    w.add(record("quac", tid, split, q, passage, [0], ans if ok else None, [ans] if ok else [],
                                 "span", history=list(history), evidence=[ans] if ok else [],
                                 meta={"yesno": r["yesnos"][k]}, licence=LIC["quac"]))
                history += [{"role": "user", "text": q}, {"role": "assistant", "text": ans if ok else refusal}]
    return w.close()


def multidoc2dial():
    w = Writer("multidoc2dial")
    docs = {}
    for r in rows("multidoc2dial/document_domain/*/*.parquet"):
        spans = {s["id_sp"]: s["text_sp"] for s in literal(r["spans"])}
        docs[r["doc_id"]] = {"title": r["title"].split("#")[0], "text": r["doc_text"], "spans": spans}
    for split, name in (("train", "train"), ("heldout", "validation")):
        for r in rows(f"multidoc2dial/dialogue_domain/{name}/*.parquet"):
            turns = literal(r["turns"])
            for k, t in enumerate(turns):
                if t["role"] != "agent" or k == 0 or turns[k - 1]["role"] != "user":
                    continue
                refs = [x for x in t["references"] if x["doc_id"] in docs]
                history = [{"role": "user" if p["role"] == "user" else "assistant", "text": p["utterance"]}
                           for p in turns[:k - 1]]
                question = turns[k - 1]["utterance"]
                user_refs = [x for x in turns[k - 1]["references"] if x["doc_id"] in docs]
                if t["da"].startswith("respond_solution") and refs:
                    doc_ids = list(dict.fromkeys(x["doc_id"] for x in refs))
                    passages = [{"title": docs[d]["title"], "text": docs[d]["text"]} for d in doc_ids]
                    evidence = [docs[x["doc_id"]]["spans"][x["id_sp"]] for x in refs if x["id_sp"] in docs[x["doc_id"]]["spans"]]
                    w.add(record("multidoc2dial", f"{r['dial_id']}-{t['turn_id']}", split, question, passages,
                                 range(len(passages)), t["utterance"], (), "free", history=history,
                                 evidence=evidence, meta={"domain": r["domain"], "da": t["da"]},
                                 licence=LIC["multidoc2dial"]))
                elif t["da"] == "respond_no_solution" and turns[k - 1]["da"].startswith("query") and user_refs:
                    # only a real question the documents cannot answer; "no solution" after "ok thanks" is not one
                    # the agent says the document has no answer: a natural "I don't know" case
                    doc_ids = list(dict.fromkeys(x["doc_id"] for x in user_refs))
                    passages = [{"title": docs[d]["title"], "text": docs[d]["text"]} for d in doc_ids]
                    w.add(record("multidoc2dial", f"{r['dial_id']}-{t['turn_id']}", split, question, passages,
                                 [], None, history=history, meta={"domain": r["domain"], "da": t["da"],
                                                                  "agent_reply": t["utterance"]},
                                 licence=LIC["multidoc2dial"]))
    return w.close()


# ---------------------------------------------------------------- annotated generated answers

def ragbench():
    w = Writer("ragbench")
    for path in sorted(glob.glob(str(DATASET / "ragbench/*/*.parquet"))):
        subset, fname = path.split("/")[-2], path.split("/")[-1]
        if subset == "msmarco":
            continue
        split = "train" if fname.startswith("train") else "heldout"
        for r in pq.read_table(path).to_pylist():
            if r["adherence_score"] is not True or literal(r["unsupported_response_sentence_keys"]):
                w.rejected["response not fully supported"] = w.rejected.get("response not fully supported", 0) + 1
                continue
            if REFUSAL.search(r["response"]):            # generated refusals are not reference answers
                w.rejected["response is a refusal"] = w.rejected.get("response is a refusal", 0) + 1
                continue
            documents = list(r["documents"])
            used = literal(r["all_utilized_sentence_keys"]) or []
            gold = sorted({int(m.group(1)) for k in used if (m := re.match(r"(\d+)", k)) and int(m.group(1)) < len(documents)})
            if not gold:
                w.rejected["no utilized document"] = w.rejected.get("no utilized document", 0) + 1
                continue
            w.add(record("ragbench", f"{subset}-{r['id']}", split, r["question"],
                         [{"title": "", "text": d} for d in documents], gold, r["response"], (), "free",
                         meta={"subset": subset, "generator": r["generation_model_name"]}, licence=LIC["ragbench"]))
    return w.close()


SOURCES = {f.__name__: f for f in (squad_v2, quoref, boolq, drop, neural_bridge_rag_12000, dolly15k, hotpotqa,
                                   wikimultihop, musique, triviaqa, techqa, qasper, quac, multidoc2dial, ragbench)}


def run(name):
    try:
        return SOURCES[name]()
    except Exception as exc:  # report and keep the other sources going
        return {"source": name, "error": repr(exc)}


if __name__ == "__main__":
    names = sys.argv[1:] or list(SOURCES)
    with Pool(len(names)) as pool:
        for rep in pool.imap_unordered(run, names):
            print(json.dumps(rep), flush=True)
