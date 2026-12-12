"""
Model check of stage-3 answers: MiniCheck-Flan-T5-Large (Tang et al. 2024, MIT licence) scores every cited sentence /
list step against the passages it cites; a row is kept only if every unit is supported (probability >= --min).

    /root/venv/bin/python -I adapter/answering_adapter/prep/stage3/minicheck_rows.py <rows.jsonl> <kept.jsonl> [--min 0.5]

Input: rows from check.py (answers and idk rows; idk rows pass through). Output: the kept rows with "support"
(per-unit probabilities) added, and <kept>.dropped.jsonl with the dropped ones and their weakest unit.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check import CITE, units  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rows")
    ap.add_argument("out")
    ap.add_argument("--min", type=float, default=0.5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--cpu", action="store_true", help="run on the CPU (while the GPU is busy)")
    a = ap.parse_args()
    dev = "cpu" if a.cpu else "cuda"
    torch.set_num_threads(32)
    path = glob.glob("/root/.cache/huggingface/hub/models--lytang--MiniCheck-Flan-T5-Large/snapshots/*/")[0]
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSeq2SeqLM.from_pretrained(path, torch_dtype=torch.float32 if a.cpu else torch.bfloat16).to(dev).eval()
    one = tok.convert_tokens_to_ids("▁1")
    rows = [json.loads(l) for l in open(a.rows, encoding="utf-8")]
    pairs, owner = [], []
    for ri, r in enumerate(rows):
        if r["kind"] != "answer":
            continue
        us = units(r["target"])
        for k, u in enumerate(us):
            cites = sorted({int(x) for x in CITE.findall(u)})
            if not cites:
                continue                                    # a list intro line (check.py allows only those)
            doc = "\n".join(f"{r['chunks'][c - 1]['title']}: {r['chunks'][c - 1]['text']}" for c in cites)
            claim = re.sub(r"^\s*\d+\.\s", "", CITE.sub("", u)).strip()
            pairs.append((doc, claim))
            owner.append(ri)
    probs = []
    with torch.no_grad():
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]))
        scored = {}
        for b in range(0, len(order), a.batch):
            ids = order[b:b + a.batch]
            x = tok([f"premise: {pairs[i][0]} hypothesis: {pairs[i][1]}" for i in ids], return_tensors="pt",
                    padding=True, truncation=True, max_length=2048).to(dev)
            dec = torch.full((len(ids), 1), model.config.decoder_start_token_id, device=dev)
            p = torch.softmax(model(**x, decoder_input_ids=dec).logits[:, 0, :].float(), -1)[:, one].tolist()
            scored.update(zip(ids, p))
        probs = [scored[i] for i in range(len(pairs))]
    support = {}
    for ri, p in zip(owner, probs):
        support.setdefault(ri, []).append(round(p, 4))
    kept = dropped = 0
    with open(a.out, "w", encoding="utf-8") as f, open(Path(a.out).with_suffix(".dropped.jsonl"), "w", encoding="utf-8") as d:
        for ri, r in enumerate(rows):
            s = support.get(ri, [])
            if r["kind"] == "answer" and (not s or min(s) < a.min):
                d.write(json.dumps({"id": r["id"], "support": s, "target": r["target"]}, ensure_ascii=False) + "\n")
                dropped += 1
                continue
            f.write(json.dumps(dict(r, support=s), ensure_ascii=False) + "\n")
            kept += 1
    print("kept", kept, "dropped", dropped, "units scored", len(pairs))


if __name__ == "__main__":
    main()
