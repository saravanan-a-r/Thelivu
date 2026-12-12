"""
Writes the verified ASQA records (from asqa_select.py's strict.pkl) to dataset/converted/asqa.jsonl.

ASQA ships no passages, only page names; asqa_select.py fetched those pages from our 2023 Wikipedia units and kept
a question only when EVERY sentence of its long answer is supported by one unit (or two neighbouring units of
the same article): all names and numbers of the sentence inside, and at least 70% of its content words; every
short answer inside the chosen units; at most 4 units. The chosen units are the gold passages.
"""
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Writer, licences, record  # noqa: E402

SRC = "/home/admin1/projects/EchoMeBetter/adapter/answering_adapter/dataset/work/asqa/strict.pkl"
LIC = licences()["asqa"] + "; passages: Wikipedia 2023-11-01 (CC BY-SA 3.0)"

w = Writer("asqa")
for x in pickle.load(open(SRC, "rb")):
    units = x["gold_units"]
    w.add(record("asqa", x["sample_id"], x["split"], x["question"], [{"title": u["title"], "text": u["text"]} for u in units],
                 range(len(units)), x["answer"], x["short"], "free", evidence=x["short"],
                 meta={"wiki_units": [u["uid"] for u in units], "support": round(x["cov"], 3)}, licence=LIC))
print(w.close())
