"""
Writes the retrieval queries for distractor mining from dataset/clean/*.jsonl.

    /root/venv/bin/python -I adapter/answering_adapter/prep/make_queries.py

Wikipedia pool: sources whose passages come from Wikipedia. Conversation turns ("what else did he do?") are
searched together with the previous user turn, as a chat retriever would see them. Train and held-out
records are both mined: the held-out set must be built the same way as the training data.
Output: dataset/mined/queries-wiki.jsonl ({"qid", "text"}).
"""
from __future__ import annotations

import json
from pathlib import Path

DATASET = Path(__file__).resolve().parent.parent / "dataset"
WIKI_SOURCES = ["squad_v2", "hotpotqa", "2wikimultihopqa", "musique", "boolq", "drop", "quoref", "quac",
                "triviaqa_wikipedia", "dolly15k", "asqa"]


def query_text(rec):
    users = [h["text"] for h in rec["history"] if h["role"] == "user"]
    return (users[-1] + " " + rec["question"]) if users else rec["question"]


def main():
    out = DATASET / "mined"
    out.mkdir(exist_ok=True)
    n = 0
    with (out / "queries-wiki.jsonl").open("w", encoding="utf-8") as dst:
        for src in WIKI_SOURCES:
            with (DATASET / "clean" / f"{src}.jsonl").open(encoding="utf-8") as handle:
                for line in handle:
                    rec = json.loads(line)
                    dst.write(json.dumps({"qid": rec["id"], "text": query_text(rec)}, ensure_ascii=False) + "\n")
                    n += 1
    print("queries", n)


if __name__ == "__main__":
    main()
