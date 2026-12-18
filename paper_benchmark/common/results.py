"""Questions in, results out: the JSONL files every client reads and writes, and the answer comparison.

    python -m paper_benchmark.common.results compare a.jsonl b.jsonl

A question file holds one {"id", "question"} per line. A result row holds the question, the passages it
was answered from, the answer (text and, for Thelivu, token ids), timings in milliseconds and bytes sent
and received.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_questions(path: Path, limit: int = 0) -> list[dict]:
    rows = read_jsonl(path)
    for n, row in enumerate(rows, 1):
        if not isinstance(row.get("question"), str) or "id" not in row:
            raise ValueError(f"{path}:{n}: every line needs an id and a question")
    questions = [{"id": str(row["id"]), "question": row["question"]} for row in rows]
    return questions[:limit] if limit else questions


class ResultWriter:
    """Appends one JSON row per answered question, flushed so an interrupted run keeps its rows."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("w", encoding="utf-8")

    def write(self, row: dict) -> None:
        self.file.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.file.flush()

    def close(self) -> None:
        self.file.close()

    def __enter__(self) -> ResultWriter:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _answer(row: dict) -> list[int] | str:
    """Token ids where the row has them (Thelivu), otherwise the answer text."""
    return row["answer_ids"] if "answer_ids" in row else row["answer"]


def _passage_ids(row: dict) -> list[str]:
    return [passage["id"] for passage in row["passages"]]


def compare(a: list[dict], b: list[dict]) -> dict:
    """Same passages and same answer, question by question (matched by id)."""
    by_id = {row["id"]: row for row in b}
    shared = [row for row in a if row["id"] in by_id]
    differing = [row["id"] for row in shared if _answer(row) != _answer(by_id[row["id"]])]
    passages = [row["id"] for row in shared if _passage_ids(row) != _passage_ids(by_id[row["id"]])]
    return {"compared": len(shared), "identical_answers": len(shared) - len(differing), "different_answers": differing,
            "different_passages": passages, "only_in_first": len(a) - len(shared), "only_in_second": len(b) - len(shared)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare the answers of two result files.")
    sub = parser.add_subparsers(dest="command", required=True)
    cmp = sub.add_parser("compare")
    cmp.add_argument("first", type=Path)
    cmp.add_argument("second", type=Path)
    args = parser.parse_args()
    report = compare(read_jsonl(args.first), read_jsonl(args.second))
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if not report["different_answers"] and report["compared"] else 1)


if __name__ == "__main__":
    main()
