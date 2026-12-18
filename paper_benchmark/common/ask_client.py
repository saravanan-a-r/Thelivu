"""The thin client of the server-side setups: send each question to POST /ask, record what comes back."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import httpx

from .results import ResultWriter, read_questions


def ask(client: httpx.Client, question: str) -> tuple[dict, dict]:
    """The server's reply, and what the client measured: wall time and bytes on the wire (bodies only)."""
    body = json.dumps({"question": question}).encode()
    started = time.perf_counter()
    response = client.post("/ask", content=body, headers={"Content-Type": "application/json"})
    elapsed = (time.perf_counter() - started) * 1000
    response.raise_for_status()
    return response.json(), {"total_ms": elapsed, "bytes_sent": len(body), "bytes_received": len(response.content)}


def run(url: str, questions: list[dict], out: Path, timeout: float) -> None:
    with httpx.Client(base_url=url, timeout=timeout) as client, ResultWriter(out) as writer:
        for n, item in enumerate(questions, 1):
            reply, measured = ask(client, item["question"])
            writer.write({"id": item["id"], "question": item["question"], **reply, "client": measured})
            print(f"{n}/{len(questions)} {item['id']} {measured['total_ms']:.0f} ms", flush=True)


def main(description: str) -> None:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--questions", type=Path, required=True, help="JSONL file, one {id, question} per line")
    parser.add_argument("--out", type=Path, required=True, help="result rows, JSONL")
    parser.add_argument("--limit", type=int, default=0, help="only the first N questions")
    parser.add_argument("--timeout", type=float, default=600.0, help="seconds per question")
    args = parser.parse_args()
    run(args.url, read_questions(args.questions, args.limit), args.out, args.timeout)
