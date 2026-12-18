"""Simulate several users at once against one running setup and measure the server.

    python -m paper_benchmark.load_test.run --setup server_one_model --url http://127.0.0.1:8000 \\
        --questions questions.jsonl --users 1 8 32 64 --per-user 4 --out results/load_server_one_model.json

    client_answers and split_model also take --models (to make the question vectors) and --profile (the
    result file of that setup's browser run; split_model needs it). --pace makes each simulated user also
    spend the time the real browser spent on its own work.

For each number of users, every user asks --per-user questions one after another (each user starts at a
different place in the question list). The server's /stats is read twice a second. Written: one JSON
summary (per number of users: throughput, latency percentiles, errors, bytes, server memory and CPU) and,
next to it, every request as JSONL.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from dataclasses import asdict
from pathlib import Path

import httpx
import numpy as np

from ..common.results import read_questions
from .scenarios import SETUPS, Outcome, Scenario, question_vectors, read_profiles


def percentiles(values: list[float]) -> dict | None:
    if not values:
        return None
    p50, p90, p95, p99 = np.percentile(values, [50, 90, 95, 99])
    return {"mean": float(np.mean(values)), "p50": float(p50), "p90": float(p90), "p95": float(p95), "p99": float(p99),
            "max": float(np.max(values))}


class StatsSampler:
    """Reads the server's /stats every `interval` seconds while a level runs."""

    def __init__(self, url: str, interval: float = 0.5):
        self.client = httpx.AsyncClient(base_url=url, timeout=10)
        self.interval = interval
        self.samples: list[dict] = []
        self._task: asyncio.Task | None = None

    async def read(self) -> dict:
        response = await self.client.get("/stats")
        response.raise_for_status()
        return response.json()

    async def _run(self) -> None:
        while True:
            try:
                self.samples.append(await self.read())
            except httpx.HTTPError:
                pass   # a busy server may miss a reading; the next one counts
            await asyncio.sleep(self.interval)

    def start(self) -> None:
        self.samples.clear()
        self._task = asyncio.create_task(self._run())

    async def stop(self) -> list[dict]:
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
        return list(self.samples)

    async def close(self) -> None:
        await self.client.aclose()


def server_summary(before: dict, after: dict, samples: list[dict], seconds: float) -> dict:
    cpu = (after["cpu_user_s"] + after["cpu_system_s"]) - (before["cpu_user_s"] + before["cpu_system_s"])
    summary = {"rss_before_bytes": before["rss_bytes"], "rss_after_bytes": after["rss_bytes"],
               "rss_max_sampled_bytes": max([s["rss_bytes"] for s in samples] + [after["rss_bytes"]]),
               "peak_rss_since_start_bytes": after["peak_rss_bytes"], "cpu_seconds": cpu,
               "cpu_cores_busy": cpu / seconds if seconds else 0.0}
    if "gpu_peak_allocated_bytes" in after:
        summary["gpu_peak_allocated_bytes"] = after["gpu_peak_allocated_bytes"]
        summary["gpu_reserved_bytes"] = after["gpu_reserved_bytes"]
    return summary


async def run_level(scenario: Scenario, stats: StatsSampler, questions: list[dict], users: int,
                    per_user: int) -> tuple[dict, list[dict]]:
    async def user(number: int) -> list[tuple[str, Outcome]]:
        start = number * len(questions) // users
        done = []
        for k in range(per_user):
            question = questions[(start + k) % len(questions)]
            done.append((question["id"], await scenario.ask(question)))
        return done

    before = await stats.read()
    stats.start()
    started = time.perf_counter()
    per_user_outcomes = await asyncio.gather(*(user(u) for u in range(users)))
    seconds = time.perf_counter() - started
    samples = await stats.stop()
    after = await stats.read()

    rows = [{"users": users, "user": u, "question": qid, **asdict(outcome)}
            for u, outcomes in enumerate(per_user_outcomes) for qid, outcome in outcomes]
    ok = [row for row in rows if row["ok"]]
    errors = [row["error"] for row in rows if not row["ok"]]
    summary = {
        "users": users, "requests": len(rows), "errors": len(errors), "first_errors": errors[:5],
        "seconds": seconds, "questions_per_second": len(ok) / seconds,
        "latency_ms": percentiles([row["latency_ms"] for row in ok]),
        "bytes_sent_per_question": float(np.mean([row["bytes_sent"] for row in ok])) if ok else None,
        "bytes_received_per_question": float(np.mean([row["bytes_received"] for row in ok])) if ok else None,
        "server": server_summary(before, after, samples, seconds),
    }
    steps = [ms for row in ok for ms in row["step_ms"]]
    if steps:
        summary["step_latency_ms"] = percentiles(steps)
    return summary, rows


async def main_async(args: argparse.Namespace) -> None:
    questions = read_questions(args.questions, args.limit)
    profiles = read_profiles(args.profile) if args.profile else None
    if profiles is not None:
        missing = [q["id"] for q in questions if q["id"] not in profiles]
        if missing:
            raise SystemExit(f"--profile has no row for {len(missing)} questions, first: {missing[0]}")
    if profiles is None and (args.pace or args.setup == "split_model"):
        raise SystemExit("--pace and the split_model setup need --profile")
    vectors = None
    if args.setup in ("client_answers", "split_model"):
        if not args.models:
            raise SystemExit(f"{args.setup} needs --models to make the question vectors")
        print("making the question vectors", flush=True)
        vectors = question_vectors(args.models, questions, args.threads)

    scenario = Scenario(args.setup, args.url, args.timeout, vectors, profiles, args.pace)
    stats = StatsSampler(args.url)
    levels, requests = [], []
    try:
        for question in questions[:args.warmup]:
            outcome = await scenario.ask(question)
            if not outcome.ok:
                raise SystemExit(f"warm-up request failed: {outcome.error}")
        for users in args.users:
            print(f"{users} users ...", flush=True)
            summary, rows = await run_level(scenario, stats, questions, users, args.per_user)
            levels.append(summary)
            requests += rows
            p50 = summary["latency_ms"]["p50"] if summary["latency_ms"] else float("nan")
            print(f"  {summary['questions_per_second']:.2f} questions/s, median {p50:.0f} ms, {summary['errors']} errors",
                  flush=True)
    finally:
        await scenario.close()
        await stats.close()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = {"setup": args.setup, "url": args.url, "questions": len(questions), "per_user": args.per_user,
              "pace": args.pace, "profile": str(args.profile) if args.profile else None, "levels": levels}
    args.out.write_text(json.dumps(report, indent=2))
    with args.out.with_suffix(".requests.jsonl").open("w") as file:
        for row in requests:
            file.write(json.dumps(row) + "\n")
    print(f"summary in {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--setup", choices=SETUPS, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--questions", type=Path, required=True, help="JSONL file, one {id, question} per line")
    parser.add_argument("--users", type=int, nargs="+", default=[1, 8, 32, 64])
    parser.add_argument("--per-user", type=int, default=4, help="questions each simulated user asks")
    parser.add_argument("--warmup", type=int, default=1, help="questions asked once before measuring")
    parser.add_argument("--limit", type=int, default=0, help="only the first N questions")
    parser.add_argument("--models", type=Path, help="Thelivu model folder (client_answers, split_model)")
    parser.add_argument("--threads", type=int, default=8, help="CPU threads for making the question vectors")
    parser.add_argument("--profile", type=Path, help="result rows of a real run of this setup")
    parser.add_argument("--pace", action="store_true", help="wait as long as the real browser worked")
    parser.add_argument("--timeout", type=float, default=1800.0, help="seconds per request")
    parser.add_argument("--out", type=Path, required=True)
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
