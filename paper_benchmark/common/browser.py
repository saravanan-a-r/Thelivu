"""Run a client-side setup's page in headless Chromium and save its results.

    python -m paper_benchmark.common.browser --url http://localhost:8000/ --out results/client_answers.jsonl \\
        [--threads 8 --limit 0]

Writes the result rows (JSONL) and, next to them, <out>.summary.json with the browser's environment, the
model download and load cost, and the peak memory of Chromium's processes while the page ran.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path
from urllib.parse import urlencode

import psutil
from playwright.sync_api import sync_playwright

from .results import ResultWriter


class MemorySampler:
    """Peak resident memory of all Chromium processes (browser, GPU, page) started under this process."""

    def __init__(self, interval: float = 0.25):
        self.root = psutil.Process()
        self.interval = interval
        self.peak = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _total(self) -> int:
        total = 0
        for process in self.root.children(recursive=True):
            try:
                if "chrom" in process.name().lower() or "headless" in process.name().lower():
                    total += process.memory_info().rss
            except psutil.NoSuchProcess:
                pass
        return total

    def _run(self) -> None:
        while not self._stop.is_set():
            self.peak = max(self.peak, self._total())
            time.sleep(self.interval)

    def __enter__(self) -> MemorySampler:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--url", default="http://localhost:8000/")
    parser.add_argument("--out", type=Path, required=True, help="result rows, JSONL")
    parser.add_argument("--threads", type=int, default=0, help="WebAssembly threads (default: the page's choice)")
    parser.add_argument("--limit", type=int, default=0, help="only the first N questions")
    parser.add_argument("--timeout", type=float, default=24 * 3600, help="seconds for the whole run")
    parser.add_argument("--chromium", type=Path, help="Chromium executable (default: Playwright's own)")
    args = parser.parse_args()

    query = {"run": 1, **({"threads": args.threads} if args.threads else {}), **({"limit": args.limit} if args.limit else {})}
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=args.chromium)
        page = browser.new_page()
        page.on("console", lambda message: print(f"[page] {message.text}", flush=True))
        page.on("pageerror", lambda error: print(f"[page error] {error}", flush=True))
        with MemorySampler() as memory:
            page.goto(f"{args.url}?{urlencode(query)}")
            page.wait_for_function("['done', 'failed'].includes(window.benchmark?.status)", timeout=args.timeout * 1000,
                                   polling=1000)
        state = page.evaluate("window.benchmark")
        browser.close()

    with ResultWriter(args.out) as writer:
        for row in state["results"]:
            writer.write(row)
    summary = {key: state.get(key) for key in ("setup", "status", "environment", "load", "memoryBytesAfter", "error")}
    summary["questions"] = len(state["results"])
    summary["chromium_peak_rss_bytes"] = memory.peak
    summary_path = args.out.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"{state['status']}: {len(state['results'])} results in {args.out}, summary in {summary_path}")
    raise SystemExit(0 if state["status"] == "done" else 1)


if __name__ == "__main__":
    main()
