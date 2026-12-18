"""Pieces every server shares: the FastAPI app with /health and /stats, a bounded pool for model runs, the
browser files of the client-side setups, and the command-line options."""
from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import anyio
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import DEMO_LIB, ELASTICSEARCH_URL
from .metrics import process_stats
from .results import read_questions

T = TypeVar("T")
COMMON_WEB = Path(__file__).resolve().parent / "web"


def create_app(setup: str) -> FastAPI:
    app = FastAPI(title=f"paper_benchmark: {setup}", docs_url=None, redoc_url=None, openapi_url=None)
    app.get("/health")(lambda: {"setup": setup, "status": "ok"})
    app.get("/stats")(process_stats)
    return app


class ModelPool:
    """Runs blocking model work on worker threads, at most `workers` at a time; later requests wait."""

    def __init__(self, workers: int):
        if workers < 1:
            raise ValueError("workers must be at least 1")
        self.limiter = anyio.CapacityLimiter(workers)

    async def run(self, function: Callable[..., T], *args: object) -> T:
        return await anyio.to_thread.run_sync(function, *args, limiter=self.limiter)


def serve_browser_client(app: FastAPI, web_dir: Path, models: Path, ort_dir: Path, questions: Path) -> None:
    """The page of a client-side setup with everything it loads, from this server's own origin.

    Cross-origin isolation lets onnxruntime-web use several threads; browsers grant it on localhost or
    HTTPS, so open the page through http://localhost (an SSH tunnel works for a remote server).
    """
    for path, what in ((models, "--models"), (ort_dir, "--ort"), (questions, "--questions")):
        if not path.exists():
            raise SystemExit(f"{what}: {path} does not exist")
    question_list = read_questions(questions)

    @app.middleware("http")
    async def isolate(request: Request, call_next):
        response = await call_next(request)
        response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
        response.headers["Cross-Origin-Embedder-Policy"] = "require-corp"
        response.headers["Cache-Control"] = "no-store"
        return response

    app.get("/questions.json")(lambda: JSONResponse(question_list))
    app.mount("/models", StaticFiles(directory=models), name="models")
    app.mount("/ort", StaticFiles(directory=ort_dir), name="ort")
    app.mount("/lib", StaticFiles(directory=DEMO_LIB), name="lib")
    app.mount("/common", StaticFiles(directory=COMMON_WEB), name="common")
    app.mount("/", StaticFiles(directory=web_dir, html=True), name="page")


def server_arguments(description: str, browser: bool = False, model: bool = True) -> argparse.ArgumentParser:
    """Options every server takes; `browser` adds the page's files, `model` the CPU threads of a model run."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--elasticsearch", default=ELASTICSEARCH_URL, help="Elasticsearch address")
    parser.add_argument("--workers", type=int, default=1, help="requests served at the same time")
    if model:
        parser.add_argument("--threads", type=int, default=8, help="CPU threads per model run")
    if browser:
        parser.add_argument("--models", type=Path, required=True, help="folder from paper_benchmark.common.models")
        parser.add_argument("--ort", type=Path, required=True, help="folder with onnxruntime-web (fetch_ort)")
        parser.add_argument("--questions", type=Path, required=True, help="JSONL file, one {id, question} per line")
    return parser


def run_server(app: FastAPI, host: str, port: int) -> None:
    uvicorn.run(app, host=host, port=port, log_level="warning", ws_max_size=1 << 30)
