"""What one simulated user sends to the server in each setup.

Server-side setups (server_one_model, server_two_models): the question, as the real client sends it.

Client-side setups: the server's share of the work is replayed, the browser's share is not computed.
  client_answers  POST /search with the question's real vector (made here, once, before the load starts).
  split_model     POST /search as above, then one /decode session: the cross-attention memory and one hidden
                  state per answer token. The shapes come from a real run (--profile: input and answer length
                  per question); the values are fixed pseudo-random numbers, since the server's compute for a
                  dense transformer layer does not depend on them. Answer correctness is checked by the real
                  browser run, not here.

With pacing, each simulated user also waits as long as the real browser spent on its own share of the work
(taken from the --profile run), so the server sees the request rate of real users rather than a flood.
"""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import numpy as np
from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

from ..common.config import (HEAD_DIM, HEADS, HIDDEN, LAYERS, MAX_QUERY_TOKENS, MAX_SOURCE_TOKENS, QUERY_PREFIX,
                             SPLIT_LAYER, ModelPaths)
from ..common.wire import header

SETUPS = ("client_answers", "server_one_model", "server_two_models", "split_model")


@dataclass
class Outcome:
    ok: bool
    latency_ms: float                      # time the user waited on the server
    bytes_sent: int = 0
    bytes_received: int = 0
    step_ms: list[float] = field(default_factory=list)   # split_model: each token's round trip
    error: str | None = None


@dataclass(frozen=True)
class Profile:
    """One question's shape from a real run: lengths, and the client's own time when it was measured."""
    input_tokens: int
    steps: int                 # decoder steps: answer tokens, plus the step that produced the end token
    client_ms: float           # the browser's own work for the whole question (0 when unknown)
    client_step_ms: float      # split_model: the browser's own work per decoder step (0 when unknown)


def read_profiles(path: Path) -> dict[str, Profile]:
    profiles = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if "answer_ids" not in row or "input_tokens" not in row:
            raise ValueError(f"{path}: rows need answer_ids and input_tokens (a Thelivu setup's results)")
        steps = len(row["answer_ids"]) + (1 if row.get("finished") else 0)
        timings, server = row.get("timings_ms", {}), row.get("server")
        client_ms = client_step_ms = 0.0
        if "network" in row:   # a browser run: everything not spent waiting on the server was the browser's
            client_ms = max(0.0, timings["total"] - timings["search"] - (server or {}).get("compute_ms", 0.0))
        if server and server.get("steps"):
            client_step_ms = max(0.0, (timings["answer"] - timings["encode"] - server["compute_ms"]) / server["steps"])
        profiles[str(row["id"])] = Profile(row["input_tokens"], steps, client_ms, client_step_ms)
    return profiles


def question_vectors(models: Path, questions: list[dict], threads: int) -> dict[str, bytes]:
    """The real question vectors, made once with the base model and the embedding adapter."""
    from ..common.text import TextCodec
    from ..common.thelivu import Thelivu

    paths = ModelPaths(models)
    model = Thelivu(paths, threads, decoder=False)
    codec = TextCodec(paths.int8 / "tokenizer.json")
    return {q["id"]: model.embed(codec.query_ids(q["question"], QUERY_PREFIX, MAX_QUERY_TOKENS)).astype("<f4").tobytes()
            for q in questions}


class Scenario:
    def __init__(self, setup: str, url: str, timeout: float, vectors: dict[str, bytes] | None = None,
                 profiles: dict[str, Profile] | None = None, pace: bool = False):
        if setup not in SETUPS:
            raise ValueError(f"unknown setup {setup}")
        if setup in ("client_answers", "split_model") and not vectors:
            raise ValueError(f"{setup} needs the question vectors")
        if setup == "split_model" and not profiles:
            raise ValueError("split_model needs --profile")
        self.setup, self.url, self.vectors, self.profiles, self.pace = setup, url, vectors, profiles or {}, pace
        self.http = httpx.AsyncClient(base_url=url, timeout=timeout, limits=httpx.Limits(max_connections=None))
        if setup == "split_model":
            longest = max(p.input_tokens for p in self.profiles.values())
            values = np.random.default_rng(0).standard_normal(2 * (LAYERS - SPLIT_LAYER) * HEADS * longest * HEAD_DIM)
            self.noise = memoryview(values.astype("<f4").tobytes())

    async def close(self) -> None:
        await self.http.aclose()

    async def ask(self, question: dict) -> Outcome:
        started = time.perf_counter()
        try:
            if self.setup in ("server_one_model", "server_two_models"):
                outcome = await self._ask_server(question)
            else:
                outcome = await self._search(question)
                if self.setup == "split_model" and outcome.ok:
                    outcome = await self._decode(question, outcome)
        except (httpx.HTTPError, WebSocketException, OSError, asyncio.TimeoutError, ValueError) as error:
            return Outcome(False, (time.perf_counter() - started) * 1000, error=f"{type(error).__name__}: {error}")
        if self.pace and self.setup == "client_answers":
            await asyncio.sleep(self.profiles[question["id"]].client_ms / 1000)
        return outcome

    async def _ask_server(self, question: dict) -> Outcome:
        body = json.dumps({"question": question["question"]}).encode()
        started = time.perf_counter()
        response = await self.http.post("/ask", content=body, headers={"Content-Type": "application/json"})
        elapsed = (time.perf_counter() - started) * 1000
        response.raise_for_status()
        return Outcome(True, elapsed, len(body), len(response.content))

    async def _search(self, question: dict) -> Outcome:
        body = self.vectors[question["id"]]
        started = time.perf_counter()
        response = await self.http.post("/search", content=body, headers={"Content-Type": "application/octet-stream"})
        elapsed = (time.perf_counter() - started) * 1000
        response.raise_for_status()
        return Outcome(True, elapsed, len(body), len(response.content))

    async def _decode(self, question: dict, search: Outcome) -> Outcome:
        """One /decode session; the bundle's data is a view of the shared noise, sent without copying."""
        profile = self.profiles[question["id"]]
        n = min(profile.input_tokens, MAX_SOURCE_TOKENS)
        shape = (1, HEADS, n, HEAD_DIM)
        names = [f"cross_{kind}.{i}" for i in range(SPLIT_LAYER, LAYERS) for kind in ("key", "value")]
        head = header({name: shape for name in names})
        data = self.noise[:len(names) * HEADS * n * HEAD_DIM * 4]
        hidden = bytes(self.noise[:HIDDEN * 4])
        uri = self.url.replace("http", "ws", 1).rstrip("/") + "/decode"
        steps: list[float] = []
        received = 0
        async with connect(uri, max_size=None, compression=None) as socket:
            started = time.perf_counter()
            await socket.send([head, data])   # one message, sent in two frames
            upload_ms = (time.perf_counter() - started) * 1000
            for _ in range(profile.steps):
                if self.pace and profile.client_step_ms:
                    await asyncio.sleep(profile.client_step_ms / 1000)
                step_started = time.perf_counter()
                await socket.send(hidden)
                reply = await socket.recv()
                steps.append((time.perf_counter() - step_started) * 1000)
                if not isinstance(reply, bytes) or len(reply) != HIDDEN * 4:
                    raise ValueError("unexpected reply to a decoder step")
                received += len(reply)
            end_started = time.perf_counter()
            await socket.send("end")
            received += len(await socket.recv())
            ended = time.perf_counter()
        waited = upload_ms + sum(steps) + (ended - end_started) * 1000   # the pacing sleeps are the browser's time
        sent = len(head) + len(data) + HIDDEN * 4 * profile.steps + len(b"end")
        return Outcome(True, search.latency_ms + waited, search.bytes_sent + sent, search.bytes_received + received, steps)
