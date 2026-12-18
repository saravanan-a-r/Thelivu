"""Setup 3: everything on the server, with two separate models (the common industry design).

The browser only sends the question and shows the answer. The server runs a retriever (bge-base-en-v1.5)
to find passages and a separate generator to write the answer.

    python -m paper_benchmark.server_two_models.server --generator flan-t5-large [--device cuda --workers 4]

POST /ask {"question": "..."} returns the passages, the answer and the server's timings.
"""
from __future__ import annotations

import torch
from pydantic import BaseModel

from ..common.bge import BgeEmbedder
from ..common.config import BGE_INDEX, GENERATORS, TOP_K
from ..common.metrics import Stopwatch
from ..common.search import VectorIndex
from ..common.serving import ModelPool, create_app, run_server, server_arguments
from .generator import Generator


class Question(BaseModel):
    question: str


class TwoModelPipeline:
    def __init__(self, generator: str, device: str, dtype: str, elasticsearch: str, index: str):
        self.retriever = BgeEmbedder(device)
        self.generator = Generator(generator, device, dtype)
        self.index = VectorIndex(elasticsearch, index)

    def answer(self, question: str) -> dict:
        watch = Stopwatch()
        with watch("embed"):
            vector = self.retriever.embed_query(question)
        with watch("search"):
            passages = self.index.search(vector, TOP_K)
        answer = self.generator.answer(question, passages)
        return {
            "passages": [{"id": p.id, "title": p.title, "score": p.score} for p in passages],
            "passages_used": answer.passages_used,
            "input_tokens": answer.input_tokens,
            "answer": answer.text,
            "answer_tokens": answer.tokens,
            "finished": answer.finished,
            "timings_ms": {**watch.ms, "first_token": watch.ms["embed"] + watch.ms["search"] + answer.first_token_ms,
                           "answer": answer.total_ms, "total": watch.total()},
        }


def main() -> None:
    parser = server_arguments(__doc__.split("\n")[0])
    parser.add_argument("--generator", choices=sorted(GENERATORS), default="flan-t5-large")
    parser.add_argument("--device", default="cpu", help="cpu, cuda or cuda:N")
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="float32")
    parser.add_argument("--index", default=BGE_INDEX)
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(args.threads)

    pipeline = TwoModelPipeline(args.generator, args.device, args.dtype, args.elasticsearch, args.index)
    pool = ModelPool(args.workers)
    app = create_app("server_two_models")

    @app.post("/ask")
    async def ask(body: Question) -> dict:
        return await pool.run(pipeline.answer, body.question)

    run_server(app, args.host, args.port)


if __name__ == "__main__":
    main()
