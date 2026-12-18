"""Setup 2: everything on the server, with one base model.

The browser only sends the question and shows the answer. The server holds one copy of Thelivu-750M and
applies the embedding adapter to find passages and the answering adapter to write the answer.

    python -m paper_benchmark.server_one_model.server --models models [--device cuda --workers 4 --threads 8]

By default the server runs the int8 ONNX files the browser runs, with the browser's arithmetic (--matmul
exact). --matmul fast lets the CPU compute in int8. --runtime torch runs the full-precision checkpoint on
PyTorch instead (--dtype float32 or bfloat16; download it with `models --torch`), the way setup 3 runs its
models.

POST /ask {"question": "..."} returns the passages, the answer and the server's timings.
"""
from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel

from ..common.config import (MATMUL_MODES, MAX_ANSWER_TOKENS, MAX_QUERY_TOKENS, MAX_SOURCE_TOKENS, QUERY_PREFIX,
                             THELIVU_INDEX, TOP_K, ModelPaths)
from ..common.metrics import Stopwatch
from ..common.search import VectorIndex
from ..common.serving import ModelPool, create_app, run_server, server_arguments
from ..common.text import TextCodec
from ..common.thelivu import DEVICES, Thelivu


RUNTIMES = ("onnx", "torch")


class Question(BaseModel):
    question: str


class OneModelPipeline:
    def __init__(self, paths: ModelPaths, threads: int, device: str, elasticsearch: str, index: str,
                 runtime: str = "onnx", matmul: str = "exact", dtype: str = "float32"):
        if runtime == "onnx":
            self.model = Thelivu(paths, threads, device, matmul=matmul)
        elif runtime == "torch":
            import torch

            from ..common.thelivu_torch import TorchThelivu

            if device == "cpu":
                torch.set_num_threads(threads)
            self.model = TorchThelivu(paths, device, dtype)
        else:
            raise ValueError(f"runtime must be one of {RUNTIMES}")
        self.codec = TextCodec(paths.int8 / "tokenizer.json")
        self.index = VectorIndex(elasticsearch, index)

    def answer(self, question: str) -> dict:
        watch = Stopwatch()
        with watch("embed"):
            vector = self.model.embed(self.codec.query_ids(question, QUERY_PREFIX, MAX_QUERY_TOKENS))
        with watch("search"):
            passages = self.index.search(vector, TOP_K)
        ids, used = self.codec.answer_input(question, passages, MAX_SOURCE_TOKENS)
        generation = self.model.generate(ids, self.codec.eos, MAX_ANSWER_TOKENS)
        before_answer = watch.ms["embed"] + watch.ms["search"]
        return {
            "passages": [{"id": p.id, "title": p.title, "score": p.score} for p in passages],
            "passages_used": used,
            "input_tokens": len(ids),
            "answer": self.codec.answer_text(generation.tokens),
            "answer_ids": generation.tokens,
            "finished": generation.finished,
            "timings_ms": {**watch.ms, "encode": generation.encode_ms,
                           "first_token": before_answer + generation.first_token_ms,
                           "answer": generation.total_ms, "total": watch.total()},
        }


def main() -> None:
    parser = server_arguments(__doc__.split("\n")[0])
    parser.add_argument("--models", type=Path, required=True, help="folder from paper_benchmark.common.models")
    parser.add_argument("--device", choices=DEVICES, default="cpu", help="cuda needs the onnxruntime-gpu package")
    parser.add_argument("--runtime", choices=RUNTIMES, default="onnx", help="torch runs the full-precision weights")
    parser.add_argument("--matmul", choices=tuple(MATMUL_MODES), default="exact",
                        help="onnx: exact = the browser's arithmetic, fast = int8 arithmetic on the CPU")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32", help="torch only")
    parser.add_argument("--index", default=THELIVU_INDEX)
    args = parser.parse_args()
    if args.runtime == "torch" and args.matmul != "exact":
        parser.error("--matmul applies to --runtime onnx only")
    if args.runtime == "onnx" and args.dtype != "float32":
        parser.error("--dtype applies to --runtime torch only")

    pipeline = OneModelPipeline(ModelPaths(args.models), args.threads, args.device, args.elasticsearch, args.index,
                                args.runtime, args.matmul, args.dtype)
    pool = ModelPool(args.workers)
    app = create_app("server_one_model")

    @app.post("/ask")
    async def ask(body: Question) -> dict:
        return await pool.run(pipeline.answer, body.question)

    run_server(app, args.host, args.port)


if __name__ == "__main__":
    main()
