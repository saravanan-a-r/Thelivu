"""Setup 1: the user's browser answers; the server only searches.

The browser turns the question into a vector (base model + embedding adapter) and sends only that vector.
The server searches its passage index and returns the best passages. The browser then writes the answer
from the question and those passages (base model + answering adapter).

    python -m paper_benchmark.client_answers.server --models models --ort ort --questions questions.jsonl

Then open http://localhost:8000/ in the browser, or run the page headless with
paper_benchmark.common.browser.
"""
from __future__ import annotations

from pathlib import Path

from ..common.config import THELIVU_INDEX
from ..common.search import VectorIndex
from ..common.search_route import add_search_route
from ..common.serving import ModelPool, create_app, run_server, serve_browser_client, server_arguments

WEB = Path(__file__).resolve().parent / "web"


def main() -> None:
    parser = server_arguments(__doc__.split("\n")[0], browser=True, model=False)
    parser.add_argument("--index", default=THELIVU_INDEX)
    args = parser.parse_args()

    app = create_app("client_answers")
    add_search_route(app, VectorIndex(args.elasticsearch, args.index), ModelPool(args.workers))
    serve_browser_client(app, WEB, args.models, args.ort, args.questions)
    run_server(app, args.host, args.port)


if __name__ == "__main__":
    main()
