"""Setup 2 client: send each question to the server and record the answers.

    python -m paper_benchmark.server_one_model.client --questions questions.jsonl --out results/server_one_model.jsonl
"""
from ..common.ask_client import main

if __name__ == "__main__":
    main(__doc__.split("\n")[0])
