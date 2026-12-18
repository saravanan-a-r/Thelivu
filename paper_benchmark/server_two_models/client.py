"""Setup 3 client: send each question to the server and record the answers.

    python -m paper_benchmark.server_two_models.client --questions questions.jsonl --out results/server_two_models.jsonl
"""
from ..common.ask_client import main

if __name__ == "__main__":
    main(__doc__.split("\n")[0])
