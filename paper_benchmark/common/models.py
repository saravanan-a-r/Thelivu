"""Download the pinned model files.

    python -m paper_benchmark.common.models --out models            # Thelivu base model and both adapters
    python -m paper_benchmark.common.models --out models --two-models   # also bge and the generators
    python -m paper_benchmark.common.models --out models --torch        # also Thelivu's full-precision weights

The Thelivu files go to <out>/<repository name>/, which every setup reads; --torch adds the full-precision
checkpoint (3 GB) that server_one_model needs for --runtime torch. The two-model setup's models go
to the Hugging Face cache, at the same pinned revisions that server_two_models loads.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .config import BASE_TORCH, BGE, GENERATORS, THELIVU_MODELS, HubModel


def download(model: HubModel, out: Path | None) -> Path:
    from huggingface_hub import snapshot_download

    local_dir = out / model.repo.split("/")[1] if out else None
    path = snapshot_download(model.repo, revision=model.revision, allow_patterns=list(model.files), local_dir=local_dir)
    return Path(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True, help="folder for the Thelivu model files")
    parser.add_argument("--two-models", action="store_true", help="also download bge and the generators")
    parser.add_argument("--torch", action="store_true", help="also download Thelivu's full-precision weights")
    args = parser.parse_args()
    models = [(m, args.out) for m in THELIVU_MODELS]
    if args.torch:
        models.append((BASE_TORCH, args.out))
    if args.two_models:
        models += [(m, None) for m in (BGE, *GENERATORS.values())]
    for model, out in models:
        print(f"{model.repo}@{model.revision[:12]} -> {download(model, out)}")


if __name__ == "__main__":
    main()
