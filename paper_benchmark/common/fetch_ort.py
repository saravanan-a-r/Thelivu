"""Download onnxruntime-web 1.31.1, the version the RAG demo uses, and keep its CPU (WebAssembly) build.

    python -m paper_benchmark.common.fetch_ort --out ort

Each file is checked against the same SHA-256 sums as the demo's GitHub Pages workflow.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import tarfile
import urllib.request
from pathlib import Path

VERSION = "1.31.1"
TARBALL = f"https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-{VERSION}.tgz"
FILES = {
    "ort.wasm.min.mjs": "c21d9c326d453a4a61398270c804d5979e118540597cb0c07f7b3d64e6098234",
    "ort-wasm-simd-threaded.mjs": "30ed0b5cd1182ede931fea448afb567d4dc705ec957af09f108a2be5f770dac3",
    "ort-wasm-simd-threaded.wasm": "4b884c203b0fa48d057be3332c65513ff85aa3c5bddd6946acc0fab7ecda001d",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with urllib.request.urlopen(TARBALL, timeout=120) as response:
        archive = tarfile.open(fileobj=io.BytesIO(response.read()), mode="r:gz")
    args.out.mkdir(parents=True, exist_ok=True)
    for name, sha256 in FILES.items():
        member = archive.extractfile(f"package/dist/{name}")
        if member is None:
            raise SystemExit(f"{name} is missing from {TARBALL}")
        data = member.read()
        if hashlib.sha256(data).hexdigest() != sha256:
            raise SystemExit(f"{name} does not match its checksum")
        (args.out / name).write_bytes(data)
        print(f"{args.out / name}  {len(data):,} bytes")


if __name__ == "__main__":
    main()
