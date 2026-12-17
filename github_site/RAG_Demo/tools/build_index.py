"""
Builds data/catalogue.trag, the file the RAG demo searches, from the Nextcloud User Manual.

    git clone --branch stable35 https://github.com/nextcloud/documentation.git
    git -C documentation checkout a841db94d817021d0d4dcad3f5fe9c6cd27452b9
    sphinx-build -b text documentation/user_manual manual_text      # Sphinx 8.1.3, the repo's requirements
    python -I github_site/RAG_Demo/tools/build_index.py --text-dir manual_text \
        --model-dir Thelivu-750M/onnx/int8 --adapter-dir Thelivu-750M-Embedding

Needs numpy, onnx, onnxruntime, tokenizers and safetensors. CPU only.

The manual is CC BY 3.0, by Nextcloud GmbH and Nextcloud contributors; the page credits it.

Sections: Sphinx's text build underlines headings; each heading starts a section titled by its path
(page title > section > ...). Images are dropped, wrapped prose is joined, bullets and numbered steps stay
one per line, code blocks keep their lines and grid tables become "cell | cell" rows. Table-of-contents
sections (only bullets naming other headings) are left out.

Chunking: each section is cut on its own, so no passage runs across a heading, into whole sentences of at
most 256 tokens with no overlap, by the embedding adapter's own splitter; a section shorter than 40 tokens is
joined to the next section of the same page. This scored best of the strategies compared for the paper
(retrieval and answers on 140 questions).

Vectors come from the same int8 encoder and adapter the browser runs, so the query vectors made in the page
live in the same space.

File layout (little endian):
    "TRAG" | u32 version | u32 header bytes | header JSON | zero padding to 4 bytes
    | float32 [chunks, dimensions], unit length
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
from safetensors.numpy import load_file
from tokenizers import Tokenizer

sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent.parent
REPO = DEMO.parent.parent
CHUNK_TOKENS = 256
MERGE_BELOW = 40  # tokens: a shorter section is joined to the next one of the same page
HIDDEN_TENSOR = "rms_norm__3493"  # the encoder's final hidden state in the published int8 graph
MANUAL_COMMIT = "a841db94d817021d0d4dcad3f5fe9c6cd27452b9"  # nextcloud/documentation, branch stable35
MANUAL_URL = "https://docs.nextcloud.com/server/35/user_manual/en/"

# Example questions offered under the question box, with words of the passage that answers them.
EXAMPLES = [
    ("How long do deleted files stay in the trash?", "retained for at least 30 days"),
    ("What does the file drop option do on a shared folder link?", "without seeing the files that are already in that folder"),
    ("How can I find a time that works for everyone I invite?", "decide on a time when everyone is free"),
    ("How do I merge duplicate contacts?", "The merging dialog will show the details of both contacts"),
    ("How do I share my screen in a call?", "Click the monitor icon in the toolbar to share your screen"),
]

LEVEL = {"*": 1, "=": 2, "-": 3, "~": 4, "^": 5, '"': 6, "'": 7, "+": 8, "#": 9}
IMAGE = re.compile(r"\[image:.*?\]\[image\]", re.S)
BULLET = re.compile(r"^(\*|-|\d+\.|[a-z]\.|#\.)\s+")
CODEISH = re.compile(r"[{}$<>;]|^\s*(sudo |occ |curl |\./|/)|\w=\S|::|^\s*#")


def is_underline(line: str, above: str) -> bool:
    s = line.rstrip()
    return bool(s) and len(set(s)) == 1 and s[0] in LEVEL and len(s) >= len(above.rstrip()) > 0 and bool(above.strip())


def clean_block(lines: list[str]) -> str:
    """One blank-line-separated block of the text build."""
    lines = [line.rstrip() for line in lines if line.strip()]
    if not lines:
        return ""
    if all(line.lstrip().startswith(("+", "|")) for line in lines):  # grid table
        rows = []
        for line in lines:
            if not line.lstrip().startswith("+"):
                rows.append(" | ".join(c for c in (c.strip() for c in line.strip().strip("|").split("|")) if c))
        return "\n".join(row for row in rows if row)
    indent = min(len(line) - len(line.lstrip()) for line in lines)
    body = [line[indent:] for line in lines]
    if (any(CODEISH.search(line) for line in body) and not BULLET.match(body[0]) and not body[0][:1].isupper()) \
            or (len(body) > 1 and max(map(len, body)) < 45 and not BULLET.match(body[0])):
        return "\n".join(body)  # code or a literal block: keep its lines
    out: list[str] = []
    for line in body:
        if BULLET.match(line) or not out:
            out.append(line.strip())
        else:
            out[-1] += " " + line.strip()  # wrapped prose, or a bullet's next line
    return "\n".join(out)


def page_sections(path: Path, root: Path) -> list[dict]:
    lines = IMAGE.sub("", path.read_text(encoding="utf-8")).split("\n")
    heads: dict[int, str] = {}
    sections: list[dict] = []
    buffer: list[str] = []

    def flush() -> None:
        if not sections:
            return
        blocks, current = [], []
        for line in buffer + [""]:
            if line.strip():
                current.append(line)
            elif current:
                blocks.append(clean_block(current))
                current = []
        text = "\n".join(block for block in blocks if block)
        text = re.sub(r"(?m)^(Note|Warning|Tip|Important|Hint|Attention|See also):\n", r"\1: ", text)
        sections[-1]["text"] = text.strip()

    i = 0
    while i < len(lines):
        if i + 1 < len(lines) and is_underline(lines[i + 1], lines[i]) and not (i and is_underline(lines[i], lines[i - 1])):
            flush()
            buffer = []
            level = LEVEL[lines[i + 1].strip()[0]]
            heads = {k: v for k, v in heads.items() if k < level}
            heads[level] = lines[i].strip()
            sections.append({"page": path.relative_to(root).with_suffix("").as_posix(),
                             "path": [heads[k] for k in sorted(heads)], "text": ""})
            i += 2
            continue
        buffer.append(lines[i])
        i += 1
    flush()
    return [s for s in sections if s["text"]]


def manual_sections(root: Path) -> list[dict]:
    rows = []
    for path in sorted(root.rglob("*.txt")):
        if path.parent == root and path.name in ("contents.txt", "index.txt"):
            continue
        rows += page_sections(path, root)
    titles = {heading.lower() for row in rows for heading in row["path"]}
    is_toc = lambda row: all(line.startswith("* ") and line[2:].strip().lower() in titles for line in row["text"].split("\n"))
    return [row for row in rows if not is_toc(row)]


def splitter():
    source = REPO / "adapter/embedding_adapter/src/chunking.py"
    spec = importlib.util.spec_from_file_location("chunking", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.chunk_spans


def varint(value: int) -> bytes:
    out = bytearray()
    while value > 127:
        out.append(value & 127 | 128)
        value >>= 7
    out.append(value)
    return bytes(out)


def field(number: int, payload: bytes) -> bytes:
    return varint(number << 3 | 2) + varint(len(payload)) + payload


def hidden_state_patch(tensor: str) -> bytes:
    """
    Bytes appended to encoder.onnx so that it also returns the final hidden state.
    Protobuf merges a repeated `graph` field, so nothing in the published file changes.
    The page does the same (js/lib/model-patch.js).
    """
    name = b"last_hidden_state"
    node = field(1, tensor.encode()) + field(2, name) + field(4, b"Identity")
    dims = field(1, field(2, b"batch")) + field(1, field(2, b"hidden_sequence")) + field(1, varint(1 << 3) + varint(1024))
    tensor_type = varint(1 << 3) + varint(1) + field(2, dims)  # float
    value_info = field(1, name) + field(2, field(1, tensor_type))
    return field(7, field(1, node) + field(12, value_info))


class Embedder:
    def __init__(self, model_dir: Path, adapter_dir: Path) -> None:
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 8
        options.log_severity_level = 3
        # float32 arithmetic in the int8 MatMuls, as onnxruntime-web computes, so passage vectors made here
        # match the query vectors the page makes
        options.add_session_config_entry("session.qdq_matmulnbits_accuracy_level", "0")
        model = (model_dir / "encoder.onnx").read_bytes() + hidden_state_patch(HIDDEN_TENSOR)
        self.session = ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])

        config = json.loads((adapter_dir / "adapter_config.json").read_text())["adapter"]
        scale = config["alpha"] / math.sqrt(config["rank"] if config["use_rslora"] else config["rank"] ** 2)
        params = {}
        for key, weight in load_file(str(adapter_dir / "adapter.safetensors")).items():
            weight = weight.T if key.endswith(".lora_A") else (weight * scale).T
            params[key] = ort.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(weight, dtype=np.float32))
        adapter = ort.AdapterFormat()
        adapter.set_adapter_version(1)
        adapter.set_model_version(1)
        adapter.set_parameters(params)
        with tempfile.TemporaryDirectory() as folder:
            file = f"{folder}/embedding.onnx_adapter"
            adapter.export_adapter(file)
            self.adapter = ort.LoraAdapter()
            self.adapter.Load(file)
        self.run_options = ort.RunOptions()
        self.run_options.add_active_adapter(self.adapter)

    def tokens(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def embed(self, text: str, limit: int) -> np.ndarray:
        ids = np.asarray([self.tokens(text)[: limit - 1] + [1]], np.int64)
        hidden = self.session.run(["last_hidden_state"], {"input_ids": ids, "attention_mask": np.ones_like(ids)},
                                  self.run_options)[0][0]
        vector = hidden.mean(0)
        return vector / np.linalg.norm(vector)


def keep_list_markers(text: str, spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """The splitter reads the "5." of a numbered step as a sentence end: move such a marker to its step."""
    spans = [list(span) for span in spans]
    for current, following in zip(spans, spans[1:]):
        marker = re.search(r"(?:^|\n)(\d{1,2}\.|[a-h]\.)\s*$", text[current[0] : current[1]])
        if marker:
            current[1] = following[0] = current[0] + marker.start(1)
    return [(start, end) for start, end in spans if text[start:end].strip()]


def build_chunks(sections: list[dict], embedder: Embedder) -> list[dict]:
    groups: list[dict] = []
    for section in sections:
        last = groups[-1] if groups else None
        if last and last["page"] == section["page"] and len(embedder.tokens(last["text"])) < MERGE_BELOW:
            last["text"] += "\n" + section["path"][-1] + "\n" + section["text"]
            continue
        groups.append(dict(section))
    cut = splitter()
    chunks = []
    for group in groups:
        text = group["text"]
        ends = np.array([end for _, end in embedder.tokenizer.encode(text, add_special_tokens=False).offsets])
        for start, end in keep_list_markers(text, cut(text, ends, CHUNK_TOKENS)):
            chunks.append({"text": text[start:end].strip(), "section": group["path"], "page": group["page"]})
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--text-dir", type=Path, required=True, help="Sphinx text build of user_manual/")
    parser.add_argument("--model-dir", type=Path, required=True, help="folder with encoder.onnx and tokenizer.json")
    parser.add_argument("--adapter-dir", type=Path, required=True, help="the embedding adapter folder")
    parser.add_argument("--out", type=Path, default=DEMO / "data/catalogue.trag")
    args = parser.parse_args()

    sections = manual_sections(args.text_dir)
    if not sections:
        sys.exit(f"no sections found under {args.text_dir}")
    embedder = Embedder(args.model_dir, args.adapter_dir)
    chunks = build_chunks(sections, embedder)
    vectors = np.stack([embedder.embed("passage: " + c["text"], 512) for c in chunks]).astype("<f4")

    def holds(index: int, marker: str) -> bool:
        chunk = chunks[index]
        return " ".join(marker.lower().split()) in " ".join(" ".join([*chunk["section"], chunk["text"]]).replace("**", "").lower().split())

    for question, marker in EXAMPLES:
        order = np.argsort(-(vectors @ embedder.embed("query: " + question, 64)))
        if not any(holds(int(i), marker) for i in order[:5]):
            sys.exit(f"example question does not retrieve its answer: {question}")

    header = {
        "document": {"title": "Nextcloud User Manual", "release": "Nextcloud 35", "pages": len({c["page"] for c in chunks}),
                     "publisher": "Nextcloud GmbH and Nextcloud contributors", "license": "CC BY 3.0",
                     "licenseUrl": "https://creativecommons.org/licenses/by/3.0/", "url": MANUAL_URL,
                     "source": f"https://github.com/nextcloud/documentation/tree/{MANUAL_COMMIT}/user_manual"},
        "dimensions": int(vectors.shape[1]),
        "chunkTokens": CHUNK_TOKENS,
        "chunks": chunks,
        "examples": [question for question, _ in EXAMPLES],
    }
    encoded = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode()
    head = b"TRAG" + struct.pack("<II", 1, len(encoded)) + encoded
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(head + b"\0" * (-len(head) % 4) + vectors.tobytes())
    print(f"{args.out}: {len(chunks)} chunks, {args.out.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
