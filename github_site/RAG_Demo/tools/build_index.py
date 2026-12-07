"""
Builds data/catalogue.trag, the file the RAG demo searches, from the Salesforce guide.

    python -I github_site/RAG_Demo/tools/build_index.py \
        --pdf sales_cloud_get_started_winter27.pdf \
        --model-dir Thelivu-750M/onnx/int8 --adapter-dir Thelivu-750M-Embedding

Needs numpy, onnx, onnxruntime, tokenizers, safetensors and pdfplumber. CPU only.

Chunking: the text is cleaned (cover, contents, index, page headers and sidebar boxes
removed, headings kept above their text) and cut into whole sentences of at most 128
tokens with no overlap, by the embedding adapter's own splitter.

Vectors come from the same int8 encoder and adapter the browser runs, so the query
vectors made in the page live in the same space.

File layout (little endian):
    "TRAG" | u32 version | u32 header bytes | header JSON | zero padding to 4 bytes
    | float32 [chunks, dimensions], unit length
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import re
import struct
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pdfplumber
from safetensors.numpy import load_file
from tokenizers import Tokenizer

sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent.parent
REPO = DEMO.parent.parent
CHUNK_TOKENS = 128
HIDDEN_TENSOR = "rms_norm__3493"  # the encoder's final hidden state in the published int8 graph
PDF_SHA256 = "572f43ca39"  # first digits of the Winter '27 guide this was written for
PDF_URL = "https://resources.docs.salesforce.com/264/latest/en-us/sfdc/pdf/smb_sales_impl_guide.pdf"

# "While you wait" game: (question, words that mark the passage holding the answer).
QUIZ = [
    ("How many users can I add in one go?", "add up to 10 users at a time"),
    ("Why does my report only show 2,000 rows?", "only the first 2,000 records are displayed"),
    ("Which setting controls what data a person can see?", "Roles determine what data users can see"),
    ("I have far too many rows for the wizard. What now?", "you may need to use the Data Loader"),
    ("Can I get rid of a standard field we never use?", "You can’t delete standard fields, but you can hide them"),
    ("How do my teammates get to see my dashboard?", "share the folder where you saved it"),
    ("How do I find out who changed a record?", "who made the change"),
]
# Example questions offered under the question box, with the words that answer them.
EXAMPLES = [
    ("How do I add multiple users?", "Click Add Multiple Users"),
    ("Which tool should I use to import our data?", "Data Import Wizard"),
    ("How do I create a dashboard?", "Click New Dashboard"),
    ("Can I rename Accounts to Companies?", "“Accounts” object"),
    ("How should I prepare my users for go-live?", "train your users"),
]


def extract_sections(pdf_path: Path) -> list[dict]:
    """Headings (by font size) with their paragraphs and the PDF page of each paragraph."""
    lines = []
    with pdfplumber.open(pdf_path) as pdf:
        for number, page in enumerate(pdf.pages, 1):
            # The "Editions" and "User permissions" sidebar boxes would interleave with the body text.
            page = page.filter(lambda o: not (o.get("object_type") == "char" and o["x0"] >= 435
                                              and "VAGRounded" in o["fontname"] and round(o["size"], 1) in (9.5, 11.0)))
            found = page.extract_text_lines()
            head = " ".join(line["text"] for line in found[:3])
            if (number <= 2 or "CONTENTS" in head or re.match(r"(Contents|INDEX|Index)\b", head)
                    or sum(". . ." in line["text"] for line in found) > 3):
                continue
            for line in found:
                if 60 <= line["top"] <= 735:  # drops the running header and the page number
                    char = line["chars"][0]
                    lines.append({"page": number, "top": line["top"], "size": round(char["size"], 1),
                                  "font": char["fontname"].split("+")[-1], "text": line["text"].strip()})

    sections: list[dict] = []
    path: dict[int, str] = {}
    previous = None
    for line in lines:
        size, text = line["size"], line["text"]
        if size >= 13:
            level = 1 if size >= 20 else 2 if size >= 17 else 3 if size >= 15 else 4
            wrapped = (previous and previous["size"] == size and previous["page"] == line["page"]
                       and line["top"] - previous["top"] < 30)
            if wrapped:
                path[level] += " " + text
                sections[-1]["path"][-1] = path[level]
            else:
                path = {k: v for k, v in path.items() if k < level}
                path[level] = text
                sections.append({"path": [path[k] for k in sorted(path)], "page": line["page"], "paras": []})
            previous = line
            continue
        paras = sections[-1]["paras"]
        same_page = previous is not None and line["page"] == previous["page"]
        gap = line["top"] - previous["top"] if same_page else 0
        starts_paragraph = (
            not paras or previous["size"] >= 13 or text.startswith("•") or re.match(r"\d+\. ", text)
            or gap > 15 or (line["font"].startswith("MyriadPro-Semibold") and gap > 13.5)
            or (not same_page and paras[-1][0].rstrip().endswith((".", ":")))
        )
        if starts_paragraph:
            paras.append([text, line["page"]])
        else:
            paras[-1][0] += " " + text
        previous = line
    return sections


def title_case(heading: str) -> str:
    return heading.title().replace("’S", "’s") if heading.isupper() else heading


def build_document(sections: list[dict]):
    """One string, plus the character range of every paragraph and section in it."""
    document, paragraphs, ranges = "", [], []
    for section in sections:
        if not section["paras"]:
            continue
        start = len(document)
        names = [title_case(name) for name in section["path"]]
        document += names[-1] + "\n"
        for index, (text, page) in enumerate(section["paras"]):
            if index:
                document += "\n"
            paragraphs.append((len(document), len(document) + len(text), page))
            document += text
        ranges.append((start, len(document), names, section["page"]))
        document += "\n\n"
    return document, paragraphs, ranges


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
        import tempfile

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


def keep_list_markers(document: str, spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """The splitter reads the "5." of a numbered step as a sentence end: move such a marker to its step."""
    spans = [list(span) for span in spans]
    for current, following in zip(spans, spans[1:]):
        marker = re.search(r"(?:^|\n)(\d{1,2}\.|[a-h]\.)\s*$", document[current[0] : current[1]])
        if marker:
            current[1] = following[0] = current[0] + marker.start(1)
    return [(start, end) for start, end in spans if document[start:end].strip()]


def overlap(a: int, b: int, x: int, y: int) -> int:
    return max(0, min(b, y) - max(a, x))


def snippet(text: str, marker: str | None, size: int = 190) -> str:
    flat = " ".join(text.split())
    at = flat.find(marker) if marker else 0
    start = max(0, at - 60) if at > 0 else 0
    if start:
        start = flat.index(" ", start) + 1
    piece = flat[start : start + size]
    if start + size < len(flat):
        piece = piece.rsplit(" ", 1)[0] + "…"
    return ("…" if start else "") + piece


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True, help="folder with encoder.onnx and tokenizer.json")
    parser.add_argument("--adapter-dir", type=Path, required=True, help="the embedding adapter folder")
    parser.add_argument("--out", type=Path, default=DEMO / "data/catalogue.trag")
    args = parser.parse_args()

    digest = hashlib.sha256(args.pdf.read_bytes()).hexdigest()
    if not digest.startswith(PDF_SHA256):
        sys.exit(f"{args.pdf} is not the guide this script was written for (sha256 {digest[:10]})")

    document, paragraphs, sections = build_document(extract_sections(args.pdf))
    embedder = Embedder(args.model_dir, args.adapter_dir)
    ends = np.array([end for _, end in embedder.tokenizer.encode(document, add_special_tokens=False).offsets])

    chunks = []
    for start, end in keep_list_markers(document, splitter()(document, ends, CHUNK_TOKENS)):
        text = document[start:end].strip()
        _, _, names, _ = max(sections, key=lambda s: overlap(start, end, s[0], s[1]))
        page = next((p for a, b, p in paragraphs if overlap(start, end, a, b)), None)
        if page is None:  # a chunk that holds only a heading
            page = next(p for s, e, _, p in sections if overlap(start, end, s, e))
        chunks.append({"text": text, "section": names, "page": page})
    vectors = np.stack([embedder.embed("passage: " + c["text"], 512) for c in chunks]).astype("<f4")

    def holds(index: int, marker: str) -> bool:
        return marker in " ".join(chunks[index]["text"].split())

    def ranking(question: str) -> tuple[np.ndarray, np.ndarray]:
        scores = vectors @ embedder.embed("query: " + question, 64)
        return np.argsort(-scores), scores

    headings = {names[-1] for _, _, names, _ in sections}

    def without_headings(text: str) -> str:
        return "\n".join(line for line in text.split("\n") if line not in headings)

    quiz = []
    rng = np.random.default_rng(7)
    for question, marker in QUIZ:
        order, scores = ranking(question)
        right = next(int(i) for i in order if holds(int(i), marker))
        # Two wrong passages the model itself found tempting.
        wrong = [int(i) for i in order if not holds(int(i), marker)][:2]
        options = [int(i) for i in rng.permutation([right, *wrong])]
        quiz.append({
            "question": question,
            # Without the heading lines, which would give the answer away.
            "options": [snippet(without_headings(chunks[i]["text"]), marker if i == right else None) for i in options],
            "answer": options.index(right),
            "model": int(np.argmax([scores[i] for i in options])),
        })

    for question, marker in EXAMPLES:
        order, _ = ranking(question)
        if not any(holds(int(i), marker) for i in order[:5]):
            sys.exit(f"example question does not retrieve its answer: {question}")

    outline = [{"names": names, "page": page} for _, _, names, page in sections]
    header = {
        "document": {"title": "Get Started with Sales Cloud", "subtitle": "Implementation Guide", "release": "Winter ’27",
                     "updated": "22 July 2026", "pages": 27, "publisher": "Salesforce, Inc.", "url": PDF_URL},
        "dimensions": int(vectors.shape[1]),
        "chunkTokens": CHUNK_TOKENS,
        "chunks": chunks,
        "outline": outline,
        "quiz": quiz,
        "examples": [question for question, _ in EXAMPLES],
    }
    encoded = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode()
    head = b"TRAG" + struct.pack("<II", 1, len(encoded)) + encoded
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(head + b"\0" * (-len(head) % 4) + vectors.tobytes())
    print(f"{args.out}: {len(chunks)} chunks, {args.out.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
