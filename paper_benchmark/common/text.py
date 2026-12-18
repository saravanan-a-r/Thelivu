"""The answering adapter's input and output text, built exactly as the RAG demo's browser code builds them
(github_site/RAG_Demo/js/lib/prompt.js, answer.js and tokenizer.js), so that the server-side setups feed the
model the same token ids as the browser-side ones.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from tokenizers import Tokenizer

ESC = ""
ESCAPED_SPACE_MARK = ""
SPACE = "▁"
FRAME = {"mode": "<reserved_5>", "q_open": "<reserved_6>", "q_close": "<reserved_7>",
         "c_open": "<reserved_8>", "c_close": "<reserved_9>"}
EOS = "</s>"
_BYTE_TOKEN = re.compile(r"^<0x([0-9A-F]{2})>$")


@dataclass(frozen=True)
class Passage:
    id: str
    title: str   # "Page › Section"
    text: str
    score: float = 0.0


def escape_text(text: str) -> str:
    """A literal "▁" would decode as a space, so it is escaped as the training data was."""
    return re.sub(f"[{ESC}{SPACE}]", lambda m: ESC + ESC if m.group() == ESC else ESC + ESCAPED_SPACE_MARK, text)


def unescape_text(text: str) -> str:
    return re.sub(f"{ESC}([{ESC}{ESCAPED_SPACE_MARK}])", lambda m: ESC if m.group(1) == ESC else SPACE, text)


class TextCodec:
    """Thelivu's tokenizer, with the browser's decoding (byte pieces joined, "▁" read as a space)."""

    def __init__(self, tokenizer_json: Path):
        self.tokenizer = Tokenizer.from_file(str(tokenizer_json))
        self.pieces = [piece for piece, _ in json.loads(tokenizer_json.read_text(encoding="utf-8"))["model"]["vocab"]]
        self.eos = self.token_id(EOS)

    def token_id(self, token: str) -> int:
        token_id = self.tokenizer.token_to_id(token)
        if token_id is None:
            raise KeyError(f"{token} is not in the vocabulary")
        return token_id

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int]) -> str:
        text, pending = [], bytearray()
        for token_id in ids:
            if not 0 <= token_id < len(self.pieces):
                continue
            piece = self.pieces[token_id]
            byte = _BYTE_TOKEN.match(piece)
            if byte:
                pending.append(int(byte.group(1), 16))
                continue
            if pending:
                text.append(pending.decode("utf-8", errors="replace"))
                pending.clear()
            text.append(piece.replace(SPACE, " "))
        if pending:
            text.append(pending.decode("utf-8", errors="replace"))
        return "".join(text)

    def query_ids(self, question: str, prefix: str, limit: int) -> list[int]:
        """The embedding adapter's input: prefix + question, cut to `limit` tokens including the end token."""
        return self.encode(prefix + question)[:limit - 1] + [self.eos]

    def answer_input(self, question: str, passages: list[Passage], limit: int) -> tuple[list[int], int]:
        """<mode> <q> question </q> <c> [1] title: text </c> ... </s>, and how many passages fitted."""
        frame = {key: self.token_id(token) for key, token in FRAME.items()}
        ids = [frame["mode"], frame["q_open"], *self.encode(escape_text(question)), frame["q_close"]]
        used = 0
        for passage in passages:
            block = [frame["c_open"], *self.encode(escape_text(f"[{used + 1}] {passage.title}: {passage.text}")),
                     frame["c_close"]]
            if len(ids) + len(block) + 1 > limit:
                break
            ids += block
            used += 1
        return ids + [self.eos], used

    def answer_text(self, ids: list[int]) -> str:
        return clean_answer(unescape_text(self.decode(ids)))


# ---- clean_answer: the same rules as answer.js
# JavaScript's \d and \b are ASCII-only, so they are spelled out here; \s is Unicode-aware in both.
_CITE = re.compile(r"\s*\[[0-9]+\]")
_STEP = re.compile(r"^([0-9]+)\.\s+")
_SENTENCE = re.compile(r"(?<!(?<![A-Za-z0-9_])[A-Z]\.)(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
_WORD = re.compile(r"[a-z0-9]+")


def _words(unit: str) -> set[str]:
    return set(_WORD.findall(_CITE.sub(" ", _STEP.sub("", unit, count=1)).lower()))


def _repeats(unit: str, seen: list[set[str]]) -> bool:
    words = _words(unit)
    if len(words) < 6:
        return False
    return any(len(s) >= 6 and words <= s and len(s - words) <= 2 for s in seen)


def clean_answer(text: str) -> str:
    """Drops a sentence or numbered step that only repeats an earlier one, then renumbers the steps."""
    seen: list[set[str]] = []
    out: list[str] = []
    step = 0
    for raw in text.split("\n"):
        line = raw.strip()
        if not line:
            continue
        if _STEP.match(line):
            if _repeats(line, seen):
                continue
            seen.append(_words(line))
            step += 1
            out.append(_STEP.sub(f"{step}. ", line, count=1))
            continue
        kept = []
        for sentence in _SENTENCE.split(line):
            if sentence.strip() and not _repeats(sentence, seen):
                seen.append(_words(sentence))
                kept.append(sentence.strip())
        if kept:
            out.append(" ".join(kept))
    return "\n".join(out)
