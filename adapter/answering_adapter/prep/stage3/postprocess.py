"""
Answer clean-up applied after decoding: drop a sentence or list step that (nearly) repeats an earlier one, then
renumber the steps 1, 2, 3, ... The stage-3 adapters, decoded greedily, sometimes come back to a step they already
wrote ("9. Select a profile ..." after "6. Select a profile ..."); an n-gram ban only makes them paraphrase it and
damages words ("picklistfield"), so the repeat is removed afterwards instead. Deterministic and cheap, the same code
can run in the browser; a correct answer has no near-duplicate lines and passes through unchanged.

    from postprocess import clean_answer
    clean_answer(text)              # -> text
"""
from __future__ import annotations

import re

CITE = re.compile(r"\s*\[\d+\]")
STEP = re.compile(r"^(\d+)\.\s+")
SENT = re.compile(r"(?<!\b[A-Z]\.)(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def _tokens(unit: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", CITE.sub(" ", STEP.sub("", unit)).lower()))


def _repeats(unit: str, seen: list[set[str]]) -> bool:
    """A repeat adds no word that the earlier unit does not have and drops at most two of its words. Parallel
    lines that differ in what matters ("On Linux ... CATALINA_OPTS" vs "On Windows ... JAVA_OPTS") are kept."""
    t = _tokens(unit)
    if len(t) < 6:
        return False
    return any(not (t - s) and len(s - t) <= 2 for s in seen if len(s) >= 6)


def clean_answer(text: str) -> str:
    seen: list[set[str]] = []
    lines_out, step_no = [], 0
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if STEP.match(line):
            if _repeats(line, seen):
                continue
            seen.append(_tokens(line))
            step_no += 1
            lines_out.append(STEP.sub(f"{step_no}. ", line, count=1))
            continue
        kept = []
        for s in SENT.split(line):
            if s.strip() and not _repeats(s, seen):
                seen.append(_tokens(s))
                kept.append(s.strip())
        if kept:
            lines_out.append(" ".join(kept))
    return "\n".join(lines_out)

