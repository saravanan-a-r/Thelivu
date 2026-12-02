"""
Building samples: chunking a gold passage, and the answer checks that keep
a distractor from secretly holding the answer.

`split_chunks` uses the project tokenizer (tracked in the repo), so the
token limits here are the real ones.
"""

from __future__ import annotations

import build_samples as bs
from make_queries import query_text

TEXT = (
    "The river rises in the northern hills. It flows south for 300 kilometres. "
    "Several towns grew along its banks in the 1800s. Today it is a protected area. "
    "Fishing is allowed only in summer."
)


def test_chunks_are_whole_sentences_in_order():
    pieces = bs.split_chunks(TEXT, limit=20)
    assert len(pieces) > 1
    assert " ".join(pieces) == TEXT
    for piece in pieces:
        assert piece.endswith(".")


def test_a_chunk_stays_within_the_limit_unless_one_sentence_exceeds_it():
    for piece in bs.split_chunks(TEXT, limit=20):
        assert bs.ntok(piece) <= 20 or len(bs._SENT.split(piece)) == 1
    assert bs.split_chunks(TEXT, limit=10_000) == [TEXT]


def test_answer_strings_are_matched_as_whole_words():
    rec = {"answer_kind": "span", "answerable": True, "answer": "Paris", "short_answers": ["City of Light"]}
    strings = bs.answer_strings(rec)
    assert bs.contains_any(bs.norm("They moved to Paris in May."), strings)
    assert bs.contains_any(bs.norm("Known as the city of light."), strings)
    assert not bs.contains_any(bs.norm("Parisian cafes are busy."), strings)


def test_yes_no_and_unanswerable_records_have_no_answer_strings():
    assert bs.answer_strings({"answer_kind": "yesno", "answerable": True, "answer": "yes", "short_answers": []}) == []
    assert bs.answer_strings({"answer_kind": "none", "answerable": False, "answer": None, "short_answers": []}) == []


def test_a_follow_up_is_searched_with_the_previous_user_turn():
    rec = {"question": "what else did he do?", "history": [
        {"role": "user", "text": "Who was Tesla?"},
        {"role": "assistant", "text": "An inventor."},
        {"role": "user", "text": "Where did he work?"},
    ]}
    assert query_text(rec) == "Where did he work? what else did he do?"
    assert query_text({"question": "Who was Tesla?", "history": []}) == "Who was Tesla?"
