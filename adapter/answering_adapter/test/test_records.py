"""
The common record and the duplicate key.

Every source goes through `record` and `problems`, and `dedup.key` decides
which training records are the same. A regression here does not fail a run;
it silently keeps answers for unanswerable questions, or lets a held-out
question leak into training under a whitespace or accent variant.
"""

from __future__ import annotations

import common
import dedup


def build(**overrides):
    fields = dict(
        source="squad_v2", oid="1", split="train", question="  Who  wrote it? ",
        passages=[{"title": "Book", "text": "It was written by Ann."}], gold=[0, 0],
        answer="Ann", short_answers=["Ann", " Ann "], evidence=["written by Ann"],
    )
    fields.update(overrides)
    return common.record(**fields)


def test_text_is_normalised_and_gold_deduplicated():
    rec = build()
    assert rec["id"] == "squad_v2:1"
    assert rec["question"] == "Who wrote it?"
    assert rec["gold"] == [0]
    assert rec["short_answers"] == ["Ann"]
    assert rec["answerable"] and common.problems(rec) == []


def test_an_unanswerable_record_carries_no_answer_material():
    for answer in (None, ""):
        rec = build(answer=answer)
        assert not rec["answerable"]
        assert rec["answer"] is None
        assert rec["gold"] == [] and rec["short_answers"] == [] and rec["evidence"] == []
        assert rec["answer_kind"] == "none"


def test_problems_name_each_defect():
    assert common.problems(build(question=" ")) == ["empty question"]
    assert common.problems(build(gold=[3])) == ["gold out of range"]
    assert common.problems(build(split="dev")) == ["bad split"]
    assert common.problems(build(history=[{"role": "system", "text": "x"}])) == ["bad history"]
    assert common.problems(build(passages=[{"text": " "}], gold=[0])) == ["empty passage"]


def test_clean_keeps_the_text_but_not_its_spacing():
    assert common.clean("café\n\t costs  $3") == "café costs $3"
    assert common.clean(None) == ""


def test_the_duplicate_key_ignores_case_spacing_and_accents():
    first = build(question="Who wrote Café Society?")
    second = build(question="who  wrote cafe society")
    assert dedup.key(first) == dedup.key(second)


def test_the_duplicate_key_tells_conversations_apart():
    alone = build()
    in_chat = build(history=[{"role": "user", "text": "Tell me about the book."}])
    other_gold = build(passages=[{"title": "Book", "text": "Bob wrote it."}])
    assert dedup.key(alone) != dedup.key(in_chat)
    assert dedup.key(alone) != dedup.key(other_gold)
