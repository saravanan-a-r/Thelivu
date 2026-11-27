"""
The text metrics: SARI against its published value, and the behaviours the
acceptance bar depends on.
"""

from __future__ import annotations

import pytest

from src import text_metrics as tm


def test_sari_reproduces_the_huggingface_documented_example():
    """HuggingFace `evaluate`'s SARI card: 26.953601953601954."""
    score = tm.sentence_sari(
        "About 95 species are currently accepted.",
        "About 95 you now get in.",
        [
            "About 95 species are currently known.",
            "About 95 species are now accepted.",
            "95 species are now accepted.",
        ],
    )
    assert score == pytest.approx(26.953601953601954, abs=1e-9)


def test_sari_ranks_the_reference_above_a_copy_of_the_input():
    """
    Ordering only: under HuggingFace's 0/0 = 1 convention a copy deletes
    nothing and gets full deletion precision, so it still scores ~88 here.
    That is why copy_rate and length_ratio are tracked beside SARI.
    """
    source = "Please make sure that you submit the report by Friday."
    reference = "Submit the report by Friday."
    assert tm.sentence_sari(source, reference, [reference]) == pytest.approx(100.0)
    assert tm.sentence_sari(source, source, [reference]) < 90.0


def test_chrf_extremes_and_whitespace_insensitivity():
    assert tm.sentence_chrf("the cat sat", "the cat sat") == pytest.approx(100.0)
    assert tm.sentence_chrf("thecat sat", "the cat sat") == pytest.approx(100.0)
    assert tm.sentence_chrf("xyz", "abc") == 0.0


def test_protected_spans_cover_the_things_a_rewrite_must_not_change():
    text = "See https://ex.com/a?b=1. Mail a.b@ex.com or @bob, run `ls -la` 3 times at 10:30 (95%)."
    assert tm.protected_spans(text) == ["https://ex.com/a?b=1", "a.b@ex.com", "@bob", "`ls -la`", "3", "10:30", "95%"]
    assert tm.span_preservation(text, "At 10:30 run `ls -la` 3 times; see https://ex.com/a?b=1, mail a.b@ex.com or @bob (95%)") == 1.0
    assert tm.span_preservation(text, "Run ls 3 times at 10:30.") == pytest.approx(2 / 7)
    assert tm.span_preservation("no numbers here", "anything") is None


def test_loop_detection_and_novel_words():
    assert tm.has_loop("I am not sure. I am not sure. I am not sure.")
    assert not tm.has_loop("I am not sure. I am quite sure now.")
    assert tm.novel_word_rate("the report is due friday", "the report is due friday") == 0.0
    assert tm.novel_word_rate("the report is due friday", "the invoice is due friday") == pytest.approx(0.2)


def test_13a_tokenization_splits_punctuation_but_not_numbers():
    """sacreBLEU's '13a' rules: '.' and ',' stay inside numbers, a dash after a digit splits."""
    assert tm.tokenize_13a("Hello, world.") == "Hello , world ."
    assert tm.tokenize_13a("It costs $3.50 or 1,000 &amp; more") == "It costs $ 3.50 or 1,000 & more"
    assert tm.tokenize_13a("pages 10-20") == "pages 10 - 20"
    assert tm.tokenize_13a("line one\nline two") == "line one line two"


def test_words_are_lowercased_and_keep_one_apostrophe_suffix():
    assert tm.words("Don't STOP at 42!") == ["don't", "stop", "at", "42"]


def test_chrf_edge_cases():
    assert tm.sentence_chrf("", "") == 100.0
    assert tm.sentence_chrf("abc", "") == 0.0
    assert tm.sentence_chrf("", "abc") == 0.0
    assert 0.0 < tm.sentence_chrf("the cat sat", "the cat sat down") < 100.0


def test_loop_needs_the_full_count_of_repeats():
    assert not tm.has_loop("a b c a b c")
    assert tm.has_loop("a b c a b c a b c")
    assert tm.has_loop("no no no no no")
    assert not tm.has_loop("")


def test_novel_word_rate_of_an_output_without_words_is_none():
    assert tm.novel_word_rate("the report", "...") is None


def test_distinct_n_counts_unique_ngrams_across_outputs():
    assert tm.distinct_n([]) == 0.0
    assert tm.distinct_n(["a b c", "d e f"]) == 1.0
    assert tm.distinct_n(["a b", "a b"]) == pytest.approx(0.5)  # one bigram, seen twice


def test_length_ratio_is_output_over_source_characters():
    assert tm.length_ratio("abcd", "ab") == pytest.approx(0.5)
    assert tm.length_ratio("", "abc") == pytest.approx(3.0)
