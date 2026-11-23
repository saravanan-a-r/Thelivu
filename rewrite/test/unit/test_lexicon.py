"""
The word tables: every swap must have one right answer, and that answer must
be the word that was there.

A bad entry does not raise anywhere -- it quietly trains the model to make
the wrong edit. A word listed as its own alternative yields a "corruption"
that changes nothing; a one-way pair teaches a fix the model can never see
the reverse of; a capitalised entry is never matched, because the operators
look words up lowercased. These pin the shape of the tables.
"""

from __future__ import annotations

import string

import pytest

from src.lexicon import (
    CONFUSABLE_GROUPS,
    CONFUSABLES,
    FUNCTION_WORDS,
    KEYBOARD_NEIGHBORS,
    PREPOSITION_GROUPS,
    PREPOSITIONS,
    _build_alternatives,
)

TABLES = {"confusables": CONFUSABLES, "prepositions": PREPOSITIONS}
GROUPS = {"confusables": CONFUSABLE_GROUPS, "prepositions": PREPOSITION_GROUPS}


@pytest.mark.parametrize("name", sorted(GROUPS))
def test_every_group_holds_at_least_two_distinct_words(name):
    for group in GROUPS[name]:
        assert len(group) >= 2, group
        assert len(set(group)) == len(group), group


@pytest.mark.parametrize("name", sorted(GROUPS))
def test_no_group_is_listed_twice(name):
    seen = [frozenset(group) for group in GROUPS[name]]
    assert len(set(seen)) == len(seen)


@pytest.mark.parametrize("name", sorted(TABLES))
def test_entries_are_lowercase(name):
    """The operators look words up with `.lower()`; a capital never matches."""
    for word, alternatives in TABLES[name].items():
        assert word == word.lower(), word
        assert all(other == other.lower() for other in alternatives), word


@pytest.mark.parametrize("name", sorted(TABLES))
def test_a_word_is_never_its_own_alternative(name):
    for word, alternatives in TABLES[name].items():
        assert word not in alternatives
        assert len(set(alternatives)) == len(alternatives), word


@pytest.mark.parametrize("name", sorted(TABLES))
def test_every_swap_can_be_undone(name):
    """If `a` can be corrupted into `b`, then `b` can be corrupted into `a`."""
    table = TABLES[name]
    for word, alternatives in table.items():
        for other in alternatives:
            assert word in table[other], (word, other)


@pytest.mark.parametrize("name", sorted(TABLES))
def test_every_grouped_word_has_an_entry(name):
    words = {word for group in GROUPS[name] for word in group}
    assert set(TABLES[name]) == words


def test_alternatives_from_several_groups_are_merged_in_group_order():
    table = _build_alternatives((("where", "were"), ("was", "were"), ("were", "where")))
    assert table["were"] == ("where", "was")
    assert table["where"] == ("were",)
    assert table["was"] == ("were",)


def test_a_word_in_two_real_groups_gets_both():
    assert set(CONFUSABLES["were"]) >= {"where", "was"}


def test_function_words_are_lowercase_single_words():
    for word in FUNCTION_WORDS:
        assert word == word.lower() and word.isalpha(), word


# -- keyboard neighbours ------------------------------------------------------


def test_every_letter_has_neighbours():
    assert sorted(KEYBOARD_NEIGHBORS) == list(string.ascii_lowercase)
    assert all(KEYBOARD_NEIGHBORS.values())


def test_neighbours_are_other_lowercase_letters():
    for key, neighbours in KEYBOARD_NEIGHBORS.items():
        assert key not in neighbours, key
        assert set(neighbours) <= set(string.ascii_lowercase), key
        assert len(set(neighbours)) == len(neighbours), key


def test_neighbourhood_is_symmetric():
    """A key next to another is next to it both ways on a physical keyboard."""
    for key, neighbours in KEYBOARD_NEIGHBORS.items():
        for other in neighbours:
            assert key in KEYBOARD_NEIGHBORS[other], (key, other)
