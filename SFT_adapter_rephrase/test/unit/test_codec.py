"""
The codec: the frame around each side, decoding the model's output IDs,
and which IDs count as control tokens.

A frame that drifts from the cooldown's rewrite task, or a decode that runs
past EOS, does not fail anywhere -- it trains or scores the adapter on
something other than the product's input and output. These pin both.
"""

from __future__ import annotations

import pytest

from conftest import FAKE_TOKEN_MAP, fake_decode, fake_encode
from src.codec import Frame, TextCodec
from src.errors import SFTConfigError


def test_the_frame_ids_come_from_the_token_map(codec):
    assert codec.frame == Frame(
        style_id=FAKE_TOKEN_MAP["<style:concise>"],
        open_id=FAKE_TOKEN_MAP["<text_to_rewrite>"],
        close_id=FAKE_TOKEN_MAP["</text_to_rewrite>"],
        eos_id=FAKE_TOKEN_MAP["</s>"],
        pad_id=FAKE_TOKEN_MAP["<pad>"],
        decoder_start_id=FAKE_TOKEN_MAP["<pad>"],
    )


def test_the_frame_adds_exactly_its_overhead(codec):
    ids = codec.encode("hello")
    source = codec.frame.source(ids)
    target = codec.frame.target(ids)
    assert source == [3, 4, *ids, 5, 1]
    assert target == [*ids, 1]
    assert len(source) - len(ids) == Frame.SOURCE_OVERHEAD
    assert len(target) - len(ids) == Frame.TARGET_OVERHEAD


def test_another_style_changes_only_the_style_id():
    grammar = TextCodec(fake_encode, fake_decode, FAKE_TOKEN_MAP, "<style:grammar>")
    concise = TextCodec(fake_encode, fake_decode, FAKE_TOKEN_MAP, "<style:concise>")
    assert grammar.frame.style_id == FAKE_TOKEN_MAP["<style:grammar>"]
    assert grammar.frame.source([10])[1:] == concise.frame.source([10])[1:]


def test_a_style_token_missing_from_the_map_is_refused():
    with pytest.raises(SFTConfigError, match="style token"):
        TextCodec(fake_encode, fake_decode, FAKE_TOKEN_MAP, "<style:pirate>")


def test_decoding_stops_at_eos_and_skips_padding(codec):
    ids = codec.encode("ok")
    assert codec.decode([0, *ids, 1, *codec.encode("tail")]) == "ok"
    assert codec.decode([*ids, 0, 0]) == "ok"


def test_ordinary_pieces_and_unk_are_not_control_tokens(codec):
    assert codec.control_ids == {0, 1, 3, 4, 5, 6}
    assert not codec.contains_control(codec.encode("a plain sentence."))
    assert codec.contains_control(codec.encode("see <text_to_rewrite> here"))


def test_the_piece_lookup_is_optional(codec):
    assert codec.piece is None
    pieces = TextCodec(
        fake_encode, fake_decode, FAKE_TOKEN_MAP, "<style:concise>", piece=lambda token_id: "▁a"
    )
    assert pieces.piece(10) == "▁a"
