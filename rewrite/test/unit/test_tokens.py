"""
The frame's IDs are resolved by name, never assumed.
"""

from __future__ import annotations

import json

import pytest

from conftest import REAL_TOKEN_MAP
from src.errors import RewriteTokenError
from src.tokens import CLOSE_TOKEN, DEFAULT_STYLE_TOKEN, OPEN_TOKEN, RewriteTokens

FAKE_MAP = {
    "<pad>": 0,
    "</s>": 1,
    "<style:grammar>": 262,
    "<style:concise>": 263,
    "<text_to_rewrite>": 274,
    "</text_to_rewrite>": 275,
}


def test_ids_come_from_the_map_by_name():
    tokens = RewriteTokens.from_token_map(FAKE_MAP)
    assert (tokens.style_id, tokens.open_id, tokens.close_id) == (262, 274, 275)
    assert (tokens.eos_id, tokens.decoder_start_id) == (1, 0)
    assert tokens.style_token == DEFAULT_STYLE_TOKEN


def test_another_style_can_be_chosen():
    assert RewriteTokens.from_token_map(FAKE_MAP, style_token="<style:concise>").style_id == 263


@pytest.mark.parametrize("missing", [DEFAULT_STYLE_TOKEN, OPEN_TOKEN, CLOSE_TOKEN, "</s>", "<pad>"])
def test_a_map_missing_a_frame_token_is_refused(missing):
    with pytest.raises(RewriteTokenError, match="missing"):
        RewriteTokens.from_token_map({k: v for k, v in FAKE_MAP.items() if k != missing})


def test_frame_tokens_must_be_distinct():
    with pytest.raises(RewriteTokenError, match="distinct"):
        RewriteTokens(style_id=5, open_id=5, close_id=6, eos_id=1, decoder_start_id=0)


@pytest.mark.parametrize(
    "ids",
    [
        dict(style_id=-1),
        dict(open_id=True),
        dict(close_id=3.0),
        dict(eos_id="1"),
        dict(decoder_start_id=None),
    ],
)
def test_an_id_that_is_not_a_vocabulary_index_is_refused(ids):
    fields = dict(style_id=262, open_id=274, close_id=275, eos_id=1, decoder_start_id=0)
    with pytest.raises(RewriteTokenError, match="real vocabulary ID"):
        RewriteTokens(**{**fields, **ids})


@pytest.mark.parametrize("value", ["274", 274.0, True, None])
def test_a_map_entry_that_is_not_an_integer_is_refused(value):
    with pytest.raises(RewriteTokenError, match="not an integer"):
        RewriteTokens.from_token_map({**FAKE_MAP, OPEN_TOKEN: value})


# -- reading the map from disk ---------------------------------------------


def test_a_token_map_file_gives_the_same_ids_as_the_mapping(tmp_path):
    path = tmp_path / "token_map.json"
    path.write_text(json.dumps(FAKE_MAP), encoding="utf-8")
    assert RewriteTokens.from_token_map(path) == RewriteTokens.from_token_map(FAKE_MAP)
    assert RewriteTokens.from_token_map(str(path)) == RewriteTokens.from_token_map(FAKE_MAP)


def test_a_missing_token_map_file_is_reported(tmp_path):
    with pytest.raises(RewriteTokenError, match="not found"):
        RewriteTokens.from_token_map(tmp_path / "absent.json")


def test_a_token_map_file_that_is_not_json_is_reported(tmp_path):
    path = tmp_path / "token_map.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(RewriteTokenError, match="not valid JSON"):
        RewriteTokens.from_token_map(path)


def test_a_token_map_file_must_hold_an_object(tmp_path):
    path = tmp_path / "token_map.json"
    path.write_text(json.dumps(list(FAKE_MAP)), encoding="utf-8")
    with pytest.raises(RewriteTokenError, match="JSON object"):
        RewriteTokens.from_token_map(path)


def test_an_unsupported_token_map_source_is_refused():
    with pytest.raises(RewriteTokenError, match="unsupported"):
        RewriteTokens.from_token_map(list(FAKE_MAP.items()))


@pytest.mark.skipif(not REAL_TOKEN_MAP.is_file(), reason="tokenizer not built")
def test_the_real_vocabulary_reserves_every_frame_token():
    """The whole premise of item 4: no vocabulary change, no embedding resize."""
    tokens = RewriteTokens.from_token_map(REAL_TOKEN_MAP)
    assert len({tokens.style_id, tokens.open_id, tokens.close_id, tokens.eos_id}) == 4
