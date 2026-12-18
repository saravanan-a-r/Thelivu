"""Messages between clients and servers: tensor bundles, search vectors, result files and load profiles."""
import json

import numpy as np
import pytest
from fastapi import HTTPException

from paper_benchmark.common.results import compare
from paper_benchmark.common.search_route import parse_vector
from paper_benchmark.common.wire import header, pack, unpack
from paper_benchmark.load_test.scenarios import read_profiles

from .test_text import run_node


def test_bundle_round_trip():
    tensors = {"a": np.arange(6, dtype=np.float32).reshape(1, 2, 3), "b": np.zeros((0, 4), np.float32), "c": np.ones(5, np.float32)}
    out = unpack(pack(tensors))
    assert list(out) == ["a", "b", "c"]
    for name, tensor in tensors.items():
        np.testing.assert_array_equal(out[name], tensor)


def test_bundle_header_and_data_concatenate_to_the_packed_message():
    tensors = {"x": np.full((2, 2), 3.5, np.float32)}
    assert header({"x": (2, 2)}) + tensors["x"].tobytes() == pack(tensors)


def test_bundle_from_the_browser_is_read_by_the_server():
    from paper_benchmark.common.config import REPO_ROOT
    wire_js = (REPO_ROOT / "paper_benchmark/common/web/wire.js").as_uri()
    script = f"""
import {{ pack }} from '{wire_js}';
const bytes = new Uint8Array(pack([{{ name: 'k', dims: [1, 2], data: Float32Array.of(1.5, -2) }},
                                    {{ name: 'v', dims: [3], data: Float32Array.of(7, 8, 9) }}]));
console.log(JSON.stringify(Array.from(bytes)));
"""
    out = unpack(bytes(run_node(script)))
    np.testing.assert_array_equal(out["k"], [[1.5, -2]])
    np.testing.assert_array_equal(out["v"], [7, 8, 9])


@pytest.mark.parametrize("message", [b"", b"\x05\x00\x00\x00{}", pack({"a": np.ones(3, np.float32)})[:-4],
                                     pack({"a": np.ones(3, np.float32)}) + b"\0\0\0\0"])
def test_malformed_bundles_are_refused(message):
    with pytest.raises((ValueError, KeyError)):
        unpack(message)


def test_search_vector_must_be_1024_finite_float32():
    assert parse_vector(np.ones(1024, "<f4").tobytes()).shape == (1024,)
    for body in (np.ones(1023, "<f4").tobytes(), np.full(1024, np.nan, "<f4").tobytes()):
        with pytest.raises(HTTPException):
            parse_vector(body)


def test_compare_matches_rows_by_id():
    a = [{"id": "1", "answer_ids": [5, 6], "passages": [{"id": "3"}]}, {"id": "2", "answer_ids": [7], "passages": [{"id": "4"}]}]
    b = [{"id": "2", "answer_ids": [8], "passages": [{"id": "4"}]}, {"id": "1", "answer_ids": [5, 6], "passages": [{"id": "9"}]}]
    report = compare(a, b)
    assert report["compared"] == 2 and report["identical_answers"] == 1
    assert report["different_answers"] == ["2"] and report["different_passages"] == ["1"]


def test_profiles_from_a_browser_split_run(tmp_path):
    row = {"id": "q1", "input_tokens": 900, "answer_ids": [1, 2, 3], "finished": True, "network": {},
           "timings_ms": {"total": 5000, "search": 100, "encode": 800, "answer": 4600},
           "server": {"steps": 4, "compute_ms": 400}}
    path = tmp_path / "split.jsonl"
    path.write_text(json.dumps(row) + "\n")
    profile = read_profiles(path)["q1"]
    assert profile.input_tokens == 900 and profile.steps == 4
    assert profile.client_ms == 5000 - 100 - 400
    assert profile.client_step_ms == (4600 - 800 - 400) / 4
