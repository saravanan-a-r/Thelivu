"""
Tests for the chain record itself: what one line holds, and the hashing
underneath it.

`test_checkpoint_hash.py` covers the chain as a history (order, tampering,
torn lines). These cover the single record, where a regression would still
produce a well-formed file that no longer proves what it claims to: a nested
file left out of the hash, a size that does not match the files, a digest
that depends on the order the filesystem listed them in.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from src import hashing
from src.chain import (
    GENESIS,
    RECORD_VERSION,
    append_record,
    build_record,
    last_record,
    read_records,
    record_checkpoint,
)
from src.hashing import directory_bytes, hash_directory, hash_file, root_hash


@pytest.fixture
def checkpoint(tmp_path: Path) -> Path:
    """A checkpoint with a nested file, as an optimizer shard directory would be."""
    directory = tmp_path / "checkpoint-500"
    (directory / "shards").mkdir(parents=True)
    (directory / "model.safetensors").write_bytes(b"weights")
    (directory / "config.json").write_text('{"model_type": "t5"}')
    (directory / "shards" / "optimizer-0.pt").write_bytes(b"\x00" * 300)
    return directory


# -- hashing ----------------------------------------------------------------


def test_a_file_larger_than_one_read_hashes_like_the_whole_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The streaming loop must not drop or repeat a block at a boundary."""
    monkeypatch.setattr(hashing, "_CHUNK_BYTES", 7)
    data = bytes(range(256)) * 3  # not a multiple of the block size
    path = tmp_path / "blob.bin"
    path.write_bytes(data)
    assert hash_file(path) == hashlib.sha256(data).hexdigest()


def test_nested_files_are_hashed_under_their_relative_posix_path(checkpoint: Path) -> None:
    files = hash_directory(checkpoint)
    assert sorted(files) == ["config.json", "model.safetensors", "shards/optimizer-0.pt"]
    assert files["shards/optimizer-0.pt"] == hash_file(checkpoint / "shards" / "optimizer-0.pt")


def test_the_root_hash_does_not_depend_on_listing_order() -> None:
    files = {"b.json": "1" * 64, "a.bin": "2" * 64, "c/d.pt": "3" * 64}
    reordered = dict(reversed(list(files.items())))
    assert root_hash(files) == root_hash(reordered)


def test_the_root_hash_changes_when_any_file_does() -> None:
    files = {"a.bin": "2" * 64, "b.json": "1" * 64}
    assert root_hash(files) != root_hash({**files, "a.bin": "4" * 64})
    assert root_hash(files) != root_hash({**files, "c.txt": "1" * 64})
    assert root_hash(files) != root_hash({"a.bin": "2" * 64, "renamed.json": "1" * 64})


def test_directory_bytes_counts_every_file(checkpoint: Path) -> None:
    assert directory_bytes(checkpoint) == len(b"weights") + len('{"model_type": "t5"}') + 300


# -- one record ---------------------------------------------------------------


def test_a_record_describes_the_directory_it_was_built_from(checkpoint: Path) -> None:
    record = build_record(checkpoint, 500)
    files = hash_directory(checkpoint)
    assert record["version"] == RECORD_VERSION
    assert record["step"] == 500
    assert record["checkpoint"] == "checkpoint-500"
    assert record["algorithm"] == "sha256"
    assert record["files"] == files
    assert record["checkpoint_sha256"] == root_hash(files)
    assert record["bytes"] == directory_bytes(checkpoint)
    assert record["prev_sha256"] == GENESIS


def test_a_record_links_to_the_digest_it_is_given(checkpoint: Path) -> None:
    previous = "ab" * 32
    assert build_record(checkpoint, 500, previous)["prev_sha256"] == previous


def test_a_missing_checkpoint_directory_is_refused(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        build_record(tmp_path / "checkpoint-1", 1)


def test_an_empty_checkpoint_directory_is_refused(tmp_path: Path) -> None:
    """An empty directory would record a digest that stands for nothing."""
    (tmp_path / "checkpoint-1").mkdir()
    with pytest.raises(ValueError, match="empty"):
        build_record(tmp_path / "checkpoint-1", 1)


# -- the file -----------------------------------------------------------------


def test_each_record_is_one_line_of_sorted_json(checkpoint: Path, tmp_path: Path) -> None:
    path = tmp_path / "deep" / "dir" / "hashes.jsonl"  # parents are created
    record = build_record(checkpoint, 500)
    append_record(path, record)

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert lines[0] == json.dumps(record, sort_keys=True)


def test_a_fresh_chain_has_no_records(tmp_path: Path) -> None:
    path = tmp_path / "hashes.jsonl"
    assert read_records(path) == []
    assert last_record(path) is None


def test_blank_lines_are_skipped(checkpoint: Path, tmp_path: Path) -> None:
    path = tmp_path / "hashes.jsonl"
    record_checkpoint(checkpoint, path, 500)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write("\n   \n")
    assert [record["step"] for record in read_records(path)] == [500]


def test_the_last_record_is_the_latest_step(checkpoint: Path, tmp_path: Path) -> None:
    path = tmp_path / "hashes.jsonl"
    first = record_checkpoint(checkpoint, path, 500)
    second = record_checkpoint(checkpoint, path, 600)
    assert last_record(path) == second
    assert second["prev_sha256"] == first["checkpoint_sha256"]
