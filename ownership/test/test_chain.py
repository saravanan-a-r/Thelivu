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
from pathlib import Path

import pytest

from src import hashing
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
