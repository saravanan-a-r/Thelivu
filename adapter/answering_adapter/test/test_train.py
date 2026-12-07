"""
The training input: the frame the encoder sees, and how rows become batches.

The frame is what the released adapter is trained on; a token in the wrong
place trains a different input format than the one served. Batching must use
every row once and keep each padded batch under the token cap, or an epoch
silently skips data or runs out of memory.
"""

from __future__ import annotations

import json
import random

import pytest
import torch

import train


@pytest.fixture(scope="module")
def codec():
    return train.Codec()


def sample(history=()):
    return {
        "history": list(history),
        "question": "Who wrote it?",
        "chunks": [{"title": "Book", "text": "Ann wrote it."}, {"title": "", "text": "Unrelated."}],
        "target": "Ann wrote it [1].",
    }


def test_the_frame_wraps_each_part_in_its_reserved_tokens(codec):
    i = codec.ids
    ids = codec.source(sample())
    assert ids[0] == i["mode"] and ids[-1] == codec.eos
    assert i["h_open"] not in ids  # no history, no history block
    assert ids.count(i["q_open"]) == ids.count(i["q_close"]) == 1
    assert ids.count(i["c_open"]) == ids.count(i["c_close"]) == 2
    assert ids.index(i["q_close"]) < ids.index(i["c_open"])
    first = ids[ids.index(i["c_open"]) + 1: ids.index(i["c_close"])]
    assert codec.dec(first) == "[1] Book: Ann wrote it."


def test_history_comes_first_and_names_each_speaker(codec):
    i = codec.ids
    ids = codec.source(sample([{"role": "user", "text": "Hi"}, {"role": "assistant", "text": "Hello"}]))
    assert ids[1] == i["h_open"]
    history = ids[2: ids.index(i["h_close"])]
    assert codec.dec(history) == "user: Hi\nassistant: Hello"


def test_the_target_ends_with_eos_and_decodes_back(codec):
    target = codec.target(sample())
    assert target[-1] == codec.eos
    assert codec.dec(target) == "Ann wrote it [1]."


def test_batches_use_every_row_once_under_the_token_cap():
    rng = random.Random(0)
    rows = [([0] * rng.randrange(5, 300), [0], None) for _ in range(5000)]
    out = train.batches(rows, max_tokens=1200, rng=random.Random(1))
    assert sorted(i for b in out for i in b) == list(range(len(rows)))
    for b in out:
        assert len(b) == 1 or max(len(rows[i][0]) for i in b) * len(b) <= 1200


def test_collate_shifts_the_target_into_the_decoder_input():
    rows = [([7, 8, 9], [4, 5, 1], None), ([7], [6, 1], None)]
    enc, enc_mask, dec_in, dec_mask, labels = train.collate(rows, [0, 1], pad=0, start=0, device="cpu")
    assert enc.tolist() == [[7, 8, 9], [7, 0, 0]]
    assert dec_in.tolist() == [[0, 4, 5], [0, 6, 0]]
    assert labels.tolist() == [[4, 5, 1], [6, 1, -100]]
    assert torch.equal(dec_mask, labels != -100)
    assert enc_mask.tolist() == [[True, True, True], [True, False, False]]


def test_a_limit_takes_a_random_subset_not_the_first_lines(codec, tmp_path):
    # The final train file is grouped by category: the first lines are all one kind.
    path = tmp_path / "train.jsonl"
    with open(path, "w") as f:
        for kind in ("answer", "idk"):
            for n in range(50):
                f.write(json.dumps({**sample(), "kind": kind, "id": f"{kind}{n}"}) + "\n")
    rows, dropped = train.load_samples(path, codec, limit=20)
    assert len(rows) == 20 and dropped == 0
    assert len({s["id"] for _, _, s in rows}) == 20
    assert {s["kind"] for _, _, s in rows} == {"answer", "idk"}
    assert [s["id"] for _, _, s in rows] == [s["id"] for _, _, s in train.load_samples(path, codec, limit=20)[0]]
    everything, _ = train.load_samples(path, codec)
    assert [s["id"] for _, _, s in everything] == [f"{k}{n}" for k in ("answer", "idk") for n in range(50)]


def test_relative_paths_are_taken_from_the_adapter_folder(tmp_path):
    assert train.resolve("runs/main/best") == train.HERE / "runs/main/best"
    assert train.resolve(tmp_path) == tmp_path


def test_a_resume_names_every_setting_that_changed():
    saved = {"lr": 2e-4, "accum": 4, "train_rows": 100}
    assert train.check_resume_setup(saved, dict(saved)) == {}
    assert train.check_resume_setup(saved, {**saved, "accum": 2}) == {"accum": (4, 2)}
    assert train.check_resume_setup(saved, {**saved, "limit": 400}) == {"limit": (None, 400)}


def test_a_resume_checkpoint_is_replaced_whole(tmp_path):
    path = tmp_path / "resume.pt"
    train.save_resume(path, {"step": 1})
    train.save_resume(path, {"step": 2, "queue": [[3, 4]]})
    assert torch.load(path, weights_only=False) == {"step": 2, "queue": [[3, 4]]}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["resume.pt"]


@pytest.mark.filterwarnings("ignore:User provided device_type of .cuda.:UserWarning")
def test_answer_hit_leaves_out_answers_with_no_short_form(codec, monkeypatch):
    def row(kind, answer_kind, short_answers):
        s = {**sample(), "id": answer_kind, "kind": kind, "answer": "Ann", "answer_kind": answer_kind,
             "short_answers": short_answers, "cited": [1]}
        return codec.source(s), codec.target(s), s
    rows = [row("answer", "span", []), row("answer", "free", ["Ann"]), row("answer", "free", [])]
    rows[2][2]["answer"] = "A long paragraph that no output repeats word for word."

    class Model:
        config = type("Config", (), {"decoder_start_token_id": 0})()
        def eval(self): pass
        def train(self): pass

    monkeypatch.setattr(train, "forward_loss", lambda model, b: (torch.tensor(1.0), 1))
    monkeypatch.setattr(train, "collate", lambda *a: (None,) * 5)
    monkeypatch.setattr(train, "greedy_decode", lambda *a, **k: type("R", (), {"sequences": [codec.target(r[2]) for r in rows]})())
    metrics, _ = train.evaluate(Model(), codec, rows, "cpu", max_tokens=10**6)
    assert metrics["n_answer"] == 3 and metrics["n_answer_scored"] == 2
    assert metrics["answer_hit"] == 1.0
    assert metrics["cite_exact"] == 1.0
