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


def test_answers_up_to_max_target_tokens_are_kept(codec, tmp_path):
    # Stage-2 answers run to 511 tokens: one at the limit loads, one token more is dropped.
    def target_of(n):
        return {**sample(), "target": "Ann wrote it [1]." + " Ann" * n}
    n = next(n for n in range(train.MAX_TARGET) if len(codec.target(target_of(n))) == train.MAX_TARGET)
    assert len(codec.target(target_of(n + 1))) == train.MAX_TARGET + 1
    path = tmp_path / "train.jsonl"
    path.write_text("".join(json.dumps({**target_of(k), "id": str(k)}) + "\n" for k in (n, n + 1)))
    rows, dropped = train.load_samples(path, codec)
    assert [s["id"] for _, _, s in rows] == [str(n)] and dropped == 1


def test_a_samples_folder_with_subfolders_loads_every_file(tmp_path):
    # Stage 2: the new rows and the stage-1 replay rows sit side by side in train/ and eval/.
    for sub, names in (("train", ("train.jsonl", "stage_1_train.jsonl")), ("eval", ("eval.jsonl", "stage_1_eval.jsonl"))):
        (tmp_path / sub).mkdir()
        for name in names:
            (tmp_path / sub / name).write_text("")
    train_files, eval_files = train.data_files(tmp_path)
    assert [p.name for p in train_files] == ["stage_1_train.jsonl", "train.jsonl"]
    assert [p.name for p in eval_files] == ["eval.jsonl", "stage_1_eval.jsonl"]


def test_a_samples_folder_with_train_and_eval_files_is_read_as_before(tmp_path):
    (tmp_path / "train.jsonl").write_text("")
    assert train.data_files(tmp_path) == ([tmp_path / "train.jsonl"], [tmp_path / "eval.jsonl"])
    with pytest.raises(SystemExit):
        train.data_files(tmp_path / "missing")


def test_several_files_are_all_loaded_and_mixed(codec, tmp_path):
    # Mixed, so that an eval limit scores rows of both files, not only the first file.
    paths = [tmp_path / "a.jsonl", tmp_path / "b.jsonl"]
    for path in paths:
        path.write_text("".join(json.dumps({**sample(), "id": f"{path.stem}{n}"}) + "\n" for n in range(50)))
    rows, dropped = train.load_samples(paths, codec)
    ids = [s["id"] for _, _, s in rows]
    assert dropped == 0 and sorted(ids) == sorted(f"{k}{n}" for k in "ab" for n in range(50))
    assert {i[0] for i in ids[:20]} == {"a", "b"}
    assert ids == [s["id"] for _, _, s in train.load_samples(paths, codec)[0]]
    assert len(train.load_samples(paths, codec, limit=10)[0]) == 10


def saved_adapter(folder, rank=16, fingerprint="f" * 64, tokens=None):
    folder.mkdir()
    (folder / "adapter.safetensors").write_bytes(b"")
    (folder / "adapter_config.json").write_text(json.dumps({
        "adapter": {"rank": rank, "targets": train.TARGETS, "trainable_tokens": tokens or list(train.FRAME.values())},
        "base": {"fingerprint": fingerprint}}))
    return folder


def test_a_matching_saved_adapter_can_start_training(tmp_path):
    assert train.init_adapter_problems(saved_adapter(tmp_path / "a"), 16, "f" * 64) == []


def test_a_saved_adapter_that_does_not_fit_this_run_is_refused(tmp_path):
    # Stage 2 continues the stage-1 adapter: another rank, frame or base would not load, or not mean the same thing.
    assert train.init_adapter_problems(tmp_path / "missing", 16, "f" * 64)
    problems = train.init_adapter_problems(saved_adapter(tmp_path / "a", rank=8, fingerprint="e" * 64,
                                                         tokens=["<reserved_5>"]), 16, "f" * 64)
    assert len(problems) == 3 and "--rank 8" in problems[0]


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
             "short_answers": short_answers, "cited": [1], "source": "dolly15k"}
        return codec.source(s), codec.target(s), s
    rows = [row("answer", "span", []), row("answer", "free", ["Ann"]), row("answer", "free", [])]
    rows[2][2]["answer"] = "A long paragraph that no output repeats word for word."

    class Model:
        config = type("Config", (), {"decoder_start_token_id": 0})()
        def eval(self): pass
        def train(self): pass

    def forward_loss(model, b, stats=None):
        stats.update(correct=1, eos_correct=1, row_nll=[1.0] * len(rows), row_tokens=[1] * len(rows))
        return torch.tensor(1.0), 1

    monkeypatch.setattr(train, "forward_loss", forward_loss)
    monkeypatch.setattr(train, "collate", lambda *a: (None,) * 5)
    monkeypatch.setattr(train, "greedy_decode", lambda *a, **k: type("R", (), {"sequences": [codec.target(r[2]) for r in rows],
                                                                              "terminated": [True] * len(rows)})())
    metrics, _ = train.evaluate(Model(), codec, rows, "cpu", max_tokens=10**6)
    assert metrics["n_answer"] == 3 and metrics["n_answer_scored"] == 2
    assert metrics["answer_hit"] == 1.0
    assert metrics["cite_exact"] == 1.0


def scored_row(kind, cited, target, source="squad_v2", answer="Ann", answer_kind="span", history=(), id_="x"):
    s = {**sample(history), "id": id_, "kind": kind, "cited": cited, "target": target, "source": source,
         "answer": answer, "answer_kind": answer_kind, "short_answers": []}
    return [], [], s


def score(rows, outputs):
    forced = {"correct": 6, "eos_correct": 2, "row_nll": {i: 2.0 * (i + 1) for i in range(len(rows))},
              "row_tokens": {i: 2 for i in range(len(rows))}}
    outs = [(i, text, 5, True) for i, text in enumerate(outputs)]
    return train.score_outputs(rows, outs, nll=sum(forced["row_nll"].values()), ntok=2 * len(rows), forced=forced)[0]


def test_the_original_metrics_keep_their_definitions():
    rows = [scored_row("answer", [1], "Ann wrote it [1]."), scored_row("answer", [2], "Ann [2]."),
            scored_row("idk", [], "I don't know.", id_="y#idk")]
    m = score(rows, ["Ann wrote it [1].", "It was Ann [1].", "I don't know."])
    assert m["answer_hit"] == 1.0 and m["cite_exact"] == 0.5 and m["cite_wrong_only"] == 0.5
    assert m["idk_recall"] == 1.0 and m["false_idk"] == 0.0 and m["no_cite"] == 0.0
    assert (m["n_answer"], m["n_answer_scored"], m["n_idk"]) == (2, 2, 1)
    assert m["eval_loss"] == 12.0 / 6


def test_citation_precision_recall_and_invented_chunk_numbers():
    rows = [scored_row("answer", [1, 2], "Ann [1][2]."), scored_row("answer", [1], "Ann [1].")]
    m = score(rows, ["Ann [1][3].", "Ann [2][9]."])        # the sample has 2 chunks: [3] and [9] do not exist
    assert m["citation/precision"] == 1 / 4 and m["citation/recall"] == 1 / 3
    assert m["citation/f1"] == 2 * (1 / 4) * (1 / 3) / (1 / 4 + 1 / 3)
    assert m["citation/out_of_range"] == 1.0


def test_idk_metrics_split_by_how_the_sample_became_unanswerable():
    rows = [scored_row("idk", [], "I don't know.", id_="a"), scored_row("idk", [], "I don't know.", id_="b#idk"),
            scored_row("answer", [1], "Ann [1].")]
    m = score(rows, ["I don't know.", "Ann [1].", "I don't know [1]."])
    assert m["idk/recall_natural"] == 1.0 and m["idk/recall_removed_gold"] == 0.0
    assert m["idk/precision"] == 0.5                         # two outputs said it, one of them on an answerable row
    assert m["false_idk"] == 1.0


def test_groups_and_generation_metrics():
    rows = [scored_row("answer", [1], "Ann wrote it [1].", source="quac", history=[{"role": "user", "text": "Hi"}]),
            scored_row("answer", [1], "Bo wrote it [1].", source="boolq", answer="Bo", answer_kind="yesno")]
    m = score(rows, ["Ann wrote it [1].", "no no no no no no no no no"])
    assert m["answer_hit_by_source/quac"] == 1.0 and m["answer_hit_by_source/boolq"] == 0.0
    assert m["answer_hit_by_kind/span"] == 1.0 and m["answer_hit_by_kind/yesno"] == 0.0
    assert m["answer/hit_with_history"] == 1.0 and m["answer/hit_without_history"] == 0.0
    assert m["generation/loop_rate"] == 0.5 and m["generation/terminated_rate"] == 1.0
    assert m["generation/token_f1_reference"] == 0.5          # 1.0 for the copy, 0.0 for the loop
    assert m["eval_loss_by_source/quac"] == 1.0 and m["eval_loss_by_source/boolq"] == 2.0
    assert m["eval_loss_by_kind/answer"] == 6.0 / 4
    assert m["eval/token_accuracy"] == 6 / 4 and m["eval/eos_accuracy"] == 1.0


def test_a_rate_with_nothing_counted_is_not_logged(tmp_path):
    rows = [scored_row("answer", [1], "Ann [1].")]
    m = score(rows, ["Ann [1]."])
    assert m["idk/precision"] is None and m["idk/cites_a_chunk"] is None      # no IDK output, no IDK row
    board = train.Board(tmp_path)
    board.scalars(1, {"a": None, "b": float("nan"), "c": 1.0, "d": True})
    board.close()
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    events = EventAccumulator(str(tmp_path))
    events.Reload()
    assert events.Tags()["scalars"] == ["c"]


def test_every_original_metric_has_a_tensorboard_tag():
    rows = [scored_row("answer", [1], "Ann [1].")]
    tags = train.eval_scalars(score(rows, ["Ann [1]."]) | {"step": 3})
    assert "step" not in tags
    assert {"eval/loss", "answer/hit", "citation/exact", "idk/recall", "answer/false_idk"} <= set(tags)
    assert all("/" in t for t in tags)


def test_token_f1_ignores_citations_and_case():
    assert train._token_f1("Ann wrote it [1].", "ann WROTE it [2]") == 1.0
    assert train._token_f1("", "") == 1.0 and train._token_f1("x", "") == 0.0
    assert train._token_f1("a b", "a c") == 0.5


@pytest.mark.filterwarnings("ignore:User provided device_type of .cuda.:UserWarning")
def test_forward_loss_stats_match_the_loss(codec):
    class Out:
        def __init__(self, logits): self.logits = logits

    class Model:
        def __call__(self, **k):
            logits = torch.full((2, 3, 5), -10.0)
            logits[0, 0, 4] = logits[0, 1, 2] = logits[0, 2, 1] = 10.0   # row 0: 4 2 1 = its labels
            logits[1, 0, 3] = logits[1, 1, 0] = 10.0                      # row 1: 3 0, label 1 at the end: missed
            return Out(logits)

    labels = torch.tensor([[4, 2, 1], [3, 1, -100]])
    b = (None, None, None, labels != -100, labels)
    stats = {}
    loss, n = train.forward_loss(Model(), b, stats)
    reference = torch.nn.functional.cross_entropy(Model()().logits.reshape(-1, 5), labels.reshape(-1),
                                                  ignore_index=-100, reduction="sum")
    assert n == 5 and torch.allclose(loss, reference)
    assert stats["correct"] == 4 and stats["eos_correct"] == 1
    assert stats["row_tokens"] == [3, 2]
    assert abs(sum(stats["row_nll"]) - float(reference)) < 1e-4
