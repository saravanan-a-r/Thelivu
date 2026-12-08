"""
Answering adapter: LoRA + learned frame-token embeddings on the frozen Thelivu base.

    /root/venv/bin/python -I adapter/answering_adapter/train.py --out runs/main
    ... --time-steps 30        timing run: 30 optimizer steps, prints s/step and peak memory, saves nothing
    ... --resume               continue a stopped run from runs/main/resume.pt (same settings)
    ... evaluate --adapter runs/main/best [--limit 500]
    ... --samples dataset/samples/pilot     train / evaluate on a folder with train.jsonl + eval.jsonl instead
    ... --samples dataset/stage_2           or on every *.jsonl in its train/ and eval/ (or evals/) subfolders
    ... --init-adapter runs/main/final      start training from a saved adapter instead of a new one (stage 2)
Relative --samples, --out and --adapter paths are taken from this folder, wherever the command runs.
train.sh starts TensorBoard and the run, and continues a stopped run.

Data: dataset/final/train/train.jsonl and dataset/final/evals/evals.jsonl, the cleaned final dataset.

A run with --out writes <out>/train_log.jsonl, <out>/run_config.json, TensorBoard event files in <out>/tensorboard
(TENSORBOARD_GUIDE below says what each graph is), best/ and final/ adapters and, at the end, best/eval_full.json:
best/ scored on every eval row. Step 0 is scored before training: the base with the untrained adapter (a no-op), or
with --init-adapter the adapter training starts from.

Encoder input (reserved token ids from the tokenizer, recorded in tokenizer/USED_RESERVED.md):
    <reserved_5>                                   answer mode
    <reserved_10> user: ... \n assistant: ... <reserved_11>     history (only when there is one)
    <reserved_6> question <reserved_7>
    <reserved_8> [1] title: text <reserved_9> ... one block per chunk, numbered as the answer cites them
    </s>
Decoder target: the answer with its citations, or an "I don't know" sentence, then </s>.

Reuses the rephrase engine's pieces (SFT_adapter_rephrase/src): base loading + fingerprint, LoRA attach,
adapter save/load, greedy decoding. Samples longer than the encoder window are dropped and counted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path("/home/admin1/projects/EchoMeBetter")
sys.path.insert(0, str(ROOT / "SFT_adapter_rephrase"))
from src.adapter_io import load_adapter, save_adapter  # noqa: E402
from src.base_model import load_base_model  # noqa: E402
from src.config import AdapterConfig  # noqa: E402
from src.decoding import greedy_decode  # noqa: E402
from src.interop import tokenizer_interop  # noqa: E402
from src.lora import attach_adapter  # noqa: E402
from src.text_metrics import distinct_n, has_loop, sentence_chrf, words  # noqa: E402

HERE = Path(__file__).resolve().parent
BASE = "/home/admin1/projects/huggingface/Thelivu-750M-release/Thelivu-750M"
TOKENIZER = ROOT / "tokenizer/training/output"
FRAME = {"mode": "<reserved_5>", "q_open": "<reserved_6>", "q_close": "<reserved_7>", "c_open": "<reserved_8>",
         "c_close": "<reserved_9>", "h_open": "<reserved_10>", "h_close": "<reserved_11>"}
MAX_SOURCE, MAX_TARGET = 2048, 512
TRAIN_FILE = HERE / "dataset/final/train/train.jsonl"
EVAL_FILE = HERE / "dataset/final/evals/evals.jsonl"
TARGETS = {g: ("q_proj", "k_proj", "v_proj", "o_proj") for g in
           ("encoder_self_attention", "decoder_self_attention", "decoder_cross_attention")}
TARGETS.update({g: ("gate_proj", "up_proj", "down_proj") for g in ("encoder_ffn", "decoder_ffn")})


class Codec:
    def __init__(self):
        self.sp = tokenizer_interop.load_processor(TOKENIZER / "spm.model")
        self.map = json.loads((TOKENIZER / "token_map.json").read_text())
        self.ids = {k: self.map[v] for k, v in FRAME.items()}
        self.eos, self.pad = self.map["</s>"], self.map["<pad>"]

    def enc(self, text):
        return tokenizer_interop.encode_text(self.sp, text)

    def dec(self, ids):
        out = []
        for i in ids:
            if i == self.eos:
                break
            if i != self.pad:
                out.append(int(i))
        return tokenizer_interop.unescape_markers(self.sp.decode(out))

    def source(self, s):
        i = self.ids
        ids = [i["mode"]]
        if s["history"]:
            hist = "\n".join(f"{h['role']}: {h['text']}" for h in s["history"])
            ids += [i["h_open"], *self.enc(hist), i["h_close"]]
        ids += [i["q_open"], *self.enc(s["question"]), i["q_close"]]
        for n, c in enumerate(s["chunks"], 1):
            head = f"[{n}] {c['title']}: " if c["title"] else f"[{n}] "
            ids += [i["c_open"], *self.enc(head + c["text"]), i["c_close"]]
        return ids + [self.eos]

    def target(self, s):
        return self.enc(s["target"]) + [self.eos]


def resolve(path):
    """A relative command-line path is taken from this folder, not from the working directory."""
    path = Path(path)
    return path if path.is_absolute() else HERE / path


def data_files(folder):
    """The train and eval files of a --samples folder: train.jsonl + eval.jsonl, or every *.jsonl in its train/ and
    eval/ (or evals/) subfolders (stage 2: the new data next to the stage-1 replay rows)."""
    if (folder / "train.jsonl").exists():
        return [folder / "train.jsonl"], [folder / "eval.jsonl"]
    train_files = sorted((folder / "train").glob("*.jsonl"))
    eval_files = sorted(p for sub in ("eval", "evals") for p in (folder / sub).glob("*.jsonl"))
    if not train_files or not eval_files:
        sys.exit(f"--samples {folder}: no train.jsonl, and no *.jsonl in both train/ and eval/ (or evals/)")
    return train_files, eval_files


def load_samples(paths, codec, limit=None):
    """paths: one file or a list. With a limit, a fixed random subset: the final train file is grouped by category, so
    its first lines are all one kind of sample. Several files are mixed the same way, so that an eval --limit or
    --eval-limit scores rows of every file, not only the first one."""
    paths = [paths] if isinstance(paths, (str, Path)) else list(paths)

    def read(path):
        with open(path, encoding="utf-8") as f:
            yield from f

    lines = (line for path in paths for line in read(path))
    if limit or len(paths) > 1:
        lines = list(lines)
        random.Random(0).shuffle(lines)
    rows, dropped = [], 0
    for line in lines:
        s = json.loads(line)
        src, tgt = codec.source(s), codec.target(s)
        if len(src) > MAX_SOURCE or len(tgt) > MAX_TARGET:
            dropped += 1
            continue
        rows.append((src, tgt, s))
        if limit and len(rows) >= limit:
            break
    return rows, dropped


def batches(rows, max_tokens, rng, shuffle=True):
    """Length-grouped batches capped by padded source tokens (rows x longest source)."""
    idx = list(range(len(rows)))
    if shuffle:
        rng.shuffle(idx)
    out = []
    for w in range(0, len(idx), 2048):                       # sort within windows: little padding, mixed epoch
        win = sorted(idx[w:w + 2048], key=lambda i: len(rows[i][0]))
        cur, longest = [], 0
        for i in win:
            L = len(rows[i][0])
            if cur and max(longest, L) * (len(cur) + 1) > max_tokens:
                out.append(cur)
                cur, longest = [], 0
            cur.append(i)
            longest = max(longest, L)
        if cur:
            out.append(cur)
    if shuffle:
        rng.shuffle(out)
    return out


def collate(rows, ids, pad, start, device):
    src = [rows[i][0] for i in ids]
    tgt = [rows[i][1] for i in ids]
    S, T = max(map(len, src)), max(map(len, tgt))
    enc = torch.full((len(ids), S), pad, dtype=torch.long)
    dec_in = torch.full((len(ids), T), pad, dtype=torch.long)
    labels = torch.full((len(ids), T), -100, dtype=torch.long)
    for r, (s, t) in enumerate(zip(src, tgt)):
        enc[r, :len(s)] = torch.tensor(s)
        dec_in[r, :len(t)] = torch.tensor([start] + t[:-1])
        labels[r, :len(t)] = torch.tensor(t)
    return (enc.to(device), (enc != pad).to(device), dec_in.to(device), (labels != -100).to(device),
            labels.to(device))


def forward_loss(model, b, stats=None):
    """Summed target-token NLL and the token count. With a `stats` dict, also fills (without gradient) the tokens
    predicted exactly ("correct"), the rows whose </s> is predicted where the reference ends ("eos_correct"), and
    each row's summed NLL and token count ("row_nll", "row_tokens"), in batch order."""
    enc, emask, dec_in, dmask, labels = b
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(encoder_input_ids=enc, decoder_input_ids=dec_in, encoder_attention_mask=emask,
                    decoder_attention_mask=dmask)
    logits = out.logits.float()
    token_nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100,
                                reduction="none").view(labels.shape)
    mask = labels != -100
    if stats is not None:
        with torch.no_grad():
            hit = (logits.argmax(-1) == labels) & mask
            last = mask.sum(1) - 1                                  # each row's final target token is its </s>
            stats["correct"] = int(hit.sum())
            stats["eos_correct"] = int(hit.gather(1, last.clamp(min=0).unsqueeze(1)).sum())
            stats["row_nll"] = token_nll.detach().sum(1).tolist()
            stats["row_tokens"] = mask.sum(1).tolist()
    return token_nll.sum(), int(mask.sum())


def build_model(codec, rank, device, adapter_dir=None):
    model, info = load_base_model(BASE)
    model.to(device)
    cfg = AdapterConfig(rank=rank, alpha=8.0, use_rslora=True, dropout=0.05, targets=TARGETS,
                        trainable_tokens=tuple(FRAME.values()))
    adapter = attach_adapter(model, cfg, token_ids=[codec.map[t] for t in FRAME.values()])
    for m in adapter.lora_modules.values():
        m.to(device)
    if adapter.token_delta is not None:
        adapter.token_delta.to(device)
    if adapter_dir:
        load_adapter_weights(adapter, adapter_dir)
    return model, adapter, info


def load_adapter_weights(adapter, adapter_dir):
    from safetensors.torch import load_file
    adapter.load_state_dict(load_file(str(Path(adapter_dir) / "adapter.safetensors")))


def init_adapter_problems(adapter_dir, rank, base_fingerprint):
    """Why a saved adapter cannot be the starting point of this run (empty list: it can). Its rank, LoRA targets and
    frame tokens must be the ones this run trains, and it must belong to the same base."""
    config_file = Path(adapter_dir) / "adapter_config.json"
    if not config_file.is_file() or not (Path(adapter_dir) / "adapter.safetensors").is_file():
        return [f"{adapter_dir} has no adapter_config.json + adapter.safetensors"]
    config = json.loads(config_file.read_text())
    saved, problems = config["adapter"], []
    if saved["rank"] != rank:
        problems.append(f"rank {saved['rank']}, this run trains rank {rank} (set --rank {saved['rank']})")
    if {k: list(v) for k, v in saved["targets"].items()} != {k: list(v) for k, v in TARGETS.items()}:
        problems.append("its LoRA targets differ from this run's")
    if list(saved["trainable_tokens"]) != list(FRAME.values()):
        problems.append("its frame tokens differ from this run's")
    if config["base"]["fingerprint"] != base_fingerprint:
        problems.append(f"trained on another base (fingerprint {config['base']['fingerprint'][:12]}..., "
                        f"this base {base_fingerprint[:12]}...)")
    return problems


# ---------------------------------------------------------------- evaluation
CITE = re.compile(r"\[(\d+)\]")
IDK_RE = re.compile(r"\b(i don't know|i do not know|not able to answer|don't say|doesn't say)\b", re.I)


def _norm(t):
    return " ".join(re.sub(r"[^0-9a-z]+", " ", t.lower()).split())


def _token_f1(output, reference):
    """SQuAD-style token F1 of two texts, citations left out."""
    out, ref = _norm(CITE.sub(" ", output)).split(), _norm(CITE.sub(" ", reference)).split()
    if not out or not ref:
        return float(out == ref)
    common = sum(min(out.count(w), ref.count(w)) for w in set(out) & set(ref))
    if not common:
        return 0.0
    p, r = common / len(out), common / len(ref)
    return 2 * p * r / (p + r)


def _rate(num, den):
    """num / den, or None (not logged) when nothing was counted."""
    return num / den if den else None


@torch.no_grad()
def evaluate(model, codec, rows, device, max_tokens, limit=None, no_repeat_ngram=0):
    """Greedy decoding. no_repeat_ngram is off by default: answers legitimately repeat 3-grams ("FIFA World Cup ...
    FIFA World Cup", "[2] ... [2]"), and a ban would stop the model reproducing its own references."""
    model.eval()
    rows = rows[:limit] if limit else rows
    start = model.config.decoder_start_token_id
    nll, ntok = 0.0, 0
    forced = {"correct": 0, "eos_correct": 0, "row_nll": {}, "row_tokens": {}}
    for ids in batches(rows, max_tokens, random.Random(0), shuffle=False):
        stats = {}
        l, n = forward_loss(model, collate(rows, ids, codec.pad, start, device), stats)
        nll, ntok = nll + float(l), ntok + n
        forced["correct"] += stats["correct"]
        forced["eos_correct"] += stats["eos_correct"]
        forced["row_nll"].update(zip(ids, stats["row_nll"]))
        forced["row_tokens"].update(zip(ids, stats["row_tokens"]))
    outs = []
    for ids in batches(rows, max_tokens // 2, random.Random(0), shuffle=False):
        enc, emask, *_ = collate(rows, ids, codec.pad, start, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            res = greedy_decode(model, enc, emask, max_new_tokens=MAX_TARGET, no_repeat_ngram_size=no_repeat_ngram)
        for i, seq, done in zip(ids, res.sequences, res.terminated):
            outs.append((i, codec.dec(seq), len(seq), bool(done)))
    metrics, examples = score_outputs(rows, outs, nll, ntok, forced)
    model.train()
    return metrics, examples


def score_outputs(rows, outs, nll, ntok, forced):
    """The eval metrics. outs: (row index, decoded output, generated tokens, stopped with </s>) per row; nll / ntok and
    forced: the teacher-forced pass (see forward_loss). The first eleven keys are the original metrics (best/ is
    picked from them); every other key is a TensorBoard tag, None when nothing was counted."""
    m = {"answer": 0, "answer_scored": 0, "answer_hit": 0, "cite_exact": 0, "cite_any": 0, "cite_wrong_only": 0, "idk_said_on_answerable": 0,
         "idk": 0, "idk_hit": 0, "no_cite": 0}
    examples = []
    c = {"cites": 0, "cites_gold": 0, "gold": 0, "out_of_range": 0, "said_idk": 0, "said_idk_right": 0, "idk_cited": 0,
         "loop": 0, "empty": 0, "terminated": 0, "out_tokens": 0, "length_ratio": 0.0, "chrf": 0.0, "f1": 0.0}
    group = {}                                                   # tag -> [hits, count]

    def count(tag, hit):
        g = group.setdefault(tag, [0, 0])
        g[0] += hit
        g[1] += 1

    for i, text, n_tokens, terminated in outs:
        s = rows[i][2]
        said_idk = bool(IDK_RE.search(text))
        cites = {int(x) for x in CITE.findall(text)}
        if s["kind"] == "idk":
            m["idk"] += 1
            m["idk_hit"] += said_idk and not cites
            count("idk/recall_removed_gold" if s["id"].endswith("#idk") else "idk/recall_natural", said_idk and not cites)
            c["idk_cited"] += said_idk and bool(cites)
        else:
            m["answer"] += 1
            # answer_hit looks for a short answer inside the output. A free-form answer with no short form (Dolly) is
            # a whole paragraph no output repeats word for word: it is left out of answer_hit, kept everywhere else.
            if s["answer_kind"] != "free" or s["short_answers"]:
                refs = [s["answer"], *s["short_answers"]] if s["answer_kind"] != "yesno" else [s["answer"]]
                t = " " + _norm(text) + " "
                m["answer_scored"] += 1
                hit = any(" " + _norm(r) + " " in t for r in refs if _norm(r))
                m["answer_hit"] += hit
                count(f"answer_hit_by_source/{s['source']}", hit)
                count(f"answer_hit_by_kind/{s['answer_kind']}", hit)
                count("answer/hit_with_history" if s["history"] else "answer/hit_without_history", hit)
            gold = set(s["cited"])
            m["cite_exact"] += cites == gold
            m["cite_any"] += bool(cites & gold)
            m["cite_wrong_only"] += bool(cites) and not (cites & gold)
            m["no_cite"] += not cites
            m["idk_said_on_answerable"] += said_idk
            c["cites"] += len(cites)
            c["cites_gold"] += len(cites & gold)
            c["gold"] += len(gold)
        c["out_of_range"] += any(n < 1 or n > len(s["chunks"]) for n in cites)
        c["said_idk"] += said_idk
        c["said_idk_right"] += said_idk and s["kind"] == "idk"
        c["loop"] += has_loop(text)
        c["empty"] += not text.strip()
        c["terminated"] += terminated
        c["out_tokens"] += n_tokens
        c["length_ratio"] += len(words(text)) / max(1, len(words(s["target"])))
        c["chrf"] += sentence_chrf(text, s["target"])
        c["f1"] += _token_f1(text, s["target"])
        if len(examples) < 40:
            examples.append({"id": s["id"], "q": s["question"], "ref": s["target"], "out": text})
    A, U = max(1, m["answer"]), max(1, m["idk"])
    metrics = {"eval_loss": nll / max(1, ntok), "answer_hit": m["answer_hit"] / max(1, m["answer_scored"]), "cite_exact": m["cite_exact"] / A,
               "cite_any_gold": m["cite_any"] / A, "cite_wrong_only": m["cite_wrong_only"] / A, "no_cite": m["no_cite"] / A,
               "false_idk": m["idk_said_on_answerable"] / A, "idk_recall": m["idk_hit"] / U,
               "n_answer": m["answer"], "n_answer_scored": m["answer_scored"], "n_idk": m["idk"]}
    N = len(outs)
    precision, recall = _rate(c["cites_gold"], c["cites"]), _rate(c["cites_gold"], c["gold"])
    metrics.update({
        "eval/perplexity": math.exp(min(metrics["eval_loss"], 50.0)),
        "eval/token_accuracy": _rate(forced["correct"], ntok),
        "eval/eos_accuracy": _rate(forced["eos_correct"], N),
        "citation/precision": precision, "citation/recall": recall,
        "citation/f1": 2 * precision * recall / (precision + recall) if precision and recall else None,
        "citation/out_of_range": _rate(c["out_of_range"], N),
        "idk/precision": _rate(c["said_idk_right"], c["said_idk"]),
        "idk/cites_a_chunk": _rate(c["idk_cited"], m["idk"]),
        "generation/loop_rate": _rate(c["loop"], N), "generation/empty_rate": _rate(c["empty"], N),
        "generation/terminated_rate": _rate(c["terminated"], N), "generation/output_tokens": _rate(c["out_tokens"], N),
        "generation/length_ratio": _rate(c["length_ratio"], N), "generation/chrf_reference": _rate(c["chrf"], N),
        "generation/token_f1_reference": _rate(c["f1"], N),
        "generation/distinct_2": distinct_n([text for _, text, *_ in outs]) if outs else None,
    })
    metrics.update({tag: _rate(h, n) for tag, (h, n) in sorted(group.items())})
    by = {}                                                      # tag -> [nll, tokens]
    for i, row_nll in forced["row_nll"].items():
        s = rows[i][2]
        for tag in (f"eval_loss_by_kind/{s['kind']}", f"eval_loss_by_source/{s['source']}"):
            b = by.setdefault(tag, [0.0, 0])
            b[0] += row_nll
            b[1] += forced["row_tokens"][i]
    metrics.update({tag: _rate(v, n) for tag, (v, n) in sorted(by.items())})
    return metrics, examples


# ---------------------------------------------------------------- TensorBoard
# The original metric names (eval.json, the EVAL lines) and their TensorBoard tags.
EVAL_TAGS = {"eval_loss": "eval/loss", "answer_hit": "answer/hit", "false_idk": "answer/false_idk",
             "cite_exact": "citation/exact", "cite_any_gold": "citation/any_gold", "cite_wrong_only": "citation/wrong_only",
             "no_cite": "citation/none", "idk_recall": "idk/recall", "n_answer": "counts/eval_answer",
             "n_answer_scored": "counts/eval_answer_scored", "n_idk": "counts/eval_idk"}

TENSORBOARD_GUIDE = """\
**How to read this run.** One step = one optimizer update ({accum} micro-batches of up to {max_tokens} padded source
tokens). `train/*`, `perf/*`, `progress/*` and `adapter/grad_norm/*` are logged every 10 steps (`train/*` averaged
over those 10 steps); the eval graphs every {eval_every} steps on the first {eval_limit} eval rows (the eval file is
shuffled). Step 0 = the base model with the untrained adapter (an exact no-op: LoRA B is zero, frame-token deltas are
zero), scored before training. The run `final_eval` = best/ scored on all eval rows once training ends, placed at the
best step: the numbers to report. `gpu/*`: nvidia-smi every 30 s.

| graph | what it is | what to look for |
|---|---|---|
| train/loss, train/perplexity | target-token NLL on the training batches (10-step mean) | falls fast, then slowly |
| train/loss_step | the last step's loss alone (as in train_log.jsonl) | noisy |
| train/token_accuracy, train/eos_accuracy | next token exactly right; </s> predicted where the reference ends | rise |
| train_loss_by_kind/*, train_loss_by_source/* | train loss per sample kind (answer, idk) and source dataset | every group falls |
| train/learning_rate | warmup (5%), then cosine to 10% | sanity check |
| train/grad_norm, grad_norm_max, clipped_fraction | gradient norm before clipping at 1.0 | a high clipped share for long = lr too high |
| train/skipped_steps | updates skipped on a non-finite loss or gradient | must stay 0 |
| eval/loss, eval/perplexity | NLL on the held-out eval rows | tracks train/loss; rising while train falls = overfitting |
| eval/token_accuracy, eval/eos_accuracy | as for train, on eval rows | rise |
| eval_loss_by_kind/*, eval_loss_by_source/* | eval loss per kind / source | every group falls |
| eval/selection_score, best_selection_score | answer/hit + citation/exact + idk/recall - answer/false_idk: **picks best/** | rises |
| answer/hit | a reference short answer appears in the output (Dolly free-form answers left out) | rises |
| answer/false_idk | "I don't know" said on an answerable question | low |
| answer/hit_with_history, hit_without_history | answer/hit for conversational vs single questions | both rise |
| answer_hit_by_source/*, answer_hit_by_kind/* | answer/hit per dataset and per answer kind (span, yesno, free) | where the adapter is weak |
| citation/exact, any_gold, wrong_only, none | cited chunks == gold; at least one gold; only wrong ones; no citation | exact up, wrong_only and none down |
| citation/precision, recall, f1 | cited chunk numbers vs gold chunks, over all answerable rows | rise |
| citation/out_of_range | output cites a chunk number that does not exist | ~0: invented citations |
| idk/recall, recall_natural, recall_removed_gold | "I don't know" (without a citation) on unanswerable rows; natural = SQuAD 2.0 / QuAC, removed_gold = answer passages removed | rise |
| idk/precision | of all "I don't know" outputs, the share on unanswerable rows | high |
| idk/cites_a_chunk | says "I don't know" yet cites a chunk | low |
| generation/token_f1_reference, chrf_reference | output vs reference target (token F1 without citations; chrF 0-100) | rise |
| generation/length_ratio, output_tokens | output words / reference words; generated tokens | ratio near 1 |
| generation/terminated_rate, loop_rate, empty_rate | stopped with </s> before {max_target} tokens; a word 3-gram 3+ times; empty | ~1, ~0, 0 |
| generation/distinct_2 | unique word bigrams over all outputs | a sudden drop = degenerate outputs |
| adapter/relative_delta/* | adapter change / base weight size, per projection and group | grows smoothly |
| adapter/grad_norm/* | gradient norm per target group (before clipping) | which layers learn |
| adapter/token_delta_norm/* | learned change of each frame-token embedding | grows, then settles |
| progress/* | epoch, step fraction, examples and target tokens seen | -- |
| perf/seconds_per_step, seconds_per_step_wall | training step time; wall time per step including evals | flat |
| perf/eta_hours | time left at the wall rate (the final full eval comes on top) | -- |
| perf/tokens_per_second, examples_per_second, padding_efficiency | throughput; real / padded source tokens | flat |
| perf/gpu_peak_gb, rss_gb, eval_seconds | peak GPU memory (PyTorch), process RAM, one evaluation's time | GPU below 40 GB |
| gpu/utilization_percent, memory_used_gb, sm_clock_mhz | nvidia-smi | utilization high |
| counts/* | rows scored per evaluation | constant |

Text: `run/config` = settings, data (SHA-256), base fingerprint, code version. `samples/eval` = question / reference /
output at every evaluation.
"""


class Board:
    """TensorBoard event files of a run; every call is a no-op without a directory. None and non-finite values are
    left out (a rate with nothing counted)."""

    def __init__(self, log_dir=None, purge_step=None):
        self.tb = None
        if log_dir is not None:
            from torch.utils.tensorboard import SummaryWriter
            self.tb = SummaryWriter(log_dir=str(log_dir), purge_step=purge_step)

    def scalars(self, step, values):
        if self.tb is None:
            return
        for tag, v in values.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
                self.tb.add_scalar(tag, v, step)

    def text(self, step, tag, body):
        if self.tb is not None:
            self.tb.add_text(tag, body, step)

    def histogram(self, step, tag, values):
        if self.tb is not None and values:
            self.tb.add_histogram(tag, torch.tensor(values, dtype=torch.float64), step)

    def flush(self):
        if self.tb is not None:
            self.tb.flush()

    def close(self):
        if self.tb is not None:
            self.tb.close()


def eval_scalars(metrics):
    """An evaluation's metrics under their TensorBoard tags."""
    return {EVAL_TAGS.get(k, k): v for k, v in metrics.items() if k != "step"}


def samples_markdown(examples, n=8):
    cell = lambda t: str(t).replace("|", "\\|").replace("\n", " ")  # noqa: E731
    lines = ["| id | question | reference | output |", "|---|---|---|---|"]
    lines += [f"| {cell(e['id'])} | {cell(e['q'])} | {cell(e['ref'])} | {cell(e['out'])} |" for e in examples[:n]]
    return "\n".join(lines)


def group_grad_norms(adapter):
    """Pre-clipping gradient norm per target group and of the frame-token delta, with one GPU sync."""
    groups = {}
    for name, module in adapter.lora_modules.items():
        for p in (module.lora_A, module.lora_B):
            if p.grad is not None:
                groups.setdefault(adapter.module_groups[name], []).append(p.grad.detach().float().norm())
    if adapter.token_delta is not None and adapter.token_delta.delta.grad is not None:
        groups["token_delta"] = [adapter.token_delta.delta.grad.detach().float().norm()]
    if not groups:
        return {}
    names = sorted(groups)
    norms = torch.stack([torch.linalg.vector_norm(torch.stack(groups[g])) for g in names]).tolist()
    return {f"adapter/grad_norm/{g}": v for g, v in zip(names, norms)}


def adapter_scalars(adapter, token_names):
    out = {f"adapter/relative_delta/{k}": v for k, v in adapter.relative_delta_norms().items()}
    out.update({f"adapter/token_delta_norm/{token_names[t]}": v for t, v in adapter.token_delta_norms().items()})
    return out


class GpuTelemetry(threading.Thread):
    """nvidia-smi every 30 s into the run's TensorBoard, against the current training step. Read-only; a failed
    sample is skipped."""

    def __init__(self, board, current_step, every=30.0):
        super().__init__(daemon=True)
        self.board, self.current_step, self.every = board, current_step, every
        self.stopped = threading.Event()

    def run(self):
        while not self.stopped.wait(self.every):
            try:
                line = subprocess.run(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,clocks.sm", "--format=csv,noheader,nounits"],
                    check=True, capture_output=True, text=True, timeout=20).stdout.splitlines()[0]
                util, mem, clock = (float(x) for x in line.split(","))
            except (OSError, subprocess.SubprocessError, ValueError, IndexError):
                continue
            self.board.scalars(self.current_step(), {"gpu/utilization_percent": util, "gpu/memory_used_gb": mem / 1024,
                                                     "gpu/sm_clock_mhz": clock})

    def stop(self):
        self.stopped.set()


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def code_version():
    """The repository commit and whether this file differs from it."""
    def git(*args):
        try:
            return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, timeout=30,
                                  check=True).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
    changed = git("status", "--porcelain", "--", str(Path(__file__).resolve()))
    return {"commit": git("rev-parse", "HEAD"), "train_py_modified": bool(changed) if changed is not None else None}


def rss_gb():
    try:
        with open("/proc/self/status") as f:
            return next(int(line.split()[1]) for line in f if line.startswith("VmRSS:")) / 2**20
    except (OSError, StopIteration, ValueError):
        return None


# ---------------------------------------------------------------- training
# The settings a resumed run must share with the run it continues: anything else would silently change the training.
RESUME_SETUP = ("rank", "lr", "epochs", "max_tokens", "accum", "limit", "eval_limit", "no_repeat_ngram",
                "init_adapter")


def save_resume(path, state):
    """Written to a temporary file and renamed, so a crash while saving keeps the previous checkpoint."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def check_resume_setup(saved, current):
    """The settings that differ between the saved run and this one, as {name: (saved, now)}."""
    return {k: (saved.get(k), v) for k, v in current.items() if saved.get(k) != v}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", default="train", choices=["train", "evaluate"])
    ap.add_argument("--samples", default=None,
                    help="folder with train.jsonl + eval.jsonl, or with train/ and eval/ subfolders of *.jsonl files "
                         "(all loaded); default: dataset/final")
    ap.add_argument("--out", default=None)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--init-adapter", default=None,
                    help="train: start from this saved adapter (e.g. runs/main/final for stage 2) instead of a new one")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=8192, help="padded source tokens per micro-batch")
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=300)
    ap.add_argument("--eval-limit", type=int, default=500)
    ap.add_argument("--time-steps", type=int, default=0)
    ap.add_argument("--checkpointing", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-repeat-ngram", type=int, default=0, help="eval decoding: ban repeated n-grams (0 = off)")
    ap.add_argument("--save-every", type=int, default=500, help="steps between resume checkpoints (<out>/resume.pt)")
    ap.add_argument("--resume", action="store_true", help="continue the run in --out from its resume.pt")
    ap.add_argument("--final-eval-limit", type=int, default=None,
                    help="rows for the final eval of best/ (default: every eval row; smoke.sh uses a few)")
    a = ap.parse_args()
    if a.resume and (not a.out or a.time_steps):
        ap.error("--resume needs --out and no --time-steps")
    if a.save_every < 1:
        ap.error("--save-every must be at least 1")
    if a.mode == "evaluate" and not a.adapter:
        ap.error("evaluate needs --adapter")
    if a.mode == "evaluate" and a.init_adapter:
        ap.error("--init-adapter is for training; evaluate takes --adapter")
    if a.init_adapter:
        a.init_adapter = str(resolve(a.init_adapter))
    adapter_dir = resolve(a.adapter) if a.adapter else None
    torch.manual_seed(0)
    device = torch.device("cuda")
    codec = Codec()
    train_files, eval_files = ([TRAIN_FILE], [EVAL_FILE]) if not a.samples else data_files(resolve(a.samples))
    eval_rows, ed = load_samples(eval_files, codec)
    model, adapter, info = build_model(codec, a.rank, device, adapter_dir if a.mode == "evaluate" else None)
    if a.mode == "evaluate":
        metrics, ex = evaluate(model, codec, eval_rows, device, a.max_tokens, a.limit, a.no_repeat_ngram)
        print(json.dumps(metrics, indent=1))
        out = adapter_dir / "eval.json"
        out.write_text(json.dumps({"metrics": metrics, "no_repeat_ngram": a.no_repeat_ngram, "examples": ex}, indent=1,
                                  ensure_ascii=False))
        return
    if a.init_adapter:
        problems = init_adapter_problems(a.init_adapter, a.rank, info.fingerprint)
        if problems:
            sys.exit(f"--init-adapter {a.init_adapter}: " + "; ".join(problems))
        load_adapter_weights(adapter, a.init_adapter)
        print(f"starting from the adapter in {a.init_adapter}", flush=True)
    train_rows, td = load_samples(train_files, codec, a.limit)
    print(f"train {len(train_rows)} (dropped {td} over length), eval {len(eval_rows)} (dropped {ed}); "
          f"adapter params {adapter.parameter_count():,}", flush=True)
    if a.checkpointing:
        model.enable_gradient_checkpointing()
    model.train()
    params = adapter.parameters()
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    rng = random.Random(1234)
    epoch_batches = batches(train_rows, a.max_tokens, rng)
    total = int(len(epoch_batches) * a.epochs) // a.accum
    if a.time_steps:
        total = a.time_steps
    warm = max(10, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))))
    start = model.config.decoder_start_token_id
    out = resolve(a.out) if a.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    resume_file = out / "resume.pt" if out and not a.time_steps else None
    setup = {k: getattr(a, k) for k in RESUME_SETUP} | {"train_files": [str(p) for p in train_files],
                                                         "train_rows": len(train_rows), "total": total}
    queue, step, best, best_step, seen = list(epoch_batches), 0, None, None, {"examples": 0, "target_tokens": 0}
    if a.resume:
        if not resume_file.exists():
            sys.exit(f"--resume: no {resume_file}")
        state = torch.load(resume_file, map_location="cpu", weights_only=False)
        diff = check_resume_setup(state["setup"], setup)
        if diff:
            sys.exit(f"--resume: settings differ from the saved run (saved, now): {diff}")
        adapter.load_state_dict(state["adapter"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        rng.setstate(state["rng"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        queue, step, best = state["queue"], state["step"], state["best"]
        best_step, seen = state.get("best_step"), state.get("seen", seen)
        print(f"RESUMED at step {step} of {total}", flush=True)
    elif resume_file and resume_file.exists():
        sys.exit(f"{out} already holds a run ({resume_file.name}): continue it with --resume, or use another --out")
    log = open(out / "train_log.jsonl", "a") if out else None
    if a.resume:
        log.write(json.dumps({"resumed_at": step}) + "\n")
        log.flush()
    # TensorBoard: a resumed run drops the events the stopped run logged after its checkpoint.
    board = Board(out / "tensorboard" if resume_file else None, purge_step=step + 1 if a.resume else None)
    token_names = {codec.map[t]: k for k, t in FRAME.items()}
    if resume_file:
        config = {"args": vars(a), "setup": setup, "train_files": [{"path": str(p), "sha256": file_sha256(p)} for p in train_files],
                  "eval_files": [{"path": str(p), "sha256": file_sha256(p)} for p in eval_files],
                  "init_adapter": a.init_adapter and {"path": a.init_adapter,
                                                      "sha256": file_sha256(Path(a.init_adapter) / "adapter.safetensors")},
                  "train_rows": len(train_rows), "train_dropped_over_length": td, "eval_rows": len(eval_rows),
                  "eval_dropped_over_length": ed, "steps": total, "steps_per_epoch": len(epoch_batches) // a.accum,
                  "warmup_steps": warm, "adapter_params": adapter.parameter_count(), "base": BASE,
                  "base_info": info.__dict__, "lora": {"rank": a.rank, "alpha": 8.0, "rslora": True, "dropout": 0.05,
                                                       "targets": TARGETS, "trainable_tokens": FRAME},
                  "code": code_version(), "torch": torch.__version__, "gpu": torch.cuda.get_device_name(device),
                  "started": time.strftime("%Y-%m-%d %H:%M:%S %z"), "resumes": []}
        config_file = out / "run_config.json"
        if a.resume and config_file.exists():              # keep the run's own start; record when it was continued
            saved = json.loads(config_file.read_text())
            saved["resumes"] = saved.get("resumes", []) + [{"step": step, "time": config["started"], "code": config["code"]}]
            config = saved
        config_file.write_text(json.dumps(config, indent=1, default=str))
        board.text(step, "run/config", "```\n" + json.dumps(config, indent=1, default=str) + "\n```")
        board.text(step, "guide", TENSORBOARD_GUIDE.format(accum=a.accum, max_tokens=a.max_tokens, max_target=MAX_TARGET,
                                                           eval_every=a.eval_every, eval_limit=a.eval_limit))
        board.flush()
    telemetry = GpuTelemetry(board, lambda: step) if resume_file else None
    if telemetry:
        telemetry.start()
    def run_eval(select):
        """Score the adapter on the eval rows; with select, keep it as best/ when its score is the highest so far."""
        nonlocal best, best_step
        t = time.time()
        metrics, ex = evaluate(model, codec, eval_rows, device, a.max_tokens, a.eval_limit, a.no_repeat_ngram)
        seconds = time.time() - t
        metrics["step"] = step
        print("EVAL", json.dumps(metrics), flush=True)
        log.write(json.dumps({"eval": metrics} if select else {"eval": metrics, "baseline": True}) + "\n")
        log.flush()
        score = metrics["answer_hit"] + metrics["cite_exact"] + metrics["idk_recall"] - metrics["false_idk"]
        if select and (best is None or score > best):
            best, best_step = score, step
            save_adapter(out / "best", adapter, base=info.__dict__, token_map=codec.map,
                         extra={"step": step, "metrics": metrics, "frame": FRAME})
            (out / "best" / "eval_examples.json").write_text(json.dumps(ex, indent=1, ensure_ascii=False))
        board.scalars(step, eval_scalars(metrics) | adapter_scalars(adapter, token_names)
                      | {"eval/selection_score": score, "eval/best_selection_score": best, "perf/eval_seconds": seconds})
        board.histogram(step, "eval/output_words", [len(words(e["out"])) for e in ex])
        board.text(step, "samples/eval", samples_markdown(ex))
        board.flush()

    if resume_file and not a.resume:
        run_eval(select=False)                     # step 0: the base with the untrained (no-op) adapter
    t0, step0 = time.time(), step
    torch.cuda.reset_peak_memory_stats()
    window = {"time": 0.0, "steps": 0, "nll": 0.0, "tokens": 0, "correct": 0, "eos_correct": 0, "rows": 0, "src_real": 0,
              "src_padded": 0, "gn_max": 0.0, "clipped": 0, "by": {}}
    skipped = consecutive_skips = 0
    while step < total:
        t_step = time.time()
        loss_sum, tok_sum, micro = 0.0, 0, []
        for _ in range(a.accum):
            if not queue:
                queue = batches(train_rows, a.max_tokens, rng)
            micro.append(queue.pop())
        tokens = sum(sum(len(train_rows[i][1]) for i in ids) for ids in micro)
        for ids in micro:
            stats = {}
            l, n = forward_loss(model, collate(train_rows, ids, codec.pad, start, device), stats)
            (l / tokens).backward()
            loss_sum, tok_sum = loss_sum + float(l), tok_sum + n
            window["correct"] += stats["correct"]
            window["eos_correct"] += stats["eos_correct"]
            window["rows"] += len(ids)
            window["src_real"] += sum(len(train_rows[i][0]) for i in ids)
            window["src_padded"] += len(ids) * max(len(train_rows[i][0]) for i in ids)
            for i, row_nll, row_tokens in zip(ids, stats["row_nll"], stats["row_tokens"]):
                s = train_rows[i][2]
                for tag in (f"train_loss_by_kind/{s['kind']}", f"train_loss_by_source/{s['source']}"):
                    b = window["by"].setdefault(tag, [0.0, 0])
                    b[0] += row_nll
                    b[1] += row_tokens
        log_step = (step + 1) % 10 == 0 or a.time_steps
        group_norms = group_grad_norms(adapter) if log_step and resume_file else {}
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        if math.isfinite(gn) and math.isfinite(loss_sum):
            opt.step()
            consecutive_skips = 0
        else:                                      # a non-finite update would poison the adapter: skip it
            skipped += 1
            consecutive_skips += 1
            print(json.dumps({"step": step + 1, "skipped_update": "non-finite loss or gradient", "loss_sum": loss_sum,
                              "grad_norm": gn}), flush=True)
            if consecutive_skips >= 10:
                sys.exit(f"10 updates in a row had a non-finite loss or gradient (step {step + 1}); stopped. "
                         f"The last resume checkpoint is from before them.")
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        seen["examples"] += sum(len(ids) for ids in micro)
        seen["target_tokens"] += tok_sum
        window["steps"] += 1
        window["time"] += time.time() - t_step
        window["nll"] += loss_sum
        window["tokens"] += tok_sum
        window["gn_max"] = max(window["gn_max"], gn) if math.isfinite(gn) else window["gn_max"]
        window["clipped"] += gn > 1.0
        if step % 10 == 0 or a.time_steps:
            wall = (time.time() - t0) / (step - step0)
            rec = {"step": step, "loss": loss_sum / tok_sum, "grad_norm": gn, "lr": sched.get_last_lr()[0],
                   "s_per_step": wall, "peak_gb": torch.cuda.max_memory_allocated() / 2**30,
                   "eta_h": round((total - step) * wall / 3600, 2)}
            print(json.dumps(rec), flush=True)
            if log:
                log.write(json.dumps(rec) + "\n")
                log.flush()
            w = window
            train_loss = w["nll"] / max(1, w["tokens"])
            board.scalars(step, {
                "train/loss": train_loss, "train/perplexity": math.exp(min(train_loss, 50.0)), "train/loss_step": rec["loss"],
                "train/token_accuracy": w["correct"] / max(1, w["tokens"]), "train/eos_accuracy": w["eos_correct"] / max(1, w["rows"]),
                "train/learning_rate": rec["lr"], "train/grad_norm": gn, "train/grad_norm_max": w["gn_max"],
                "train/clipped_fraction": w["clipped"] / w["steps"], "train/skipped_steps": skipped,
                **{tag: v / max(1, n) for tag, (v, n) in sorted(w["by"].items())}, **group_norms,
                "progress/epoch": seen["examples"] / len(train_rows), "progress/fraction": step / total,
                "progress/examples_seen": seen["examples"], "progress/target_tokens_seen": seen["target_tokens"],
                "perf/seconds_per_step": w["time"] / w["steps"], "perf/seconds_per_step_wall": wall,
                "perf/eta_hours": rec["eta_h"], "perf/tokens_per_second": w["tokens"] / max(w["time"], 1e-9),
                "perf/examples_per_second": w["rows"] / max(w["time"], 1e-9),
                "perf/padding_efficiency": w["src_real"] / max(1, w["src_padded"]), "perf/gpu_peak_gb": rec["peak_gb"],
                "perf/rss_gb": rss_gb(),
            })
            window = {"time": 0.0, "steps": 0, "nll": 0.0, "tokens": 0, "correct": 0, "eos_correct": 0, "rows": 0,
                      "src_real": 0, "src_padded": 0, "gn_max": 0.0, "clipped": 0, "by": {}}
        if out and (step % a.eval_every == 0 or step == total):
            run_eval(select=True)
        if resume_file and (step % a.save_every == 0 or step == total):
            save_resume(resume_file, {"step": step, "best": best, "best_step": best_step, "seen": seen, "setup": setup,
                                      "adapter": adapter.state_dict(), "opt": opt.state_dict(),
                                      "sched": sched.state_dict(), "rng": rng.getstate(), "queue": queue,
                                      "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()})
            print(f"RESUME CHECKPOINT step {step}", flush=True)
    if a.time_steps:
        print(f"TIMING {a.time_steps} steps: {(time.time() - t0) / (step - step0):.2f} s/step, "
              f"{len(epoch_batches) // a.accum} steps per epoch, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
        return
    save_adapter(out / "final", adapter, base=info.__dict__, token_map=codec.map,
                 extra={"step": step, "frame": FRAME})
    # The numbers to report: best/ on every eval row (the periodic evals score the first eval_limit rows).
    from safetensors.torch import load_file
    adapter.load_state_dict(load_file(str(out / "best" / "adapter.safetensors")))
    t = time.time()
    metrics, ex = evaluate(model, codec, eval_rows, device, a.max_tokens, a.final_eval_limit, a.no_repeat_ngram)
    metrics["step"] = best_step
    (out / "best" / "eval_full.json").write_text(json.dumps({"metrics": metrics, "no_repeat_ngram": a.no_repeat_ngram,
                                                             "examples": ex}, indent=1, ensure_ascii=False))
    print("FULL EVAL best", json.dumps(metrics), flush=True)
    log.write(json.dumps({"full_eval_best": metrics}) + "\n")
    log.flush()
    final_board = Board(out / "tensorboard" / "final_eval")
    final_board.scalars(best_step if best_step is not None else step,
                        eval_scalars(metrics) | {"perf/eval_seconds": time.time() - t})
    final_board.text(best_step if best_step is not None else step, "samples/eval", samples_markdown(ex))
    final_board.close()
    if telemetry:
        telemetry.stop()
    board.close()
    print("TRAIN DONE", flush=True)


if __name__ == "__main__":
    main()
