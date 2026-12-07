"""
Answering adapter: LoRA + learned frame-token embeddings on the frozen Thelivu base.

    /root/venv/bin/python -I adapter/answering_adapter/train.py --out runs/main
    ... --time-steps 30        timing run: 30 optimizer steps, prints s/step and peak memory, saves nothing
    ... --resume               continue a stopped run from runs/main/resume.pt (same settings)
    ... evaluate --adapter runs/main/best [--limit 500]
    ... --samples dataset/samples/pilot     train / evaluate on a folder with train.jsonl + eval.jsonl instead
Relative --samples, --out and --adapter paths are taken from this folder, wherever the command runs.

Data: dataset/final/train/train.jsonl and dataset/final/evals/evals.jsonl, the cleaned final dataset.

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
import json
import math
import os
import random
import re
import sys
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

HERE = Path(__file__).resolve().parent
BASE = "/home/admin1/projects/huggingface/Thelivu-750M-release/Thelivu-750M"
TOKENIZER = ROOT / "tokenizer/training/output"
FRAME = {"mode": "<reserved_5>", "q_open": "<reserved_6>", "q_close": "<reserved_7>", "c_open": "<reserved_8>",
         "c_close": "<reserved_9>", "h_open": "<reserved_10>", "h_close": "<reserved_11>"}
MAX_SOURCE, MAX_TARGET = 2048, 256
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


def load_samples(path, codec, limit=None):
    """With a limit, a fixed random subset: the final train file is grouped by category, so its first lines are all
    one kind of sample."""
    rows, dropped = [], 0
    with open(path, encoding="utf-8") as f:
        lines = f
        if limit:
            lines = f.readlines()
            random.Random(0).shuffle(lines)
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


def forward_loss(model, b):
    enc, emask, dec_in, dmask, labels = b
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(encoder_input_ids=enc, decoder_input_ids=dec_in, encoder_attention_mask=emask,
                    decoder_attention_mask=dmask)
    logits = out.logits.float()
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100,
                           reduction="sum"), int((labels != -100).sum())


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
        from safetensors.torch import load_file
        adapter.load_state_dict(load_file(str(Path(adapter_dir) / "adapter.safetensors")))
    return model, adapter, info


# ---------------------------------------------------------------- evaluation
CITE = re.compile(r"\[(\d+)\]")
IDK_RE = re.compile(r"\b(i don't know|i do not know|not able to answer|don't say|doesn't say)\b", re.I)


def _norm(t):
    return " ".join(re.sub(r"[^0-9a-z]+", " ", t.lower()).split())


@torch.no_grad()
def evaluate(model, codec, rows, device, max_tokens, limit=None, no_repeat_ngram=0):
    """Greedy decoding. no_repeat_ngram is off by default: answers legitimately repeat 3-grams ("FIFA World Cup ...
    FIFA World Cup", "[2] ... [2]"), and a ban would stop the model reproducing its own references."""
    model.eval()
    rows = rows[:limit] if limit else rows
    start = model.config.decoder_start_token_id
    nll, ntok = 0.0, 0
    for ids in batches(rows, max_tokens, random.Random(0), shuffle=False):
        l, n = forward_loss(model, collate(rows, ids, codec.pad, start, device))
        nll, ntok = nll + float(l), ntok + n
    outs = []
    for ids in batches(rows, max_tokens // 2, random.Random(0), shuffle=False):
        enc, emask, *_ = collate(rows, ids, codec.pad, start, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            res = greedy_decode(model, enc, emask, max_new_tokens=128, no_repeat_ngram_size=no_repeat_ngram)
        for i, seq in zip(ids, res.sequences):
            outs.append((i, codec.dec(seq)))
    m = {"answer": 0, "answer_scored": 0, "answer_hit": 0, "cite_exact": 0, "cite_any": 0, "cite_wrong_only": 0, "idk_said_on_answerable": 0,
         "idk": 0, "idk_hit": 0, "no_cite": 0}
    examples = []
    for i, text in outs:
        s = rows[i][2]
        said_idk = bool(IDK_RE.search(text))
        cites = {int(x) for x in CITE.findall(text)}
        if s["kind"] == "idk":
            m["idk"] += 1
            m["idk_hit"] += said_idk and not cites
        else:
            m["answer"] += 1
            # answer_hit looks for a short answer inside the output. A free-form answer with no short form (Dolly) is
            # a whole paragraph no output repeats word for word: it is left out of answer_hit, kept everywhere else.
            if s["answer_kind"] != "free" or s["short_answers"]:
                refs = [s["answer"], *s["short_answers"]] if s["answer_kind"] != "yesno" else [s["answer"]]
                t = " " + _norm(text) + " "
                m["answer_scored"] += 1
                m["answer_hit"] += any(" " + _norm(r) + " " in t for r in refs if _norm(r))
            gold = set(s["cited"])
            m["cite_exact"] += cites == gold
            m["cite_any"] += bool(cites & gold)
            m["cite_wrong_only"] += bool(cites) and not (cites & gold)
            m["no_cite"] += not cites
            m["idk_said_on_answerable"] += said_idk
        if len(examples) < 40:
            examples.append({"id": s["id"], "q": s["question"], "ref": s["target"], "out": text})
    A, U = max(1, m["answer"]), max(1, m["idk"])
    metrics = {"eval_loss": nll / max(1, ntok), "answer_hit": m["answer_hit"] / max(1, m["answer_scored"]), "cite_exact": m["cite_exact"] / A,
               "cite_any_gold": m["cite_any"] / A, "cite_wrong_only": m["cite_wrong_only"] / A, "no_cite": m["no_cite"] / A,
               "false_idk": m["idk_said_on_answerable"] / A, "idk_recall": m["idk_hit"] / U,
               "n_answer": m["answer"], "n_answer_scored": m["answer_scored"], "n_idk": m["idk"]}
    model.train()
    return metrics, examples


# ---------------------------------------------------------------- training
# The settings a resumed run must share with the run it continues: anything else would silently change the training.
RESUME_SETUP = ("rank", "lr", "epochs", "max_tokens", "accum", "limit", "eval_limit", "no_repeat_ngram")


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
    ap.add_argument("--samples", default=None, help="folder with train.jsonl + eval.jsonl; default: dataset/final")
    ap.add_argument("--out", default=None)
    ap.add_argument("--adapter", default=None)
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
    a = ap.parse_args()
    if a.resume and (not a.out or a.time_steps):
        ap.error("--resume needs --out and no --time-steps")
    if a.save_every < 1:
        ap.error("--save-every must be at least 1")
    if a.mode == "evaluate" and not a.adapter:
        ap.error("evaluate needs --adapter")
    adapter_dir = resolve(a.adapter) if a.adapter else None
    torch.manual_seed(0)
    device = torch.device("cuda")
    codec = Codec()
    train_file, eval_file = TRAIN_FILE, EVAL_FILE
    if a.samples:
        samples = resolve(a.samples)
        train_file, eval_file = samples / "train.jsonl", samples / "eval.jsonl"
    eval_rows, ed = load_samples(eval_file, codec)
    model, adapter, info = build_model(codec, a.rank, device, adapter_dir if a.mode == "evaluate" else None)
    if a.mode == "evaluate":
        metrics, ex = evaluate(model, codec, eval_rows, device, a.max_tokens, a.limit, a.no_repeat_ngram)
        print(json.dumps(metrics, indent=1))
        out = adapter_dir / "eval.json"
        out.write_text(json.dumps({"metrics": metrics, "no_repeat_ngram": a.no_repeat_ngram, "examples": ex}, indent=1,
                                  ensure_ascii=False))
        return
    train_rows, td = load_samples(train_file, codec, a.limit)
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
    setup = {k: getattr(a, k) for k in RESUME_SETUP} | {"train_file": str(train_file), "train_rows": len(train_rows),
                                                         "total": total}
    queue, step, best = list(epoch_batches), 0, None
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
        print(f"RESUMED at step {step} of {total}", flush=True)
    elif resume_file and resume_file.exists():
        sys.exit(f"{out} already holds a run ({resume_file.name}): continue it with --resume, or use another --out")
    log = open(out / "train_log.jsonl", "a") if out else None
    if a.resume:
        log.write(json.dumps({"resumed_at": step}) + "\n")
        log.flush()
    t0, step0 = time.time(), step
    torch.cuda.reset_peak_memory_stats()
    while step < total:
        loss_sum, tok_sum, micro = 0.0, 0, []
        for _ in range(a.accum):
            if not queue:
                queue = batches(train_rows, a.max_tokens, rng)
            micro.append(queue.pop())
        tokens = sum(sum(len(train_rows[i][1]) for i in ids) for ids in micro)
        for ids in micro:
            l, n = forward_loss(model, collate(train_rows, ids, codec.pad, start, device))
            (l / tokens).backward()
            loss_sum, tok_sum = loss_sum + float(l), tok_sum + n
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % 10 == 0 or a.time_steps:
            rec = {"step": step, "loss": loss_sum / tok_sum, "grad_norm": gn, "lr": sched.get_last_lr()[0],
                   "s_per_step": (time.time() - t0) / (step - step0), "peak_gb": torch.cuda.max_memory_allocated() / 2**30}
            print(json.dumps(rec), flush=True)
            if log:
                log.write(json.dumps(rec) + "\n")
                log.flush()
        if out and (step % a.eval_every == 0 or step == total):
            metrics, ex = evaluate(model, codec, eval_rows, device, a.max_tokens, a.eval_limit, a.no_repeat_ngram)
            metrics["step"] = step
            print("EVAL", json.dumps(metrics), flush=True)
            log.write(json.dumps({"eval": metrics}) + "\n")
            log.flush()
            score = metrics["answer_hit"] + metrics["cite_exact"] + metrics["idk_recall"] - metrics["false_idk"]
            if best is None or score > best:
                best = score
                save_adapter(out / "best", adapter, base=info.__dict__, token_map=codec.map,
                             extra={"step": step, "metrics": metrics, "frame": FRAME})
                (out / "best" / "eval_examples.json").write_text(json.dumps(ex, indent=1, ensure_ascii=False))
        if resume_file and (step % a.save_every == 0 or step == total):
            save_resume(resume_file, {"step": step, "best": best, "setup": setup, "adapter": adapter.state_dict(),
                                      "opt": opt.state_dict(), "sched": sched.state_dict(), "rng": rng.getstate(),
                                      "queue": queue, "torch_rng": torch.get_rng_state(),
                                      "cuda_rng": torch.cuda.get_rng_state_all()})
            print(f"RESUME CHECKPOINT step {step}", flush=True)
    if a.time_steps:
        print(f"TIMING {a.time_steps} steps: {(time.time() - t0) / (step - step0):.2f} s/step, "
              f"{len(epoch_batches) // a.accum} steps per epoch, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
        return
    save_adapter(out / "final", adapter, base=info.__dict__, token_map=codec.map,
                 extra={"step": step, "frame": FRAME})
    print("TRAIN DONE", flush=True)


if __name__ == "__main__":
    main()
