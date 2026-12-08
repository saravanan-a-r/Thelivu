#!/usr/bin/env bash
# GPU smoke test of train.py, end to end, on the final dataset: run it after changing train.py and before a long run.
#
# Usage:  bash adapter/answering_adapter/smoke.sh      (about 10 minutes; the GPU must be free)
#
# A 25-step run on 3,000 training rows (evaluations on 30 eval rows) that is killed (SIGKILL) after its step-10
# resume checkpoint and continued with --resume, as a crash would be. Then checks: the step-0 evaluation, the periodic
# evaluations, best/ final/ and the final eval of best/, run_config.json and the resume record, and the TensorBoard
# graphs (every group of tags, the final_eval run, the text pages). The output folder is removed when everything
# passes and kept for inspection when something fails.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-/root/venv/bin/python}"
OUT="$(mktemp -d /tmp/answering_smoke.XXXXXX)"
ARGS=(--out "${OUT}/run" --limit 3000 --epochs 0.2 --eval-every 10 --eval-limit 30 --save-every 10 --final-eval-limit 30)

fail() { echo "SMOKE FAILED: $*  (output kept in ${OUT})" >&2; exit 1; }

BUSY="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2> /dev/null || true)"
[[ -z "${BUSY}" ]] || fail "the GPU is in use by (pid, memory): $(echo ${BUSY})"

echo "== smoke: first part, killed after the step-10 resume checkpoint (${OUT})"
"${PY}" -u -I "${HERE}/train.py" "${ARGS[@]}" > "${OUT}/part1.log" 2>&1 &
PID=$!
until grep -q "RESUME CHECKPOINT step 10" "${OUT}/part1.log"; do
  kill -0 "${PID}" 2> /dev/null || fail "train.py stopped before step 10: $(tail -3 "${OUT}/part1.log")"
  sleep 2
done
kill -9 "${PID}"
wait "${PID}" 2> /dev/null || true

echo "== smoke: second part, --resume to the end"
"${PY}" -u -I "${HERE}/train.py" "${ARGS[@]}" --resume > "${OUT}/part2.log" 2>&1 \
  || fail "the resumed run failed: $(tail -3 "${OUT}/part2.log")"

echo "== smoke: checks"
"${PY}" -I - "${OUT}/run" <<'EOF' || fail "checks failed"
import json, sys
from pathlib import Path
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

run = Path(sys.argv[1])
log = [json.loads(line) for line in open(run / "train_log.jsonl")]
evals = [r for r in log if "eval" in r]
assert evals[0].get("baseline") and evals[0]["eval"]["step"] == 0, "no step-0 evaluation"
assert [r["eval"]["step"] for r in evals if not r.get("baseline")][-1] == 25, "no evaluation at the last step"
assert {"resumed_at": 10} in log, "the resume is not in train_log.jsonl"
assert any("full_eval_best" in r for r in log), "no final eval of best/"
for path in ("best/adapter.safetensors", "best/eval_full.json", "final/adapter.safetensors", "resume.pt"):
    assert (run / path).exists(), f"{path} missing"
config = json.loads((run / "run_config.json").read_text())
assert config["steps"] == 25 and [r["step"] for r in config["resumes"]] == [10], "run_config.json resume record"
assert [len(f["sha256"]) for f in config["train_files"] + config["eval_files"]] == [64, 64]

events = EventAccumulator(str(run / "tensorboard"), size_guidance={"scalars": 0})
events.Reload()
tags = set(events.Tags()["scalars"])
need = {"train/loss", "train/token_accuracy", "train/learning_rate", "train/grad_norm", "train/skipped_steps",
        "eval/loss", "eval/selection_score", "answer/hit", "answer/false_idk", "citation/exact", "citation/f1",
        "idk/recall", "generation/terminated_rate", "generation/token_f1_reference", "progress/epoch",
        "perf/eta_hours", "perf/eval_seconds", "gpu/utilization_percent"}
missing = need - tags
assert not missing, f"TensorBoard tags missing: {sorted(missing)}"
for prefix in ("train_loss_by_source/", "eval_loss_by_source/", "answer_hit_by_source/", "adapter/grad_norm/",
               "adapter/relative_delta/", "adapter/token_delta_norm/"):
    assert any(t.startswith(prefix) for t in tags), f"no {prefix}* graphs"
steps = [e.step for e in events.Scalars("eval/loss")]
assert steps == sorted(set(steps)) and steps[0] == 0 and steps[-1] == 25, f"eval/loss steps {steps}"
assert {"guide/text_summary", "run/config/text_summary", "samples/eval/text_summary"} <= set(events.Tags()["tensors"])
final = EventAccumulator(str(run / "tensorboard" / "final_eval"), size_guidance={"scalars": 0})
final.Reload()
assert "answer/hit" in final.Tags()["scalars"], "no final_eval run in TensorBoard"
print(f"ok: {len(tags)} graphs, evaluations at {steps}")
EOF
grep -q "Traceback" "${OUT}/part1.log" "${OUT}/part2.log" && fail "a traceback in the logs"
rm -rf "${OUT}"
echo "SMOKE PASSED"
