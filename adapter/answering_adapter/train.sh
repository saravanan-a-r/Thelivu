#!/usr/bin/env bash
# Answering adapter: start TensorBoard, then train the run in runs/main, or continue it after a stop.
#
# Usage (inside tmux; a full run is about 17-18 hours on the A100: ~12.5 h of steps, ~4.5 h of evaluations,
# then about 40 minutes to score best/ on every eval row):
#   bash adapter/answering_adapter/train.sh                  # runs/main: a new run, or continue the stopped one
#   bash adapter/answering_adapter/train.sh --out runs/x     # another run folder (relative to this folder)
#   DRY_RUN=1 bash adapter/answering_adapter/train.sh        # checks only, nothing started
# Any other option goes to train.py unchanged (see its docstring). A continued run must be given the same
# options as the run it continues; train.py refuses it otherwise.
#
# - TensorBoard serves every run under runs/ on http://127.0.0.1:6008 (pretraining has 6006, the rephrase adapters
#   6007) and keeps serving after the training ends. The TEXT tab has the guide to every graph.
# - <out>/resume.pt present: the run continues from it (--resume). <out>/final present: the run is finished and is
#   never overwritten; move the folder away to train again. A folder with neither (stopped before its first resume
#   checkpoint) is moved aside to <out>.aborted-<time> and the run starts again.
# - Checked before the GPU is touched: the data files, the base model, and that no other process uses the GPU
#   (a second process on this vGPU slows both or freezes them).
# - Everything the run prints also goes to <out>/console.log.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-/root/venv/bin/python}"
TENSORBOARD="${TENSORBOARD:-/root/tensorboard-venv/bin/tensorboard}"
TB_PORT="${TB_PORT:-6008}"
BASE="/home/admin1/projects/huggingface/Thelivu-750M-release/Thelivu-750M"
TRAIN_FILE="${HERE}/dataset/final/train/train.jsonl"
EVAL_FILE="${HERE}/dataset/final/evals/evals.jsonl"

die() { echo "error: $*" >&2; exit 2; }

OUT="runs/main"
ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) OUT="${2:?--out needs a value}"; shift 2 ;;
    --resume) die "--resume is chosen by train.sh: run it again with the same options to continue" ;;
    --samples|--time-steps|evaluate) die "$1: run train.py directly for pilot, timing or evaluate runs" ;;
    -h|--help) sed -n '2,/^set /p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    *) ARGS+=("$1"); shift ;;
  esac
done
[[ "${OUT}" = /* ]] || OUT="${HERE}/${OUT}"

[[ -s "${TRAIN_FILE}" ]] || die "${TRAIN_FILE} is missing"
[[ -s "${EVAL_FILE}" ]] || die "${EVAL_FILE} is missing"
[[ -f "${BASE}/model.safetensors" && -f "${BASE}/config.json" ]] || die "${BASE} is not a model folder"
[[ -x "${PY}" ]] || die "${PY} not found"
[[ -x "${TENSORBOARD}" ]] || die "${TENSORBOARD} not found"

MODE=new
if [[ -d "${OUT}/final" ]]; then
  die "${OUT} is a finished run (final/ exists); move it away to train again"
elif [[ -f "${OUT}/resume.pt" ]]; then
  MODE=resume
elif [[ -d "${OUT}" ]] && [[ -n "$(ls -A "${OUT}")" ]]; then
  ASIDE="${OUT}.aborted-$(date +%Y%m%d-%H%M%S)"
  echo "${OUT} has no resume checkpoint (stopped before its first one): moving it to ${ASIDE}"
  [[ "${DRY_RUN:-0}" == 1 ]] || mv "${OUT}" "${ASIDE}"
fi

BUSY="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2> /dev/null || true)"
[[ -z "${BUSY}" ]] || die "the GPU is in use by (pid, memory): $(echo ${BUSY}); stop that first"

echo "${MODE}: answering adapter"
echo "  base   ${BASE}"
echo "  train  ${TRAIN_FILE}"
echo "  evals  ${EVAL_FILE}"
echo "  output ${OUT}"
[[ ${#ARGS[@]} -eq 0 ]] || echo "  extra  ${ARGS[*]}"
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  echo "dry run: everything checked, nothing started"
  exit 0
fi

mkdir -p "${HERE}/runs" "${OUT}"
if ss -ltn | grep -q ":${TB_PORT} "; then
  echo "TensorBoard: already serving on port ${TB_PORT}"
else
  # Its own session, so it outlives this script and the training: the graphs stay readable afterwards.
  setsid nohup nice -n 19 "${TENSORBOARD}" --logdir "${HERE}/runs" --host 127.0.0.1 --port "${TB_PORT}" \
    --samples_per_plugin scalars=100000,text=1000,histograms=500 --reload_interval 30 \
    --window_title "Thelivu answering adapter" > "${HERE}/runs/tensorboard_${TB_PORT}.log" 2>&1 < /dev/null &
  echo "TensorBoard: http://127.0.0.1:${TB_PORT}"
fi

RESUME=()
[[ "${MODE}" == resume ]] && RESUME=(--resume)
CMD=("${PY}" -u -I "${HERE}/train.py" --out "${OUT}" "${RESUME[@]}" "${ARGS[@]}")
echo "== $(date '+%F %T') ${MODE}: ${CMD[*]}" | tee -a "${OUT}/console.log"
CODE=0
"${CMD[@]}" 2>&1 | tee -a "${OUT}/console.log" || CODE=$?
if (( CODE != 0 )); then
  echo "== $(date '+%F %T') train.py exited with ${CODE}; run the same command again to continue from the last resume checkpoint" \
    | tee -a "${OUT}/console.log" >&2
  exit "${CODE}"
fi
echo "== $(date '+%F %T') done: ${OUT}" | tee -a "${OUT}/console.log"
