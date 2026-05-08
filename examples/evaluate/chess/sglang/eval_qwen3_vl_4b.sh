#!/usr/bin/env bash
# Boot a local SGLang server with Qwen3-VL-4B-Instruct and run the chess eval.
#
# Dependency note (from the VAGEN README): Qwen3-VL-4B needs newer pinned
# versions of transformers and sglang. If you haven't already:
#   pip install "transformers==4.57.1"
#   pip install "sglang[all]==0.5.3.post3"
set -euo pipefail

# ---------- Defaults / Paths ----------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
fileroot="${fileroot:-"${VAGEN_REPO:-$REPO_ROOT}/eval_runs/chess"}"
# Qwen3 needs its own config: temperature>0 (greedy degenerates into
# repetition loops), enable_thinking=false (so its native thinking mode
# doesn't conflict with our prompt-driven <think>/<answer> format), and
# repetition_penalty as a belt-and-suspenders.
CONFIG="${CONFIG:-"$SCRIPT_DIR/../config_qwen3.yaml"}"
PORT="${PORT:-30001}"        # different from the 3B launcher (30000)
LOG_DIR="${LOG_DIR:-"$SCRIPT_DIR/logs"}"
mkdir -p "$LOG_DIR"

# ---------- Model / Server Config ----------
MODEL_NAME="${MODEL_NAME:-"qwen_3_vl_4b"}"
MODEL_PATH="${MODEL_PATH:-"Qwen/Qwen3-VL-4B-Instruct"}"
DP_SIZE="${DP_SIZE:-1}"
TP_SIZE="${TP_SIZE:-1}"
MEM_FRACTION="${MEM_FRACTION:-0.80}"

DUMP_DIR="${DUMP_DIR:-"$fileroot/${MODEL_NAME}_baseline"}"
mkdir -p "$DUMP_DIR"

SERVER_LOG="${LOG_DIR}/${MODEL_NAME}_server.log"
EVAL_LOG="${LOG_DIR}/${MODEL_NAME}_eval.log"

# ---------- Launch Server ----------
python3 -m sglang.launch_server \
  --host 0.0.0.0 \
  --log-level warning \
  --port "${PORT}" \
  --model-path "${MODEL_PATH}" \
  --dp-size "${DP_SIZE}" \
  --tp "${TP_SIZE}" \
  --trust-remote-code \
  --mem-fraction-static "${MEM_FRACTION}" \
  >"${SERVER_LOG}" 2>&1 &
SERVER_PID=$!

cleanup() {
  kill "${SERVER_PID}" >/dev/null 2>&1 || true
  wait "${SERVER_PID}" >/dev/null 2>&1 || true
}
trap cleanup EXIT

# Reuse frozenlake's wait_for_server helper.
source "${SCRIPT_DIR}/../../frozenlake/sglang/wait_for_server.sh"
wait_for_server

# ---------- Run Eval ----------
python -m vagen.evaluate.run_eval --config "${CONFIG}" \
  run.backend=sglang \
  backends.sglang.base_url="http://127.0.0.1:${PORT}/v1" \
  backends.sglang.model="${MODEL_PATH}" \
  experiment.dump_dir="${DUMP_DIR}" \
  fileroot="${fileroot}" \
  "$@" \
  2>&1 | tee "${EVAL_LOG}"
