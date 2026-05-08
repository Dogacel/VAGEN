#!/usr/bin/env bash
# Standalone evaluation against an existing inference backend.
# Defaults to OpenAI; pass --backend=sglang or set RUN_BACKEND to switch.
#
# Examples:
#   # Quick OpenAI eval (uses gpt-4o-mini for a baseline comparison)
#   OPENAI_API_KEY=sk-... bash run_eval.sh
#
#   # Eval the local SGLang server (start it with sglang/eval_qwen25_vl_3b.sh first)
#   bash run_eval.sh run.backend=sglang
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_CONFIG="$SCRIPT_DIR/config.yaml"

# If $1 looks like an OmegaConf override (contains '=') or is empty/missing,
# keep the default config and pass everything through. Otherwise treat $1 as
# the config path. This avoids the "FileNotFoundError: run.backend=openai"
# pitfall where overrides accidentally land in the $1 slot.
if [[ $# -ge 1 && "$1" != *"="* ]]; then
    CONFIG="$1"
    shift
else
    CONFIG="$DEFAULT_CONFIG"
fi

LOG_FILE="${LOG_FILE:-run.log}"

python -m vagen.evaluate.run_eval --config "$CONFIG" "$@" \
  2>&1 | tee "${LOG_FILE}"
