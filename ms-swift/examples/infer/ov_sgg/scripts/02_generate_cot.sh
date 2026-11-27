#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
: "${DATASET:?vg150 or psg}"
: "${TASK:?predcls or sgdet}"
: "${INPUT_FILE:?Scene-graph JSON}"
: "${OUTPUT:?Stage2 output JSON}"
: "${API_BASE_URL:?Comma-separated vLLM base URLs}"
: "${API_MODEL:=Qwen3-VL-4B-Instruct}"
: "${SGDET_JSON:=}"
args=(
  --dataset "$DATASET"
  --task "$TASK"
  --input_file "$INPUT_FILE"
  --output "$OUTPUT"
  --api_base_url "$API_BASE_URL"
  --api_model "$API_MODEL"
)
if [[ -n "$SGDET_JSON" ]]; then
  args+=(--sgdet_input_json "$SGDET_JSON")
fi
python "$ROOT/cot/generate.py" "${args[@]}"
