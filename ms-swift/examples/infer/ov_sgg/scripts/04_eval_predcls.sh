#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
: "${DATASET:?vg150 or psg}"
: "${GT_FILE:?Ground-truth scene-graph JSON}"
: "${STAGE3_JSON:?Stage3 output JSON}"
: "${OUTPUT_JSON:=}"
args=(
  stage3
  --dataset "$DATASET"
  --gt_file "$GT_FILE"
  --stage3_file "$STAGE3_JSON"
)
if [[ -n "$OUTPUT_JSON" ]]; then
  args+=(--output_json "$OUTPUT_JSON")
fi
python "$ROOT/eval/eval_predcls.py" "${args[@]}"
