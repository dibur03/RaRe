#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
: "${DATASET:?vg150 or psg}"
: "${GT_FILE:?Ground-truth scene-graph JSON}"
: "${STAGE3_JSON:?Stage3 output JSON}"
: "${SGDET_JSON:?Detector export JSON}"
: "${DICT_FILE:?VG-SGG dict or psg_for_acc_dicts.json}"
: "${OUTPUT_JSON:=}"
args=(
  --dataset "$DATASET"
  --gt_file "$GT_FILE"
  --stage3_file "$STAGE3_JSON"
  --sgdet_input_json "$SGDET_JSON"
  --dict_file "$DICT_FILE"
)
if [[ -n "$OUTPUT_JSON" ]]; then
  args+=(--output_json "$OUTPUT_JSON")
fi
python "$ROOT/eval/eval_sgdet.py" "${args[@]}"
