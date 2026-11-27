#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
: "${DATASET:?vg150 or psg}"
: "${INPUT_FILE:?Scene-graph JSON}"
: "${STAGE2_JSON:?Stage2 CoT JSON}"
: "${SGDET_JSON:?Detector export JSON}"
: "${OUTPUT:?Stage3 output JSON}"
: "${EMBED_MODEL:?Qwen3-VL-Embedding model}"
: "${ADAPTER:=}"
: "${PRIOR_JSON:=}"
: "${PRIOR_BETA:=0}"
: "${NUM_GPUS:=0}"
args=(
  --dataset "$DATASET"
  --task sgdet
  --input_file "$INPUT_FILE"
  --stage2_file "$STAGE2_JSON"
  --sgdet_input_json "$SGDET_JSON"
  --output_file "$OUTPUT"
  --model_path "$EMBED_MODEL"
  --num_gpus "$NUM_GPUS"
  --so_prior_beta "$PRIOR_BETA"
)
if [[ -n "$ADAPTER" ]]; then
  args+=(--adapter_path "$ADAPTER")
fi
if [[ -n "$PRIOR_JSON" ]]; then
  args+=(--so_prior_json "$PRIOR_JSON")
fi
python "$ROOT/stage3/infer.py" "${args[@]}"
