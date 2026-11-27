#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
: "${DATASET:?vg150 or psg}"
: "${TRAIN_JSON:?Training scene-graph or triplet JSON}"
: "${PRIOR_JSON:?Output prior JSON}"
: "${EMBED_MODEL:=}"
args=(
  --dataset "$DATASET"
  --input "$TRAIN_JSON"
  --output "$PRIOR_JSON"
)
if [[ -n "$EMBED_MODEL" ]]; then
  args+=(--model_path "$EMBED_MODEL")
fi
python "$ROOT/priors/build_so_prior.py" "${args[@]}"
