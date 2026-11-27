#!/usr/bin/env bash
# Slim detector JSON: drop unused fields, round floats, optional gzip.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="$ROOT/data/detections/slim_detections.py"
DET="$ROOT/data/detections"

if [[ "${1:-}" == "vg150" || -z "${1:-}" ]]; then
  SRC="${VG150_DET_SRC:-$DET/vg150_acc_sgdet_topk100.json}"
  OUT="${VG150_DET_OUT:-$DET/vg150_acc_sgdet_topk100.json.gz}"
  python3 "$PY" \
    --input "$SRC" \
    --output "$OUT" \
    --dataset vg150 \
    --detector "ACC Swin-B" \
    --pair_selection distance_topk \
    --bbox-decimals "${BBOX_DECIMALS:-2}" \
    --score-decimals "${SCORE_DECIMALS:-4}" \
    --gzip
fi

if [[ "${1:-}" == "psg" || -z "${1:-}" ]]; then
  SRC="${PSG_DET_SRC:-$DET/psg_pgsg_sgdet_topk100.json}"
  OUT="${PSG_DET_OUT:-$DET/psg_pgsg_sgdet_topk100.json.gz}"
  python3 "$PY" \
    --input "$SRC" \
    --output "$OUT" \
    --dataset psg \
    --detector "Pix2Graph PGSG" \
    --pair_selection distance_filter_then_triplet_score_desc \
    --bbox-decimals "${BBOX_DECIMALS:-2}" \
    --score-decimals "${SCORE_DECIMALS:-4}" \
    --gzip
fi