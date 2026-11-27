#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
: "${OPENPSG_JSON:?Set OPENPSG_JSON to psg_train_val.json}"
: "${COCO_ROOT:?Set COCO_ROOT to the COCO image root}"
: "${PSG_OUT:?Set PSG_OUT to the directory that should receive the scene graphs}"
python "$ROOT/data/psg/prepare_psg.py" \
  --input "$OPENPSG_JSON" \
  --coco_root "$COCO_ROOT" \
  --output_dir "$PSG_OUT"
