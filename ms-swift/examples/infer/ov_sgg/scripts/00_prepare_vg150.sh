#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
: "${VG_H5:?Set VG_H5 to VG-SGG-with-attri.h5}"
: "${VG_DICT:?Set VG_DICT to VG-SGG-dicts-with-attri.json}"
: "${VG_IMAGE_DATA:?Set VG_IMAGE_DATA to image_data.json}"
: "${VG_IMAGE_ROOT:?Set VG_IMAGE_ROOT to the directory containing VG_100K and VG_100K_2}"
: "${VG_OUT:?Set VG_OUT to the directory that should receive the scene graphs}"
python "$ROOT/data/vg150/prepare_vg150.py" \
  --h5 "$VG_H5" \
  --dict_file "$VG_DICT" \
  --image_data "$VG_IMAGE_DATA" \
  --image_root "$VG_IMAGE_ROOT" \
  --output_dir "$VG_OUT"
