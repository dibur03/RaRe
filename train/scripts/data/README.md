# GRPO training data

Three steps from scene graphs to `train.parquet` / `val.parquet`. VG150 and PSG share the same scripts.

1. `sample_triplets.py`: sample by base predicates. VG150 defaults to OvDR (both endpoints must be base object classes). PSG uses 40 base predicates.
2. `build_prompts.py`: normalize boxes to 0–999 from image size; prompts with three section markers.
3. `json_to_parquet.py`: keep user messages only; `answer` is the predicate.

With `--image_root`, parquet stores paths relative to that root. Pass the same directory as `IMAGE_DIR` at training time.

## VG150

Input is flat triplet JSON (`image_id`, `image_path`, `predicate`, `subject`, `object`). `--vg_dict` is `VG-SGG-dicts-with-attri.json`.

## PSG

Input is scene-graph JSON (`objects`, `relations`). The script flattens relations first. Training uses GT boxes (no detections).

Each predicate keeps up to 3000 examples by default (seed 2026). Validation split defaults to ~1%. For the original PSG split, use `--val_split 0.02`.

For PSG test with detector boxes instead of GT, pass `--split test --detector_json /path/to/sgdet.json`. Detections need IoU ≥ 0.5 and matching categories with GT.