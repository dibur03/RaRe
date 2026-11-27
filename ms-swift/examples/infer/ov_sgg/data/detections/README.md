# Detection outputs

SGDet reads `--sgdet_input_json` (supports **`.json` or `.json.gz`**).

| File | Notes |
|------|------|
| `vg150_acc_sgdet_topk100.json[.gz]` | ACC Swin-B, VG150 test, 100 `topk_pairs` per image |
| `psg_pgsg_sgdet_topk100.json[.gz]` | Pix2Graph PGSG, PSG test list |

Per image: `image_id`, `objects[]` (`det_id`, `bbox`, `pred_class`; VG also `pred_score`), `topk_pairs[]`.

**Optional slim** (drop redundant fields, bbox to 2 decimals, gzip; **boxes unchanged**):

```bash
cd ms-swift/examples/infer/ov_sgg
bash scripts/slim_detections.sh vg150   # or psg, or both with no args
```

Shipped copies use `*.json.gz`. `run_pipeline.sh` prefers a matching `.json.gz` when present.

```bash
SGDET_JSON=data/detections/vg150_acc_sgdet_topk100.json.gz bash scripts/run_pipeline.sh
```