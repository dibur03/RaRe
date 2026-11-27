# PSG

Download the dataset from [OpenPSG](https://github.com/Jingkang50/OpenPSG) ([project page](https://psgdataset.org)). Use their COCO release: `psg_train_val.json` plus the COCO images under `data/coco/` (`train2017/`, `val2017/`). That `data/coco` directory is `COCO_ROOT` below, because annotation `file_name` values look like `val2017/000000123456.jpg`.

`prepare_psg.py` reads that OpenPSG JSON:

- `image_id` is the integer in the COCO file name
- Object categories from `thing_classes` / `stuff_classes`
- Relations `[subject_idx, object_idx, predicate_idx]` become predicate strings
- Images listed in `psg_val2017_1000_file_names.txt` form the test split; the rest is training. The list has 1000 lines; `000000042276.jpg` and `000000293071.jpg` each appear twice—998 unique test images after dedup
- Writes relative paths, absolute paths with `COCO_ROOT`, and `psg_for_acc_dicts.json`

Outputs in `PSG_OUT`:

- `psg_train_scene_graph.json` and `psg_train_scene_graph_abs.json`
- `psg_val2017_test_scene_graph.json` and `psg_val2017_test_scene_graph_abs.json`
- `psg_for_acc_dicts.json`

Inference uses the `*_abs.json` test file so `image_path` points at `COCO_ROOT`. SGDet evaluation uses `psg_for_acc_dicts.json`.

Novel predicate indices (16 of 56) are defined in `configs/psg.py`.