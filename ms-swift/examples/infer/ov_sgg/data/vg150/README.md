# VG150

Prepare raw annotations per [RAHP](https://github.com/Leon022/RAHP) Dataset Preparation (Visual Genome under `DATASET/VG150`). Downloads are linked from [Scene-Graph-Benchmark DATASET.md](https://github.com/KaihuaTang/Scene-Graph-Benchmark.pytorch/blob/master/DATASET.md).

Layout:

```text
VG150/
  VG_100K/
  VG_100K_2/
  image_data.json
  VG-SGG-dicts-with-attri.json
  VG-SGG-with-attri.h5
```

1. Images: [part 1](https://cs.stanford.edu/people/rak248/VG_100K_2/images.zip), [part 2](https://cs.stanford.edu/people/rak248/VG_100K_2/images2.zip). Unzip into `VG_100K/` and `VG_100K_2/` respectively.
2. Scene graph `VG-SGG-with-attri.h5`: [OneDrive](https://1drv.ms/u/s!AmRLLNf6bzcir8xf9oC3eNWlVMTRDw?e=63t7Ed).
3. If `image_data.json` and `VG-SGG-dicts-with-attri.json` are missing from your pack, use the [OneDrive folder](https://1drv.ms/f/c/3d84f776196ffd75/EiHmeyb9-iVFrh4JMtpAL80BeHADc5tdZXuC8wrl6XF46g?e=zz4Zkb) from the RAHP README. `image_data.json` is also at [Visual Genome](https://visualgenome.org/static/data/dataset/image_data.json.zip).

`prepare_vg150.py` reads the h5, vocabulary, `image_data.json`, and image roots. `region_descriptions.json` under RAHP is not used in this inference path.

```bash
VG_H5=/path/to/VG150/VG-SGG-with-attri.h5 \
VG_DICT=/path/to/VG150/VG-SGG-dicts-with-attri.json \
VG_IMAGE_DATA=/path/to/VG150/image_data.json \
VG_IMAGE_ROOT=/path/to/VG150 \
VG_OUT=/path/to/vg150 \
bash scripts/00_prepare_vg150.sh
```

Inference and PredCls eval use `vg150_test_scene_graph.json`. Train priors can use the scene graph or `vg150_train_triplets.json`. SGDet eval vocabulary is `vg150_dicts.json`.