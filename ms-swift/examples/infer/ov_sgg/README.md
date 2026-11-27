# RaRe inference

VG150 PredCls, VG150 SGDet, and PSG SGDet: CoT → relation scoring → evaluation. Requires the ms-swift environment and a GPU.

Commands below start from the repository root (the directory that contains `ms-swift/` and `train/`).

## Models

**Qwen bases** on [ModelScope](https://www.modelscope.cn) (download once; set `EMBED_MODEL` to the local embedding dir for Stage3):

- [Qwen/Qwen3-VL-4B-Instruct](https://www.modelscope.cn/models/Qwen/Qwen3-VL-4B-Instruct) — reference instruct model; our `*/cot` checkpoints are built on this family
- [Qwen/Qwen3-VL-Embedding-2B](https://www.modelscope.cn/models/Qwen/Qwen3-VL-Embedding-2B) — backbone for Stage3 and for the `*/emb` LoRAs

```bash
pip install -U modelscope
modelscope download --model Qwen/Qwen3-VL-4B-Instruct --local_dir /path/to/Qwen3-VL-4B-Instruct
modelscope download --model Qwen/Qwen3-VL-Embedding-2B --local_dir /path/to/Qwen3-VL-Embedding-2B
export EMBED_MODEL=/path/to/Qwen3-VL-Embedding-2B
```

**RaRe checkpoints** (CoT + embedding LoRAs for VG150 and PSG): [javy03/rare-checkpoints](https://www.modelscope.cn/models/javy03/rare-checkpoints) on ModelScope. Download into this directory; later commands use the same `./ckpt`:

```bash
cd ms-swift/examples/infer/ov_sgg
modelscope download --model javy03/rare-checkpoints --local_dir ./ckpt
```

## Data

Inference reads **scene-graph JSON** (fields in [data/README.md](data/README.md)). PredCls uses GT boxes; SGDet also needs detection JSON and an evaluation vocabulary.

**VG150** (download raw data per [data/vg150/README.md](data/vg150/README.md)):

```bash
cd ms-swift/examples/infer/ov_sgg
VG_H5=... VG_DICT=... VG_IMAGE_DATA=... VG_IMAGE_ROOT=... VG_OUT=... \
  bash scripts/00_prepare_vg150.sh
```

PredCls: `INPUT_FILE=$VG_OUT/vg150_test_scene_graph.json`  
SGDet: `DICT_FILE=$VG_OUT/vg150_dicts.json` (or raw `VG-SGG-dicts-with-attri.json`). Detector input is `data/detections/vg150_acc_sgdet_topk100.json.gz` ([data/detections](data/detections/README.md)).  
VG150 probes ship as `assets/predicate_probe_templates.json`. Replace that file with your own; see [assets/TEMPLATES.md](assets/TEMPLATES.md).

**PSG** (download from [OpenPSG](https://github.com/Jingkang50/OpenPSG); details in [data/psg/README.md](data/psg/README.md)):

```bash
cd ms-swift/examples/infer/ov_sgg
OPENPSG_JSON=... COCO_ROOT=... PSG_OUT=... bash scripts/00_prepare_psg.sh
```

SGDet: `INPUT_FILE=$PSG_OUT/psg_val2017_test_scene_graph_abs.json` (absolute image paths), `DICT_FILE=$PSG_OUT/psg_for_acc_dicts.json`. Detector input is `data/detections/psg_pgsg_sgdet_topk100.json.gz`. PSG probes ship as `assets/psg_predicate_probe_templates.json`; replace that file the same way as VG150.

Precomputed priors live under `data/priors/`; `run_pipeline.sh` uses them by default—usually no need to rebuild.

## Run

vLLM and relation scoring both load models on GPU. Give them different cards. `VLLM_GPUS=0` keeps CoT on GPU 0 (`http://127.0.0.1:8991/v1`). `CUDA_VISIBLE_DEVICES` on the scoring command is every other card.

```bash
cd ms-swift/examples/infer/ov_sgg
VLLM_GPUS=0 MODEL_PATH=./ckpt/vg150/predcls/cot bash cot/serve_vllm.sh
```

In another terminal:

```bash
cd ms-swift/examples/infer/ov_sgg
export CKPT_ROOT=./ckpt API_BASE_URL=http://127.0.0.1:8991/v1
export CUDA_VISIBLE_DEVICES=1   # every GPU except 0; list them, e.g. 1,2,3

TASK=vg150_predcls INPUT_FILE=/path/to/vg150_test_scene_graph.json bash scripts/run_pipeline.sh

TASK=vg150_sgdet INPUT_FILE=/path/to/vg150_test_scene_graph.json DICT_FILE=/path/to/vg_dict.json bash scripts/run_pipeline.sh

TASK=psg_sgdet INPUT_FILE=/path/to/psg_val2017_test_scene_graph_abs.json DICT_FILE=/path/to/psg_for_acc_dicts.json bash scripts/run_pipeline.sh
```

One GPU cannot hold both. Do not set `CUDA_VISIBLE_DEVICES`. Add `SKIP_STAGE3=1 SKIP_EVAL=1` to the pipeline command, stop vLLM, then run it again with `SKIP_COT=1` instead.

Outputs go to `./runs/<TASK>/`. More CoT servers: `VLLM_GPUS=0,1` and a comma-separated `API_BASE_URL` (ports are `8991` + GPU id). `VLLM_GPUS=all` uses every card and leaves none for scoring until those servers stop. Set `SKIP_COT=1` if CoT JSON already exists.

| TASK | CoT | LoRA |
|------|-----|------|
| vg150_predcls | `vg150/predcls/cot` | `vg150/predcls/emb` |
| vg150_sgdet | `vg150/sgdet/cot` | `vg150/sgdet/emb` |
| psg_sgdet | `psg/sgdet/cot` | `psg/sgdet/emb` |

Hyperparameters: `configs/infer.py`. Step-by-step scripts: `scripts/01`–`04_*.sh`. Checkpoint layout: [CHECKPOINTS.md](CHECKPOINTS.md).