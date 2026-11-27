# RaRe

**Paper:** [Reasoning-Aware Relational Representation Learning for Open-Vocabulary Scene Graph Generation (RaRe)](https://arxiv.org/abs/2611.13496v1)

**Code:** [github.com/dibur03/RaRe](https://github.com/dibur03/RaRe)

Open-vocabulary scene graphs on VG150 (PredCls, SGDet) and PSG (SGDet): CoT, then relation scoring, then evaluation.

## Install

Inference uses this checkout of ms-swift:

```bash
cd ms-swift
pip install -e .
```

GRPO needs the EasyR1 environment in `train/` (Python 3.9+, PyTorch, transformers, vLLM, flash-attn). See `train/README.md`. Embedding training also needs `peft` and `qwen-vl-utils`; versions are listed in `train/embedding_training/vlm2vec_qwen_stable_env.txt`.

Download Qwen bases from [ModelScope](https://www.modelscope.cn) (used under our LoRAs and for training):

- CoT / vLLM: [Qwen/Qwen3-VL-4B-Instruct](https://www.modelscope.cn/models/Qwen/Qwen3-VL-4B-Instruct)
- Embedding / Stage3 / priors / GRPO reward: [Qwen/Qwen3-VL-Embedding-2B](https://www.modelscope.cn/models/Qwen/Qwen3-VL-Embedding-2B)

```bash
pip install -U modelscope
modelscope download --model Qwen/Qwen3-VL-4B-Instruct --local_dir /path/to/Qwen3-VL-4B-Instruct
modelscope download --model Qwen/Qwen3-VL-Embedding-2B --local_dir /path/to/Qwen3-VL-Embedding-2B
```

RaRe CoT and embedding LoRA weights: [javy03/rare-checkpoints](https://www.modelscope.cn/models/javy03/rare-checkpoints) on ModelScope. Download steps are in the inference README below. Set `EMBED_MODEL` to your local Qwen embedding directory for Stage3.

## Where to go

| Goal | Read |
| --- | --- |
| Prepare data, download checkpoints, run PredCls / SGDet | [`ms-swift/examples/infer/ov_sgg/README.md`](ms-swift/examples/infer/ov_sgg/README.md) |
| Train the embedding LoRA used at inference and as the GRPO reward | [`train/embedding_training/README.md`](train/embedding_training/README.md) |
| Retrain a text-text LoRA tied to probe sentences | [`ms-swift/examples/train/embedding/qwen3/qwen3_vl_emb_text_tt.sh`](ms-swift/examples/train/embedding/qwen3/qwen3_vl_emb_text_tt.sh) |
| GRPO for the CoT model | [`train/examples/GRPO_COT.md`](train/examples/GRPO_COT.md) |
| Edit or replace probe sentences | [`ms-swift/examples/infer/ov_sgg/assets/TEMPLATES.md`](ms-swift/examples/infer/ov_sgg/assets/TEMPLATES.md) |

## Inference

Follow `ms-swift/examples/infer/ov_sgg/README.md`. Prepare the scene-graph JSON before `scripts/run_pipeline.sh`. Detector gzip files and `(subject, object)` priors already live in that tree; the script loads them. That is the default scoring setup.

VG150 and PSG probe files ship under `ms-swift/examples/infer/ov_sgg/assets/`. They are a baseline so the pipeline runs. Write your own set when you change the model or the predicates (`assets/TEMPLATES.md`).

## Training

`train/embedding_training` is the image-text contrastive trainer. Checkpoints named `best_model_eval` are the embedding LoRAs: inference loads them from `*/emb`, and GRPO can load the same directory as `REWARD_LORA_CHECKPOINT`.

`qwen3_vl_emb_text_tt.sh` is a separate ms-swift InfoNCE run. Positives and negatives come from the probe JSON. Set `PREDICATE_TEMPLATES_JSON` to your file, and point Stage3 at that same file.

GRPO data steps are in `train/scripts/data/README.md`. The launcher is `train/examples/train_grpo_cot.sh`. After training, point vLLM `MODEL_PATH` at that checkpoint and use the inference README.

## Acknowledgements

- [ACC](https://github.com/HKUST-LongGroup/ACC) for the VG150 Swin-B detections used in SGDet.
- [PGSG / Pix2Graph](https://github.com/SHTUPLUS/Pix2Grp_CVPR2024) for the PSG detections used in SGDet.
- [veRL](https://github.com/volcengine/verl) and [EasyR1](https://github.com/hiyouga/EasyR1) for the GRPO training stack in `train/`.
- [ms-swift](https://github.com/modelscope/ms-swift) for the training and inference framework in `ms-swift/`.
